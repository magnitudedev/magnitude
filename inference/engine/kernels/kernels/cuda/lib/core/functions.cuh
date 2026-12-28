// Pointwise functions of the projection epilogues, evaluated in F32 exactly as
// the portable bodies write them. The counterpart of
// `metal/lib/core/functions.h`, `vulkan/lib/core/functions.glsl` and
// `cpu/lib/core/functions.rs`.
//
// Feed-forward activation functions, by the code the entries take
// (`activation: i32`):
//   0  SiLU          x / (1 + exp(-x))
//   1  GELU-tanh     x / (1 + exp(-2u)), u = √(2/π) (x + 0.044715 x³)
//                    (0.5 x (1 + tanh u) in its stable form)
//   2  ReLU²         max(x, 0)²
//   4  Clamped ReLU² (cap · tanh(max(x, 0) / cap))², upper 16 bits carry cap's BF16 bits
// The softcap c * tanh(z / c) is written c * (2 / (1 + exp(-2z / c)) - 1).
//
// This file is independent of any entry ABI.

namespace functions {

constexpr int silu = 0;
constexpr int gelu_tanh = 1;
constexpr int relu_squared = 2;
constexpr int situ = 3;
constexpr int clamped_relu_squared = 4;

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float softcap(float cap, float z) {
    return cap * (2.0f / (1.0f + expf(-2.0f * z / cap)) - 1.0f);
}

__device__ __forceinline__ float activate(int function, float x) {
    const unsigned int kind = static_cast<unsigned int>(function) & 0xFFu;
    if (kind == static_cast<unsigned int>(gelu_tanh)) {
        const float u = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
        return x / (1.0f + expf(-2.0f * u));
    }
    if (kind == static_cast<unsigned int>(relu_squared)) {
        const float r = fmaxf(x, 0.0f);
        return r * r;
    }
    if (kind == static_cast<unsigned int>(clamped_relu_squared)) {
        const float cap = __uint_as_float(static_cast<unsigned int>(function) & 0xFFFF0000u);
        const float pos = fmaxf(x, 0.0f);
        const float r = cap > 0.0f ? softcap(cap, pos) : pos;
        return r * r;
    }
    return x / (1.0f + expf(-x));
}

// A gated delta net's output gate on z, by the code the entries take
// (`gate_function: i32`): 0 SiLU, 1 sigmoid.
constexpr int gate_sigmoid = 1;

__device__ __forceinline__ float output_gate(int function, float z) {
    if (function == gate_sigmoid)
        return sigmoid(z);
    return z / (1.0f + expf(-z));
}

} // namespace functions
