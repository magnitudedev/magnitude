// Pointwise functions of the projection epilogues, evaluated in F32 exactly as
// the portable bodies write them. The counterpart of
// `metal/lib/core/functions.h`, `cuda/lib/core/functions.cuh` and
// `cpu/lib/core/functions.rs`. Divisions round correctly
// (`seismic_div_rn`); GELU and the softcap use the bounded-error `exp` (their
// arguments are unbounded), SiLU the plain one as the Qwen SiLU does.
//
// Feed-forward activation functions, by the code the entries take
// (`activation: i32`):
//   0  SiLU          x / (1 + exp(-x))
//   1  GELU-tanh     x / (1 + exp(-2u)), u = √(2/π) (x + 0.044715 x³)
//                    (0.5 x (1 + tanh u) in its stable form)
//   2  ReLU²         max(x, 0)²
//   4  Clamped ReLU² (cap · tanh(max(x, 0) / cap))², upper 16 bits carry cap BF16
// The softcap c * tanh(z / c) is written c * (2 / (1 + exp(-2z / c)) - 1).
//
// This file is independent of any entry ABI.
#include "precise.glsl"

#define FUNCTIONS_SILU 0
#define FUNCTIONS_GELU_TANH 1
#define FUNCTIONS_RELU_SQUARED 2
#define FUNCTIONS_SITU 3
#define FUNCTIONS_CLAMPED_RELU_SQUARED 4

float functions_softcap(float cap, float z) {
    return cap * (seismic_div_rn(2.0, 1.0 + precise_exp(seismic_div_rn(-2.0 * z, cap))) - 1.0);
}

// The function is a launch word, so every form is compiled wherever this is
// inlined: SiLU and GELU share one division, whose correctly rounded form is
// long.
float functions_activate(const int function, float x) {
    const uint kind = uint(function) & 0xFFu;
    if (kind == uint(FUNCTIONS_RELU_SQUARED)) {
        const float r = max(x, 0.0);
        return r * r;
    }
    if (kind == uint(FUNCTIONS_CLAMPED_RELU_SQUARED)) {
        const float cap = uintBitsToFloat(uint(function) & 0xFFFF0000u);
        const float pos = max(x, 0.0);
        const float r = cap > 0.0 ? functions_softcap(cap, pos) : pos;
        return r * r;
    }
    float e;
    if (kind == uint(FUNCTIONS_GELU_TANH)) {
        const float u = 0.7978845608028654 * (x + 0.044715 * (x * x * x));
        e = precise_exp(-2.0 * u);
    } else {
        e = exp(-x);
    }
    return seismic_div_rn(x, 1.0 + e);
}

// A gated delta net's output gate on z, by the code the entries take
// (`gate_function: i32`): 0 SiLU, 1 sigmoid.
#define FUNCTIONS_GATE_SIGMOID 1

float functions_output_gate(const int function, float z) {
    return seismic_div_rn(function == FUNCTIONS_GATE_SIGMOID ? 1.0 : z, 1.0 + exp(-z));
}
