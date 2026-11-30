// Shared CUDA helpers for `message_gate_mix` and `message_gate_mix_norm`:
//   - Stable F32 tanh gate blending `(1 - tanh(f)) * dest + tanh(g) * msg`
//   - Same-type 16-bit Tensor-Core `m16n8k16` MMA traits (`Bf16` and `F16`)
//   - Conflict-free XOR-swizzled K=64 shared staging for `[rows, 64]` tiles
#pragma once
#include <seismic/element.cuh>

namespace message_gate {

using element::u16;
using element::u32;
using element::u64;
using element::u8;

__device__ __forceinline__ float stable_tanh(float x) {
    return 2.0f / (1.0f + expf(-2.0f * x)) - 1.0f;
}

__device__ __forceinline__ float blend(float d, float m, float g, float f) {
    const float tf = stable_tanh(f);
    const float tg = stable_tanh(g);
    return (1.0f - tf) * d + tg * m;
}

// Same-type 16-bit Tensor-Core MMA (`m16n8k16`, F32 accumulate). Mixed 16-bit
// `(Bf16, F16)` operands take the F32 CUDA-core path so neither range overflows
// during cross-conversion (e.g. `Bf16` 65536 * `F16` 2^-16 == 1.0).
template <class W> struct Mma16 {
    static constexpr bool supported = false;
    __device__ static __forceinline__ void mma(float (&)[4], const u32 (&)[4], const u32 (&)[2]) {}
};

template <> struct Mma16<element::Bf16> {
    static constexpr bool supported = true;
    __device__ static __forceinline__ void mma(float (&acc)[4], const u32 (&a)[4], const u32 (&b)[2]) {
        seismic_mma_m16n8k16_bf16(acc, a, b);
    }
};

template <> struct Mma16<element::F16> {
    static constexpr bool supported = true;
    __device__ static __forceinline__ void mma(float (&acc)[4], const u32 (&a)[4], const u32 (&b)[2]) {
        seismic_mma_m16n8k16_f16(acc, a, b);
    }
};

// Bank-conflict-free index into a `[ROWS, 64]` u16 shared-memory tile
// (`8` 16-byte chunks per row XORed with `row & 7`).
__device__ __forceinline__ u32 swizzle_k64(u32 r, u32 k) {
    const u32 c8 = k >> 3;
    return (r << 6) | (((c8 ^ (r & 7u)) << 3) | (k & 7u));
}

// Cooperatively load `[rows, 64]` 16-bit elements of type `Elem` starting at
// `(row_base, col_off, k0)` into `dst_sh`, zero-padding rows `>= max_row` or
// columns `>= K`. Requires 256 threads and 16-byte row alignment.
template <class Elem>
__device__ __forceinline__ void load_swizzled_k64(
    u16 *dst_sh,
    const u8 *src_bytes,
    u64 row_base,
    u64 max_row,
    u64 col_off,
    u64 src_stride0,
    u64 k0,
    u64 K,
    u32 rows) {
    if constexpr (Elem::bytes == 2u) {
        const u32 total_chunks = rows << 3;
        const u16 *src = reinterpret_cast<const u16 *>(src_bytes);
        for (u32 idx = threadIdx.x; idx < total_chunks; idx += blockDim.x) {
            const u32 r = idx >> 3;
            const u32 c8 = idx & 7u;
            const u64 row = row_base + static_cast<u64>(r);
            const u64 k = k0 + static_cast<u64>(c8 << 3);
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (row < max_row && k < K) {
                const u16 *ptr = src + row * src_stride0 + col_off + k;
                if (k + 8u <= K) {
                    v = *reinterpret_cast<const uint4 *>(ptr);
                } else {
                    u16 tail[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                    for (u64 i = 0u; k + i < K; ++i)
                        tail[i] = ptr[i];
                    v = *reinterpret_cast<const uint4 *>(tail);
                }
            }
            *reinterpret_cast<uint4 *>(dst_sh + swizzle_k64(r, c8 << 3)) = v;
        }
    }
}

// Read one 16x16 `m16n8k16` A-fragment pair `(a[0..3])` from `a_sh` at `row_off`, `k_off`.
// When `SINGLE_HALF == true`, only rows `0..7` are read (`a[1] = a[3] = 0`).
template <bool SINGLE_HALF = false>
__device__ __forceinline__ void read_a_frag_k16(
    const u16 *a_sh, u32 row_off, u32 k_off, u32 g, u32 t, u32 (&a)[4]) {
    const u32 *a_u32 = reinterpret_cast<const u32 *>(a_sh);
    const u32 k_lo = k_off + (t << 1);
    const u32 k_hi = k_lo + 8u;
    a[0] = a_u32[swizzle_k64(row_off + g, k_lo) >> 1];
    a[2] = a_u32[swizzle_k64(row_off + g, k_hi) >> 1];
    if constexpr (SINGLE_HALF) {
        a[1] = 0u;
        a[3] = 0u;
    } else {
        a[1] = a_u32[swizzle_k64(row_off + g + 8u, k_lo) >> 1];
        a[3] = a_u32[swizzle_k64(row_off + g + 8u, k_hi) >> 1];
    }
}

// Read one 16x8 `m16n8k16` B-fragment `(b[0..1])` from `w_sh` at weight row `w_row_off + g`, `k_off`.
__device__ __forceinline__ void read_b_frag_k16(
    const u16 *w_sh, u32 w_row_off, u32 k_off, u32 g, u32 t, u32 (&b)[2]) {
    const u32 *w_u32 = reinterpret_cast<const u32 *>(w_sh);
    const u32 k_lo = k_off + (t << 1);
    b[0] = w_u32[swizzle_k64(w_row_off + g, k_lo) >> 1];
    b[1] = w_u32[swizzle_k64(w_row_off + g, k_lo + 8u) >> 1];
}

} // namespace message_gate
