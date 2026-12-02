// Shared CUDA helpers for `message_gate_mix` and `message_gate_mix_norm`:
//   - Stable F32 tanh gate blending `(1 - tanh(f)) * dest + tanh(g) * msg`
//   - Same-type 16-bit Tensor-Core `m16n8k16` MMA traits (`Bf16` and `F16`)
//   - Conflict-free XOR-swizzled K=64 `cp.async` staging and `ldmatrix` readers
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

// Cooperatively issue `cp.async.16` copies for `[rows, 64]` 16-bit elements of
// type `Elem` starting at `(row_base, col_off, k0)` into `dst_sh`, zero-filling
// rows `>= max_row` or columns `>= K`. Requires `(K & 7u) == 0u`,
// `(src_stride0 & 7u) == 0u`, `(col_off & 7u) == 0u`, and 16-byte alignment of `src_bytes`.
template <class Elem>
__device__ __forceinline__ void cp_async_swizzled_k64(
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
            const bool valid = (row < max_row) && (k < K);
            const u16 *gptr = valid ? (src + row * src_stride0 + col_off + k) : src;
            u16 *sptr = dst_sh + swizzle_k64(r, c8 << 3);
            seismic_cp_async_16_zfill(sptr, gptr, valid ? 16u : 0u);
        }
    }
}

// Load one `16x16` `m16n8k16` A-fragment (`a[0..3]`) from `a_sh` via `ldmatrix.x4`.
__device__ __forceinline__ void ldmatrix_a_k16(
    const u16 *a_sh, u32 row_off, u32 k_off, u32 lane, u32 (&a)[4]) {
    const u32 r = row_off + (lane & 15u);
    const u32 k = k_off + ((lane >> 4) << 3);
    seismic_ldmatrix_x4(a, a_sh + swizzle_k64(r, k));
}

// Load a paired `16x8` `m16n8k16` B-fragment for both `wg_sh` (`b4[0..1]`) and
// `wf_sh` (`b4[2..3]`) at weight row `w_row_off` and `k_off` in one `ldmatrix.x4`.
__device__ __forceinline__ void ldmatrix_b_pair_k16(
    const u16 *wg_sh, const u16 *wf_sh, u32 w_row_off, u32 k_off, u32 lane, u32 (&b4)[4]) {
    const u16 *src = ((lane & 16u) == 0u) ? wg_sh : wf_sh;
    const u32 r = w_row_off + (lane & 7u);
    const u32 k = k_off + (lane & 8u);
    seismic_ldmatrix_x4(b4, src + swizzle_k64(r, k));
}

} // namespace message_gate
