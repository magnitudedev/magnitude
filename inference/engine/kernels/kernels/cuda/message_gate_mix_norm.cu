// message_gate_mix_norm: fused cross-pass message gate + RMSNorm to A:
//   y[m, h]   = (1 - tanh(forget)) * dest + tanh(gain) * msg
//   inv[m]    = rsqrt(mean_h(y[m, h]^2) + epsilon)
//   out[m, h] = A((y[m, h] * inv[m]) * norm[h])
// One 256-thread block per row.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"
#include "lib/core/reduce.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using element::u64;
using element::u8;

extern "C" __global__ void message_gate_mix_norm(SEISMIC_KERNEL_PARAMS) {
    using Norm = ELEMENT_OF(SEISMIC_NORM);
    __shared__ float partials[32];

    const u64 row = blockIdx.x;
    const u64 H = SEISMIC_DIM_H;
    const float eps = __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON);
    const float *dest = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_DEST))
        + row * SEISMIC_DEST_STRIDE_0;
    const float *msg = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MSG))
        + row * SEISMIC_MSG_STRIDE_0;
    const float *gain = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_GAIN))
        + row * SEISMIC_GAIN_STRIDE_0;
    const float *forget = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_FORGET))
        + row * SEISMIC_FORGET_STRIDE_0;
    const u8 *norm = SEISMIC_PTR(SEISMIC_BUFFER_NORM);
    const auto result = SEISMIC_RESULT_0_OUT.offset(row * SEISMIC_RESULT_0_STRIDE_0);

    // Static norm weights: warm L2 before waiting on predecessor.
    if (static_cast<u64>(threadIdx.x) < H)
        seismic_prefetch_l2(norm + static_cast<u64>(threadIdx.x) * SEISMIC_NORM_STRIDE_0 * Norm::bytes);
    seismic_dependency_start();

    const bool fast_vec = (SEISMIC_DEST_STRIDE_1 == 1u)
        && (SEISMIC_MSG_STRIDE_1 == 1u)
        && (SEISMIC_GAIN_STRIDE_1 == 1u)
        && (SEISMIC_FORGET_STRIDE_1 == 1u)
        && (SEISMIC_NORM_STRIDE_0 == 1u)
        && (SEISMIC_RESULT_0_STRIDE_1 == 1u)
        && ((H & 3u) == 0u)
        && (H <= 4096u);

    if (fast_vec) {
        const u64 vecs = H >> 2;
        float y_reg[4][4];
        int n_chunks = 0;
        float sq = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const u64 v_idx = static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u;
            if (v_idx < vecs) {
                const u64 off = v_idx << 2;
                float d[4], m[4], g[4], f[4];
                activation::load4_f32_aligned(dest + off, d);
                activation::load4_f32_aligned(msg + off, m);
                activation::load4_f32_aligned(gain + off, g);
                activation::load4_f32_aligned(forget + off, f);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float tf = 2.0f / (1.0f + expf(-2.0f * f[k])) - 1.0f;
                    const float tg = 2.0f / (1.0f + expf(-2.0f * g[k])) - 1.0f;
                    const float y = (1.0f - tf) * d[k] + tg * m[k];
                    y_reg[c][k] = y;
                    sq = seismic_fma_rn(y, y, sq);
                }
                n_chunks = c + 1;
            }
        }
        const float inv = rsqrtf(reduce::group_sum(sq, partials) / (float)H + eps);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < n_chunks) {
                const u64 off = (static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u) << 2;
                float nv[4], out_v[4];
                if ((reinterpret_cast<u64>(norm + off * Norm::bytes) & (4u * Norm::bytes - 1u)) == 0u) {
                    element::span<Norm, 4, true>(norm, off, nv);
                } else {
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        nv[k] = element::at<Norm>(norm, off + k);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    out_v[k] = (y_reg[c][k] * inv) * nv[k];
                activation::put4_aligned(result, off, out_v);
            }
        }
        return;
    }

    constexpr u64 CACHE = 32ull;
    const bool can_cache = H <= CACHE * 256ull;
    float cached[CACHE];
    float sq = 0.0f;

    if (can_cache) {
#pragma unroll
        for (u64 slot = 0; slot < CACHE; ++slot) {
            const u64 i = (u64)threadIdx.x + slot * 256ull;
            if (i < H) {
                const float d = dest[i * SEISMIC_DEST_STRIDE_1];
                const float m = msg[i * SEISMIC_MSG_STRIDE_1];
                const float g = gain[i * SEISMIC_GAIN_STRIDE_1];
                const float f = forget[i * SEISMIC_FORGET_STRIDE_1];
                const float tf = 2.0f / (1.0f + expf(-2.0f * f)) - 1.0f;
                const float tg = 2.0f / (1.0f + expf(-2.0f * g)) - 1.0f;
                const float y = (1.0f - tf) * d + tg * m;
                cached[slot] = y;
                sq = seismic_fma_rn(y, y, sq);
            }
        }
        const float inv = rsqrtf(reduce::group_sum(sq, partials) / (float)H + eps);
#pragma unroll
        for (u64 slot = 0; slot < CACHE; ++slot) {
            const u64 i = (u64)threadIdx.x + slot * 256ull;
            if (i < H) {
                const float nv = element::at<Norm>(norm, i * SEISMIC_NORM_STRIDE_0);
                result.put(i * SEISMIC_RESULT_0_STRIDE_1, (cached[slot] * inv) * nv);
            }
        }
    } else {
        for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
            const float d = dest[i * SEISMIC_DEST_STRIDE_1];
            const float m = msg[i * SEISMIC_MSG_STRIDE_1];
            const float g = gain[i * SEISMIC_GAIN_STRIDE_1];
            const float f = forget[i * SEISMIC_FORGET_STRIDE_1];
            const float tf = 2.0f / (1.0f + expf(-2.0f * f)) - 1.0f;
            const float tg = 2.0f / (1.0f + expf(-2.0f * g)) - 1.0f;
            const float y = (1.0f - tf) * d + tg * m;
            sq = seismic_fma_rn(y, y, sq);
        }
        const float inv = rsqrtf(reduce::group_sum(sq, partials) / (float)H + eps);
        for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
            const float d = dest[i * SEISMIC_DEST_STRIDE_1];
            const float m = msg[i * SEISMIC_MSG_STRIDE_1];
            const float g = gain[i * SEISMIC_GAIN_STRIDE_1];
            const float f = forget[i * SEISMIC_FORGET_STRIDE_1];
            const float tf = 2.0f / (1.0f + expf(-2.0f * f)) - 1.0f;
            const float tg = 2.0f / (1.0f + expf(-2.0f * g)) - 1.0f;
            const float y = (1.0f - tf) * d + tg * m;
            const float nv = element::at<Norm>(norm, i * SEISMIC_NORM_STRIDE_0);
            result.put(i * SEISMIC_RESULT_0_STRIDE_1, (y * inv) * nv);
        }
    }
}
