// message_gate_mix_norm: fused cross-pass message gate + RMSNorm to A:
//   y[m, h]   = (1 - tanh(forget)) * dest + tanh(gain) * msg
//   inv[m]    = rsqrt(mean_h(y[m, h]^2) + epsilon)
//   out[m, h] = A((y[m, h] * inv[m]) * norm[h])
// One 256-thread threadgroup per row.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.h"
#include "lib/core/reduce.h"

typedef ELEMENT_OF(SEISMIC_NORM) Norm;

kernel void message_gate_mix_norm(
    device const float *dest [[buffer(SEISMIC_BUFFER_DEST)]],
    device const float *msg [[buffer(SEISMIC_BUFFER_MSG)]],
    device const float *gain [[buffer(SEISMIC_BUFFER_GAIN)]],
    device const float *forget [[buffer(SEISMIC_BUFFER_FORGET)]],
    device const uchar *norm [[buffer(SEISMIC_BUFFER_NORM)]],
    SEISMIC_RESULT_0_PARAM(result_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partials[8];

    const ulong row = ulong(tg.x);
    const ulong q = ulong(tg.y);
    const ulong H = SEISMIC_DIM_H;
    const ulong NG = SEISMIC_DIM_NG;
    const ulong norm_row = (NG == 1ul) ? 0ul : q;
    const bool packed_gf = (SEISMIC_DIM_FH == 0ul);
    const float eps = as_type<float>(uint(SEISMIC_PARAM_EPSILON));
    device const float *dr = dest + q * SEISMIC_DEST_STRIDE_0 + row * SEISMIC_DEST_STRIDE_1;
    device const float *mr = msg + q * SEISMIC_MSG_STRIDE_0 + row * SEISMIC_MSG_STRIDE_1;
    device const float *gr = gain + row * SEISMIC_GAIN_STRIDE_0
        + (packed_gf ? (q * 2ul * H * SEISMIC_GAIN_STRIDE_1) : 0ul);
    device const float *fr = packed_gf
        ? (gr + H * SEISMIC_GAIN_STRIDE_1)
        : (forget + row * SEISMIC_FORGET_STRIDE_0);
    const ulong forget_stride_1 = packed_gf ? SEISMIC_GAIN_STRIDE_1 : SEISMIC_FORGET_STRIDE_1;
    const ulong norm_base = norm_row * SEISMIC_NORM_STRIDE_0;
    const element::Out<activation::Act> result(result_cells);
    const ulong out_base = q * SEISMIC_RESULT_0_STRIDE_0 + row * SEISMIC_RESULT_0_STRIDE_1;

    const bool fast_vec = (SEISMIC_DEST_STRIDE_2 == 1ul)
        && (SEISMIC_MSG_STRIDE_2 == 1ul)
        && (SEISMIC_GAIN_STRIDE_1 == 1ul)
        && (packed_gf || (SEISMIC_FORGET_STRIDE_1 == 1ul && (SEISMIC_FORGET_STRIDE_0 & 3ul) == 0ul))
        && (SEISMIC_NORM_STRIDE_1 == 1ul)
        && (SEISMIC_RESULT_0_STRIDE_2 == 1ul)
        && ((H & 3ul) == 0ul)
        && (H <= 4096ul)
        && ((SEISMIC_DEST_STRIDE_0 & 3ul) == 0ul)
        && ((SEISMIC_DEST_STRIDE_1 & 3ul) == 0ul)
        && ((SEISMIC_MSG_STRIDE_0 & 3ul) == 0ul)
        && ((SEISMIC_MSG_STRIDE_1 & 3ul) == 0ul)
        && ((SEISMIC_GAIN_STRIDE_0 & 3ul) == 0ul);

    if (fast_vec) {
        const ulong vecs = H >> 2;
        device const float4 *dr4 = reinterpret_cast<device const float4 *>(dr);
        device const float4 *mr4 = reinterpret_cast<device const float4 *>(mr);
        device const float4 *gr4 = reinterpret_cast<device const float4 *>(gr);
        device const float4 *fr4 = reinterpret_cast<device const float4 *>(fr);
        float4 y_reg[4];
        int n_chunks = 0;
        float sq = 0.0f;
        for (int c = 0; c < 4; ++c) {
            const ulong v_idx = ulong(thread_index) + ulong(c) * 256ul;
            if (v_idx < vecs) {
                const float4 d = dr4[v_idx];
                const float4 m = mr4[v_idx];
                const float4 g = gr4[v_idx];
                const float4 f = fr4[v_idx];
                const float4 tf = 2.0f / (1.0f + metal::exp(-2.0f * f)) - 1.0f;
                const float4 tg = 2.0f / (1.0f + metal::exp(-2.0f * g)) - 1.0f;
                const float4 y = (1.0f - tf) * d + tg * m;
                y_reg[c] = y;
                sq = metal::fma(y.x, y.x, sq);
                sq = metal::fma(y.y, y.y, sq);
                sq = metal::fma(y.z, y.z, sq);
                sq = metal::fma(y.w, y.w, sq);
                n_chunks = c + 1;
            }
        }
        const float inv = metal::rsqrt(reduce::group_sum<8>(sq, partials, sg, lane) / float(H) + eps);
        device const typename Norm::storage *norm_s =
            reinterpret_cast<device const typename Norm::storage *>(norm) + norm_base;
        for (int c = 0; c < n_chunks; ++c) {
            const ulong off = (ulong(thread_index) + ulong(c) * 256ul) << 2;
            const float4 nv = Norm::load4(norm_s + off);
            result.put4(out_base + off, (y_reg[c] * inv) * nv);
        }
        return;
    }

    constexpr ulong CACHE = 32ul;
    const bool can_cache = H <= CACHE * 256ul;
    float cached[CACHE];
    float sq = 0.0f;

    if (can_cache) {
        for (ulong slot = 0ul; slot < CACHE; ++slot) {
            const ulong i = ulong(thread_index) + slot * 256ul;
            if (i < H) {
                const float d = dr[i * SEISMIC_DEST_STRIDE_2];
                const float m = mr[i * SEISMIC_MSG_STRIDE_2];
                const float g = gr[i * SEISMIC_GAIN_STRIDE_1];
                const float f = fr[i * forget_stride_1];
                const float tf = 2.0f / (1.0f + metal::exp(-2.0f * f)) - 1.0f;
                const float tg = 2.0f / (1.0f + metal::exp(-2.0f * g)) - 1.0f;
                const float y = (1.0f - tf) * d + tg * m;
                cached[slot] = y;
                sq = metal::fma(y, y, sq);
            }
        }
        const float inv = metal::rsqrt(reduce::group_sum<8>(sq, partials, sg, lane) / float(H) + eps);
        for (ulong slot = 0ul; slot < CACHE; ++slot) {
            const ulong i = ulong(thread_index) + slot * 256ul;
            if (i < H) {
                const float nv = element::at<Norm>(norm, norm_base + i * SEISMIC_NORM_STRIDE_1);
                result.put(out_base + i * SEISMIC_RESULT_0_STRIDE_2, (cached[slot] * inv) * nv);
            }
        }
    } else {
        for (ulong i = thread_index; i < H; i += 256u) {
            const float d = dr[i * SEISMIC_DEST_STRIDE_2];
            const float m = mr[i * SEISMIC_MSG_STRIDE_2];
            const float g = gr[i * SEISMIC_GAIN_STRIDE_1];
            const float f = fr[i * forget_stride_1];
            const float tf = 2.0f / (1.0f + metal::exp(-2.0f * f)) - 1.0f;
            const float tg = 2.0f / (1.0f + metal::exp(-2.0f * g)) - 1.0f;
            const float y = (1.0f - tf) * d + tg * m;
            sq = metal::fma(y, y, sq);
        }
        const float inv = metal::rsqrt(reduce::group_sum<8>(sq, partials, sg, lane) / float(H) + eps);
        for (ulong i = thread_index; i < H; i += 256u) {
            const float d = dr[i * SEISMIC_DEST_STRIDE_2];
            const float m = mr[i * SEISMIC_MSG_STRIDE_2];
            const float g = gr[i * SEISMIC_GAIN_STRIDE_1];
            const float f = fr[i * forget_stride_1];
            const float tf = 2.0f / (1.0f + metal::exp(-2.0f * f)) - 1.0f;
            const float tg = 2.0f / (1.0f + metal::exp(-2.0f * g)) - 1.0f;
            const float y = (1.0f - tf) * d + tg * m;
            const float nv = element::at<Norm>(norm, norm_base + i * SEISMIC_NORM_STRIDE_1);
            result.put(out_base + i * SEISMIC_RESULT_0_STRIDE_2, (y * inv) * nv);
        }
    }
}
