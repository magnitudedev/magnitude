// rms_concat: `[RMS(a, eps) || RMS(b, eps)]` rounded to A.
// When `QA == 1`, one block per row computes `RMS(a[0, row])` once in registers
// and broadcasts it across all `Q` output slices (`[M, Q * 2 * H] A`).
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"
#include "lib/core/reduce.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using element::u64;

namespace {

template <int Q_CNT>
__device__ __forceinline__ void rms_concat_broadcast_fast(
    const float *a_base,
    const float *b_base,
    const element::Out<activation::Act> &out_row,
    float *partials,
    u64 H,
    u64 b_s0,
    float eps) {
    const u64 vecs = H >> 2;
    const float inv_h = 1.0f / static_cast<float>(H);
    float a_reg[4][4];
    float b_reg[Q_CNT][4][4];
    float sq[1 + Q_CNT];
    sq[0] = 0.0f;
#pragma unroll
    for (int qi = 0; qi < Q_CNT; ++qi)
        sq[1 + qi] = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const u64 v_idx = static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u;
        if (v_idx < vecs) {
            const u64 off = v_idx << 2;
            activation::load4_f32_aligned(a_base + off, a_reg[c]);
#pragma unroll
            for (int qi = 0; qi < Q_CNT; ++qi)
                activation::load4_f32_aligned(b_base + static_cast<u64>(qi) * b_s0 + off, b_reg[qi][c]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                sq[0] = seismic_fma_rn(a_reg[c][k], a_reg[c][k], sq[0]);
#pragma unroll
                for (int qi = 0; qi < Q_CNT; ++qi)
                    sq[1 + qi] = seismic_fma_rn(b_reg[qi][c][k], b_reg[qi][c][k], sq[1 + qi]);
            }
        }
    }
    reduce::group_sum_n<1 + Q_CNT>(sq, partials);
    const float inv_a = rsqrtf(sq[0] * inv_h + eps);
    float inv_b[Q_CNT];
#pragma unroll
    for (int qi = 0; qi < Q_CNT; ++qi)
        inv_b[qi] = rsqrtf(sq[1 + qi] * inv_h + eps);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const u64 v_idx = static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u;
        if (v_idx < vecs) {
            const u64 off = v_idx << 2;
            float out_a[4] = {
                a_reg[c][0] * inv_a, a_reg[c][1] * inv_a,
                a_reg[c][2] * inv_a, a_reg[c][3] * inv_a
            };
#pragma unroll
            for (int qi = 0; qi < Q_CNT; ++qi) {
                const auto result = out_row.offset(static_cast<u64>(qi) * 2u * H);
                float out_b[4] = {
                    b_reg[qi][c][0] * inv_b[qi], b_reg[qi][c][1] * inv_b[qi],
                    b_reg[qi][c][2] * inv_b[qi], b_reg[qi][c][3] * inv_b[qi]
                };
                activation::put4_aligned(result, off, out_a);
                activation::put4_aligned(result, H + off, out_b);
            }
        }
    }
}

} // namespace

extern "C" __global__ void rms_concat(SEISMIC_KERNEL_PARAMS) {
    __shared__ float partials[32];
    const u64 row = blockIdx.x;
    const u64 H = SEISMIC_DIM_H;
    const u64 Q = SEISMIC_DIM_Q;
    const bool broadcast_a = (SEISMIC_DIM_QA == 1u);
    const u64 q_lo = broadcast_a ? 0u : static_cast<u64>(blockIdx.y);
    const u64 q_hi = broadcast_a ? Q : (q_lo + 1u);
    const float eps = __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON);
    const float *a_base = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_A))
        + row * SEISMIC_A_STRIDE_1;
    const float *b_base = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_B))
        + row * SEISMIC_B_STRIDE_1;
    const auto out_row = SEISMIC_RESULT_0_OUT.offset(row * SEISMIC_RESULT_0_STRIDE_0);

    seismic_dependency_start();

    const bool fast_vec = (SEISMIC_A_STRIDE_2 == 1u)
        && (SEISMIC_B_STRIDE_2 == 1u)
        && (SEISMIC_RESULT_0_STRIDE_1 == 1u)
        && ((SEISMIC_A_STRIDE_0 & 3u) == 0u)
        && ((SEISMIC_A_STRIDE_1 & 3u) == 0u)
        && ((SEISMIC_B_STRIDE_0 & 3u) == 0u)
        && ((SEISMIC_B_STRIDE_1 & 3u) == 0u)
        && ((SEISMIC_RESULT_0_STRIDE_0 & 3u) == 0u)
        && ((H & 3u) == 0u)
        && (H <= 4096u);

    if (fast_vec) {
        const u64 vecs = H >> 2;
        const float inv_h = 1.0f / static_cast<float>(H);
        if (broadcast_a && Q <= 3u) {
            if (Q == 1u) {
                rms_concat_broadcast_fast<1>(a_base, b_base, out_row, partials, H, SEISMIC_B_STRIDE_0, eps);
            } else if (Q == 2u) {
                rms_concat_broadcast_fast<2>(a_base, b_base, out_row, partials, H, SEISMIC_B_STRIDE_0, eps);
            } else {
                rms_concat_broadcast_fast<3>(a_base, b_base, out_row, partials, H, SEISMIC_B_STRIDE_0, eps);
            }
            return;
        }
        float a_reg[4][4];
        float inv_a = 0.0f;
        if (broadcast_a) {
            float sq_a = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const u64 v_idx = static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u;
                if (v_idx < vecs) {
                    const u64 off = v_idx << 2;
                    activation::load4_f32_aligned(a_base + off, a_reg[c]);
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        sq_a = seismic_fma_rn(a_reg[c][k], a_reg[c][k], sq_a);
                }
            }
            inv_a = rsqrtf(reduce::group_sum(sq_a, partials) * inv_h + eps);
        }

        for (u64 q = q_lo; q < q_hi; ++q) {
            const float *br = b_base + q * SEISMIC_B_STRIDE_0;
            const auto result = out_row.offset(q * 2u * H);
            float b_reg[4][4];
            if (broadcast_a) {
                float sq_b = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const u64 v_idx = static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u;
                    if (v_idx < vecs) {
                        const u64 off = v_idx << 2;
                        activation::load4_f32_aligned(br + off, b_reg[c]);
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            sq_b = seismic_fma_rn(b_reg[c][k], b_reg[c][k], sq_b);
                    }
                }
                const float inv_b = rsqrtf(reduce::group_sum(sq_b, partials) * inv_h + eps);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const u64 v_idx = static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u;
                    if (v_idx < vecs) {
                        const u64 off = v_idx << 2;
                        float out_a[4] = {
                            a_reg[c][0] * inv_a, a_reg[c][1] * inv_a,
                            a_reg[c][2] * inv_a, a_reg[c][3] * inv_a
                        };
                        float out_b[4] = {
                            b_reg[c][0] * inv_b, b_reg[c][1] * inv_b,
                            b_reg[c][2] * inv_b, b_reg[c][3] * inv_b
                        };
                        activation::put4_aligned(result, off, out_a);
                        activation::put4_aligned(result, H + off, out_b);
                    }
                }
            } else {
                const float *ar = a_base + q * SEISMIC_A_STRIDE_0;
                float sq[2] = {0.0f, 0.0f};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const u64 v_idx = static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u;
                    if (v_idx < vecs) {
                        const u64 off = v_idx << 2;
                        activation::load4_f32_aligned(ar + off, a_reg[c]);
                        activation::load4_f32_aligned(br + off, b_reg[c]);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            sq[0] = seismic_fma_rn(a_reg[c][k], a_reg[c][k], sq[0]);
                            sq[1] = seismic_fma_rn(b_reg[c][k], b_reg[c][k], sq[1]);
                        }
                    }
                }
                reduce::group_sum_n<2>(sq, partials);
                const float q_inv_a = rsqrtf(sq[0] * inv_h + eps);
                const float q_inv_b = rsqrtf(sq[1] * inv_h + eps);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const u64 v_idx = static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u;
                    if (v_idx < vecs) {
                        const u64 off = v_idx << 2;
                        float out_a[4] = {
                            a_reg[c][0] * q_inv_a, a_reg[c][1] * q_inv_a,
                            a_reg[c][2] * q_inv_a, a_reg[c][3] * q_inv_a
                        };
                        float out_b[4] = {
                            b_reg[c][0] * q_inv_b, b_reg[c][1] * q_inv_b,
                            b_reg[c][2] * q_inv_b, b_reg[c][3] * q_inv_b
                        };
                        activation::put4_aligned(result, off, out_a);
                        activation::put4_aligned(result, H + off, out_b);
                    }
                }
            }
        }
        return;
    }

    const float inv_h = 1.0f / static_cast<float>(H);
    float inv_a = 0.0f;
    if (broadcast_a) {
        float sq_a = 0.0f;
        for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
            const float va = a_base[i * SEISMIC_A_STRIDE_2];
            sq_a = seismic_fma_rn(va, va, sq_a);
        }
        inv_a = rsqrtf(reduce::group_sum(sq_a, partials) * inv_h + eps);
    }
    for (u64 q = q_lo; q < q_hi; ++q) {
        const float *ar = a_base + (broadcast_a ? 0u : q * SEISMIC_A_STRIDE_0);
        const float *br = b_base + q * SEISMIC_B_STRIDE_0;
        const auto result = out_row.offset((q * 2u * H) * SEISMIC_RESULT_0_STRIDE_1);
        float q_inv_a = inv_a;
        float sq_b = 0.0f;
        if (broadcast_a) {
            for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
                const float vb = br[i * SEISMIC_B_STRIDE_2];
                sq_b = seismic_fma_rn(vb, vb, sq_b);
            }
            sq_b = reduce::group_sum(sq_b, partials);
        } else {
            float sq[2] = {0.0f, 0.0f};
            for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
                const float va = ar[i * SEISMIC_A_STRIDE_2];
                const float vb = br[i * SEISMIC_B_STRIDE_2];
                sq[0] = seismic_fma_rn(va, va, sq[0]);
                sq[1] = seismic_fma_rn(vb, vb, sq[1]);
            }
            reduce::group_sum_n<2>(sq, partials);
            q_inv_a = rsqrtf(sq[0] * inv_h + eps);
            sq_b = sq[1];
        }
        const float q_inv_b = rsqrtf(sq_b * inv_h + eps);
        for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
            result.put(i * SEISMIC_RESULT_0_STRIDE_1, ar[i * SEISMIC_A_STRIDE_2] * q_inv_a);
            result.put((H + i) * SEISMIC_RESULT_0_STRIDE_1, br[i * SEISMIC_B_STRIDE_2] * q_inv_b);
        }
    }
}
