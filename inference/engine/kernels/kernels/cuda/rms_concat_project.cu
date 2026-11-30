// rms_concat_project: fused `[RMS(a, eps) || RMS(b, eps)] @ W^T` rounded to A.
// Eliminates materializing `[M, Q * 2 * H]` between `rms_concat` and `W_down`.
//
// Fast path (BF16 A & W, H % 64 == 0, aligned contiguous rows):
// computes `inv_a` and `inv_b[0..Q_CNT]` per 32-row tile first, then scales
// `a * inv_a` and `b * inv_b` BEFORE BF16 rounding into SMEM and Tensor-Core
// `m16n8k16` GEMM (`BM=32, BN=64, BK=64`, 8 warps = 256 threads, 12 KiB SMEM).
// Normalizing before BF16 quantization matches `attn_res.seismic` exactly:
// prevents F32 dot overflow on large inputs (`a ~ 1e17, W ~ 1e22`) and matches
// post-normalization BF16 cancellation while halving MMA accumulator registers.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"
#include "lib/core/message_gate.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using element::u16;
using element::u32;
using element::u64;
using element::u8;

namespace {

template <int Q_CNT>
__device__ __forceinline__ void rms_concat_project_bf16_mma(
    const float *a_ptr,
    const float *b_ptr,
    const u8 *w_ptr,
    const element::Out<activation::Act> &out_base,
    u16 *a_sh,
    u16 *w_sh,
    u64 q_lo,
    u64 n_base,
    u64 M,
    u64 H,
    u64 R,
    bool broadcast_a,
    float eps,
    const seismic_words_t &seismic_words_value) {
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2;
    const u32 t = lane & 3u;
    const u32 wm = warp >> 2;       // 0..1 (16 rows per warp -> 32 rows/CTA)
    const u32 wn = warp & 3u;       // 0..3 (16 cols per warp -> 64 cols/CTA)
    const u32 a_row_off = wm * 16u;
    const u32 w_row_off = wn * 16u;
    const u32 row_t = tid >> 3;     // 0..31 (32 rows per CTA)
    const u32 col_t = tid & 7u;     // 0..7  (8 threads x 4 A/B pairs = 64 interleaved cols/row)
    const u64 k_tiles_sq = H >> 6;
    const u64 k_tiles_ab = H >> 5;  // 32 A + 32 B = 64 interleaved K per MMA tile
    const float inv_h = 1.0f / static_cast<float>(H);
    const u64 m_tiles = (M + 31u) >> 5;

    auto load_interleaved_ab_to_bf16_sh = [&](
        const float *a_base,
        u64 a_row_stride,
        const float *b_base,
        u64 b_row_stride,
        u64 m_base,
        u64 k0,
        float inv_a_val,
        float inv_b_val) {
        const u64 row = m_base + static_cast<u64>(row_t);
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (row < M) {
            const u64 col = k0 + static_cast<u64>(col_t << 2);
            const float4 va = *reinterpret_cast<const float4 *>(a_base + row * a_row_stride + col);
            const float4 vb = *reinterpret_cast<const float4 *>(b_base + row * b_row_stride + col);
            // Interleave [na[k], nb[k]] pairs in K so every m16n8k16 MMA pairs
            // 8 A elements with 8 B elements (matching attn_res.seismic
            // alternating A/B accumulation and preventing F32 overflow when
            // W_a and W_b cancel at large magnitude).
            packed.x = seismic_pack_bf16x2(va.x * inv_a_val, vb.x * inv_b_val);
            packed.y = seismic_pack_bf16x2(va.y * inv_a_val, vb.y * inv_b_val);
            packed.z = seismic_pack_bf16x2(va.z * inv_a_val, vb.z * inv_b_val);
            packed.w = seismic_pack_bf16x2(va.w * inv_a_val, vb.w * inv_b_val);
        }
        *reinterpret_cast<uint4 *>(a_sh + message_gate::swizzle_k64(row_t, col_t << 3)) = packed;
    };

    auto load_interleaved_w_to_bf16_sh = [&](u16 *w_sh, const u8 *w_q, u64 k0) {
        const u16 *w_q16 = reinterpret_cast<const u16 *>(w_q);
        const u64 col = k0 + static_cast<u64>(col_t << 2);
#pragma unroll
        for (u32 half = 0u; half < 2u; ++half) {
            const u32 wr = (half << 5) + row_t;
            const u64 n = n_base + static_cast<u64>(wr);
            uint4 packed = make_uint4(0u, 0u, 0u, 0u);
            if (n < R) {
                const u16 *w_row = w_q16 + n * SEISMIC_WEIGHT_STRIDE_1;
                const uint2 wa2 = *reinterpret_cast<const uint2 *>(w_row + col);
                const uint2 wb2 = *reinterpret_cast<const uint2 *>(w_row + H + col);
                packed.x = (wa2.x & 0xffffu) | ((wb2.x & 0xffffu) << 16);
                packed.y = (wa2.x >> 16) | (wb2.x & 0xffff0000u);
                packed.z = (wa2.y & 0xffffu) | ((wb2.y & 0xffffu) << 16);
                packed.w = (wa2.y >> 16) | (wb2.y & 0xffff0000u);
            }
            *reinterpret_cast<uint4 *>(w_sh + message_gate::swizzle_k64(wr, col_t << 3)) = packed;
        }
    };

    auto sum_sq_row_tile = [&](const float *base, u64 row_stride, u64 m_base) -> float {
        const u64 row = m_base + static_cast<u64>(row_t);
        float sq = 0.0f;
        if (row < M) {
            const float *row_ptr = base + row * row_stride + static_cast<u64>(col_t << 3);
            for (u64 kt = 0u; kt < k_tiles_sq; ++kt) {
                const float *src = row_ptr + (kt << 6);
                const float4 v0 = *reinterpret_cast<const float4 *>(src);
                const float4 v1 = *reinterpret_cast<const float4 *>(src + 4);
                sq = seismic_fma_rn(v0.x, v0.x, sq);
                sq = seismic_fma_rn(v0.y, v0.y, sq);
                sq = seismic_fma_rn(v0.z, v0.z, sq);
                sq = seismic_fma_rn(v0.w, v0.w, sq);
                sq = seismic_fma_rn(v1.x, v1.x, sq);
                sq = seismic_fma_rn(v1.y, v1.y, sq);
                sq = seismic_fma_rn(v1.z, v1.z, sq);
                sq = seismic_fma_rn(v1.w, v1.w, sq);
            }
        }
        sq += seismic_shfl_xor_f32(sq, 1);
        sq += seismic_shfl_xor_f32(sq, 2);
        sq += seismic_shfl_xor_f32(sq, 4);
        return rsqrtf(sq * inv_h + eps);
    };

    auto run_mma_k64 = [&](const u16 *w_sh, float (&acc)[2][4]) {
        const u32 b_r = w_row_off + (lane & 7u) + ((lane & 16u) ? 8u : 0u);
#pragma unroll
        for (u32 k_off = 0u; k_off < 64u; k_off += 16u) {
            u32 a_frag[4];
            u32 b4[4];
            message_gate::ldmatrix_a_k16(a_sh, a_row_off, k_off, lane, a_frag);
            seismic_ldmatrix_x4(b4, w_sh + message_gate::swizzle_k64(b_r, k_off + (lane & 8u)));
            const u32 b0[2] = {b4[0], b4[1]};
            const u32 b1[2] = {b4[2], b4[3]};
            seismic_mma_m16n8k16_bf16(acc[0], a_frag, b0);
            seismic_mma_m16n8k16_bf16(acc[1], a_frag, b1);
        }
    };

    const float *a_stream = a_ptr + (broadcast_a ? 0u : q_lo * SEISMIC_A_STRIDE_0);

    for (u64 my = blockIdx.y; my < m_tiles; my += gridDim.y) {
        const u64 m_base = my << 5;
        // Compute per-row `inv_a` and `inv_b[0..Q_CNT]` first (L2-resident for
        // 32 rows x H) so BF16 quantization sees normalized inputs `a * inv_a`
        // and `b * inv_b` before any Tensor-Core MMA.
        const float inv_a = sum_sq_row_tile(a_stream, SEISMIC_A_STRIDE_1, m_base);
        float inv_b[Q_CNT];
#pragma unroll
        for (int qi = 0; qi < Q_CNT; ++qi) {
            const u64 q_cur = q_lo + static_cast<u64>(qi);
            inv_b[qi] = sum_sq_row_tile(b_ptr + q_cur * SEISMIC_B_STRIDE_0, SEISMIC_B_STRIDE_1, m_base);
        }

        float acc[Q_CNT][2][4];
#pragma unroll
        for (int qi = 0; qi < Q_CNT; ++qi) {
#pragma unroll
            for (int j = 0; j < 2; ++j)
                acc[qi][j][0] = acc[qi][j][1] = acc[qi][j][2] = acc[qi][j][3] = 0.0f;
        }

        for (u64 kt = 0u; kt < k_tiles_ab; ++kt) {
            const u64 k0 = kt << 5;
#pragma unroll
            for (int qi = 0; qi < Q_CNT; ++qi) {
                const u64 q_cur = q_lo + static_cast<u64>(qi);
                const u8 *w_q = w_ptr + q_cur * SEISMIC_WEIGHT_STRIDE_0 * 2u;
                load_interleaved_ab_to_bf16_sh(
                    a_stream,
                    SEISMIC_A_STRIDE_1,
                    b_ptr + q_cur * SEISMIC_B_STRIDE_0,
                    SEISMIC_B_STRIDE_1,
                    m_base,
                    k0,
                    inv_a,
                    inv_b[qi]);
                load_interleaved_w_to_bf16_sh(w_sh, w_q, k0);
                __syncthreads();
                run_mma_k64(w_sh, acc[qi]);
                __syncthreads();
            }
        }

        const u64 r0 = m_base + static_cast<u64>(a_row_off + g);
        const u64 r1 = r0 + 8u;
#pragma unroll
        for (int qi = 0; qi < Q_CNT; ++qi) {
            const u64 q_col_off = (q_lo + static_cast<u64>(qi)) * R;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const u64 c0 = n_base + static_cast<u64>(w_row_off + j * 8u + (t << 1));
                if (c0 < R) {
                    if (r0 < M) {
                        const auto dst0 = out_base.offset(r0 * SEISMIC_RESULT_0_STRIDE_0);
                        if (c0 + 1u < R) {
                            dst0.put2(q_col_off + c0, acc[qi][j][0], acc[qi][j][1]);
                        } else {
                            dst0.put(q_col_off + c0, acc[qi][j][0]);
                        }
                    }
                    if (r1 < M) {
                        const auto dst1 = out_base.offset(r1 * SEISMIC_RESULT_0_STRIDE_0);
                        if (c0 + 1u < R) {
                            dst1.put2(q_col_off + c0, acc[qi][j][2], acc[qi][j][3]);
                        } else {
                            dst1.put(q_col_off + c0, acc[qi][j][2]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

} // namespace

extern "C" __global__ void rms_concat_project(SEISMIC_KERNEL_PARAMS) {
    using WElem = ELEMENT_OF(SEISMIC_ELEMENT_W);
    const u64 M = SEISMIC_DIM_M;
    const u64 H = SEISMIC_DIM_H;
    const u64 Q = SEISMIC_DIM_Q;
    const u64 R = SEISMIC_DIM_R;
    const bool broadcast_a = (SEISMIC_DIM_QA == 1u);
    const u64 q_lo = broadcast_a ? 0u : static_cast<u64>(blockIdx.z);
    const u64 q_cnt = broadcast_a ? Q : 1u;
    const u64 n_base = static_cast<u64>(blockIdx.x) * 64u;
    const float eps = __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON);

    const float *a_ptr = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_A));
    const float *b_ptr = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_B));
    const u8 *w_ptr = SEISMIC_PTR(SEISMIC_BUFFER_WEIGHT);

    seismic_dependency_start();

    if (n_base >= R || q_lo >= Q)
        return;

#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 && ELEMENT_KIND(SEISMIC_ELEMENT_W) == ELEMENT_BF16
    const bool can_mma = (q_cnt <= 3u)
        && ((H & 63u) == 0u)
        && (SEISMIC_A_STRIDE_2 == 1u)
        && (SEISMIC_B_STRIDE_2 == 1u)
        && (SEISMIC_WEIGHT_STRIDE_2 == 1u)
        && (SEISMIC_RESULT_0_STRIDE_1 == 1u)
        && ((SEISMIC_A_STRIDE_0 & 3u) == 0u)
        && ((SEISMIC_A_STRIDE_1 & 3u) == 0u)
        && ((SEISMIC_B_STRIDE_0 & 3u) == 0u)
        && ((SEISMIC_B_STRIDE_1 & 3u) == 0u)
        && ((SEISMIC_WEIGHT_STRIDE_0 & 7u) == 0u)
        && ((SEISMIC_WEIGHT_STRIDE_1 & 7u) == 0u)
        && ((reinterpret_cast<u64>(a_ptr) & 15u) == 0u)
        && ((reinterpret_cast<u64>(b_ptr) & 15u) == 0u)
        && ((reinterpret_cast<u64>(w_ptr) & 15u) == 0u);

    if (can_mma) {
        extern __shared__ u16 shared_u16[];
        // 12288 B layout:
        //   w_sh: 4096 u16 (8192 B)
        //   a_sh: 2048 u16 (4096 B)
        u16 *w_sh = shared_u16;
        u16 *a_sh = shared_u16 + 4096u;
        if (q_cnt == 1u) {
            rms_concat_project_bf16_mma<1>(a_ptr, b_ptr, w_ptr, SEISMIC_RESULT_0_OUT,
                a_sh, w_sh, q_lo, n_base, M, H, R, broadcast_a, eps,
                seismic_words_value);
        } else if (q_cnt == 2u) {
            rms_concat_project_bf16_mma<2>(a_ptr, b_ptr, w_ptr, SEISMIC_RESULT_0_OUT,
                a_sh, w_sh, q_lo, n_base, M, H, R, broadcast_a, eps,
                seismic_words_value);
        } else {
            rms_concat_project_bf16_mma<3>(a_ptr, b_ptr, w_ptr, SEISMIC_RESULT_0_OUT,
                a_sh, w_sh, q_lo, n_base, M, H, R, broadcast_a, eps,
                seismic_words_value);
        }
        return;
    }
#endif

    // Exact generic fallback for non-BF16, non-multiple-of-64 H, or Q > 3.
    const u64 m_tiles = (M + 31u) >> 5;
    const float inv_h = 1.0f / static_cast<float>(H);
    const u32 tid = threadIdx.x;
    for (u64 my = blockIdx.y; my < m_tiles; my += gridDim.y) {
        const u64 m_base = my << 5;
        for (u64 q = q_lo; q < q_lo + q_cnt; ++q) {
            const u64 qa = broadcast_a ? 0u : q;
            for (u64 mr = 0u; mr < 32u; ++mr) {
                const u64 row = m_base + mr;
                if (row >= M)
                    break;
                const float *ar = a_ptr + qa * SEISMIC_A_STRIDE_0 + row * SEISMIC_A_STRIDE_1;
                const float *br = b_ptr + q * SEISMIC_B_STRIDE_0 + row * SEISMIC_B_STRIDE_1;
                float sq_a = 0.0f;
                float sq_b = 0.0f;
                for (u64 h = 0u; h < H; ++h) {
                    const float va = ar[h * SEISMIC_A_STRIDE_2];
                    const float vb = br[h * SEISMIC_B_STRIDE_2];
                    sq_a = seismic_fma_rn(va, va, sq_a);
                    sq_b = seismic_fma_rn(vb, vb, sq_b);
                }
                const float inv_a = rsqrtf(sq_a * inv_h + eps);
                const float inv_b = rsqrtf(sq_b * inv_h + eps);
                for (u64 ri = tid; ri < 64u; ri += blockDim.x) {
                    const u64 r = n_base + ri;
                    if (r < R) {
                        const u64 w_row = q * SEISMIC_WEIGHT_STRIDE_0 + r * SEISMIC_WEIGHT_STRIDE_1;
                        float acc = 0.0f;
                        for (u64 h = 0u; h < H; ++h) {
                            const float na = activation::Act::round(ar[h * SEISMIC_A_STRIDE_2] * inv_a);
                            const float nb = activation::Act::round(br[h * SEISMIC_B_STRIDE_2] * inv_b);
                            const float wa = element::at<WElem>(w_ptr, w_row + h * SEISMIC_WEIGHT_STRIDE_2);
                            const float wb = element::at<WElem>(w_ptr, w_row + (H + h) * SEISMIC_WEIGHT_STRIDE_2);
                            acc = seismic_fma_rn(na, wa, acc);
                            acc = seismic_fma_rn(nb, wb, acc);
                        }
                        SEISMIC_RESULT_0_OUT.put(
                            row * SEISMIC_RESULT_0_STRIDE_0 + (q * R + r) * SEISMIC_RESULT_0_STRIDE_1,
                            acc);
                    }
                }
            }
        }
    }
}
