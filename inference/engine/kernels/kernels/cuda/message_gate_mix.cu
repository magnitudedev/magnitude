// message_gate_mix: `(1 - tanh(forget)) * dest + tanh(gain) * msg`, F32.
// Launches:
//   - `message_gate_mix` (K == 0): reads materialized `gain` and `forget`.
//   - `message_gate_mix_fused` (K > 0): 512-thread CTA fusing `[M, K] A @ [2*H, K]^T W`
//     via 64x64 Tensor-Core MMA tiles (cp.async double-buffered + ldmatrix) without
//     materializing `[M, H]` F32 intermediates.
#include "lib/core/activation.cuh"
#include "lib/core/message_gate.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using element::u16;
using element::u32;
using element::u64;
using element::u8;

extern "C" __global__ void message_gate_mix(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_start();
    const u64 index = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 total = SEISMIC_DIM_M * SEISMIC_DIM_H;
    if (index >= total)
        return;
    const u64 row = (SEISMIC_DIM_M == 1u) ? 0ull : (index / SEISMIC_DIM_H);
    const u64 col = (SEISMIC_DIM_M == 1u) ? index : (index % SEISMIC_DIM_H);
    const float *dest = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_DEST));
    const float *msg = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MSG));
    const float *gain = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_GAIN));
    const float *forget = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_FORGET));
    const float d = dest[row * SEISMIC_DEST_STRIDE_0 + col * SEISMIC_DEST_STRIDE_1];
    const float m = msg[row * SEISMIC_MSG_STRIDE_0 + col * SEISMIC_MSG_STRIDE_1];
    const float g = gain[row * SEISMIC_GAIN_STRIDE_0 + col * SEISMIC_GAIN_STRIDE_1];
    const float f = forget[row * SEISMIC_FORGET_STRIDE_0 + col * SEISMIC_FORGET_STRIDE_1];
    SEISMIC_RESULT_0_OUT.put(row * SEISMIC_RESULT_0_STRIDE_0 + col * SEISMIC_RESULT_0_STRIDE_1,
        message_gate::blend(d, m, g, f));
}

extern "C" __global__ void __launch_bounds__(512, 2) message_gate_mix_fused(SEISMIC_KERNEL_PARAMS) {
    using LowElem = ELEMENT_OF(SEISMIC_ELEMENT_A);
    using WElem = ELEMENT_OF(SEISMIC_ELEMENT_W);
    extern __shared__ u16 shared_u16[];
    // Double-buffered layout inside 49152 B (2 stages x 24576 B, 12288 u16/stage):
    //   stage s: a_sh (0..4095), wg_sh (4096..8191), wf_sh (8192..12287).
    auto stage_a = [&](u32 s) -> u16 * { return shared_u16 + (s ? 12288u : 0u); };
    auto stage_wg = [&](u32 s) -> u16 * { return shared_u16 + 4096u + (s ? 12288u : 0u); };
    auto stage_wf = [&](u32 s) -> u16 * { return shared_u16 + 8192u + (s ? 12288u : 0u); };

    const u64 M = SEISMIC_DIM_M;
    const u64 H = SEISMIC_DIM_H;
    const u64 K = SEISMIC_DIM_K;
    const u64 h_base = static_cast<u64>(blockIdx.x) * 64u;

    const float *dest = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_DEST));
    const float *msg = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MSG));
    const u8 *low = SEISMIC_PTR(SEISMIC_BUFFER_LOW);
    const u8 *w_gain = SEISMIC_PTR(SEISMIC_BUFFER_W_GAIN);
    const u8 *w_forget = SEISMIC_PTR(SEISMIC_BUFFER_W_FORGET);

    const bool can_mma = (h_base < H)
        && element::Same<LowElem, WElem>::value
        && message_gate::Mma16<WElem>::supported
        && (SEISMIC_LOW_STRIDE_1 == 1u)
        && (SEISMIC_W_GAIN_STRIDE_1 == 1u)
        && (SEISMIC_W_FORGET_STRIDE_1 == 1u)
        && ((K & 15u) == 0u)
        && ((SEISMIC_LOW_STRIDE_0 & 7u) == 0u)
        && ((SEISMIC_W_GAIN_STRIDE_0 & 7u) == 0u)
        && ((SEISMIC_W_FORGET_STRIDE_0 & 7u) == 0u)
        && ((reinterpret_cast<u64>(low) & 15u) == 0u)
        && ((reinterpret_cast<u64>(w_gain) & 15u) == 0u)
        && ((reinterpret_cast<u64>(w_forget) & 15u) == 0u);

    // Static weights can begin staging before waiting on the predecessor's activations.
    if (can_mma) {
        message_gate::cp_async_swizzled_k64<WElem>(
            stage_wg(0u), w_gain, h_base, H, 0u, SEISMIC_W_GAIN_STRIDE_0, 0u, K, 64u);
        message_gate::cp_async_swizzled_k64<WElem>(
            stage_wf(0u), w_forget, h_base, H, 0u, SEISMIC_W_FORGET_STRIDE_0, 0u, K, 64u);
        seismic_cp_async_commit();
    }
    seismic_dependency_wait();
    seismic_dependents_launch();

    if (h_base >= H)
        return;

    const u64 m_tiles = (M + 63u) / 64u;
    if (can_mma) {
        const u32 warp = threadIdx.x >> 5;
        const u32 lane = threadIdx.x & 31u;
        const u32 g = lane >> 2;
        const u32 t = lane & 3u;
        const u32 wm = warp >> 2;     // 0..3 (16 rows per warp -> 64 rows/CTA)
        const u32 wn = warp & 3u;     // 0..3 (16 cols per warp -> 64 cols/CTA)
        const u32 a_row_off = wm * 16u;
        const u32 w_row_off = wn * 16u;
        const u64 col_base = h_base + static_cast<u64>(w_row_off + (t << 1));
        const bool fast_vec2 = (SEISMIC_DEST_STRIDE_1 == 1u)
            && (SEISMIC_MSG_STRIDE_1 == 1u)
            && (SEISMIC_RESULT_0_STRIDE_1 == 1u)
            && ((SEISMIC_DEST_STRIDE_0 & 1u) == 0u)
            && ((SEISMIC_MSG_STRIDE_0 & 1u) == 0u)
            && ((SEISMIC_RESULT_0_STRIDE_0 & 1u) == 0u)
            && ((reinterpret_cast<u64>(dest) & 7u) == 0u)
            && ((reinterpret_cast<u64>(msg) & 7u) == 0u)
            && ((reinterpret_cast<u64>(SEISMIC_RESULT_0_OUT.stored()) & 7u) == 0u);

        const u64 k_tiles = (K + 63u) / 64u;
        const bool single_k = (k_tiles == 1u);

        for (u64 my = blockIdx.y; my < m_tiles; my += gridDim.y) {
            const u64 m_base = my * 64u;
            const bool warp_active = (m_base + static_cast<u64>(a_row_off)) < M;
            float acc_g[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc_f[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

            message_gate::cp_async_swizzled_k64<LowElem>(
                stage_a(0u), low, m_base, M, 0u, SEISMIC_LOW_STRIDE_0, 0u, K, 64u);
            if (!single_k && my > blockIdx.y) {
                message_gate::cp_async_swizzled_k64<WElem>(
                    stage_wg(0u), w_gain, h_base, H, 0u, SEISMIC_W_GAIN_STRIDE_0, 0u, K, 64u);
                message_gate::cp_async_swizzled_k64<WElem>(
                    stage_wf(0u), w_forget, h_base, H, 0u, SEISMIC_W_FORGET_STRIDE_0, 0u, K, 64u);
            }
            seismic_cp_async_commit();

            for (u64 kt = 0u; kt < k_tiles; ++kt) {
                const u32 st = static_cast<u32>(kt & 1u);
                seismic_cp_async_wait<0>();
                __syncthreads();

                if (kt + 1u < k_tiles) {
                    const u32 nxt = st ^ 1u;
                    const u64 nk0 = (kt + 1u) * 64u;
                    message_gate::cp_async_swizzled_k64<LowElem>(
                        stage_a(nxt), low, m_base, M, 0u, SEISMIC_LOW_STRIDE_0, nk0, K, 64u);
                    message_gate::cp_async_swizzled_k64<WElem>(
                        stage_wg(nxt), w_gain, h_base, H, 0u, SEISMIC_W_GAIN_STRIDE_0, nk0, K, 64u);
                    message_gate::cp_async_swizzled_k64<WElem>(
                        stage_wf(nxt), w_forget, h_base, H, 0u, SEISMIC_W_FORGET_STRIDE_0, nk0, K, 64u);
                    seismic_cp_async_commit();
                }

                if (warp_active) {
                    const u32 k_rem = static_cast<u32>(min(static_cast<u64>(64u), K - kt * 64u));
                    const u16 *a_ptr = stage_a(st);
                    const u16 *wg_ptr = stage_wg(st);
                    const u16 *wf_ptr = stage_wf(st);
                    for (u32 k_off = 0u; k_off < k_rem; k_off += 16u) {
                        u32 a[4], b0[4], b1[4];
                        message_gate::ldmatrix_a_k16(a_ptr, a_row_off, k_off, lane, a);
                        message_gate::ldmatrix_b_pair_k16(wg_ptr, wf_ptr, w_row_off, k_off, lane, b0);
                        message_gate::ldmatrix_b_pair_k16(wg_ptr, wf_ptr, w_row_off + 8u, k_off, lane, b1);
                        const u32 bg0[2] = {b0[0], b0[1]};
                        const u32 bf0[2] = {b0[2], b0[3]};
                        const u32 bg1[2] = {b1[0], b1[1]};
                        const u32 bf1[2] = {b1[2], b1[3]};
                        message_gate::Mma16<WElem>::mma(acc_g[0], a, bg0);
                        message_gate::Mma16<WElem>::mma(acc_g[1], a, bg1);
                        message_gate::Mma16<WElem>::mma(acc_f[0], a, bf0);
                        message_gate::Mma16<WElem>::mma(acc_f[1], a, bf1);
                    }
                }
            }

            if (warp_active) {
                const u64 r0 = m_base + static_cast<u64>(a_row_off + g);
                const u64 r1 = r0 + 8u;
                auto emit_pair = [&](u64 row, u64 col, float g0, float g1, float f0, float f1) {
                    if (row >= M || col >= H)
                        return;
                    const auto res_row = SEISMIC_RESULT_0_OUT.offset(row * SEISMIC_RESULT_0_STRIDE_0);
                    if (fast_vec2 && col + 1u < H) {
                        const float2 d2 = *reinterpret_cast<const float2 *>(
                            dest + row * SEISMIC_DEST_STRIDE_0 + col);
                        const float2 m2 = *reinterpret_cast<const float2 *>(
                            msg + row * SEISMIC_MSG_STRIDE_0 + col);
                        const float y0 = message_gate::blend(d2.x, m2.x, g0, f0);
                        const float y1 = message_gate::blend(d2.y, m2.y, g1, f1);
                        res_row.put2(col, y0, y1);
                    } else {
                        const float d0 = dest[row * SEISMIC_DEST_STRIDE_0 + col * SEISMIC_DEST_STRIDE_1];
                        const float m0 = msg[row * SEISMIC_MSG_STRIDE_0 + col * SEISMIC_MSG_STRIDE_1];
                        res_row.put(col * SEISMIC_RESULT_0_STRIDE_1, message_gate::blend(d0, m0, g0, f0));
                        if (col + 1u < H) {
                            const float d1 = dest[row * SEISMIC_DEST_STRIDE_0 + (col + 1u) * SEISMIC_DEST_STRIDE_1];
                            const float m1 = msg[row * SEISMIC_MSG_STRIDE_0 + (col + 1u) * SEISMIC_MSG_STRIDE_1];
                            res_row.put((col + 1u) * SEISMIC_RESULT_0_STRIDE_1,
                                message_gate::blend(d1, m1, g1, f1));
                        }
                    }
                };
                emit_pair(r0, col_base, acc_g[0][0], acc_g[0][1], acc_f[0][0], acc_f[0][1]);
                emit_pair(r1, col_base, acc_g[0][2], acc_g[0][3], acc_f[0][2], acc_f[0][3]);
                emit_pair(r0, col_base + 8u, acc_g[1][0], acc_g[1][1], acc_f[1][0], acc_f[1][1]);
                emit_pair(r1, col_base + 8u, acc_g[1][2], acc_g[1][3], acc_f[1][2], acc_f[1][3]);
            }
            if (my + gridDim.y < m_tiles)
                __syncthreads();
        }
        return;
    }

    // General CUDA-core fallback for F32, odd K, or unaligned strides.
    for (u64 my = blockIdx.y; my < m_tiles; my += gridDim.y) {
        const u64 m_base = my * 64u;
        for (u32 item = threadIdx.x; item < 64u * 64u; item += blockDim.x) {
            const u64 row = m_base + static_cast<u64>(item >> 6);
            const u64 col = h_base + static_cast<u64>(item & 63u);
            if (row < M && col < H) {
                float gv = 0.0f;
                float fv = 0.0f;
                const u64 l_base = row * SEISMIC_LOW_STRIDE_0;
                const u64 wg_base = col * SEISMIC_W_GAIN_STRIDE_0;
                const u64 wf_base = col * SEISMIC_W_FORGET_STRIDE_0;
                for (u64 k = 0u; k < K; ++k) {
                    const float lv = element::at<LowElem>(low, l_base + k * SEISMIC_LOW_STRIDE_1);
                    gv = seismic_fma_rn(lv, element::at<WElem>(w_gain, wg_base + k * SEISMIC_W_GAIN_STRIDE_1), gv);
                    fv = seismic_fma_rn(lv, element::at<WElem>(w_forget, wf_base + k * SEISMIC_W_FORGET_STRIDE_1), fv);
                }
                const float d = dest[row * SEISMIC_DEST_STRIDE_0 + col * SEISMIC_DEST_STRIDE_1];
                const float m = msg[row * SEISMIC_MSG_STRIDE_0 + col * SEISMIC_MSG_STRIDE_1];
                SEISMIC_RESULT_0_OUT.put(
                    row * SEISMIC_RESULT_0_STRIDE_0 + col * SEISMIC_RESULT_0_STRIDE_1,
                    message_gate::blend(d, m, gv, fv));
            }
        }
    }
}
