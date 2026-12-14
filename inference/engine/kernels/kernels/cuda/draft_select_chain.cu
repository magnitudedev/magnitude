// draft_select_chain: one block of 256 threads per slot runs all P ordered
// steps of DFlash2's candidate selector chain in one launch. Each step gathers
// `table[prev]` via `<seismic/gather.cuh>`, multiplies by `hidden[row]` into
// shared `joint`, scores all K candidates one warp each, writes `(chosen, 0)`
// to `selection[row]`, and carries `prev = chosen` into step + 1.
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_T SEISMIC_TABLE
#include "lib/core/activation.cuh"
#include <seismic/gather.cuh>

extern "C" __global__ void draft_select_chain(SEISMIC_KERNEL_PARAMS) {
    typedef unsigned long long u64;
    constexpr u64 VEC_ALIGN_MASK = u64(4u * activation::Act::bytes) - 1u;

    extern __shared__ uint4 dynamic_shared[];
    float *joint = reinterpret_cast<float *>(dynamic_shared);
    __shared__ float warp_best[32];
    __shared__ u64 warp_chosen[32];
    __shared__ int shared_prev;

    const u64 steps = SEISMIC_DIM_P;
    const u64 slots = SEISMIC_DIM_S;
    const u64 count = SEISMIC_DIM_K;
    const u64 rank = SEISMIC_DIM_R;
    const u64 vocab = SEISMIC_DIM_V;
    if (steps == 0 || count == 0) {
        return;
    }

    const u64 slot = blockIdx.x;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;

    const auto table = KERNEL_T_AT(SEISMIC_PTR(SEISMIC_BUFFER_TABLE));
    const int *anchors = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ANCHORS));
    const int *candidates = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_CANDIDATES));
    const float *unary = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_UNARY));
    const element::u8 *hidden = SEISMIC_PTR(SEISMIC_BUFFER_HIDDEN);
    const element::u8 *successor = SEISMIC_PTR(SEISMIC_BUFFER_SUCCESSOR);
    int *selection = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_BUFFER_SELECTION));

    const bool hid_unit = SEISMIC_HIDDEN_STRIDE_1 == 1;
    const bool succ_unit = SEISMIC_SUCCESSOR_STRIDE_1 == 1;
    const u64 vec_end = rank & ~u64(3);
    const float neg_inf = -__int_as_float(0x7f800000);

    if (threadIdx.x == 0) {
        shared_prev = anchors[slot * SEISMIC_ANCHORS_STRIDE_0];
    }
    __syncthreads();

    for (u64 step = 0; step < steps; ++step) {
        const u64 row = step * slots + slot;
        const u64 hid_row = row * SEISMIC_HIDDEN_STRIDE_0;
        const int prev = shared_prev;

        if (prev >= 0 && u64(prev) < vocab) {
            if (hid_unit) {
                packets::gather_row(table, u64(prev), 0, rank, [&](u64 column, float decoded) {
                    joint[column] = activation::Act::round(decoded) *
                                    element::at<activation::Act>(hidden, hid_row + column);
                });
            } else {
                packets::gather_row(table, u64(prev), 0, rank, [&](u64 column, float decoded) {
                    joint[column] = activation::Act::round(decoded) *
                                    element::at<activation::Act>(hidden, hid_row + column * SEISMIC_HIDDEN_STRIDE_1);
                });
            }
        } else {
            for (u64 r = threadIdx.x; r < rank; r += blockDim.x) {
                joint[r] = 0.0f;
            }
        }
        __syncthreads();

        float best = neg_inf;
        u64 chosen = 0;

        for (u64 candidate = warp; candidate < count; candidate += warps) {
            const u64 at = row * count + candidate;
            const u64 succ_row = at * SEISMIC_SUCCESSOR_STRIDE_0;
            const bool succ_aligned =
                succ_unit &&
                ((reinterpret_cast<u64>(successor + succ_row * activation::Act::bytes) & VEC_ALIGN_MASK) == 0);
            float partial = 0.0f;

            if (succ_aligned) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (u64 r = u64(lane) * 4; r < vec_end; r += 128) {
                    const float4 j = reinterpret_cast<const float4 *>(joint + r)[0];
                    float s[4];
                    element::span<activation::Act, 4, false>(successor, succ_row + r, s);
                    acc0 = seismic_fma_rn(j.x, s[0], acc0);
                    acc1 = seismic_fma_rn(j.y, s[1], acc1);
                    acc2 = seismic_fma_rn(j.z, s[2], acc2);
                    acc3 = seismic_fma_rn(j.w, s[3], acc3);
                }
                partial = (acc0 + acc1) + (acc2 + acc3);
                for (u64 r = vec_end + lane; r < rank; r += 32) {
                    partial = seismic_fma_rn(
                        joint[r], element::at<activation::Act>(successor, succ_row + r), partial);
                }
            } else {
                for (u64 r = lane; r < rank; r += 32) {
                    partial = seismic_fma_rn(
                        joint[r],
                        element::at<activation::Act>(successor, succ_row + r * SEISMIC_SUCCESSOR_STRIDE_1),
                        partial);
                }
            }

            const float score = seismic_warp_sum_f32(partial) +
                                unary[row * SEISMIC_UNARY_STRIDE_0 + candidate * SEISMIC_UNARY_STRIDE_1];
            if (score > best) {
                best = score;
                chosen = candidate;
            }
        }

        if (lane == 0 && u64(warp) < count) {
            warp_best[warp] = best;
            warp_chosen[warp] = chosen;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            const u64 active_warps = count < u64(warps) ? count : u64(warps);
            float best_score = neg_inf;
            u64 best_candidate = 0;
            for (u64 w = 0; w < active_warps; ++w) {
                const float score = warp_best[w];
                const u64 cand = warp_chosen[w];
                if (score > best_score || (score == best_score && score > neg_inf && cand < best_candidate)) {
                    best_score = score;
                    best_candidate = cand;
                }
            }
            const u64 chosen_at = row * count + best_candidate;
            const int token = candidates[chosen_at * SEISMIC_CANDIDATES_STRIDE_0];
            const bool valid = token >= 0 && u64(token) < vocab;
            selection[row * SEISMIC_SELECTION_STRIDE_0] = valid ? token : 0;
            selection[row * SEISMIC_SELECTION_STRIDE_0 + SEISMIC_SELECTION_STRIDE_1] = valid ? 0 : 2;
            shared_prev = valid ? token : -1;
        }
        __syncthreads();
    }
}
