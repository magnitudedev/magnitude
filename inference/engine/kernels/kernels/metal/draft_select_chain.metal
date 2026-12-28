// draft_select_chain: one threadgroup of 256 threads per slot runs all P
// ordered steps of DFlash2's candidate selector chain in one launch. Each step
// gathers `table[prev]` via `<seismic/gather.h>`, multiplies by `hidden[row]`
// into threadgroup `joint`, scores all K candidates one simdgroup each, writes
// `(chosen, 0)` to `selection[row]`, and carries `prev = chosen` to step + 1.
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_T SEISMIC_TABLE
#include "lib/core/activation.h"
#include <seismic/gather.h>

typedef activation::Act activation_element;

kernel void draft_select_chain(
    device const uchar *table [[buffer(SEISMIC_BUFFER_TABLE)]],
    device const int *anchors [[buffer(SEISMIC_BUFFER_ANCHORS)]],
    device const int *candidates [[buffer(SEISMIC_BUFFER_CANDIDATES)]],
    device const float *unary [[buffer(SEISMIC_BUFFER_UNARY)]],
    device const uchar *hidden [[buffer(SEISMIC_BUFFER_HIDDEN)]],
    device const uchar *successor [[buffer(SEISMIC_BUFFER_SUCCESSOR)]],
    device int *selection [[buffer(SEISMIC_BUFFER_SELECTION)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    threadgroup float *joint [[threadgroup(0)]],
    uint slot_id [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    typedef typename activation_element::storage storage;
    constexpr ulong SIMDGROUPS = 8ul;

    threadgroup float sg_best[8];
    threadgroup ulong sg_chosen[8];
    threadgroup int shared_prev;

    const ulong steps = SEISMIC_DIM_P;
    const ulong slots = SEISMIC_DIM_S;
    const ulong count = SEISMIC_DIM_K;
    const ulong rank = SEISMIC_DIM_R;
    const ulong vocab = SEISMIC_DIM_V;
    if (steps == 0ul || count == 0ul) {
        return;
    }

    const ulong slot = ulong(slot_id);
    const bool hid_unit = SEISMIC_HIDDEN_STRIDE_1 == 1ul;
    const bool succ_unit = SEISMIC_SUCCESSOR_STRIDE_1 == 1ul;
    const ulong vec_end = rank & ~3ul;

    const auto table_rows = KERNEL_T_AT(table, uint(rank));
    device const storage *hid_base = reinterpret_cast<device const storage *>(hidden);
    device const storage *succ_base = reinterpret_cast<device const storage *>(successor);

    if (thread_index == 0u) {
        shared_prev = anchors[slot * SEISMIC_ANCHORS_STRIDE_0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ulong step = 0ul; step < steps; ++step) {
        const ulong row_u = step * slots + slot;
        const ulong hid_row = row_u * SEISMIC_HIDDEN_STRIDE_0;
        const int prev = shared_prev;

        if (prev >= 0 && ulong(prev) < vocab) {
            if (hid_unit) {
                device const storage *hid_storage = hid_base + hid_row;
                packets::gather_row(table_rows, ulong(prev), 0u, uint(rank), sg, uint(SIMDGROUPS), lane,
                    [&](uint column, float decoded) {
                        joint[column] = activation_element::round(decoded) * activation_element::load(hid_storage[column]);
                    });
            } else {
                packets::gather_row(table_rows, ulong(prev), 0u, uint(rank), sg, uint(SIMDGROUPS), lane,
                    [&](uint column, float decoded) {
                        joint[column] = activation_element::round(decoded) *
                            element::at<activation_element>(hidden, hid_row + ulong(column) * SEISMIC_HIDDEN_STRIDE_1);
                    });
            }
        } else {
            for (ulong r = ulong(thread_index); r < rank; r += 256ul) {
                joint[r] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float best = -INFINITY;
        ulong chosen = 0ul;

        for (ulong candidate = ulong(sg); candidate < count; candidate += SIMDGROUPS) {
            const ulong at = row_u * count + candidate;
            const ulong succ_row = at * SEISMIC_SUCCESSOR_STRIDE_0;
            float partial = 0.0f;

            if (succ_unit) {
                device const storage *succ_storage = succ_base + succ_row;
                float4 acc = float4(0.0f);
                for (ulong r = ulong(lane) * 4ul; r < vec_end; r += 128ul) {
                    const float4 j = reinterpret_cast<threadgroup const float4 *>(joint + r)[0];
                    const float4 s = activation_element::load4(succ_storage + r);
                    acc = metal::fma(j, s, acc);
                }
                partial = (acc.x + acc.y) + (acc.z + acc.w);
                for (ulong r = vec_end + ulong(lane); r < rank; r += 32ul) {
                    partial = metal::fma(joint[r], activation_element::load(succ_storage[r]), partial);
                }
            } else {
                for (ulong r = ulong(lane); r < rank; r += 32ul) {
                    partial = metal::fma(
                        joint[r],
                        element::at<activation_element>(successor, succ_row + r * SEISMIC_SUCCESSOR_STRIDE_1),
                        partial);
                }
            }

            const float score = simd_sum(partial) +
                unary[row_u * SEISMIC_UNARY_STRIDE_0 + candidate * SEISMIC_UNARY_STRIDE_1];
            if (score > best) {
                best = score;
                chosen = candidate;
            }
        }

        if (lane == 0u && ulong(sg) < count) {
            sg_best[sg] = best;
            sg_chosen[sg] = chosen;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (thread_index == 0u) {
            const ulong active_sgs = count < SIMDGROUPS ? count : SIMDGROUPS;
            float best_score = -INFINITY;
            ulong best_candidate = 0ul;
            for (ulong w = 0ul; w < active_sgs; ++w) {
                const float score = sg_best[w];
                const ulong cand = sg_chosen[w];
                if (score > best_score || (score == best_score && score > -INFINITY && cand < best_candidate)) {
                    best_score = score;
                    best_candidate = cand;
                }
            }
            const ulong chosen_at = row_u * count + best_candidate;
            const int token = candidates[chosen_at * SEISMIC_CANDIDATES_STRIDE_0];
            const bool valid = token >= 0 && ulong(token) < vocab;
            selection[row_u * SEISMIC_SELECTION_STRIDE_0] = valid ? token : 0;
            selection[row_u * SEISMIC_SELECTION_STRIDE_0 + SEISMIC_SELECTION_STRIDE_1] = valid ? 0 : 2;
            shared_prev = valid ? token : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
