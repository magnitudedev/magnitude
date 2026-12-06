// select_unit_segments on CUDA (contract and portable body in indexer.seismic):
//
// Fuses the decode selection chain (`rows_topk` over unit list [0, complete[row])
// -> `unit_reads` tail append -> `candidate_rows` with no fill over the row's
// visible spans `spans`) into a single [M, 1, 1] block of 256 threads per row.
//
// Phase 1 (unit selection + tail):
//   - If `complete <= K` or `scored <= K` (prefix row), picks are 0..min(scored, K).
//   - Otherwise, a 4-pass MSB-first radix select over `order::key(scores)` finds
//     the K-th best score `threshold` and `take` equal ties (ties to lower
//     ordinal), holding up to CHUNK = 2048 keys in registers across all 4 passes
//     and emit (1 global load pass instead of 5).
//   - Appends the tail unit `complete[row]` (when >= 0) directly in shared
//     memory (for K + 1 <= PICK_CACHE_MAX, else global scratch `picks`), with
//     no intermediate `picks` / `units` / `bitmap` global buffers.
//
// Phase 2 (span emission, fill = 0):
//   - Scans `spans[row, 0..R]` (R <= 64 by contract) into shared memory.
//   - Maps each ascending picked unit `u` to `[u * BU, (u + 1) * BU)` clipped to
//     `units`, coalescing adjacent units and cutting at visible span boundaries
//     exactly as `candidate_rows` with K_fill = 0.
//   - Pads remaining entries up to `K + 1 + R` with `[-1, -1]`.

#include "lib/core/order.cuh"
#include "lib/core/reduce.cuh"
#include "lib/indexer/indexer.cuh"

namespace unit_segments {

typedef unsigned int u32;
typedef unsigned long long u64;

constexpr u32 THREADS = 256;
constexpr u32 ITEMS = 8;
constexpr u32 CHUNK = THREADS * ITEMS;  // 2048 keys in registers per chunk
constexpr u32 PICK_CACHE_MAX = 4096;    // 16 KiB shared cache for picked units
constexpr u32 SPAN_CACHE_MAX = 64;      // contract: R <= 64

__device__ __forceinline__ void warp_histogram_add(u32 *bins, u32 key, u32 shift, bool match, int lane) {
    const u32 active = __ballot_sync(0xffffffffu, match);
    if (match) {
        const u32 bin = (key >> shift) & 255u;
        const u32 peers = __match_any_sync(active, bin);
        if (__ffs(peers) - 1 == lane) atomicAdd(&bins[bin], static_cast<u32>(__popc(peers)));
    }
}

__device__ __forceinline__ void load_contiguous_keys(const float *row_scores, u64 score_stride, bool vec4, u32 lo,
                                                     u32 scored, u32 *keys) {
    if (vec4 && lo < scored && scored - lo >= ITEMS) {
        const float4 v0 = *reinterpret_cast<const float4 *>(row_scores + lo);
        const float4 v1 = *reinterpret_cast<const float4 *>(row_scores + lo + 4);
        keys[0] = order::key(v0.x);
        keys[1] = order::key(v0.y);
        keys[2] = order::key(v0.z);
        keys[3] = order::key(v0.w);
        keys[4] = order::key(v1.x);
        keys[5] = order::key(v1.y);
        keys[6] = order::key(v1.z);
        keys[7] = order::key(v1.w);
    } else {
#pragma unroll
        for (u32 i = 0; i < ITEMS; ++i)
            keys[i] = lo + i < scored ? order::key(row_scores[(lo + i) * score_stride]) : 0u;
    }
}

}  // namespace unit_segments

extern "C" __global__ void __launch_bounds__(unit_segments::THREADS) select_unit_segments(SEISMIC_KERNEL_PARAMS) {
    using namespace unit_segments;
    __shared__ u32 bins[256];
    __shared__ u32 totals[THREADS / 32];
    __shared__ u32 state[4];
    __shared__ u32 span_cache[SPAN_CACHE_MAX + 1];
    __shared__ int pick_cache[PICK_CACHE_MAX];

    const u64 row = blockIdx.x;
    const u32 thread = threadIdx.x;
    const int lane = static_cast<int>(thread & 31u);
    const u32 n = static_cast<u32>(SEISMIC_DIM_N);
    const u32 r = static_cast<u32>(SEISMIC_DIM_R);
    const u32 k = static_cast<u32>(SEISMIC_DIM_K);
    const u32 bu = static_cast<u32>(SEISMIC_DIM_BU);
    const u32 capacity = k + 1u + r;

    const float *row_scores =
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCORES)) + row * SEISMIC_SCORES_STRIDE_0;
    const u64 score_stride = SEISMIC_SCORES_STRIDE_1;
    const bool vec4 = score_stride == 1 && (reinterpret_cast<u64>(row_scores) & 15ull) == 0ull;
    const int c_raw =
        reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_COMPLETE))[row * SEISMIC_COMPLETE_STRIDE_0];
    const int *row_spans =
        reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_SPANS)) + row * SEISMIC_SPANS_STRIDE_0;
    const u64 span_stride = SEISMIC_SPANS_STRIDE_1;
    const u64 bound_stride = SEISMIC_SPANS_STRIDE_2;
    int *out = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER)) + row * SEISMIC_RESULT_0_STRIDE_0;
    const u64 out_stride = SEISMIC_RESULT_0_STRIDE_1;
    const u64 out_bound = SEISMIC_RESULT_0_STRIDE_2;

    const bool use_pick_cache = k + 1u <= PICK_CACHE_MAX;
    int *picked_units = use_pick_cache
                            ? pick_cache
                            : reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PICKS)) +
                                  row * (static_cast<u64>(k) + 1ull);

    // Phase 1: top-K unit ordinals in [0, c_raw) + tail unit c_raw.
    const u32 listed = c_raw > 0 ? static_cast<u32>(c_raw) : 0u;
    const u32 scored = min(listed, n);
    const bool prefix = k == 0u || c_raw <= static_cast<int>(k) || scored <= k;
    const u32 limit = min(scored, k);
    u32 placed = 0;

    if (prefix) {
        for (u32 i = thread; i < limit; i += THREADS)
            picked_units[i] = static_cast<int>(i);
        placed = limit;
    } else {
        auto key = [&](u32 ordinal) { return order::key(row_scores[ordinal * score_stride]); };
        const bool single_chunk = scored <= CHUNK;
        u32 keys[ITEMS];
        if (single_chunk)
            load_contiguous_keys(row_scores, score_stride, vec4, thread * ITEMS, scored, keys);

        if (thread == 0) {
            state[0] = 0u;
            state[1] = k;
        }
        bins[thread] = 0u;
        __syncthreads();

        u32 mask = 0u;
        u32 total = 0u;
        for (int digit = 3; digit >= 0; --digit) {
            const u32 prefix_bits = state[0];
            const u32 remaining = state[1];
            const u32 shift = static_cast<u32>(digit) * 8u;
            if (single_chunk) {
                const u32 lo = thread * ITEMS;
#pragma unroll
                for (u32 i = 0; i < ITEMS; ++i) {
                    const bool match = lo + i < scored && (keys[i] & mask) == prefix_bits;
                    warp_histogram_add(bins, keys[i], shift, match, lane);
                }
            } else {
                for (u32 base = 0; base < scored; base += CHUNK) {
#pragma unroll
                    for (u32 i = 0; i < ITEMS; ++i) {
                        const u32 ordinal = base + i * THREADS + thread;
                        keys[i] = ordinal < scored ? key(ordinal) : 0u;
                    }
#pragma unroll
                    for (u32 i = 0; i < ITEMS; ++i) {
                        const u32 ordinal = base + i * THREADS + thread;
                        const bool match = ordinal < scored && (keys[i] & mask) == prefix_bits;
                        warp_histogram_add(bins, keys[i], shift, match, lane);
                    }
                }
            }
            __syncthreads();
            const u32 bin = 255u - thread;
            const u32 count = bins[bin];
            const u32 above = reduce::group_exclusive_add(count, totals, total);
            if (above < remaining && remaining <= above + count) {
                state[0] = prefix_bits | (bin << shift);
                state[1] = remaining - above;
            }
            if (digit > 0) bins[bin] = 0u;
            mask |= 255u << shift;
            __syncthreads();
        }
        const u32 threshold = state[0];
        const u32 take = state[1];

        u32 ranked = 0u;
        for (u32 base = 0; base < scored; base += CHUNK) {
            const u32 lo = min(base + thread * ITEMS, scored);
            const u32 hi = min(lo + ITEMS, scored);
            if (!single_chunk)
                load_contiguous_keys(row_scores, score_stride, vec4, base + thread * ITEMS, scored, keys);
            u32 equal = 0u;
#pragma unroll
            for (u32 i = 0; i < ITEMS; ++i)
                equal += lo + i < hi && keys[i] == threshold ? 1u : 0u;
            u32 chunk_equal = 0u;
            u32 rank = ranked + reduce::group_exclusive_add(equal, totals, chunk_equal);
            ranked += chunk_equal;

            u32 picked_mask = 0u;
            u32 picks = 0u;
#pragma unroll
            for (u32 i = 0; i < ITEMS; ++i) {
                const u32 ordinal = lo + i;
                const bool picked =
                    ordinal < hi && (keys[i] > threshold || (keys[i] == threshold && rank++ < take));
                if (picked) {
                    picked_mask |= 1u << i;
                    ++picks;
                }
            }
            u32 chunk_picks = 0u;
            u32 position = placed + reduce::group_exclusive_add(picks, totals, chunk_picks);
            placed += chunk_picks;
            if (picks > 0) {
#pragma unroll
                for (u32 i = 0; i < ITEMS; ++i) {
                    const u32 ordinal = lo + i;
                    if (ordinal >= hi) break;
                    if (((picked_mask >> i) & 1u) != 0u && position < k)
                        picked_units[position++] = static_cast<int>(ordinal);
                }
            }
        }
    }

    // Append tail unit c_raw (if non-negative); since all picks are < scored <= c_raw,
    // ascending order is preserved.
    u32 valid = placed;
    if (c_raw >= 0) {
        if (thread == 0) picked_units[placed] = c_raw;
        valid = placed + 1u;
    }

    // Phase 2: scan visible span offsets (R <= 64 fits in one warp/block pass)
    // and emit coalesced token segments with fill = 0.
    u32 units = 0u;
    if (r == 1u) {
        units = indexer::span_length(row_spans[0], row_spans[bound_stride]);
    } else if (r > 1u) {
        const u32 length =
            thread < r ? indexer::span_length(row_spans[thread * span_stride],
                                              row_spans[thread * span_stride + bound_stride])
                       : 0u;
        const u32 before = reduce::group_exclusive_add(length, totals, units);
        if (thread < r) span_cache[thread] = before;
        if (thread == 0) span_cache[r] = units;
    }
    // Publishes both `picked_units[0..valid]` and `span_cache[0..r]`.
    __syncthreads();

    auto first_unit = [&](u32 s) -> u32 {
        return static_cast<u32>(min(static_cast<u64>(units), static_cast<u64>(picked_units[s]) * bu));
    };
    auto end_unit = [&](u32 s) -> u32 {
        return static_cast<u32>(min(static_cast<u64>(units), (static_cast<u64>(picked_units[s]) + 1ull) * bu));
    };

    const u32 share = (valid + THREADS - 1u) / THREADS;
    const u32 lo = min(thread * share, valid);
    const u32 hi = min(lo + share, valid);

    auto pieces = [&](u32 a, u32 e, bool preceded, bool followed, bool write, u32 &entry) {
        if (r == 1u) {
            const bool opens = !preceded;
            const bool closes = !followed;
            if (!write) {
                entry += opens ? 1u : 0u;
            } else {
                const int row_lo = row_spans[0];
                if (opens) {
                    if (entry < capacity) out[entry * out_stride] = row_lo + static_cast<int>(a);
                    ++entry;
                }
                if (closes && entry - 1u < capacity)
                    out[(entry - 1u) * out_stride + out_bound] = row_lo + static_cast<int>(e);
            }
            return;
        }
        u32 span = 0u;
        for (u32 high = r - 1u; span < high;) {
            const u32 middle = (span + high + 1u) / 2u;
            if (span_cache[middle] <= a) span = middle;
            else high = middle - 1u;
        }
        for (u32 at = a; at < e;) {
            while (at >= span_cache[span + 1u]) ++span;
            const u32 offset = span_cache[span];
            const u32 span_end = span_cache[span + 1u];
            const u32 stop = min(e, span_end);
            const bool opens = at == offset || (at == a && !preceded);
            const bool closes = stop == span_end || !followed;
            if (!write) {
                entry += opens ? 1u : 0u;
            } else {
                const int row_lo = row_spans[span * span_stride];
                if (opens) {
                    if (entry < capacity) out[entry * out_stride] = row_lo + static_cast<int>(at - offset);
                    ++entry;
                }
                if (closes && entry - 1u < capacity)
                    out[(entry - 1u) * out_stride + out_bound] = row_lo + static_cast<int>(stop - offset);
            }
            at = stop;
        }
    };

    auto ranges = [&](bool write, u32 &entry) {
        for (u32 s = lo; s < hi; ++s) {
            const u32 a = first_unit(s);
            const u32 e = end_unit(s);
            if (a >= e) continue;
            const bool preceded = s > 0u && picked_units[s - 1u] + 1 == picked_units[s];
            const bool followed = e < units && s + 1u < valid && picked_units[s + 1u] == picked_units[s] + 1;
            pieces(a, e, preceded, followed, write, entry);
        }
    };

    u32 opened = 0u;
    ranges(false, opened);
    u32 count = 0u;
    u32 entry = reduce::group_exclusive_add(opened, totals, count);
    ranges(true, entry);
    for (u32 pad = count + thread; pad < capacity; pad += THREADS) {
        out[pad * out_stride] = -1;
        out[pad * out_stride + out_bound] = -1;
    }
}
