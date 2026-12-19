// Groups the choices of the rows[0] rows from row first[0] by expert into T-row tiles;
// the CUDA form of `metal/routed_group.metal`. `routed_group_count` counts
// each chunk of CUDA_GROUP_CHOICES flat choices per expert (`__match_any_sync`
// warp coalescing + shared atomics); `routed_group_place` runs one 256-thread
// block per chunk. Thread e < E sums expert e's partials over every chunk and
// over the chunks before this one; the experts' first tiles are an exclusive
// block scan of their tile counts. For E <= 512, each warp owns a contiguous
// slice of the chunk, counts per-expert hits in a 2 KiB-to-8 KiB per-warp
// histogram, prefix-sums across the 8 warps, and writes `order` / `inverse`
// directly in 2 barriers (falling back to 2-pass 5-bit radix sort for E > 512).

namespace {

constexpr unsigned experts = SEISMIC_DIM_E;
constexpr unsigned expert_warps = (experts + 31) / 32;
constexpr unsigned K = SEISMIC_DIM_K;
constexpr unsigned chunk_choices = SEISMIC_CONST_CUDA_GROUP_CHOICES;
constexpr unsigned SUB_CHOICES = 1024;

} // namespace

// The flat index of the first grouped choice: row first[0]'s.
#define GROUP_BASE (static_cast<unsigned>(reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_FIRST))[0]) * K)
// The grouped choices: K of each of the rows[0] rows from the first (within
// the M rows: the contract bounds first[0] + rows[0]).
#define GROUP_LIVE (static_cast<unsigned>(reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROWS))[0]) * K)
#define GROUP_ROUTE(flat)                                                                                             \
    (reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES))[static_cast<unsigned long long>((flat) / K) *   \
                                                                           SEISMIC_ROUTES_STRIDE_0 +                   \
                                                                       static_cast<unsigned long long>((flat) % K) *   \
                                                                           SEISMIC_ROUTES_STRIDE_1])

extern "C" __global__ void routed_group_count(SEISMIC_KERNEL_PARAMS) {
    unsigned *partials = reinterpret_cast<unsigned *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS));
    extern __shared__ unsigned histogram[];
    const unsigned base = GROUP_BASE;
    const unsigned live = GROUP_LIVE;
    const unsigned begin = blockIdx.x * chunk_choices;
    if (begin >= live)
        return;
    const unsigned end = min(begin + chunk_choices, live);
    for (unsigned expert = threadIdx.x; expert < experts; expert += blockDim.x)
        histogram[expert] = 0u;
    __syncthreads();
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5u;
    const unsigned stride = blockDim.x;
    for (unsigned blk = begin + warp * 32u; blk < end; blk += stride) {
        const unsigned flat = blk + lane;
        const bool act = flat < end;
        const int raw = act ? GROUP_ROUTE(base + flat) : -1;
        const bool valid = raw >= 0;
        const unsigned ex = valid ? static_cast<unsigned>(raw) : 0xffffffffu;
        const unsigned same = __match_any_sync(0xffffffffu, ex);
        if (valid && (same & ((1u << lane) - 1u)) == 0u)
            atomicAdd(&histogram[ex], static_cast<unsigned>(__popc(same)));
    }
    __syncthreads();
    for (unsigned expert = threadIdx.x; expert < experts; expert += blockDim.x)
        partials[static_cast<unsigned long long>(blockIdx.x) * experts + expert] = histogram[expert];
}

extern "C" __global__ void routed_group_place(SEISMIC_KERNEL_PARAMS) {
    int *counts = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_BUFFER_COUNTS));
    int *order = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_BUFFER_ORDER));
    int *inverse = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_BUFFER_INVERSE));
    int *blocks = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_BUFFER_BLOCKS));
    int *used = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_BUFFER_USED));
    const unsigned *partials = reinterpret_cast<const unsigned *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS));
    extern __shared__ uint4 group_shared[];
    const unsigned tile = static_cast<unsigned>(SEISMIC_DIM_T);
    const unsigned live = GROUP_LIVE;
    const unsigned chunks = (live + chunk_choices - 1u) / chunk_choices;
    const unsigned chunk = blockIdx.x;
    // The first chunk's block writes the per-expert tables even when no
    // choice is grouped.
    if (chunk >= max(chunks, 1u))
        return;
    const unsigned base = GROUP_BASE;
    const unsigned first = chunk * chunk_choices;
    const unsigned choices = min(chunk_choices, live - min(first, live));

    // Shared memory layout (max(E * 16, 2 * 1024 * 4 + 32 * 32 * 2) + E * 12 + 128 bytes):
    //   work area (either warp_hist[E][8] u16 for E <= 512, or keys0[1024]+keys1[1024]+hist[32][32]),
    //   followed by bases[E], sub_start[E], sub_end[E], sums[32].
    constexpr unsigned WORK_U32S = (experts * 4u > 2u * SUB_CHOICES + 512u) ? (experts * 4u) : (2u * SUB_CHOICES + 512u);
    unsigned *work = reinterpret_cast<unsigned *>(group_shared);
    unsigned *bases = work + WORK_U32S;
    unsigned *sub_start = bases + experts;
    unsigned *sub_end = sub_start + experts;
    unsigned *sums = sub_end + experts;

    const unsigned thread = threadIdx.x;
    const unsigned lane = thread & 31u;
    const unsigned warp = thread >> 5u;
    const unsigned warps = blockDim.x >> 5u;

    // Exclusive scan of the experts' tile counts across chunks of blockDim.x experts.
    if (chunks <= 1u) {
        for (unsigned e = thread; e < experts; e += blockDim.x)
            bases[e] = 0u;
        __syncthreads();
        for (unsigned blk = warp * 32u; blk < choices; blk += blockDim.x) {
            const unsigned flat = blk + lane;
            const bool act = flat < choices;
            const int raw = act ? GROUP_ROUTE(base + first + flat) : -1;
            const bool valid = raw >= 0;
            const unsigned ex = valid ? static_cast<unsigned>(raw) : 0xffffffffu;
            const unsigned same = __match_any_sync(0xffffffffu, ex);
            if (valid && (same & ((1u << lane) - 1u)) == 0u)
                atomicAdd(&bases[ex], static_cast<unsigned>(__popc(same)));
        }
        __syncthreads();
        // Snapshot counts into sub_start before bases[] gets overwritten with tile bases.
        for (unsigned e = thread; e < experts; e += blockDim.x)
            sub_start[e] = bases[e];
        __syncthreads();
    }

    unsigned running_tile = 0u;
    for (unsigned e_base = 0u; e_base < experts; e_base += blockDim.x) {
        const unsigned e = e_base + thread;
        unsigned total = 0u, before = 0u;
        if (e < experts) {
            if (chunks > 1u) {
                for (unsigned other = 0u; other < chunks; ++other) {
                    const unsigned value = partials[static_cast<unsigned long long>(other) * experts + e];
                    total += value;
                    before += other < chunk ? value : 0u;
                }
            } else {
                total = sub_start[e];
            }
        }
        const unsigned tiles = e < experts ? (total + tile - 1u) / tile : 0u;
        unsigned inclusive = tiles;
#pragma unroll
        for (unsigned offset = 1u; offset < 32u; offset *= 2u) {
            const unsigned value = __shfl_up_sync(0xffffffffu, inclusive, offset);
            if (lane >= offset)
                inclusive += value;
        }
        if (lane == 31u)
            sums[warp] = inclusive;
        __syncthreads();
        if (warp == 0u) {
            unsigned value = lane < warps ? sums[lane] : 0u;
#pragma unroll
            for (unsigned offset = 1u; offset < 32u; offset *= 2u) {
                const unsigned other = __shfl_up_sync(0xffffffffu, value, offset);
                if (lane >= offset)
                    value += other;
            }
            if (lane < warps)
                sums[lane] = value;
        }
        __syncthreads();
        const unsigned chunk_total_tiles = sums[warps - 1u];
        const unsigned warp_before = warp > 0u ? sums[warp - 1u] : 0u;
        if (e < experts) {
            const unsigned start = running_tile + warp_before + inclusive - tiles;
            bases[e] = start * tile + before;
            if (chunk == 0u) {
                counts[e * SEISMIC_COUNTS_STRIDE_0] = static_cast<int>(total);
                for (unsigned padding = start * tile + total; padding < (start + tiles) * tile; ++padding)
                    order[static_cast<unsigned long long>(padding / tile) * SEISMIC_ORDER_STRIDE_0 +
                          static_cast<unsigned long long>(padding % tile) * SEISMIC_ORDER_STRIDE_1] = -1;
                for (unsigned block = start; block < start + tiles; ++block)
                    blocks[block * SEISMIC_BLOCKS_STRIDE_0] = static_cast<int>(e);
                if (e == experts - 1u)
                    used[0] = static_cast<int>(start + tiles);
            }
        }
        running_tile += chunk_total_tiles;
        __syncthreads();
    }

    if constexpr (experts <= 512u) {
        // Single-pass per-warp histogram + 8-warp prefix sum + direct place (2 barriers total).
        unsigned short *warp_hist = reinterpret_cast<unsigned short *>(work);
        for (unsigned i = thread; i < experts * 8u; i += blockDim.x)
            warp_hist[i] = 0u;
        __syncthreads();

        const unsigned per_warp = (choices + 7u) / 8u;
        const unsigned w_lo = min(warp * per_warp, choices);
        const unsigned w_hi = min(w_lo + per_warp, choices);
        constexpr unsigned MAX_ITERS = (chunk_choices / 8u + 31u) / 32u;
        unsigned ex_cached[MAX_ITERS];
        for (unsigned it = 0u; w_lo + it * 32u < w_hi; ++it) {
            const unsigned idx = w_lo + it * 32u + lane;
            const bool act = idx < w_hi;
            const int raw = act ? GROUP_ROUTE(base + first + idx) : -1;
            const bool valid = raw >= 0;
            const unsigned ex = valid ? static_cast<unsigned>(raw) : 0xffffffffu;
            ex_cached[it] = ex;
            const unsigned same = __match_any_sync(0xffffffffu, ex);
            if (valid && (same & ((1u << lane) - 1u)) == 0u)
                warp_hist[ex * 8u + warp] += static_cast<unsigned short>(__popc(same));
        }
        __syncthreads();

        for (unsigned e = thread; e < experts; e += blockDim.x) {
            unsigned acc = 0u;
#pragma unroll
            for (unsigned w = 0u; w < 8u; ++w) {
                const unsigned c = static_cast<unsigned>(warp_hist[e * 8u + w]);
                warp_hist[e * 8u + w] = static_cast<unsigned short>(acc);
                acc += c;
            }
        }
        __syncthreads();

        for (unsigned it = 0u; w_lo + it * 32u < w_hi; ++it) {
            const unsigned idx = w_lo + it * 32u + lane;
            const bool act = idx < w_hi;
            const unsigned ex = ex_cached[it];
            const bool valid = act && ex != 0xffffffffu;
            const unsigned same = __match_any_sync(0xffffffffu, ex);
            const unsigned r = __popc(same & ((1u << lane) - 1u));
            const unsigned w_off = valid ? static_cast<unsigned>(warp_hist[ex * 8u + warp]) : 0u;
            if (valid) {
                const unsigned position = bases[ex] + w_off + r;
                const unsigned flat = base + first + idx;
                const unsigned row = flat / K;
                order[static_cast<unsigned long long>(position / tile) * SEISMIC_ORDER_STRIDE_0 +
                      static_cast<unsigned long long>(position % tile) * SEISMIC_ORDER_STRIDE_1] = static_cast<int>(row);
                inverse[static_cast<unsigned long long>(row) * SEISMIC_INVERSE_STRIDE_0 +
                        static_cast<unsigned long long>(flat % K) * SEISMIC_INVERSE_STRIDE_1] = static_cast<int>(position);
            } else if (act) {
                const unsigned flat = base + first + idx;
                const unsigned row = flat / K;
                inverse[static_cast<unsigned long long>(row) * SEISMIC_INVERSE_STRIDE_0 +
                        static_cast<unsigned long long>(flat % K) * SEISMIC_INVERSE_STRIDE_1] = -1;
            }
            __syncwarp();
            if (valid && r == 0u)
                warp_hist[ex * 8u + warp] = static_cast<unsigned short>(w_off + __popc(same));
            __syncwarp();
        }
        return;
    }

    // Fallback for E > 512: 2-pass 5-bit stable radix sort on (expert << 16 | local_flat).
    unsigned *keys0 = work;
    unsigned *keys1 = keys0 + SUB_CHOICES;
    unsigned short *hist = reinterpret_cast<unsigned short *>(keys1 + SUB_CHOICES);

    for (unsigned i = thread; i < choices; i += blockDim.x) {
        const int raw = GROUP_ROUTE(base + first + i);
        if (raw < 0) {
            const unsigned flat = base + first + i;
            const unsigned row = flat / K;
            inverse[static_cast<unsigned long long>(row) * SEISMIC_INVERSE_STRIDE_0 +
                    static_cast<unsigned long long>(flat % K) * SEISMIC_INVERSE_STRIDE_1] = -1;
            keys0[i] = 0xffffffffu;
        } else {
            keys0[i] = (static_cast<unsigned>(raw) << 16u) | i;
        }
    }
    __syncthreads();

    unsigned active_choices = choices;

#pragma unroll
    for (unsigned pass = 0u; pass < 2u; ++pass) {
        const unsigned shift = 16u + pass * 5u;
        const unsigned *src = (pass == 0u) ? keys0 : keys1;
        unsigned *dst = (pass == 0u) ? keys1 : keys0;
        const unsigned per_warp = (active_choices + warps - 1u) / warps;
        const unsigned w_lo = min(warp * per_warp, active_choices);
        const unsigned w_hi = min(w_lo + per_warp, active_choices);

        for (unsigned i = thread; i < 32u * 32u; i += blockDim.x)
            hist[i] = 0u;
        __syncthreads();

        for (unsigned pos = w_lo; pos < w_hi; pos += 32u) {
            const bool in_range = (pos + lane) < w_hi;
            const unsigned key = in_range ? src[pos + lane] : 0xffffffffu;
            const bool act = in_range && (key != 0xffffffffu);
            const unsigned bin = act ? ((key >> shift) & 31u) : 32u;
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (act && (same & ((1u << lane) - 1u)) == 0u)
                hist[bin * 32u + warp] += static_cast<unsigned short>(__popc(same));
        }
        __syncthreads();

        for (unsigned b = warp; b < 32u; b += warps) {
            unsigned val = static_cast<unsigned>(hist[b * 32u + lane]);
            unsigned inc = val;
#pragma unroll
            for (unsigned offset = 1u; offset < 32u; offset *= 2u) {
                const unsigned up = __shfl_up_sync(0xffffffffu, inc, offset);
                if (lane >= offset)
                    inc += up;
            }
            hist[b * 32u + lane] = static_cast<unsigned short>(inc - val);
            if (lane == 31u)
                sums[b] = inc;
        }
        __syncthreads();

        if (warp == 0u) {
            unsigned val = sums[lane];
            unsigned inc = val;
#pragma unroll
            for (unsigned offset = 1u; offset < 32u; offset *= 2u) {
                const unsigned up = __shfl_up_sync(0xffffffffu, inc, offset);
                if (lane >= offset)
                    inc += up;
            }
            sums[lane] = inc - val;
            if (lane == 31u)
                sub_end[0] = inc;
        }
        __syncthreads();

        for (unsigned b = warp; b < 32u; b += warps)
            hist[b * 32u + lane] = static_cast<unsigned short>(static_cast<unsigned>(hist[b * 32u + lane]) + sums[b]);
        __syncthreads();

        for (unsigned pos = w_lo; pos < w_hi; pos += 32u) {
            const bool in_range = (pos + lane) < w_hi;
            const unsigned key = in_range ? src[pos + lane] : 0xffffffffu;
            const bool act = in_range && (key != 0xffffffffu);
            const unsigned bin = act ? ((key >> shift) & 31u) : 32u;
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            const unsigned r = __popc(same & ((1u << lane) - 1u));
            const unsigned base_off = act ? static_cast<unsigned>(hist[bin * 32u + warp]) : 0u;
            if (act)
                dst[base_off + r] = key;
            __syncwarp();
            if (act && r == 0u)
                hist[bin * 32u + warp] = static_cast<unsigned short>(base_off + __popc(same));
            __syncwarp();
        }
        __syncthreads();
        active_choices = sub_end[0];
    }

    for (unsigned i = thread; i < active_choices; i += blockDim.x) {
        const unsigned ex = keys0[i] >> 16u;
        if (i == 0u || (keys0[i - 1u] >> 16u) != ex)
            sub_start[ex] = i;
    }
    __syncthreads();

    for (unsigned i = thread; i < active_choices; i += blockDim.x) {
        const unsigned key = keys0[i];
        const unsigned ex = key >> 16u;
        const unsigned local_flat = key & 0xffffu;
        const unsigned position = bases[ex] + (i - sub_start[ex]);
        const unsigned flat = base + first + local_flat;
        const unsigned row = flat / K;
        order[static_cast<unsigned long long>(position / tile) * SEISMIC_ORDER_STRIDE_0 +
              static_cast<unsigned long long>(position % tile) * SEISMIC_ORDER_STRIDE_1] = static_cast<int>(row);
        inverse[static_cast<unsigned long long>(row) * SEISMIC_INVERSE_STRIDE_0 +
                static_cast<unsigned long long>(flat % K) * SEISMIC_INVERSE_STRIDE_1] = static_cast<int>(position);
    }
}
