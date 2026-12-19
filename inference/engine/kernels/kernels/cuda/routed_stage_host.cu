// Unified device-classified 3-tier decode staging (`routed_stage_host` in
// routed.seismic) for CUDA:
//
// 1. Classifies every choice in `front_sources` into:
//    - `VRAM_HIT` (`source >= 0`): already served by `DecodeHits` (masked to -1
//      in `back_sources` when `READY_RING_MASK_HITS != 0`, else preserved).
//    - `HOST_STAGE` (`source <= -2`, unique host-RAM count `<= DECODE_STAGE_SLOTS`
//      and `< policy[POLICY_CE_MIN_EXPERTS]`): deduplicated by physical
//      `tier_record`, assigned VRAM scratch slot `stage_base + s`, copied by
//      all `gridDim.x` CTAs x 256 threads via coalesced `uint4` `__ldcs` (`UNROLL=4`).
//    - `HOST_WORK` (NVMe miss `land_grid[0] != 0`, CPU-sited `site >= 0`, or
//      host-RAM burst `>= ce_min` / `> DECODE_STAGE_SLOTS`): wakes `DecodeReactor`
//      via `ready_slot[READY_RING_READY_GEN]`.
// 2. When `host_work == 0`, CTA 0 thread 0 executes `__threadfence_system()`
//    and `st.release.sys.global.u32 [land_gate_addr], (u32)gen`, satisfying
//    the top-level `BatchMemOp(WAIT_VALUE_32: land_gate >= g_L)` purely on
//    device with zero CPU wakeup.
// 3. When `host_work > 0`, CTA 0 thread 0 publishes `ready_slot` with
//    `st.release.sys.global.u64 [&ready_slot[READY_RING_READY_GEN]], gen`,
//    after `back_sources` is written, so `DecodeReactor` services only residual
//    `HOST_WORK` and preserves any SM-staged `back_sources` entries.

#include <seismic/slab.cuh>
#include "lib/streaming/control.cuh"
#include <seismic/element.cuh>

extern "C" __global__ void routed_stage_host(SEISMIC_KERNEL_PARAMS) {
    __shared__ int s_tiers[SEISMIC_CONST_DECODE_STAGE_SLOTS];
    __shared__ unsigned s_stage_count;
    __shared__ int s_flags;
    __shared__ int s_stage_base;
    __shared__ int s_mesh_stage;
    __shared__ int s_mask_hits;
    __shared__ int s_file_pending;
    __shared__ unsigned s_any_sited;

    const unsigned K = static_cast<unsigned>(SEISMIC_DIM_K);
    const unsigned choices = static_cast<unsigned>(SEISMIC_DIM_M) * K;
    const int *front = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_FRONT_SOURCES));
    int *front_host = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_BUFFER_FRONT_SOURCES_HOST));
    int *back = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_BUFFER_BACK_SOURCES));
    int *file_src = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_BUFFER_FILE_SOURCES));
    const int *policy = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_POLICY));
    const int *step = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_STEP));
    const int *land_grid = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_LAND_GRID));
    int *ready = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_BUFFER_READY_SLOT));

    // Only thread 0 reads pinned-host `ready_slot` (avoiding warp-wide PCIe
    // reads). Explicit `SEISMIC_PARAM_DIRECT_TIER` selects direct-tier
    // ownership; `READY_RING_MASK_HITS` controls hit masking in `back_sources`;
    // `SEISMIC_DIM_E` only bounds physical VRAM staging (`max_stage`).
    const bool direct_tier = (SEISMIC_PARAM_DIRECT_TIER != 0);
    if (threadIdx.x == 0) {
        // Issue both independent pinned reads before consuming either value.
        const int mask = streaming_load(ready + SEISMIC_CONST_READY_RING_MASK_HITS * SEISMIC_READY_SLOT_STRIDE_0);
        const int base = direct_tier ? 0 : streaming_load(ready + SEISMIC_CONST_READY_RING_STAGE_BASE * SEISMIC_READY_SLOT_STRIDE_0);
        // The generation stamp is acknowledged only after classification.
        // Never use the ACK for the current flight. Other CTAs must see
        // exactly the same policy while they stripe the staging slab.
        const int requested = direct_tier ? 0 :
            streaming_load(ready + SEISMIC_CONST_READY_RING_MESH_STAGE * SEISMIC_READY_SLOT_STRIDE_0);
        const int expected = requested == 0 ? 0 :
            (0x51400000 | (streaming_load(ready + SEISMIC_CONST_READY_RING_GEN * SEISMIC_READY_SLOT_STRIDE_0) & 0x000fffff));
        s_mesh_stage = requested == expected ? requested : 0;
        s_mask_hits = mask;
        s_stage_base = base;
        s_file_pending = (land_grid[0] != 0) ? 1 : 0;
        s_any_sited = 0u;
    }
    __syncthreads();

    if (direct_tier) {
        // Direct-tier (`mask_hits == 0`): host-RAM misses (`src <= -2`) are
        // read directly from mapped `tier_*` by `DecodeHits (late == 3)` and
        // `routed_output_streamed`, so 0 bytes are copied.
        if (blockIdx.x != 0)
            return;
        bool local_sited = false;
        for (unsigned c = threadIdx.x; c < choices; c += blockDim.x) {
            const u64 f_at = u64(c / K) * SEISMIC_FRONT_SOURCES_STRIDE_1 + u64(c % K) * SEISMIC_FRONT_SOURCES_STRIDE_2;
            const int site = front[SEISMIC_CONST_SOURCE_SITE * SEISMIC_FRONT_SOURCES_STRIDE_0 + f_at];
            if (site >= 0) {
                local_sited = true;
                break;
            }
        }
        if (__any_sync(0xffffffffu, local_sited) && (threadIdx.x & 31u) == 0u)
            atomicOr(&s_any_sited, 1u);
        __syncthreads();
        if (threadIdx.x == 0) {
            int flags = 0;
            if (s_file_pending != 0)
                flags |= SEISMIC_CONST_READY_FLAG_FILE_PENDING;
            if (s_any_sited != 0u)
                flags |= SEISMIC_CONST_READY_FLAG_CPU_SITED;
            s_stage_count = 0u;
            s_flags = flags;
        }
    } else if (threadIdx.x < 32u) {
        const unsigned lane = threadIdx.x;
        const unsigned slots = static_cast<unsigned>(SEISMIC_CONST_DECODE_STAGE_SLOTS);
        bool cpu_sited = false;
        unsigned unique_host_ram = 0u;
        if (choices > 32u && slots <= 64u) {
            // Every CTA stripes the same destination slots. Warp 0 gives each
            // physical record the index of its first occurrence in row order:
            // process tiles in order, then the lowest remaining lane first.
            // Lane i owns dictionary entries i and i+32 in registers. The
            // full-warp votes include inactive tail choices with sentinel -1.
            int lo = -1, hi = -1;
            unsigned sites = 0u;
            for (unsigned first = 0; first < choices; first += 32u) {
                const unsigned c = first + lane;
                int src = -1, site = -1;
                if (c < choices) {
                    const u64 at = u64(c / K) * SEISMIC_FRONT_SOURCES_STRIDE_1 + u64(c % K) * SEISMIC_FRONT_SOURCES_STRIDE_2;
                    src = front[SEISMIC_CONST_SOURCE_RECORD * SEISMIC_FRONT_SOURCES_STRIDE_0 + at];
                    site = front[SEISMIC_CONST_SOURCE_SITE * SEISMIC_FRONT_SOURCES_STRIDE_0 + at];
                }
                sites |= __ballot_sync(0xffffffffu, site >= 0);
                unsigned pending = __ballot_sync(0xffffffffu, src <= -2);
                // On overflow the CE path owns all misses. Continue collecting
                // sites from every tile even after crossing the slot limit.
                while (pending != 0u && unique_host_ram <= slots) {
                    const int key = __shfl_sync(0xffffffffu, src, __ffs(pending) - 1);
                    pending &= ~__ballot_sync(0xffffffffu, src == key);
                    const int tr = -2 - key;
                    if (!__any_sync(0xffffffffu, lo == tr || hi == tr)) {
                        if (lane == unique_host_ram)
                            lo = tr;
                        if (lane + 32u == unique_host_ram)
                            hi = tr;
                        ++unique_host_ram;
                    }
                }
            }
            cpu_sited = sites != 0u;
            if (lane < unique_host_ram && lane < slots)
                s_tiers[lane] = lo;
            if (lane + 32u < unique_host_ram && lane + 32u < slots)
                s_tiers[lane + 32u] = hi;
        } else if (lane == 0u) {
            // Retain the scalar scan for a single tile and for configurations
            // larger than the two register entries available per lane.
            for (unsigned c = 0; c < choices; ++c) {
                const u64 at = u64(c / K) * SEISMIC_FRONT_SOURCES_STRIDE_1 + u64(c % K) * SEISMIC_FRONT_SOURCES_STRIDE_2;
                const int src = front[SEISMIC_CONST_SOURCE_RECORD * SEISMIC_FRONT_SOURCES_STRIDE_0 + at];
                const int site = front[SEISMIC_CONST_SOURCE_SITE * SEISMIC_FRONT_SOURCES_STRIDE_0 + at];
                cpu_sited |= site >= 0;
                if (src <= -2) {
                    const int tr = -2 - src;
                    bool seen = false;
                    const unsigned cap = unique_host_ram < slots ? unique_host_ram : slots;
                    for (unsigned i = 0; i < cap; ++i) {
                        if (s_tiers[i] == tr) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) {
                        if (unique_host_ram < slots)
                            s_tiers[unique_host_ram] = tr;
                        ++unique_host_ram;
                    }
                }
            }
        }
        if (lane == 0u) {
            const int ce_min = streaming_load(policy + SEISMIC_CONST_POLICY_CE_MIN_EXPERTS * SEISMIC_POLICY_STRIDE_0);
            const int stage_base = s_stage_base;
            const bool file_pending = (s_file_pending != 0);
            const unsigned max_stage = static_cast<unsigned>(
                (SEISMIC_DIM_E < SEISMIC_CONST_DECODE_STAGE_SLOTS) ? SEISMIC_DIM_E : SEISMIC_CONST_DECODE_STAGE_SLOTS);
            // SM-stage on the compute stream when `file_pending == false` and either
            // `cpu_sited == false` (so `s_flags == 0` and CTA 0 self-gates
            // `land_gate` with zero host round-trip) or SM pull is at least as fast
            // per byte as Copy-Engine DMA (`ce_min > max_stage`), where routing
            // host-RAM misses to a slower CE would waste link bandwidth even when
            // `DecodeReactor` still wakes the CPU site noticer.
            const bool sm_beats_ce = (ce_min > 0) && (static_cast<unsigned>(ce_min) > max_stage);
            // Resolved mesh flights have a stable, complete mapping. Never
            // enlist the host copy engine for one. Copy the unique records
            // once when they fit, otherwise leave *all* tier records negative
            // for mapped reads in the existing late=3 miss path. No partial
            // staging, no indexing s_tiers beyond its capacity. An ordinary
            // flight (including unresolved/file work) retains CE pricing.
            const bool resident = s_mesh_stage != 0 && !file_pending;
            const bool priced_sm = (!cpu_sited || sm_beats_ce) && (ce_min > 0) &&
                                   (unique_host_ram < static_cast<unsigned>(ce_min));
            const bool use_sm_stage = !file_pending && (unique_host_ram > 0u) &&
                                      (stage_base >= 0) && (unique_host_ram <= max_stage) && (resident || priced_sm);
            const bool ce_dma = (unique_host_ram > 0u) && !use_sm_stage && !resident;
            int flags = 0;
            if (file_pending)
                flags |= SEISMIC_CONST_READY_FLAG_FILE_PENDING;
            if (cpu_sited)
                flags |= SEISMIC_CONST_READY_FLAG_CPU_SITED;
            if (ce_dma)
                flags |= SEISMIC_CONST_READY_FLAG_CE_DMA;
            s_stage_count = use_sm_stage ? unique_host_ram : 0u;
            s_flags = flags;
        }
    }
    __syncthreads();

    const unsigned stage_count = s_stage_count;
    const int stage_base = s_stage_base;

    // Single shared publication tail on CTA 0: writes `back_sources`,
    // `file_sources`, and (when waking `DecodeReactor` for DMA/file work)
    // `front_sources_host`, then either self-gates `land_gate` (`s_flags == 0`)
    // or publishes `ready_slot` (`s_flags != 0`).
    if (blockIdx.x == 0) {
        const int mask_hits = s_mask_hits;
        const bool publish_host =
            (s_flags & (SEISMIC_CONST_READY_FLAG_FILE_PENDING | SEISMIC_CONST_READY_FLAG_CE_DMA)) != 0;
        for (unsigned c = threadIdx.x; c < choices; c += blockDim.x) {
            const u64 f_at = u64(c / K) * SEISMIC_FRONT_SOURCES_STRIDE_1 + u64(c % K) * SEISMIC_FRONT_SOURCES_STRIDE_2;
            const u64 b_at = u64(c / K) * SEISMIC_BACK_SOURCES_STRIDE_1 + u64(c % K) * SEISMIC_BACK_SOURCES_STRIDE_2;
            const int src = front[SEISMIC_CONST_SOURCE_RECORD * SEISMIC_FRONT_SOURCES_STRIDE_0 + f_at];
            const int site = front[SEISMIC_CONST_SOURCE_SITE * SEISMIC_FRONT_SOURCES_STRIDE_0 + f_at];
            if (publish_host) {
                const u64 fh_at = u64(c / K) * SEISMIC_FRONT_SOURCES_HOST_STRIDE_1 +
                                  u64(c % K) * SEISMIC_FRONT_SOURCES_HOST_STRIDE_2;
                streaming_store(
                    front_host + SEISMIC_CONST_SOURCE_RECORD * SEISMIC_FRONT_SOURCES_HOST_STRIDE_0 + fh_at, src);
                streaming_store(
                    front_host + SEISMIC_CONST_SOURCE_SITE * SEISMIC_FRONT_SOURCES_HOST_STRIDE_0 + fh_at, site);
            }
            int back_rec = -1;
            if (src >= 0) {
                back_rec = (mask_hits == 0) ? src : -1;
            } else if (src <= -2) {
                if (stage_count > 0u) {
                    const int tr = -2 - src;
                    for (unsigned i = 0; i < stage_count; ++i) {
                        if (s_tiers[i] == tr) {
                            back_rec = stage_base + static_cast<int>(i);
                            break;
                        }
                    }
                } else {
                    // Direct-tier or residual CE_DMA miss: preserve `-2 - tier_record`.
                    back_rec = src;
                }
            }
            streaming_store(back + SEISMIC_CONST_SOURCE_RECORD * SEISMIC_BACK_SOURCES_STRIDE_0 + b_at, back_rec);
            streaming_store(back + SEISMIC_CONST_SOURCE_SITE * SEISMIC_BACK_SOURCES_STRIDE_0 + b_at, site);
            const u64 fi_at = u64(c / K) * SEISMIC_FILE_SOURCES_STRIDE_1 + u64(c % K) * SEISMIC_FILE_SOURCES_STRIDE_2;
            const int file_rec = (!direct_tier && mask_hits == 0 && src < 0) ? back_rec : -1;
            const int file_site = (mask_hits == 0 && src < 0) ? site : -1;
            streaming_store(file_src + SEISMIC_CONST_SOURCE_RECORD * SEISMIC_FILE_SOURCES_STRIDE_0 + fi_at, file_rec);
            streaming_store(file_src + SEISMIC_CONST_SOURCE_SITE * SEISMIC_FILE_SOURCES_STRIDE_0 + fi_at, file_site);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            if (s_mesh_stage != 0 && s_file_pending == 0) {
                streaming_store(ready + SEISMIC_CONST_READY_RING_MESH_ACK * SEISMIC_READY_SLOT_STRIDE_0, s_mesh_stage);
            }
            if (!direct_tier || s_flags != 0)
                __threadfence_system();
            const u64 gen = streaming_load_u64(ready + SEISMIC_CONST_READY_RING_GEN * SEISMIC_READY_SLOT_STRIDE_0);
            if (s_flags == 0) {
                const unsigned int g32 = static_cast<unsigned int>(gen);
                const u64 gate_addr =
                    streaming_load_u64(ready + SEISMIC_CONST_READY_RING_GATE_ADDR * SEISMIC_READY_SLOT_STRIDE_0);
                if (gate_addr != 0ull) {
                    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(gate_addr), "r"(g32) : "memory");
                }
                const u64 file_gate_addr =
                    streaming_load_u64(ready + SEISMIC_CONST_READY_RING_FILE_GATE_ADDR * SEISMIC_READY_SLOT_STRIDE_0);
                if (file_gate_addr != 0ull) {
                    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(file_gate_addr), "r"(g32) : "memory");
                }
            } else {
                const u64 q = streaming_step(step, SEISMIC_STEP_STRIDE_0);
                const u64 seq_idx = SEISMIC_CONST_READY_RING_SEQUENCE * SEISMIC_READY_SLOT_STRIDE_0;
                streaming_store(ready + seq_idx, static_cast<int>(q & 0xFFFFFFFFull));
                streaming_store(ready + seq_idx + 1, static_cast<int>(q >> 32));
                streaming_store(ready + SEISMIC_CONST_READY_RING_FLAGS * SEISMIC_READY_SLOT_STRIDE_0, s_flags);
                streaming_store(ready + SEISMIC_CONST_READY_RING_STAGE_COUNT * SEISMIC_READY_SLOT_STRIDE_0,
                                static_cast<int>(stage_count));
                streaming_store_u64_release(
                    ready + SEISMIC_CONST_READY_RING_READY_GEN * SEISMIC_READY_SLOT_STRIDE_0, gen);
            }
        }
    }

    if (stage_count == 0u)
        return;

    // All `gridDim.x` CTAs x 256 threads execute coalesced uint4 __ldcs
    // UNROLL=4 copies from host-tier slabs into VRAM scratch `stage_base + s`.
    const u64 tid = static_cast<u64>(blockIdx.x) * static_cast<u64>(blockDim.x) + static_cast<u64>(threadIdx.x);
    const u64 total_threads = static_cast<u64>(gridDim.x) * static_cast<u64>(blockDim.x);
    const unsigned char *t_gate = SEISMIC_PTR(SEISMIC_BUFFER_TIER_GATE);
    const unsigned char *t_up = SEISMIC_PTR(SEISMIC_BUFFER_TIER_UP);
    const unsigned char *t_down = SEISMIC_PTR(SEISMIC_BUFFER_TIER_DOWN);
    unsigned char *e_gate = SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_GATE);
    unsigned char *e_up = SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_UP);
    unsigned char *e_down = SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_DOWN);
    const u64 gate_bytes = (SEISMIC_DIM_GV > 0) ? ELEMENT_MATRIX_BYTES(SEISMIC_TIER_GATE) : 0ull;
    const u64 up_bytes = ELEMENT_MATRIX_BYTES(SEISMIC_TIER_UP);
    const u64 down_bytes = ELEMENT_MATRIX_BYTES(SEISMIC_TIER_DOWN);

    // `expert_gate`/`expert_up`/`expert_down` are bound to the disjoint tail
    // scratch slice `[stage_base .. stage_base + DECODE_STAGE_SLOTS)` so
    // `DagOrder` forks `routed_stage_host` in parallel with `DecodeHits`
    // (which reads `[0 .. stage_base)`). Record index `i` in this slice writes
    // physical slot `stage_base + i`, matching `back_sources` for `DecodeBack`.
    for (unsigned i = 0; i < stage_count; ++i) {
        const u64 src_rec = static_cast<u64>(s_tiers[i]);
        const u64 dst_rec = static_cast<u64>(i);
        if (gate_bytes > 0ull) {
            streaming::copy_rows(slab::region(t_gate, src_rec), 0, slab::region(e_gate, dst_rec), 0, 1, gate_bytes, tid,
                                 total_threads);
        }
        streaming::copy_rows(slab::region(t_up, src_rec), 0, slab::region(e_up, dst_rec), 0, 1, up_bytes, tid,
                             total_threads);
        streaming::copy_rows(slab::region(t_down, src_rec), 0, slab::region(e_down, dst_rec), 0, 1, down_bytes, tid,
                             total_threads);
    }
}
