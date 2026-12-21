// Expert streaming's decode resolve and assignment (`resolve` and `assign`
// in routed.seismic), shared by every streamed route, over the backend's
// shim (streaming/contract.hpp) and the rings' writer (streaming/hint.hpp,
// which the includer includes first): after its selection, the group that holds
// every row's routes resolves each expert's source once, on its first
// choice, into the step's snapshot (`sources`, which every later entry of
// the layer reads), every choice of the expert taking it:
// - the bank record its layer's map holds for the step (`streaming_held`
//   over the group's map `map` [GM, MAP_WORDS], the layer's expert e at row
//   `home + e`, its home `policy[POLICY_HOME]`);
// - else the host tier record its tier map names (`tier`, `tiered` 0
//   without a tier) as -2 - record;
// - else none (-1, absent).
// Beside it each thread writes its choices and their sources as resolved
// into the step's routing record (`routing`'s row q mod FLIGHT, choice c's
// source at ROUTING_SOURCE(`width`, c)), and thread 0 its count, guesses' kinds and
// sequence:
// host-shared stores, since the host reads the record at the step's park
// (the records its entries may still read, `decode::parked_reads`), so the
// publication barrier orders them before the request.
//
// Across a link (`tiered`), at a layer with a CPU site (`sited`, as its
// graph encodes it: a layer without one reads every miss in place), the
// group then assigns the layer's missed experts (tier-held or absent)
// between the GPU in place and the CPU by the layer's policy lines, the one
// cost function's (streaming_words.seismic's assignment). The group first
// takes the policy words into group memory, each word one thread's load, so
// the host-shared words cross the link once a layer; each thread marks its
// choices' rows (their expert's, on its first choice); thread 0 then
// assigns. Every choice of a CPU expert is sourced
// none for the GPU (SOURCE_RECORD -1) and its tier record for the CPU
// (SOURCE_SITE t, or -2 while absent: the tier wait names it).
//
// On an absent choice thread 0 then requests the step's slot of the layer's
// file table (`file`, its slot the routing record's, q mod `flight`), after
// every thread's stores (`streaming_publish_barrier`): each choice (an
// absent expert as itself, any other as -1 - expert), the count, then the
// request (`streaming_request_slot`). It does not wait. Thread 0 writes the
// landing launch's grid (`land_grid`, `routed_land`'s): `land_groups`
// threadgroups where the step requested, else none.
//
// Front rows (the step's STEP_FRONT bits) compute only the choices of an
// expert the step holds or an exact row chooses (`streaming_computes`),
// whose bytes are on the device or read anyway: any other keeps
// source -1 in the snapshot alone (no record, so it contributes nothing;
// the routing record keeps its source as resolved), and is no miss of the
// step (no wait, no request word, no assignment). Thread 0 publishes every
// front row's choice, with its weight, to the layer's front ring (`front`)
// once the request is out (`streaming_publish_front`); the host reads the
// absent ones ahead for the step the front row's token is exact in.
//
// A whole group's route (`whole`) sources each choice from its home record,
// `policy[POLICY_HOME]` + expert, every one held, front rows' too: every
// expert is at home, nothing misses, and its landing grid is empty; it
// writes its routing record, each choice's source its home record, so the
// host reads every layer's routing of every step.
//
// Every route also writes each row's selection key of every expert into the
// step's slot of the layer's key records (`keys`, streaming_words.seismic;
// `streaming_record_key`, from its selecting lanes, before the resolve),
// which placement ranks every expert by.

// The group words a resolve of `choices` choices takes: the missing flag;
// then each choice's expert, its source as resolved, its CPU site (-1: the
// GPU's), its rows (its expert's exact rows, on the expert's standing choice; 0 on any
// other); the policy words.
#define STREAMING_RESOLVE_WORDS(choices) (1 + 4 * (choices) + SEISMIC_CONST_POLICY_WORDS)
#define STREAMING_RESOLVE_EXPERT(choice) (1 + (choice))
#define STREAMING_RESOLVE_SOURCE(choices, choice) (1 + (choices) + (choice))
#define STREAMING_RESOLVE_SITE(choices, choice) (1 + 2 * (choices) + (choice))
#define STREAMING_RESOLVE_ROWS(choices, choice) (1 + 3 * (choices) + (choice))
#define STREAMING_RESOLVE_POLICY(choices, word) (1 + 4 * (choices) + (word))

// A choice's word of a file request (its entry's FILE_CHOICE): an absent expert as
// itself, any other as -1 - expert.
STREAMING_FN int streaming_request_choice(int expert, bool absent) {
    return absent ? expert : -1 - expert;
}

// Whether `expert` belongs to this rank's static EP ownership interval
// `[own_start, own_end)` (always true when `own_masked == 0`).
STREAMING_FN bool streaming_owned_expert(int expert, int own_masked, int own_start, int own_end) {
    return own_masked == 0 || (expert >= own_start && expert < own_end);
}

// Step q's slot of a table of a slot for each step in flight (`table`, its
// slots `table0` words apart): its row q mod `flight`.
STREAMING_FN STREAMING_SYSTEM_WORDS streaming_slot_of(STREAMING_SYSTEM_WORDS table, u64 table0, u64 q, u32 flight) {
    return STREAMING_AT(table, streaming_modulo(q, u64(flight)) * table0);
}

// Row `row`'s selection key of expert `expert`, as its f32 bits `key`, into
// the step's key record `record` (its rows and experts `keys1`, `keys2`
// words apart). Relaxed store: the host reads keys only after step completion.
STREAMING_FN void streaming_record_key(STREAMING_SYSTEM_WORDS record, u64 keys1, u64 keys2, u32 row, u32 expert,
    int key) {
    streaming_store_relaxed(STREAMING_AT(record, u64(row) * keys1 + u64(expert) * keys2), key);
}

// Choice c's expert's first choice, in choice order.
STREAMING_FN u32 streaming_first_choice(u32 c, STREAMING_GROUP_PARAM) {
    const int expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(c));
    for (u32 earlier = 0; earlier < c; ++earlier)
        if (STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(earlier)) == expert)
            return earlier;
    return c;
}

// A policy word from group memory, as a u64 line.
STREAMING_FN u64 streaming_line(u32 choices, int word, STREAMING_GROUP_PARAM) {
    return u64(STREAMING_GROUP(STREAMING_RESOLVE_POLICY(choices, word)));
}

// Whether row `row` is a front row of `front_rows` (STEP_FRONT's bits).
STREAMING_FN bool streaming_front_row(int front_rows, u32 row) {
    return ((u32(front_rows) >> row) & 1u) != 0u;
}

// Whether choice c, its expert of source `source` as resolved (-1 absent,
// <= -2 host-tier resident needing PCIe H2D, >= 0 Tier-0 resident), is
// computed: any choice of a non-front (`1 + K`) row; a front (`F`) row's ONLY
// where Tier 0 already holds its expert (`source >= 0`) or a non-front (`1 + K`)
// row chooses it (distinct compulsory union of `1 + K` rows only — front-only
// host-resident experts never trigger critical-path Phase A H2D transfers).
STREAMING_FN bool streaming_computes(u32 c, u32 choices, int source, int front_rows, STREAMING_GROUP_PARAM) {
    const u32 K = u32(SEISMIC_DIM_K);
    if (!streaming_front_row(front_rows, c / K) || source >= 0)
        return true;
    const int expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(c));
    for (u32 other = 0; other < choices; ++other)
        if (!streaming_front_row(front_rows, other / K) && STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(other)) == expert)
            return true;
    return false;
}

// The routing record's head, by one thread: the count of its `choices`, the
// step's guesses' kinds, then its sequence (the step's low word).
STREAMING_FN void streaming_record_head(STREAMING_SYSTEM_WORDS record, u64 routing1, u32 choices,
    STREAMING_DEVICE_READ step, u64 step0) {
    streaming_store(STREAMING_AT(record, SEISMIC_CONST_RING_COUNT * routing1), int(choices));
    streaming_store(STREAMING_AT(record, SEISMIC_CONST_RING_GUESSES * routing1),
        streaming_device_load(STREAMING_AT(step, SEISMIC_CONST_STEP_GUESSES * step0)));
    streaming_store(STREAMING_AT(record, SEISMIC_CONST_RING_SEQUENCE * routing1),
        streaming_device_load(STREAMING_AT(step, SEISMIC_CONST_STEP_LOW * step0)));
}

// The landing launch's grid (`routed_land`'s, of stride `land_grid0`), by
// one thread: a row of `groups` threadgroups (none: it dispatches nothing).
STREAMING_FN void streaming_land_grid(STREAMING_DEVICE_WORDS land_grid, u64 land_grid0, int groups) {
    streaming_device_store(STREAMING_AT(land_grid, 0), groups);
    streaming_device_store(STREAMING_AT(land_grid, land_grid0), 1);
    streaming_device_store(STREAMING_AT(land_grid, 2 * land_grid0), 1);
}

// Whether choice c stands for its expert in the assignment: the first of the
// choices of rows not of `front_rows` that name it (a front row's never does).
STREAMING_FN bool streaming_stands(u32 c, int front_rows, STREAMING_GROUP_PARAM) {
    const u32 K = u32(SEISMIC_DIM_K);
    if (streaming_front_row(front_rows, c / K))
        return false;
    const int expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(c));
    for (u32 earlier = 0; earlier < c; ++earlier)
        if (!streaming_front_row(front_rows, earlier / K) && STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(earlier)) == expert)
            return false;
    return true;
}

// The choice that stands for choice c's expert in the assignment: the first
// of the exact rows' choices of it, else (an expert only front rows name,
// which the assignment never sites) its first.
STREAMING_FN u32 streaming_standing(u32 c, u32 choices, int front_rows, STREAMING_GROUP_PARAM) {
    const u32 K = u32(SEISMIC_DIM_K);
    const int expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(c));
    for (u32 candidate = 0; candidate < choices; ++candidate)
        if (!streaming_front_row(front_rows, candidate / K) && STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(candidate)) == expert)
            return candidate;
    return streaming_first_choice(c, streaming_group);
}

// The layer's front ring, in parallel across the group once the request is out:
// every choice of the front rows, in rank order (rank r of a row is its choice
// K - 1 - r, as routing ranks them), each as its expert, rank, row and weight's
// word (its magnitude's bits of `weights`, `streaming_ring_entry`; each front
// row is its own source, so an expert two front rows chose is named by both),
// as a seqlock (streaming/hint.hpp). The host's interest ledger publishes every
// one as an interest of the step its token is exact in: it reads the absent
// ones that pay, and the bank's ranking holds the ones it wants until that step
// has logged its own read of the layer.
#ifndef STREAMING_WEIGHTS_READ
#define STREAMING_WEIGHTS_READ STREAMING_DEVICE_READ
#define STREAMING_WEIGHT_WORD(weights, index) streaming_device_load(STREAMING_AT(weights, index))
#endif

#define STREAMING_PUBLISH_FRONT_BODY(CHOICES, FRONT_ROWS, OWN_MASKED, OWN_START, OWN_END, STEP, STEP0, RING, RING0, \
    WEIGHTS, WEIGHTS0, WEIGHTS1, TID, THREADS) \
    do { \
        const u32 _spf_choices = (CHOICES); \
        const int _spf_front_rows = (FRONT_ROWS); \
        const int _spf_own_masked = (OWN_MASKED); \
        const int _spf_own_start = (OWN_START); \
        const int _spf_own_end = (OWN_END); \
        const STREAMING_DEVICE_READ _spf_step = (STEP); \
        const u64 _spf_step0 = (STEP0); \
        const STREAMING_SYSTEM_WORDS _spf_ring = (RING); \
        const u64 _spf_ring0 = (RING0); \
        const STREAMING_WEIGHTS_READ _spf_weights = (WEIGHTS); \
        const u64 _spf_weights0 = (WEIGHTS0); \
        const u64 _spf_weights1 = (WEIGHTS1); \
        const u32 _spf_tid = (TID); \
        const u32 _spf_threads = (THREADS); \
        const u32 _spf_K = u32(SEISMIC_DIM_K); \
        const u32 _spf_rows = _spf_choices / _spf_K; \
        if (_spf_tid == 0) { \
            streaming_ring_open(_spf_ring, _spf_ring0); \
            if (_spf_own_masked != 0) { \
                u32 _spf_total_w = 0; \
                for (u32 _spf_rank = 0; _spf_rank < _spf_K; ++_spf_rank) { \
                    const u32 _spf_choice = _spf_K - 1 - _spf_rank; \
                    for (u32 _spf_row = 0; _spf_row < _spf_rows; ++_spf_row) { \
                        if (!streaming_front_row(_spf_front_rows, _spf_row)) \
                            continue; \
                        const int _spf_expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(_spf_row * _spf_K + _spf_choice)); \
                        if (!streaming_owned_expert(_spf_expert, _spf_own_masked, _spf_own_start, _spf_own_end)) \
                            continue; \
                        STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(_spf_choices, _spf_total_w)) = int(_spf_rank); \
                        STREAMING_GROUP(STREAMING_RESOLVE_SITE(_spf_choices, _spf_total_w)) = int(_spf_row); \
                        ++_spf_total_w; \
                    } \
                } \
                STREAMING_GROUP(0) = int(_spf_total_w); \
            } \
        } \
        streaming_barrier(); \
        u32 _spf_front_count = 0; \
        u32 _spf_total; \
        if (_spf_own_masked == 0) { \
            for (u32 _spf_r = 0; _spf_r < _spf_rows; ++_spf_r) \
                if (streaming_front_row(_spf_front_rows, _spf_r)) \
                    ++_spf_front_count; \
            _spf_total = _spf_front_count * _spf_K; \
        } else { \
            _spf_total = u32(STREAMING_GROUP(0)); \
        } \
        for (u32 _spf_idx = _spf_tid; _spf_idx < _spf_total; _spf_idx += _spf_threads) { \
            u32 _spf_rank = 0; \
            u32 _spf_row = 0; \
            if (_spf_own_masked == 0) { \
                _spf_rank = _spf_idx / _spf_front_count; \
                const u32 _spf_target = _spf_idx % _spf_front_count; \
                u32 _spf_seen = 0; \
                for (u32 _spf_r = 0; _spf_r < _spf_rows; ++_spf_r) { \
                    if (streaming_front_row(_spf_front_rows, _spf_r)) { \
                        if (_spf_seen == _spf_target) { \
                            _spf_row = _spf_r; \
                            break; \
                        } \
                        ++_spf_seen; \
                    } \
                } \
            } else { \
                _spf_rank = u32(STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(_spf_choices, _spf_idx))); \
                _spf_row = u32(STREAMING_GROUP(STREAMING_RESOLVE_SITE(_spf_choices, _spf_idx))); \
            } \
            const u32 _spf_choice = _spf_K - 1 - _spf_rank; \
            streaming_ring_entry(_spf_ring, _spf_ring0, int(_spf_idx), \
                STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(_spf_row * _spf_K + _spf_choice)), \
                int(_spf_rank), int(_spf_row), \
                STREAMING_WEIGHT_WORD(_spf_weights, u64(_spf_row) * _spf_weights0 + u64(_spf_choice) * _spf_weights1)); \
        } \
        streaming_publish_barrier(); \
        if (_spf_tid == 0) \
            streaming_ring_close(_spf_ring, _spf_ring0, int(_spf_total), _spf_step, _spf_step0); \
    } while (false)

STREAMING_FN void streaming_publish_front(u32 choices, int front_rows, int own_masked, int own_start, int own_end,
    STREAMING_DEVICE_READ step, u64 step0, STREAMING_SYSTEM_WORDS ring, u64 ring0, STREAMING_WEIGHTS_READ weights,
    u64 weights0, u64 weights1, STREAMING_GROUP_PARAM, u32 tid, u32 threads) {
    STREAMING_PUBLISH_FRONT_BODY(choices, front_rows, own_masked, own_start, own_end, step, step0, ring, ring0,
        weights, weights0, weights1, tid, threads);
}

// The assignment, by thread 0, over the group's resolved sources and rows
// (streaming_words.seismic's): compares GPU-only uncontended completion time
// (C = 0, POLICY_LINK_NS) against offloading the first C of N distinct missed
// experts (ordered fewest-rows-first, ties in choice order) to the CPU
// (POLICY_CPU_NS + handshake) while the remaining N - C run on the GPU at the
// contended link rate (max(POLICY_LINK_NS, POLICY_LINK_CONTENDED_NS)). Offloads
// to CPU only when the joint makespan is strictly less than uncontended
// GPU-only completion time, choosing the C minimizing makespan (ties to smaller
// C). Its site is written on its standing choice (the first of the exact
// rows'); the snapshot gives every choice its standing one's. Caller guards on
// POLICY_PRICED != 0.
STREAMING_FN void streaming_assign(u32 choices, STREAMING_GROUP_PARAM) {
    const u64 hit_line = streaming_line(choices, SEISMIC_CONST_POLICY_HIT_NS, streaming_group);
    const u64 hit_row = streaming_line(choices, SEISMIC_CONST_POLICY_HIT_ROW_NS, streaming_group);
    const u64 link = streaming_line(choices, SEISMIC_CONST_POLICY_LINK_NS, streaming_group);
    const u64 link_contended = max(link, streaming_line(choices, SEISMIC_CONST_POLICY_LINK_CONTENDED_NS, streaming_group));
    const u64 link_row = streaming_line(choices, SEISMIC_CONST_POLICY_LINK_ROW_NS, streaming_group);
    const u64 busy = streaming_line(choices, SEISMIC_CONST_POLICY_LINK_BUSY_NS, streaming_group);
    const u64 one = streaming_line(choices, SEISMIC_CONST_POLICY_CPU_NS, streaming_group);
    const u64 each = streaming_line(choices, SEISMIC_CONST_POLICY_CPU_ROW_NS, streaming_group);
    const u64 handshake_ns = streaming_line(choices, SEISMIC_CONST_POLICY_HANDSHAKE_NS, streaming_group);
    u64 hit = 0;
    u64 total_uncontended = 0;
    u64 total_contended = 0;
    u32 total_misses = 0;
    u32 max_miss_rows = 0;
    u32 min_miss_c = choices;
    u32 max_miss_c = 0;
    for (u32 c = 0; c < choices; ++c) {
        const u32 rows = u32(STREAMING_GROUP(STREAMING_RESOLVE_ROWS(choices, c)));
        if (rows == 0)
            continue;
        if (STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(choices, c)) >= 0) {
            hit += max(hit_line, u64(rows) * hit_row);
        } else {
            total_uncontended += max(link, u64(rows) * link_row);
            total_contended += max(link_contended, u64(rows) * link_row);
            ++total_misses;
            if (rows > max_miss_rows)
                max_miss_rows = rows;
            if (c < min_miss_c)
                min_miss_c = c;
            if (c > max_miss_c)
                max_miss_c = c;
        }
    }
    if (total_misses == 0)
        return;
    const u64 gpu_start = max(hit, busy);
    u64 best_t = gpu_start + total_uncontended;
    u32 best_c = 0;
    u64 cpu = 0;
    u64 rem_contended = total_contended;
    u32 count = 0;
    for (u32 wanted = 1; wanted <= max_miss_rows; ++wanted) {
        const u64 rows = u64(wanted);
        const u64 cpu_work = one + (rows - 1) * each;
        const u64 link_contended_work = max(link_contended, rows * link_row);
        for (u32 c = min_miss_c; c <= max_miss_c; ++c) {
            const int source = STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(choices, c));
            if (source >= 0 || u32(STREAMING_GROUP(STREAMING_RESOLVE_ROWS(choices, c))) != wanted)
                continue;
            ++count;
            cpu += cpu_work + (count == 1 ? handshake_ns : u64(0));
            rem_contended -= link_contended_work;
            const u64 gpu_c = count < total_misses ? (gpu_start + rem_contended) : hit;
            const u64 makespan = max(gpu_c, cpu);
            if (makespan < best_t) {
                best_t = makespan;
                best_c = count;
            }
        }
    }
    if (best_c == 0)
        return;
    u32 assigned = 0;
    for (u32 wanted = 1; wanted <= max_miss_rows && assigned < best_c; ++wanted) {
        for (u32 c = min_miss_c; c <= max_miss_c && assigned < best_c; ++c) {
            const int source = STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(choices, c));
            if (source >= 0 || u32(STREAMING_GROUP(STREAMING_RESOLVE_ROWS(choices, c))) != wanted)
                continue;
            ++assigned;
            STREAMING_GROUP(STREAMING_RESOLVE_SITE(choices, c)) = source <= -2 ? -2 - source : -2;
        }
    }
}

// Choice c of `choices` is the route of `routes` at row c / K, slot c % K
// (`routes0`, `routes1` its strides), weighed by `weights` (its routing
// weights, read as their bits, of strides `weights0`, `weights1`); `step`
// the step pair (stride `step0`); `land_grid` (stride `land_grid0`) the
// landing launch's grid, of `land_groups` threadgroups while it lands.
// Every thread of the group calls it, after the routes and weights are the
// group's own stores. Where the backend's group barrier does not make one
// thread's device stores visible to another (Vulkan's plain references),
// the includer defines STREAMING_ROUTES_GROUPED and its selection also
// stores each choice's expert at the group word STREAMING_RESOLVE_EXPERT(c),
// which the resolve then reads in place of `routes`.
#ifdef STREAMING_ROUTES_GROUPED
#define STREAMING_RESOLVE_LOAD_ROUTES(ROUTES, ROUTES0, ROUTES1, ACTIVE_CHOICES, K_VAL, TID, THREADS) \
    streaming_barrier();
#else
#define STREAMING_RESOLVE_LOAD_ROUTES(ROUTES, ROUTES0, ROUTES1, ACTIVE_CHOICES, K_VAL, TID, THREADS) \
    streaming_device_barrier(); \
    for (u32 _sr_rc = (TID); _sr_rc < (ACTIVE_CHOICES); _sr_rc += (THREADS)) \
        STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(_sr_rc)) = \
            streaming_device_load(STREAMING_AT((ROUTES), u64(_sr_rc / (K_VAL)) * (ROUTES0) + u64(_sr_rc % (K_VAL)) * (ROUTES1))); \
    streaming_barrier();
#endif

#if defined(__CUDA_ARCH__)
#define STREAMING_RESOLVE_ACQUIRE(LOADED, TIERED, ANY_STAGED) \
    if ((LOADED) && ((TIERED) == 0 || (ANY_STAGED))) \
        streaming_acquire_fence();
#else
#define STREAMING_RESOLVE_ACQUIRE(LOADED, TIERED, ANY_STAGED) \
    if (LOADED) \
        streaming_acquire_fence();
#endif

// Single-owner macro body of `streaming_resolve`: expanded inside the normal
// `streaming_resolve` function on Metal/CUDA, and directly inside Vulkan entry
// functions (`ROUTED_RESOLVE`) so every `barrier()` stays in the entry body
// when `inline_calls = false` (`AMD_PROPRIETARY` LLPC, Issue #716).
#define STREAMING_RESOLVE_BODY(ROUTES, ROUTES0, ROUTES1, CHOICES, WEIGHTS, WEIGHTS0, WEIGHTS1, STEP, STEP0, WHOLE, \
    MAP, MAP0, MAP1, TIER, TIER0, TIERED, SITED, SOURCES, SOURCES0, SOURCES1, SOURCES2, ROUTING, ROUTING0, ROUTING1, \
    FLIGHT, WIDTH, FILE_ARG, FILE0, FILE1, POLICY, FRONT, FRONT0, LAND_GRID, LAND_GRID0, LAND_GROUPS, TID, THREADS) \
    do { \
        const STREAMING_DEVICE_READ _sr_routes = (ROUTES); \
        const u64 _sr_routes0 = (ROUTES0); \
        const u64 _sr_routes1 = (ROUTES1); \
        const u32 _sr_choices = (CHOICES); \
        const STREAMING_WEIGHTS_READ _sr_weights = (WEIGHTS); \
        const u64 _sr_weights0 = (WEIGHTS0); \
        const u64 _sr_weights1 = (WEIGHTS1); \
        const STREAMING_DEVICE_READ _sr_step = (STEP); \
        const u64 _sr_step0 = (STEP0); \
        const bool _sr_whole = (WHOLE); \
        const STREAMING_SYSTEM_READ _sr_map = (MAP); \
        const u64 _sr_map0 = (MAP0); \
        const u64 _sr_map1 = (MAP1); \
        const STREAMING_SYSTEM_READ _sr_tier = (TIER); \
        const u64 _sr_tier0 = (TIER0); \
        const u32 _sr_tiered = (TIERED); \
        const u32 _sr_sited = (SITED); \
        const STREAMING_DEVICE_WORDS _sr_sources = (SOURCES); \
        const u64 _sr_sources0 = (SOURCES0); \
        const u64 _sr_sources1 = (SOURCES1); \
        const u64 _sr_sources2 = (SOURCES2); \
        const STREAMING_SYSTEM_WORDS _sr_routing = (ROUTING); \
        const u64 _sr_routing0 = (ROUTING0); \
        const u64 _sr_routing1 = (ROUTING1); \
        const u32 _sr_flight = (FLIGHT); \
        const u32 _sr_width = (WIDTH); \
        const STREAMING_SYSTEM_WORDS _sr_file = (FILE_ARG); \
        const u64 _sr_file0 = (FILE0); \
        const u64 _sr_file1 = (FILE1); \
        const STREAMING_SYSTEM_READ _sr_policy = (POLICY); \
        const STREAMING_SYSTEM_WORDS _sr_front = (FRONT); \
        const u64 _sr_front0 = (FRONT0); \
        const STREAMING_DEVICE_WORDS _sr_land_grid = (LAND_GRID); \
        const u64 _sr_land_grid0 = (LAND_GRID0); \
        const int _sr_land_groups = (LAND_GROUPS); \
        const u32 _sr_tid = (TID); \
        const u32 _sr_threads = (THREADS); \
        const u32 _sr_K = u32(SEISMIC_DIM_K); \
        const u32 _sr_class_rows = _sr_choices / _sr_K; \
        const int _sr_raw_rows = streaming_device_load(STREAMING_AT(_sr_step, SEISMIC_CONST_STEP_ROWS * _sr_step0)); \
        const u32 _sr_active_rows = (_sr_raw_rows > 0 && u32(_sr_raw_rows) < _sr_class_rows) ? u32(_sr_raw_rows) : _sr_class_rows; \
        const u32 _sr_active_choices = _sr_active_rows * _sr_K; \
        const int _sr_front_rows = streaming_device_load(STREAMING_AT(_sr_step, SEISMIC_CONST_STEP_FRONT * _sr_step0)); \
        if (_sr_tid == 0) \
            STREAMING_GROUP(0) = 0; \
        for (u32 _sr_word = _sr_tid; _sr_word < u32(SEISMIC_CONST_POLICY_WORDS); _sr_word += _sr_threads) \
            STREAMING_GROUP(STREAMING_RESOLVE_POLICY(_sr_active_choices, _sr_word)) = \
                streaming_load(STREAMING_AT(_sr_policy, _sr_word * SEISMIC_POLICY_STRIDE_0)); \
        STREAMING_RESOLVE_LOAD_ROUTES(_sr_routes, _sr_routes0, _sr_routes1, _sr_active_choices, _sr_K, _sr_tid, _sr_threads) \
        const int _sr_home = STREAMING_GROUP(STREAMING_RESOLVE_POLICY(_sr_active_choices, SEISMIC_CONST_POLICY_HOME)); \
        const bool _sr_is_whole = _sr_whole || STREAMING_GROUP(STREAMING_RESOLVE_POLICY(_sr_active_choices, SEISMIC_CONST_POLICY_WHOLE)) != 0; \
        const bool _sr_priced = STREAMING_GROUP(STREAMING_RESOLVE_POLICY(_sr_active_choices, SEISMIC_CONST_POLICY_PRICED)) != 0; \
        const int _sr_own_masked = STREAMING_GROUP(STREAMING_RESOLVE_POLICY(_sr_active_choices, SEISMIC_CONST_POLICY_OWN_MASKED)); \
        const int _sr_own_start = STREAMING_GROUP(STREAMING_RESOLVE_POLICY(_sr_active_choices, SEISMIC_CONST_POLICY_OWN_START)); \
        const int _sr_own_end = STREAMING_GROUP(STREAMING_RESOLVE_POLICY(_sr_active_choices, SEISMIC_CONST_POLICY_OWN_END)); \
        if (!_sr_whole) \
            streaming_barrier(); \
        const u64 _sr_q = streaming_step(_sr_step, _sr_step0); \
        STREAMING_SYSTEM_WORDS _sr_record = streaming_slot_of(_sr_routing, _sr_routing0, _sr_q, _sr_flight); \
        if (_sr_is_whole) { \
            for (u32 _sr_c = _sr_tid; _sr_c < _sr_choices; _sr_c += _sr_threads) { \
                const u64 _sr_at = u64(_sr_c / _sr_K) * _sr_sources1 + u64(_sr_c % _sr_K) * _sr_sources2; \
                if (_sr_c < _sr_active_choices) { \
                    const int _sr_expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(_sr_c)); \
                    const bool _sr_owned = streaming_owned_expert(_sr_expert, _sr_own_masked, _sr_own_start, _sr_own_end); \
                    const bool _sr_computes = _sr_owned \
                        && (_sr_front_rows == 0 || streaming_computes(_sr_c, _sr_active_choices, _sr_home + _sr_expert, _sr_front_rows, streaming_group)); \
                    streaming_device_store(STREAMING_AT(_sr_sources, SEISMIC_CONST_SOURCE_RECORD * _sr_sources0 + _sr_at), \
                        _sr_computes ? _sr_home + _sr_expert : -1); \
                    streaming_device_store(STREAMING_AT(_sr_sources, SEISMIC_CONST_SOURCE_SITE * _sr_sources0 + _sr_at), -1); \
                    streaming_store(STREAMING_AT(_sr_record, SEISMIC_CONST_ROUTING_EXPERT(_sr_c) * _sr_routing1), _sr_expert); \
                    streaming_store(STREAMING_AT(_sr_record, SEISMIC_CONST_ROUTING_SOURCE(_sr_width, _sr_c) * _sr_routing1), \
                        _sr_owned ? _sr_home + _sr_expert : -1); \
                } else { \
                    streaming_device_store(STREAMING_AT(_sr_sources, SEISMIC_CONST_SOURCE_RECORD * _sr_sources0 + _sr_at), -1); \
                    streaming_device_store(STREAMING_AT(_sr_sources, SEISMIC_CONST_SOURCE_SITE * _sr_sources0 + _sr_at), -1); \
                } \
            } \
            if (_sr_tid == 0) { \
                streaming_record_head(_sr_record, _sr_routing1, _sr_active_choices, _sr_step, _sr_step0); \
                streaming_land_grid(_sr_land_grid, _sr_land_grid0, 0); \
            } \
        } else { \
            bool _sr_loaded = false; \
            bool _sr_any_staged = false; \
            for (u32 _sr_c = _sr_tid; _sr_c < _sr_active_choices; _sr_c += _sr_threads) { \
                const u32 _sr_first = streaming_first_choice(_sr_c, streaming_group); \
                STREAMING_GROUP(STREAMING_RESOLVE_ROWS(_sr_active_choices, _sr_c)) = int(_sr_first); \
                if (_sr_first != _sr_c) \
                    continue; \
                const int _sr_expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(_sr_c)); \
                if (!streaming_owned_expert(_sr_expert, _sr_own_masked, _sr_own_start, _sr_own_end)) { \
                    STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(_sr_active_choices, _sr_c)) = -1; \
                    STREAMING_GROUP(STREAMING_RESOLVE_SITE(_sr_active_choices, _sr_c)) = 0; \
                    continue; \
                } \
                STREAMING_SYSTEM_READ _sr_map_row = STREAMING_AT(_sr_map, u64(_sr_home + _sr_expert) * _sr_map0); \
                const u64 _sr_until = streaming_load_u64(STREAMING_AT(_sr_map_row, SEISMIC_CONST_MAP_UNTIL * _sr_map1)); \
                const u32 _sr_staged = u32(streaming_load(STREAMING_AT(_sr_map_row, SEISMIC_CONST_MAP_STAGE * _sr_map1))); \
                _sr_loaded = true; \
                int _sr_fallback = -1; \
                const u32 _sr_slot = _sr_staged & 0xFFFFu; \
                if (_sr_slot != 0u && (_sr_staged >> 16) == u32(_sr_q & 0xFFFFu)) { \
                    _sr_fallback = int(_sr_slot - 1u); \
                    _sr_any_staged = true; \
                } \
                STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(_sr_active_choices, _sr_c)) = _sr_fallback; \
                STREAMING_GROUP(STREAMING_RESOLVE_SITE(_sr_active_choices, _sr_c)) = _sr_q < _sr_until ? 1 : 0; \
            } \
            STREAMING_RESOLVE_ACQUIRE(_sr_loaded, _sr_tiered, _sr_any_staged) \
            for (u32 _sr_c = _sr_tid; _sr_c < _sr_active_choices; _sr_c += _sr_threads) { \
                if (u32(STREAMING_GROUP(STREAMING_RESOLVE_ROWS(_sr_active_choices, _sr_c))) != _sr_c) \
                    continue; \
                if (STREAMING_GROUP(STREAMING_RESOLVE_SITE(_sr_active_choices, _sr_c)) == 0) \
                    continue; \
                const int _sr_expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(_sr_c)); \
                STREAMING_SYSTEM_READ _sr_map_row = STREAMING_AT(_sr_map, u64(_sr_home + _sr_expert) * _sr_map0); \
                const u64 _sr_from = streaming_load_u64(STREAMING_AT(_sr_map_row, SEISMIC_CONST_MAP_FROM * _sr_map1)); \
                const int _sr_rec = streaming_load(STREAMING_AT(_sr_map_row, SEISMIC_CONST_MAP_RECORD * _sr_map1)); \
                if (_sr_q >= _sr_from && _sr_rec >= 0) \
                    STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(_sr_active_choices, _sr_c)) = _sr_rec; \
            } \
            if (_sr_tiered != 0) { \
                bool _sr_any_tier = false; \
                for (u32 _sr_c = _sr_tid; _sr_c < _sr_active_choices; _sr_c += _sr_threads) { \
                    if (u32(STREAMING_GROUP(STREAMING_RESOLVE_ROWS(_sr_active_choices, _sr_c))) != _sr_c) \
                        continue; \
                    if (STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(_sr_active_choices, _sr_c)) != -1) \
                        continue; \
                    const int _sr_expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(_sr_c)); \
                    if (!streaming_owned_expert(_sr_expert, _sr_own_masked, _sr_own_start, _sr_own_end)) \
                        continue; \
                    const int _sr_tier_held = streaming_load(STREAMING_AT(_sr_tier, u64(_sr_expert) * _sr_tier0)); \
                    if (_sr_tier_held >= 0) { \
                        STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(_sr_active_choices, _sr_c)) = -2 - _sr_tier_held; \
                        _sr_any_tier = true; \
                    } \
                } \
                if (_sr_any_tier) \
                    streaming_acquire_fence(); \
            } \
            streaming_barrier(); \
            const bool _sr_assigns = _sr_tiered != 0 && _sr_sited != 0 && _sr_priced; \
            for (u32 _sr_c = _sr_tid; _sr_c < _sr_active_choices; _sr_c += _sr_threads) { \
                const int _sr_expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(_sr_c)); \
                const bool _sr_owned = streaming_owned_expert(_sr_expert, _sr_own_masked, _sr_own_start, _sr_own_end); \
                const u32 _sr_first = u32(STREAMING_GROUP(STREAMING_RESOLVE_ROWS(_sr_active_choices, _sr_c))); \
                const int _sr_source = _sr_owned ? STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(_sr_active_choices, _sr_first)) : -1; \
                if (_sr_owned && _sr_source == -1 && (_sr_front_rows == 0 || streaming_computes(_sr_c, _sr_active_choices, _sr_source, _sr_front_rows, streaming_group))) \
                    STREAMING_GROUP(0) = 1; \
                if (_sr_first != _sr_c || !_sr_owned) \
                    STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(_sr_active_choices, _sr_c)) = _sr_source; \
                STREAMING_GROUP(STREAMING_RESOLVE_SITE(_sr_active_choices, _sr_c)) = -1; \
                if (_sr_assigns) { \
                    const bool _sr_stands = _sr_owned && (_sr_front_rows == 0 ? (_sr_first == _sr_c) : streaming_stands(_sr_c, _sr_front_rows, streaming_group)); \
                    int _sr_rows = 0; \
                    if (_sr_stands) { \
                        for (u32 _sr_other = _sr_c; _sr_other < _sr_active_choices; ++_sr_other) \
                            if ((_sr_front_rows == 0 || !streaming_front_row(_sr_front_rows, _sr_other / _sr_K)) \
                                && STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(_sr_other)) == _sr_expert) \
                                ++_sr_rows; \
                    } \
                    STREAMING_GROUP(STREAMING_RESOLVE_ROWS(_sr_active_choices, _sr_c)) = _sr_rows; \
                } \
                streaming_store(STREAMING_AT(_sr_record, SEISMIC_CONST_ROUTING_EXPERT(_sr_c) * _sr_routing1), _sr_expert); \
                streaming_store(STREAMING_AT(_sr_record, SEISMIC_CONST_ROUTING_SOURCE(_sr_width, _sr_c) * _sr_routing1), _sr_source); \
            } \
            if (_sr_tid == 0) \
                streaming_record_head(_sr_record, _sr_routing1, _sr_active_choices, _sr_step, _sr_step0); \
            streaming_barrier(); \
            if (_sr_assigns) { \
                if (_sr_tid == 0) \
                    streaming_assign(_sr_active_choices, streaming_group); \
                streaming_barrier(); \
            } \
            const int _sr_missing = STREAMING_GROUP(0); \
            STREAMING_SYSTEM_WORDS _sr_file_slot = STREAMING_AT(_sr_file, streaming_modulo(_sr_q, u64(_sr_flight)) * _sr_file0); \
            for (u32 _sr_c = _sr_tid; _sr_c < _sr_choices; _sr_c += _sr_threads) { \
                const u64 _sr_at = u64(_sr_c / _sr_K) * _sr_sources1 + u64(_sr_c % _sr_K) * _sr_sources2; \
                if (_sr_c < _sr_active_choices) { \
                    const int _sr_expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(_sr_c)); \
                    const bool _sr_owned = streaming_owned_expert(_sr_expert, _sr_own_masked, _sr_own_start, _sr_own_end); \
                    const int _sr_source = _sr_owned ? STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(_sr_active_choices, _sr_c)) : -1; \
                    const bool _sr_computes = _sr_owned \
                        && (_sr_front_rows == 0 || streaming_computes(_sr_c, _sr_active_choices, _sr_source, _sr_front_rows, streaming_group)); \
                    int _sr_site = -1; \
                    if (_sr_assigns && _sr_computes) { \
                        const u32 _sr_stand = _sr_front_rows == 0 \
                            ? streaming_first_choice(_sr_c, streaming_group) \
                            : streaming_standing(_sr_c, _sr_active_choices, _sr_front_rows, streaming_group); \
                        _sr_site = STREAMING_GROUP(STREAMING_RESOLVE_SITE(_sr_active_choices, _sr_stand)); \
                    } \
                    streaming_device_store(STREAMING_AT(_sr_sources, SEISMIC_CONST_SOURCE_RECORD * _sr_sources0 + _sr_at), \
                        _sr_computes && _sr_site == -1 ? _sr_source : -1); \
                    streaming_device_store(STREAMING_AT(_sr_sources, SEISMIC_CONST_SOURCE_SITE * _sr_sources0 + _sr_at), _sr_site); \
                    if (_sr_missing != 0) { \
                        streaming_store(STREAMING_AT(_sr_file_slot, \
                                            (SEISMIC_CONST_FILE_ENTRY(_sr_c) + SEISMIC_CONST_FILE_CHOICE) * _sr_file1), \
                            streaming_request_choice(_sr_expert, _sr_source == -1 && _sr_computes)); \
                    } \
                } else { \
                    streaming_device_store(STREAMING_AT(_sr_sources, SEISMIC_CONST_SOURCE_RECORD * _sr_sources0 + _sr_at), -1); \
                    streaming_device_store(STREAMING_AT(_sr_sources, SEISMIC_CONST_SOURCE_SITE * _sr_sources0 + _sr_at), -1); \
                } \
            } \
            if (_sr_missing != 0) \
                streaming_publish_barrier(); \
            else \
                streaming_barrier(); \
            if (_sr_tid == 0) { \
                streaming_land_grid(_sr_land_grid, _sr_land_grid0, _sr_missing != 0 ? _sr_land_groups : 0); \
                if (_sr_missing != 0) { \
                    streaming_store(STREAMING_AT(_sr_file_slot, SEISMIC_CONST_FILE_COUNT * _sr_file1), int(_sr_active_choices)); \
                    streaming_request_slot(_sr_file_slot, _sr_file1, _sr_q); \
                } \
            } \
            if (_sr_front_rows != 0) { \
                STREAMING_PUBLISH_FRONT_BODY(_sr_active_choices, _sr_front_rows, _sr_own_masked, _sr_own_start, _sr_own_end, \
                    _sr_step, _sr_step0, _sr_front, _sr_front0, _sr_weights, _sr_weights0, _sr_weights1, _sr_tid, _sr_threads); \
            } \
        } \
    } while (false)

STREAMING_FN void streaming_resolve(STREAMING_DEVICE_READ routes, u64 routes0, u64 routes1, u32 choices,
    STREAMING_WEIGHTS_READ weights, u64 weights0, u64 weights1,
    STREAMING_DEVICE_READ step, u64 step0, bool whole, STREAMING_SYSTEM_READ map, u64 map0, u64 map1,
    STREAMING_SYSTEM_READ tier, u64 tier0, u32 tiered, u32 sited,
    STREAMING_DEVICE_WORDS sources, u64 sources0, u64 sources1, u64 sources2,
    STREAMING_SYSTEM_WORDS routing, u64 routing0, u64 routing1, u32 flight, u32 width,
    STREAMING_SYSTEM_WORDS file, u64 file0, u64 file1,
    STREAMING_SYSTEM_READ policy, STREAMING_SYSTEM_WORDS front, u64 front0,
    STREAMING_DEVICE_WORDS land_grid, u64 land_grid0, int land_groups, STREAMING_GROUP_PARAM, u32 tid, u32 threads) {
    STREAMING_RESOLVE_BODY(routes, routes0, routes1, choices, weights, weights0, weights1, step, step0, whole,
        map, map0, map1, tier, tier0, tiered, sited, sources, sources0, sources1, sources2, routing, routing0, routing1,
        flight, width, file, file0, file1, policy, front, front0, land_grid, land_grid0, land_groups, tid, threads);
}
