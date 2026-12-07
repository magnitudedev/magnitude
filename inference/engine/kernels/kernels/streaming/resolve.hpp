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

STREAMING_FN void streaming_publish_front(u32 choices, int front_rows, int own_masked, int own_start, int own_end,
    STREAMING_DEVICE_READ step, u64 step0, STREAMING_SYSTEM_WORDS ring, u64 ring0, STREAMING_WEIGHTS_READ weights,
    u64 weights0, u64 weights1, STREAMING_GROUP_PARAM, u32 tid, u32 threads) {
    const u32 K = u32(SEISMIC_DIM_K);
    const u32 rows = choices / K;
    if (tid == 0) {
        streaming_ring_open(ring, ring0);
        if (own_masked != 0) {
            u32 total = 0;
            for (u32 rank = 0; rank < K; ++rank) {
                const u32 choice = K - 1 - rank;
                for (u32 row = 0; row < rows; ++row) {
                    if (!streaming_front_row(front_rows, row))
                        continue;
                    const int expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(row * K + choice));
                    if (!streaming_owned_expert(expert, own_masked, own_start, own_end))
                        continue;
                    STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(choices, total)) = int(rank);
                    STREAMING_GROUP(STREAMING_RESOLVE_SITE(choices, total)) = int(row);
                    ++total;
                }
            }
            STREAMING_GROUP(0) = int(total);
        }
    }
    streaming_barrier();
    u32 front_count = 0;
    u32 total;
    if (own_masked == 0) {
        for (u32 r = 0; r < rows; ++r)
            if (streaming_front_row(front_rows, r))
                ++front_count;
        total = front_count * K;
    } else {
        total = u32(STREAMING_GROUP(0));
    }
    for (u32 idx = tid; idx < total; idx += threads) {
        u32 rank = 0;
        u32 row = 0;
        if (own_masked == 0) {
            rank = idx / front_count;
            const u32 target = idx % front_count;
            u32 seen = 0;
            for (u32 r = 0; r < rows; ++r) {
                if (streaming_front_row(front_rows, r)) {
                    if (seen == target) {
                        row = r;
                        break;
                    }
                    ++seen;
                }
            }
        } else {
            rank = u32(STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(choices, idx)));
            row = u32(STREAMING_GROUP(STREAMING_RESOLVE_SITE(choices, idx)));
        }
        const u32 choice = K - 1 - rank;
        streaming_ring_entry(ring, ring0, int(idx), STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(row * K + choice)),
            int(rank), int(row), STREAMING_WEIGHT_WORD(weights, u64(row) * weights0 + u64(choice) * weights1));
    }
    streaming_publish_barrier();
    if (tid == 0)
        streaming_ring_close(ring, ring0, int(total), step, step0);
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
STREAMING_FN void streaming_resolve(STREAMING_DEVICE_READ routes, u64 routes0, u64 routes1, u32 choices,
    STREAMING_WEIGHTS_READ weights, u64 weights0, u64 weights1,
    STREAMING_DEVICE_READ step, u64 step0, bool whole, STREAMING_SYSTEM_READ map, u64 map0, u64 map1,
    STREAMING_SYSTEM_READ tier, u64 tier0, u32 tiered, u32 sited,
    STREAMING_DEVICE_WORDS sources, u64 sources0, u64 sources1, u64 sources2,
    STREAMING_SYSTEM_WORDS routing, u64 routing0, u64 routing1, u32 flight, u32 width,
    STREAMING_SYSTEM_WORDS file, u64 file0, u64 file1,
    STREAMING_SYSTEM_READ policy, STREAMING_SYSTEM_WORDS front, u64 front0,
    STREAMING_DEVICE_WORDS land_grid, u64 land_grid0, int land_groups, STREAMING_GROUP_PARAM, u32 tid, u32 threads) {
    const u32 K = u32(SEISMIC_DIM_K);
    const u32 class_rows = choices / K;
    const int raw_rows = streaming_device_load(STREAMING_AT(step, SEISMIC_CONST_STEP_ROWS * step0));
    const u32 active_rows = (raw_rows > 0 && u32(raw_rows) < class_rows) ? u32(raw_rows) : class_rows;
    const u32 active_choices = active_rows * K;
    const int front_rows = streaming_device_load(STREAMING_AT(step, SEISMIC_CONST_STEP_FRONT * step0));
    if (tid == 0)
        STREAMING_GROUP(0) = 0;
    // Load the entire policy table once into group memory (one coalesced
    // system read across the first POLICY_WORDS threads, overlapped with the
    // route loads below).
    for (u32 word = tid; word < u32(SEISMIC_CONST_POLICY_WORDS); word += threads)
        STREAMING_GROUP(STREAMING_RESOLVE_POLICY(active_choices, word)) =
            streaming_load(STREAMING_AT(policy, word * SEISMIC_POLICY_STRIDE_0));
#ifdef STREAMING_ROUTES_GROUPED
    streaming_barrier();
#else
    streaming_device_barrier();
    for (u32 c = tid; c < active_choices; c += threads)
        STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(c)) =
            streaming_device_load(STREAMING_AT(routes, u64(c / K) * routes0 + u64(c % K) * routes1));
    streaming_barrier();
#endif
    const int home = STREAMING_GROUP(STREAMING_RESOLVE_POLICY(active_choices, SEISMIC_CONST_POLICY_HOME));
    const bool is_whole = whole || STREAMING_GROUP(STREAMING_RESOLVE_POLICY(active_choices, SEISMIC_CONST_POLICY_WHOLE)) != 0;
    const bool priced = STREAMING_GROUP(STREAMING_RESOLVE_POLICY(active_choices, SEISMIC_CONST_POLICY_PRICED)) != 0;
    const int own_masked = STREAMING_GROUP(STREAMING_RESOLVE_POLICY(active_choices, SEISMIC_CONST_POLICY_OWN_MASKED));
    const int own_start = STREAMING_GROUP(STREAMING_RESOLVE_POLICY(active_choices, SEISMIC_CONST_POLICY_OWN_START));
    const int own_end = STREAMING_GROUP(STREAMING_RESOLVE_POLICY(active_choices, SEISMIC_CONST_POLICY_OWN_END));
    if (!whole)
        streaming_barrier();
    const u64 q = streaming_step(step, step0);
    STREAMING_SYSTEM_WORDS record = streaming_slot_of(routing, routing0, q, flight);
    if (is_whole) {
        for (u32 c = tid; c < choices; c += threads) {
            const u64 at = u64(c / K) * sources1 + u64(c % K) * sources2;
            if (c < active_choices) {
                const int expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(c));
                const bool owned = streaming_owned_expert(expert, own_masked, own_start, own_end);
                const bool computes = owned
                    && (front_rows == 0 || streaming_computes(c, active_choices, home + expert, front_rows, streaming_group));
                streaming_device_store(STREAMING_AT(sources, SEISMIC_CONST_SOURCE_RECORD * sources0 + at),
                    computes ? home + expert : -1);
                streaming_device_store(STREAMING_AT(sources, SEISMIC_CONST_SOURCE_SITE * sources0 + at), -1);
                streaming_store(STREAMING_AT(record, SEISMIC_CONST_ROUTING_EXPERT(c) * routing1), expert);
                streaming_store(STREAMING_AT(record, SEISMIC_CONST_ROUTING_SOURCE(width, c) * routing1),
                    owned ? home + expert : -1);
            } else {
                streaming_device_store(STREAMING_AT(sources, SEISMIC_CONST_SOURCE_RECORD * sources0 + at), -1);
                streaming_device_store(STREAMING_AT(sources, SEISMIC_CONST_SOURCE_SITE * sources0 + at), -1);
            }
        }
        if (tid == 0) {
            streaming_record_head(record, routing1, active_choices, step, step0);
            streaming_land_grid(land_grid, land_grid0, 0);
        }
        return;
    }
    // Each expert's source, read once, on its first choice: the host maps
    // and unmaps while a step runs, so two reads of an expert's words may
    // differ, and every choice of an expert takes its expert's one source.
    // Pass 1: batch relaxed loads of `MAP_UNTIL` and `MAP_STAGE` from `map`
    // (device VRAM on discrete CUDA, zero PCIe traffic on VRAM hits).
    // Pass 2: after an acquire fence when needed (`tiered == 0` or a matching
    // `MAP_STAGE` hit), resolve permanent VRAM hits (`MAP_FROM`, `MAP_RECORD`).
    // Pass 3 (`tiered != 0`): ONLY for experts that missed both the permanent
    // bank and `MAP_STAGE`, read the live host-shared `tier[expert]` word
    // (coherent with mid-step `HostRecords` park reclamation) and execute one
    // acquire fence if any host-tier hit was observed.
    bool loaded = false;
    bool any_staged = false;
    for (u32 c = tid; c < active_choices; c += threads) {
        const u32 first = streaming_first_choice(c, streaming_group);
        STREAMING_GROUP(STREAMING_RESOLVE_ROWS(active_choices, c)) = int(first);
        if (first != c)
            continue;
        const int expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(c));
        if (!streaming_owned_expert(expert, own_masked, own_start, own_end)) {
            STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(active_choices, c)) = -1;
            STREAMING_GROUP(STREAMING_RESOLVE_SITE(active_choices, c)) = 0;
            continue;
        }
        STREAMING_SYSTEM_READ map_row = STREAMING_AT(map, u64(home + expert) * map0);
        const u64 until = streaming_load_u64(STREAMING_AT(map_row, SEISMIC_CONST_MAP_UNTIL * map1));
        const u32 staged = u32(streaming_load(STREAMING_AT(map_row, SEISMIC_CONST_MAP_STAGE * map1)));
        loaded = true;
        int fallback = -1;
        const u32 slot = staged & 0xFFFFu;
        if (slot != 0u && (staged >> 16) == u32(q & 0xFFFFu)) {
            fallback = int(slot - 1u);
            any_staged = true;
        }
        STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(active_choices, c)) = fallback;
        STREAMING_GROUP(STREAMING_RESOLVE_SITE(active_choices, c)) = q < until ? 1 : 0;
    }
#if defined(__CUDA_ARCH__)
    // On discrete CUDA (`tiered != 0`), `DeviceTableMirror` holds `policy`
    // and `map` words `0..5` in device VRAM synced before step launch.
    // The only concurrent writer to `map` during a step is `LinkMover`'s
    // Copy-Engine `MAP_STAGE` signal (word 5), so a system-scope acquire
    // fence is needed here only when a matching `MAP_STAGE` hit was observed
    // (or on unified memory `tiered == 0`, where the host mutates `map`
    // concurrently).
    if (loaded && (tiered == 0 || any_staged))
        streaming_acquire_fence();
#else
    if (loaded)
        streaming_acquire_fence();
#endif
    for (u32 c = tid; c < active_choices; c += threads) {
        if (u32(STREAMING_GROUP(STREAMING_RESOLVE_ROWS(active_choices, c))) != c)
            continue;
        if (STREAMING_GROUP(STREAMING_RESOLVE_SITE(active_choices, c)) == 0)
            continue;
        const int expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(c));
        STREAMING_SYSTEM_READ map_row = STREAMING_AT(map, u64(home + expert) * map0);
        const u64 from = streaming_load_u64(STREAMING_AT(map_row, SEISMIC_CONST_MAP_FROM * map1));
        const int rec = streaming_load(STREAMING_AT(map_row, SEISMIC_CONST_MAP_RECORD * map1));
        if (q >= from && rec >= 0)
            STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(active_choices, c)) = rec;
    }
    if (tiered != 0) {
        bool any_tier = false;
        for (u32 c = tid; c < active_choices; c += threads) {
            if (u32(STREAMING_GROUP(STREAMING_RESOLVE_ROWS(active_choices, c))) != c)
                continue;
            if (STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(active_choices, c)) != -1)
                continue;
            const int expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(c));
            if (!streaming_owned_expert(expert, own_masked, own_start, own_end))
                continue;
            const int tier_held = streaming_load(STREAMING_AT(tier, u64(expert) * tier0));
            if (tier_held >= 0) {
                STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(active_choices, c)) = -2 - tier_held;
                any_tier = true;
            }
        }
        if (any_tier)
            streaming_acquire_fence();
    }
    streaming_barrier();
    const bool assigns = tiered != 0 && sited != 0 && priced;
    for (u32 c = tid; c < active_choices; c += threads) {
        const int expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(c));
        const bool owned = streaming_owned_expert(expert, own_masked, own_start, own_end);
        const u32 first = u32(STREAMING_GROUP(STREAMING_RESOLVE_ROWS(active_choices, c)));
        const int source = owned ? STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(active_choices, first)) : -1;
        if (owned && source == -1 && (front_rows == 0 || streaming_computes(c, active_choices, source, front_rows, streaming_group)))
            STREAMING_GROUP(0) = 1;
        if (first != c || !owned)
            STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(active_choices, c)) = source;
        STREAMING_GROUP(STREAMING_RESOLVE_SITE(active_choices, c)) = -1;
        if (assigns) {
            const bool stands = owned && (front_rows == 0 ? (first == c) : streaming_stands(c, front_rows, streaming_group));
            int rows = 0;
            if (stands) {
                for (u32 other = c; other < active_choices; ++other)
                    if ((front_rows == 0 || !streaming_front_row(front_rows, other / K))
                        && STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(other)) == expert)
                        ++rows;
            }
            STREAMING_GROUP(STREAMING_RESOLVE_ROWS(active_choices, c)) = rows;
        }
        streaming_store(STREAMING_AT(record, SEISMIC_CONST_ROUTING_EXPERT(c) * routing1), expert);
        streaming_store(STREAMING_AT(record, SEISMIC_CONST_ROUTING_SOURCE(width, c) * routing1), source);
    }
    if (tid == 0)
        streaming_record_head(record, routing1, active_choices, step, step0);
    streaming_barrier();
    if (assigns) {
        if (tid == 0)
            streaming_assign(active_choices, streaming_group);
        streaming_barrier();
    }
    // The snapshot and (when absent choices exist) the file request entries,
    // written in parallel across all threads before the publication barrier.
    // Padding rows (c >= active_choices) always receive -1/-1 so downstream
    // MoE GEMMs, site publishers, and host staging cleanly skip them.
    const int missing = STREAMING_GROUP(0);
    STREAMING_SYSTEM_WORDS file_slot = STREAMING_AT(file, streaming_modulo(q, u64(flight)) * file0);
    for (u32 c = tid; c < choices; c += threads) {
        const u64 at = u64(c / K) * sources1 + u64(c % K) * sources2;
        if (c < active_choices) {
            const int expert = STREAMING_GROUP(STREAMING_RESOLVE_EXPERT(c));
            const bool owned = streaming_owned_expert(expert, own_masked, own_start, own_end);
            const int source = owned ? STREAMING_GROUP(STREAMING_RESOLVE_SOURCE(active_choices, c)) : -1;
            const bool computes = owned
                && (front_rows == 0 || streaming_computes(c, active_choices, source, front_rows, streaming_group));
            int site = -1;
            if (assigns && computes) {
                const u32 stand = front_rows == 0
                    ? streaming_first_choice(c, streaming_group)
                    : streaming_standing(c, active_choices, front_rows, streaming_group);
                site = STREAMING_GROUP(STREAMING_RESOLVE_SITE(active_choices, stand));
            }
            streaming_device_store(STREAMING_AT(sources, SEISMIC_CONST_SOURCE_RECORD * sources0 + at),
                computes && site == -1 ? source : -1);
            streaming_device_store(STREAMING_AT(sources, SEISMIC_CONST_SOURCE_SITE * sources0 + at), site);
            if (missing != 0) {
                streaming_store(STREAMING_AT(file_slot,
                                    (SEISMIC_CONST_FILE_ENTRY(c) + SEISMIC_CONST_FILE_CHOICE) * file1),
                    streaming_request_choice(expert, source == -1 && computes));
            }
        } else {
            streaming_device_store(STREAMING_AT(sources, SEISMIC_CONST_SOURCE_RECORD * sources0 + at), -1);
            streaming_device_store(STREAMING_AT(sources, SEISMIC_CONST_SOURCE_SITE * sources0 + at), -1);
        }
    }
    // Every thread's stores (routing, sources, file entries), published before
    // the file request when absent choices exist. When `missing == 0`, no host
    // file request is posted and `sources` is device-local (`front_sources_dev`
    // in the same queue), so a full system-scope PCIe fence is unnecessary
    // (`streaming_publish_front` issues its own barrier when `front_rows != 0`).
    if (missing != 0)
        streaming_publish_barrier();
    else
        streaming_barrier();
    if (tid == 0) {
        streaming_land_grid(land_grid, land_grid0, missing != 0 ? land_groups : 0);
        if (missing != 0) {
            streaming_store(STREAMING_AT(file_slot, SEISMIC_CONST_FILE_COUNT * file1), int(active_choices));
            streaming_request_slot(file_slot, file1, q);
        }
    }
    if (front_rows != 0)
        streaming_publish_front(active_choices, front_rows, own_masked, own_start, own_end, step, step0, front, front0,
            weights, weights0, weights1, streaming_group, tid, threads);
}
