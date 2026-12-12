// Expert streaming: a streamed layer's absent choices' sources
// (`source_landed` in routed.seismic, the end of `routed_land`), over the
// backend's shim (streaming/contract.hpp): the body of the landing
// launch's threadgroup 0, once it has converted what it claimed. The launch
// runs only on the grid of a step whose route requested its slot
// (`resolve`'s `land_grid`), so a slot not this step's request is no state
// the protocol reaches: the slot's SLOT_VIOLATED stored, as
// `streaming_land_await` stores it, and nothing written.
//
// Each thread waits on the slot (`streaming_await_slot`, which the host
// answers once it landed every absent choice's expert and wrote where each
// lies), then writes the sources of its choices among the absent ones (a
// choice's request word an expert, not -1 - a held one) into the step's
// snapshot (`sources`): a bank record (>= 0, unified memory) is read as a
// hit; a tier record t (-2 - t, across a link) goes where the route
// assigned its expert: to the CPU where its SOURCE_SITE is pending (-2:
// SOURCE_SITE t), else to the GPU in place (SOURCE_RECORD -2 - t). A failed
// read (record -1) or a failed step sources none: SOURCE_RECORD and
// SOURCE_SITE -1. Every thread reads the same words, so no thread waits for
// another.

// Thread `tid` of `threads`' wait and its choices' sources: `file` the
// layer's file table (strides `file0`, `file1`), `sources0`..`sources2` the
// route's sources' strides; `step` the step pair; `streaming_group` one word
// of group memory used to broadcast thread 0's `streaming_await_slot` outcome
// so only thread 0 polls host-shared memory.
#if SEISMIC_PARKS_IN_KERNELS
STREAMING_FN void streaming_tier_wait(STREAMING_DEVICE_READ step, u64 step0, STREAMING_SYSTEM_WORDS file, u64 file0,
    u64 file1, STREAMING_DEVICE_WORDS sources, u64 sources0, u64 sources1, u64 sources2, STREAMING_GROUP_PARAM,
    u32 tid, u32 threads STREAMING_WORDS_PARAM) {
    const u64 q = streaming_step(step, step0);
    STREAMING_SYSTEM_WORDS slot = STREAMING_AT(file, streaming_modulo(q, u64(SEISMIC_DIM_FLIGHT)) * file0);
    // Ensure every thread has finished reading any prior shared-memory word at
    // `STREAMING_GROUP(0)` (e.g. `streaming_land`'s `STREAMING_LAND_CLAIM` exit
    // test) before thread 0 overwrites it.
    streaming_barrier();
    if (tid == 0) {
        if (streaming_load_u64_acquire(STREAMING_AT(slot, SEISMIC_CONST_SLOT_REQUEST * file1)) != q) {
            streaming_store(STREAMING_AT(slot, SEISMIC_CONST_SLOT_VIOLATED * file1),
                int(u32(q) | u32(SEISMIC_CONST_VIOLATED_STAMP)));
            streaming_system_fence();
            STREAMING_GROUP(0) = -1;
        } else {
            STREAMING_GROUP(0) = streaming_await_slot(slot, file1, q) ? 1 : 0;
        }
    }
    streaming_barrier();
    const int wait_state = STREAMING_GROUP(0);
    if (wait_state < 0)
        return;
    const bool answered = wait_state != 0;
    if (answered)
        streaming_acquire_fence();
    const u32 K = u32(SEISMIC_DIM_K);
    const u32 count = u32(streaming_load(STREAMING_AT(slot, SEISMIC_CONST_FILE_COUNT * file1)));
    for (u32 choice = tid; choice < count; choice += threads) {
        const u64 entry = SEISMIC_CONST_FILE_ENTRY(u64(choice));
        const int expert = streaming_load(STREAMING_AT(slot, (entry + SEISMIC_CONST_FILE_CHOICE) * file1));
        if (expert < 0)
            continue;
        const u64 at = u64(choice / K) * sources1 + u64(choice % K) * sources2;
        STREAMING_DEVICE_WORDS record = STREAMING_AT(sources, SEISMIC_CONST_SOURCE_RECORD * sources0 + at);
        STREAMING_DEVICE_WORDS site = STREAMING_AT(sources, SEISMIC_CONST_SOURCE_SITE * sources0 + at);
        const int source =
            answered ? streaming_load(STREAMING_AT(slot, (entry + SEISMIC_CONST_FILE_RECORD) * file1)) : -1;
        if (source == -1) {
            streaming_device_store(record, -1);
            streaming_device_store(site, -1);
        } else if (source >= 0)
            streaming_device_store(record, source);
        else if (streaming_device_load(site) == -2)
            streaming_device_store(site, -2 - source);
        else
            streaming_device_store(record, source);
    }
}
#else
// Macro-inlined directly into `routed_land()` / `main()` on boundary-parked
// backends (Vulkan: `SEISMIC_PARKS_IN_KERNELS` 0) so its two `barrier()` calls
// never live inside a non-inlined helper function on drivers with
// `inline_calls = false` (`AMD_PROPRIETARY` LLPC, Issues #355/#500).
#define streaming_tier_wait(step_, step0_, file_, file0_, file1_, sources_, sources0_, sources1_, sources2_, \
    group_, tid_, threads_) \
    do { \
        const u64 stw_step = (step_); \
        const u64 stw_step0 = (step0_); \
        const u64 stw_file = (file_); \
        const u64 stw_file0 = (file0_); \
        const u64 stw_file1 = (file1_); \
        const u64 stw_sources = (sources_); \
        const u64 stw_sources0 = (sources0_); \
        const u64 stw_sources1 = (sources1_); \
        const u64 stw_sources2 = (sources2_); \
        const u32 streaming_group = (group_); \
        const u32 stw_tid = (tid_); \
        const u32 stw_threads = (threads_); \
        const u64 stw_q = streaming_step(stw_step, stw_step0); \
        const u64 stw_slot = STREAMING_AT(stw_file, streaming_modulo(stw_q, u64(SEISMIC_DIM_FLIGHT)) * stw_file0); \
        streaming_barrier(); \
        if (stw_tid == 0u) { \
            if (streaming_load_u64_acquire(STREAMING_AT(stw_slot, SEISMIC_CONST_SLOT_REQUEST * stw_file1)) != stw_q) { \
                streaming_store(STREAMING_AT(stw_slot, SEISMIC_CONST_SLOT_VIOLATED * stw_file1), \
                    int(u32(stw_q) | u32(SEISMIC_CONST_VIOLATED_STAMP))); \
                streaming_system_fence(); \
                STREAMING_GROUP(0) = -1; \
            } else { \
                STREAMING_GROUP(0) = streaming_await_slot(stw_slot, stw_file1, stw_q) ? 1 : 0; \
            } \
        } \
        streaming_barrier(); \
        const int stw_wait_state = STREAMING_GROUP(0); \
        if (stw_wait_state >= 0) { \
            const bool stw_answered = stw_wait_state != 0; \
            if (stw_answered) \
                streaming_acquire_fence(); \
            const u32 stw_k = u32(SEISMIC_DIM_K); \
            const u32 stw_count = u32(streaming_load(STREAMING_AT(stw_slot, SEISMIC_CONST_FILE_COUNT * stw_file1))); \
            for (u32 stw_choice = stw_tid; stw_choice < stw_count; stw_choice += stw_threads) { \
                const u64 stw_entry = SEISMIC_CONST_FILE_ENTRY(u64(stw_choice)); \
                const int stw_expert = streaming_load(STREAMING_AT(stw_slot, (stw_entry + SEISMIC_CONST_FILE_CHOICE) * stw_file1)); \
                if (stw_expert < 0) \
                    continue; \
                const u64 stw_at = u64(stw_choice / stw_k) * stw_sources1 + u64(stw_choice % stw_k) * stw_sources2; \
                const u64 stw_record = STREAMING_AT(stw_sources, SEISMIC_CONST_SOURCE_RECORD * stw_sources0 + stw_at); \
                const u64 stw_site = STREAMING_AT(stw_sources, SEISMIC_CONST_SOURCE_SITE * stw_sources0 + stw_at); \
                const int stw_source = \
                    stw_answered ? streaming_load(STREAMING_AT(stw_slot, (stw_entry + SEISMIC_CONST_FILE_RECORD) * stw_file1)) : -1; \
                if (stw_source == -1) { \
                    streaming_device_store(stw_record, -1); \
                    streaming_device_store(stw_site, -1); \
                } else if (stw_source >= 0) \
                    streaming_device_store(stw_record, stw_source); \
                else if (streaming_device_load(stw_site) == -2) \
                    streaming_device_store(stw_site, -2 - stw_source); \
                else \
                    streaming_device_store(stw_record, stw_source); \
            } \
        } \
    } while (false)
#endif
