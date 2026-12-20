// The CPU's answer to a streamed decode combine (`routed_down_sited`,
// `routed_output_sited` in routed.seismic): the counterpart of
// `metal/lib/routed/sited.h`. The includer includes the protocol's
// `streaming/site.hpp` first, and binds the entry's step, sources, site
// and site_output ports.
#define ROUTED_SITED

// Whether the CPU answered the step's request (its slot `slot`, `q` the
// step): a choice of the step is the CPU's, and invocation 0 reads the
// slot of the layer's site table (`streaming_await_slot`; the park before
// the call opened once the slot was answered); the outcome reaches the
// workgroup through its group memory. A step with no CPU choice reads
// neither table. Every invocation calls it.
#ifndef ROUTED_SOURCE_ROWS
#define ROUTED_SOURCE_ROWS SEISMIC_CONST_SOURCE_ROWS
#endif

// Inlined via macro so `barrier()` and `seismic_shared_i32[0]` stay directly
// inside the entry function body on drivers with `inline_calls = false`
// (`AMD_PROPRIETARY` LLPC, Issues #500, #716).
#define ROUTED_SITE_ANSWERED(q_expr, slot_expr, out_answered)                                                          \
    bool out_answered = false;                                                                                         \
    do {                                                                                                               \
        const uint64_t _rsa_q = (q_expr);                                                                              \
        const uint64_t _rsa_slot = (slot_expr);                                                                        \
        if (SEISMIC_DIM_FLIGHT == 0ul || ROUTED_SOURCE_ROWS <= SEISMIC_CONST_SOURCE_SITE                               \
            || !streaming_site_any(SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), SEISMIC_SOURCES_STRIDE_0,                      \
                SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, uint(SEISMIC_DIM_M) * uint(SEISMIC_DIM_K)))        \
            break;                                                                                                     \
        if (gl_LocalInvocationIndex == 0u)                                                                             \
            seismic_shared_i32[0] = streaming_await_slot(                                                              \
                SEISMIC_PTR(SEISMIC_BUFFER_SITE) + _rsa_slot * SEISMIC_SITE_STRIDE_0 * 4ul, SEISMIC_SITE_STRIDE_1,     \
                _rsa_q) ? 1 : 0;                                                                                       \
        barrier();                                                                                                     \
        out_answered = seismic_shared_i32[0] != 0;                                                                     \
        if (out_answered)                                                                                              \
            streaming_acquire_fence();                                                                                 \
    } while (false)

// The CPU's weighted sum of row m at channel n (`site_output[slot, m, n]`)
// added to `selected` where the CPU answered the step (`decode_selected`),
// else `selected` as it is. `site_output` lives in recycled host-shared memory
// (`Contract::Shared`), so reads go through `devicecoherent` references
// (`MakePointerVisible | NonPrivatePointer` at Device scope) to bypass stale
// per-CU/L2 cache lines.
float routed_sited(const float selected, const bool answered, const uint64_t slot, const uint64_t m,
    const uint64_t n) {
    if (!answered)
        return selected;
    return selected + uintBitsToFloat(streaming_coherent_u32_t(SEISMIC_PTR(SEISMIC_BUFFER_SITE_OUTPUT)
        + (slot * SEISMIC_SITE_OUTPUT_STRIDE_0 + m * SEISMIC_SITE_OUTPUT_STRIDE_1
            + n * SEISMIC_SITE_OUTPUT_STRIDE_2) * 4ul).v);
}

// Four contiguous channels of `routed_sited`, reading `site_output` as one
// 16-byte `devicecoherent` vector load when unit-strided and 16-byte aligned.
vec4 routed_sited4(const vec4 selected, const bool answered, const uint64_t slot, const uint64_t m,
    const uint64_t n) {
    if (!answered)
        return selected;
    const uint64_t base = SEISMIC_PTR(SEISMIC_BUFFER_SITE_OUTPUT)
        + (slot * SEISMIC_SITE_OUTPUT_STRIDE_0 + m * SEISMIC_SITE_OUTPUT_STRIDE_1) * 4ul;
    if (SEISMIC_SITE_OUTPUT_STRIDE_2 == 1ul) {
        const uint64_t addr = base + n * 4ul;
        if ((addr & 15ul) == 0ul)
            return selected + uintBitsToFloat(streaming_coherent_uvec4_t(addr).v);
    }
    return selected + vec4(
        uintBitsToFloat(streaming_coherent_u32_t(base + n * SEISMIC_SITE_OUTPUT_STRIDE_2 * 4ul).v),
        uintBitsToFloat(streaming_coherent_u32_t(base + (n + 1ul) * SEISMIC_SITE_OUTPUT_STRIDE_2 * 4ul).v),
        uintBitsToFloat(streaming_coherent_u32_t(base + (n + 2ul) * SEISMIC_SITE_OUTPUT_STRIDE_2 * 4ul).v),
        uintBitsToFloat(streaming_coherent_u32_t(base + (n + 3ul) * SEISMIC_SITE_OUTPUT_STRIDE_2 * 4ul).v));
}
