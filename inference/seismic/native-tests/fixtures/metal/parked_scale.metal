#pragma METAL internals : enable

constant metal::thread_scope system_scope = static_cast<metal::thread_scope>(3);

inline void system_fence() {
    metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, system_scope);
}

kernel void parked_scale(
    volatile coherent(system) device const int *answer [[buffer(SEISMIC_BUFFER_ANSWER)]],
    volatile coherent(system) device int *arrival [[buffer(SEISMIC_BUFFER_ARRIVAL)]],
    volatile coherent(system) device const float *x [[buffer(SEISMIC_BUFFER_X)]],
    device float *out [[buffer(SEISMIC_BUFFER_OUT)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]]) {
    system_fence();
    arrival[0] = 1;
    int seen = 0;
    for (uint spin = 0; spin < (1u << 24) && seen == 0; ++spin) {
        seen = answer[0];
        system_fence();
    }
    for (ulong i = 0; i < SEISMIC_DIM_N; ++i)
        out[i] = seen != 0 ? x[i] * float(seen) : 0.0f;
}
