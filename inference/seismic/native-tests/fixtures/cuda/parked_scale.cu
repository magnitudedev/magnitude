// Publish arrival to the host. A finite polling budget prevents a missed
// answer from holding the device indefinitely.
extern "C" __global__ void parked_scale(SEISMIC_KERNEL_PARAMS) {
    auto answer = reinterpret_cast<const volatile int *>(SEISMIC_PTR(SEISMIC_BUFFER_ANSWER));
    auto arrival = reinterpret_cast<volatile int *>(SEISMIC_PTR(SEISMIC_BUFFER_ARRIVAL));
    auto x = reinterpret_cast<const volatile float *>(SEISMIC_PTR(SEISMIC_BUFFER_X));
    auto out = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_OUT));
    __threadfence_system();
    arrival[0] = 1;
    int seen = 0;
    for (unsigned spin = 0; spin < (1u << 24) && seen == 0; ++spin) {
        seen = answer[0];
        __threadfence_system();
    }
    for (unsigned long long i = 0; i < SEISMIC_DIM_N; ++i)
        out[i] = seen != 0 ? x[i] * float(seen) : 0.0f;
}
