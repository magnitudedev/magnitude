extern "C" __global__ void routed_own_routes(SEISMIC_KERNEL_PARAMS) {
    const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES));
    int *owned = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER));
    const int e_start = static_cast<int>(SEISMIC_PARAM_E_START);
    const int e_end = static_cast<int>(SEISMIC_PARAM_E_END);
    const int rebase = static_cast<int>(SEISMIC_PARAM_REBASE);
    const unsigned long long choice = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (choice >= SEISMIC_DIM_K)
        return;
    for (unsigned long long row = static_cast<unsigned long long>(blockIdx.y); row < SEISMIC_DIM_M;
         row += static_cast<unsigned long long>(gridDim.y)) {
        const int e = routes[row * SEISMIC_ROUTES_STRIDE_0 + choice * SEISMIC_ROUTES_STRIDE_1];
        owned[row * SEISMIC_RESULT_0_STRIDE_0 + choice * SEISMIC_RESULT_0_STRIDE_1] =
            (e >= e_start && e < e_end) ? (rebase != 0 ? (e - e_start) : e) : -1;
    }
}
