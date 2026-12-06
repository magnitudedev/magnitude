kernel void routed_own_routes(
    device const int *routes [[buffer(SEISMIC_BUFFER_ROUTES)]],
    device int *owned [[buffer(SEISMIC_RESULT_0_BUFFER)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint2 position [[thread_position_in_grid]]) {
    const ulong choice = ulong(position.x);
    const ulong row = ulong(position.y);
    if (choice >= SEISMIC_DIM_K || row >= SEISMIC_DIM_M)
        return;
    const int e_start = int(SEISMIC_PARAM_E_START);
    const int e_end = int(SEISMIC_PARAM_E_END);
    const int rebase = int(SEISMIC_PARAM_REBASE);
    const int e = routes[row * SEISMIC_ROUTES_STRIDE_0 + choice * SEISMIC_ROUTES_STRIDE_1];
    owned[row * SEISMIC_RESULT_0_STRIDE_0 + choice * SEISMIC_RESULT_0_STRIDE_1] =
        (e >= e_start && e < e_end) ? (rebase != 0 ? (e - e_start) : e) : -1;
}
