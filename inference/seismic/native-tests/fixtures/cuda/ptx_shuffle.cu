extern "C" __global__ void ptx_shuffle(SEISMIC_KERNEL_PARAMS) {
    constexpr unsigned mask = 0xffffffff;
    const float *x = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_X));
    const unsigned lane = threadIdx.x;
    const auto index = (unsigned long long)blockIdx.x * 32 + lane;
    const float v = x[index];
    float *out = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER)) + index;
    const auto plane = 32 * SEISMIC_DIM_W;
    out[0] = __shfl_sync(mask, v, 31 - lane);
    out[plane] = __shfl_down_sync(mask, v, 3);
    out[2 * plane] = __shfl_up_sync(mask, v, 3);
    float total = v, largest = v;
    for (unsigned delta = 16; delta > 0; delta >>= 1) {
        total += __shfl_xor_sync(mask, total, delta);
        largest = fmaxf(largest, __shfl_xor_sync(mask, largest, delta));
    }
    out[3 * plane] = total;
    out[4 * plane] = largest;
}
