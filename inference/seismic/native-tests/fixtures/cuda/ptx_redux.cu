// One warp reduces each input row. Only lane zero publishes the three results.
template<class T>
__device__ void reduce_row(const T *x, T *out) {
    const T v = x[blockIdx.x * 32 + threadIdx.x];
    const T sum = __reduce_add_sync(0xffffffff, v);
    const T lo = __reduce_min_sync(0xffffffff, v);
    const T hi = __reduce_max_sync(0xffffffff, v);
    if (threadIdx.x == 0) {
        out[blockIdx.x * 3] = sum;
        out[blockIdx.x * 3 + 1] = lo;
        out[blockIdx.x * 3 + 2] = hi;
    }
}

extern "C" __global__ void ptx_redux_s32(SEISMIC_KERNEL_PARAMS) {
    reduce_row(reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_X)),
               reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER)));
}

extern "C" __global__ void ptx_redux_u32(SEISMIC_KERNEL_PARAMS) {
    reduce_row(reinterpret_cast<const unsigned *>(SEISMIC_PTR(SEISMIC_BUFFER_X)),
               reinterpret_cast<unsigned *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER)));
}
