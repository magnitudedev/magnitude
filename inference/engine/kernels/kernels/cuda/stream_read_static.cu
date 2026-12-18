// stream_read_static (contract and portable body in streams.seismic): one
// block per row, each thread summing its columns' streams in stream order
// (`streams::collapse`) by the static per-stream `read` weights, and when
// W == 1 broadcasting the static `write` and `mix` into the row's join output.
#include "lib/core/streams.cuh"

constexpr unsigned STREAMS = SEISMIC_DIM_S;

extern "C" __global__ void stream_read_static(SEISMIC_KERNEL_PARAMS) {
    typedef unsigned long long u64;
    const u64 row = blockIdx.x;
    const float *hidden =
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_HIDDEN)) + row * SEISMIC_HIDDEN_STRIDE_0;
    const float *read = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_READ));
    const element::Out<element::F32> input = SEISMIC_RESULT_0_OUT.offset(row * SEISMIC_RESULT_0_STRIDE_0);
    streams::collapse<STREAMS>(hidden, SEISMIC_HIDDEN_STRIDE_1, SEISMIC_HIDDEN_STRIDE_2, read, SEISMIC_READ_STRIDE_0,
                               input, SEISMIC_RESULT_0_STRIDE_1, SEISMIC_DIM_H, threadIdx.x, blockDim.x);
    if constexpr (SEISMIC_DIM_W == 1) {
        const float *write = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_WRITE));
        const float *mix = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MIX));
        const element::Out<element::F32> join = SEISMIC_RESULT_1_OUT.offset(row * SEISMIC_RESULT_1_STRIDE_0);
        constexpr unsigned JOIN_COLS = STREAMS + STREAMS * STREAMS;
        for (unsigned col = threadIdx.x; col < JOIN_COLS; col += blockDim.x) {
            float val;
            if (col < STREAMS) {
                val = write[static_cast<u64>(col) * SEISMIC_WRITE_STRIDE_0];
            } else {
                const unsigned idx = col - STREAMS;
                const unsigned source = idx / STREAMS;
                const unsigned target = idx % STREAMS;
                val = mix[static_cast<u64>(source) * SEISMIC_MIX_STRIDE_0 +
                          static_cast<u64>(target) * SEISMIC_MIX_STRIDE_1];
            }
            join.put(static_cast<u64>(col) * SEISMIC_RESULT_1_STRIDE_1, val);
        }
    }
}
