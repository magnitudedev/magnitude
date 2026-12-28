// stream_read_static (contract and portable body in streams.seismic): one
// threadgroup per row, each thread summing its columns' streams in stream
// order by the static `read` weights (and optional `read2` when D == 1 in one
// pass over `hidden`), and when W == 1 broadcasting the static `write` and
// `mix` weights into the row's join row.
#include "lib/core/streams.h"

constant constexpr uint STREAMS = uint(SEISMIC_DIM_S);

kernel void stream_read_static(device const float *hidden [[buffer(SEISMIC_BUFFER_HIDDEN)]],
    device const float *read [[buffer(SEISMIC_BUFFER_READ)]],
    device const float *read2 [[buffer(SEISMIC_BUFFER_READ2)]],
    device const float *write [[buffer(SEISMIC_BUFFER_WRITE)]],
    device const float *mix [[buffer(SEISMIC_BUFFER_MIX)]],
    SEISMIC_RESULT_0_PARAM(input),
    SEISMIC_RESULT_1_PARAM(join),
    SEISMIC_RESULT_2_PARAM(input2),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint row [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    device const float *streams = hidden + ulong(row) * SEISMIC_HIDDEN_STRIDE_0;
    const element::Out<element::F32> out
        = element::Out<element::F32>(input).offset(ulong(row) * SEISMIC_RESULT_0_STRIDE_0);
    if constexpr (SEISMIC_DIM_D == 1) {
        const element::Out<element::F32> out2
            = element::Out<element::F32>(input2).offset(ulong(row) * SEISMIC_RESULT_2_STRIDE_0);
        streams::collapse_dual<STREAMS>(streams, SEISMIC_HIDDEN_STRIDE_1, SEISMIC_HIDDEN_STRIDE_2,
            read, SEISMIC_READ_STRIDE_0, read2, SEISMIC_READ2_STRIDE_0, out, SEISMIC_RESULT_0_STRIDE_1,
            out2, SEISMIC_RESULT_2_STRIDE_1, uint(SEISMIC_DIM_H), thread_index, threads);
    } else {
        streams::collapse<STREAMS>(streams, SEISMIC_HIDDEN_STRIDE_1, SEISMIC_HIDDEN_STRIDE_2,
            read, SEISMIC_READ_STRIDE_0, out, SEISMIC_RESULT_0_STRIDE_1,
            uint(SEISMIC_DIM_H), thread_index, threads);
    }
    if constexpr (SEISMIC_DIM_W == 1) {
        const element::Out<element::F32> join_out
            = element::Out<element::F32>(join).offset(ulong(row) * SEISMIC_RESULT_1_STRIDE_0);
        for (uint s = thread_index; s < STREAMS; s += threads) {
            join_out.put(ulong(s) * SEISMIC_RESULT_1_STRIDE_1, write[ulong(s) * SEISMIC_WRITE_STRIDE_0]);
        }
        for (uint idx = thread_index; idx < STREAMS * STREAMS; idx += threads) {
            const uint source = idx / STREAMS;
            const uint target = idx % STREAMS;
            join_out.put(ulong(STREAMS + idx) * SEISMIC_RESULT_1_STRIDE_1,
                mix[ulong(source) * SEISMIC_MIX_STRIDE_0 + ulong(target) * SEISMIC_MIX_STRIDE_1]);
        }
    }
}
