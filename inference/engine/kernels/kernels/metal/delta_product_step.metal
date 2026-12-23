// Row-sequential Gated DeltaProduct step (`delta_product_step`; contract in
// recurrent.seismic). A threadgroup of four simdgroups owns (value head, block
// of ROWS state rows, slot); each simdgroup keeps ROWS / 4 rectangular state
// rows in registers, DK / 32 contiguous key columns per lane. Per token, the
// state decays once and then applies P sequential Householder delta-rule
// updates before forming o = S * q. The last of a head's threadgroups to
// arrive (`arrivals[head]`) applies GateBeforeNorm per-head output gating into
// the result.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/recurrent/delta_product_convolution.h"

constant constexpr uint DPS_LANE_ROWS = uint(SEISMIC_TUNE_ROWS) / 4u;
constant constexpr uint DPS_ROW_FLOATS = (1u + uint(DP_P)) * uint(DP_DK) + uint(DP_P) * uint(SEISMIC_TUNE_ROWS)
    + uint(DP_P) + 1u;
constant constexpr uint DPS_SPAN_RAW = 4096u / DPS_ROW_FLOATS;
constant constexpr uint DPS_SPAN = DPS_SPAN_RAW < 1u ? 1u : (DPS_SPAN_RAW > 8u ? 8u : DPS_SPAN_RAW);

kernel void delta_product_step(
    device const delta_product::Storage *projection [[buffer(SEISMIC_BUFFER_PROJECTION)]],
    device const float *convolution [[buffer(SEISMIC_BUFFER_CONVOLUTION)]],
    device const float *rate [[buffer(SEISMIC_BUFFER_RATE)]],
    device const float *time_bias [[buffer(SEISMIC_BUFFER_TIME_BIAS)]],
    device const uchar *recurrent_norm [[buffer(SEISMIC_BUFFER_RECURRENT_NORM)]],
    device const int *segments [[buffer(SEISMIC_BUFFER_SEGMENTS)]],
    device const int *stop [[buffer(SEISMIC_BUFFER_STOP)]],
    device const int *previous_bank [[buffer(SEISMIC_BUFFER_PREVIOUS_BANK)]],
    device const int *previous_tape [[buffer(SEISMIC_BUFFER_PREVIOUS_TAPE)]],
    device const int *following_bank [[buffer(SEISMIC_BUFFER_FOLLOWING_BANK)]],
    SEISMIC_OUT_WINDOW_PARAM(window),
    SEISMIC_OUT_DELTA_PARAM(delta),
    SEISMIC_OUT_TAPE_PARAM(tape),
    SEISMIC_RESULT_0_PARAM(gated),
    arrive::coherent_device<delta_product::Storage> mixed [[buffer(SEISMIC_BUFFER_SCRATCH_MIXED)]],
    arrive::coherent_device<atomic_uint> arrivals [[buffer(SEISMIC_BUFFER_SCRATCH_ARRIVALS)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint3 threadgroup_shape [[threads_per_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float query_block[DPS_SPAN * DP_DK];
    threadgroup float key_block[DPS_SPAN * DP_P * DP_DK];
    threadgroup float value_block[DPS_SPAN * DP_P * SEISMIC_TUNE_ROWS];
    threadgroup float beta_block[DPS_SPAN * DP_P];
    threadgroup float decay_block[DPS_SPAN];
    threadgroup uint last;

    const delta_product::Slot slot = versions::slot_of(
        {segments, stop, previous_bank, previous_tape, following_bank}, group.z, seismic_words);
    const ulong head = group.x;
    const ulong block_row0 = ulong(group.y) * SEISMIC_TUNE_ROWS;
    const ulong row0 = block_row0 + ulong(simdgroup) * DPS_LANE_ROWS;

    if (group.y == 0 && slot.lo < slot.hi) {
        delta_product::publish_window(projection, window, slot, head, thread_index, threadgroup_shape.x,
            seismic_words);
    }
    if (slot.lo < slot.hi) {
        delta_product::advance_rows<DPS_LANE_ROWS, SEISMIC_TUNE_ROWS, DPS_SPAN>(
            delta_product::Convolving{projection, window, convolution, slot},
            projection, rate, time_bias, delta, tape, mixed, slot, slot.lo, head,
            block_row0, row0, query_block, key_block, value_block, beta_block, decay_block,
            thread_index, threadgroup_shape.x, simdgroup, lane, seismic_words);
    }

    const uint expected = uint((DP_DV / SEISMIC_TUNE_ROWS) * SEISMIC_DIM_B);
    if (!arrive::last(arrivals + head, expected, &last, thread_index)) {
        return;
    }
    delta_product::gate_head(mixed, versions::covered_end(segments, seismic_words), projection,
        recurrent_norm, element::Out<activation::Act>(gated), head, thread_index, threadgroup_shape.x,
        seismic_words);
}
