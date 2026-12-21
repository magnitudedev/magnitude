// `delta_product_step` over the convolved channels published by
// `delta_product_project_convolved`: the same threadgroups (value head, block
// of ROWS state rows, slot), rectangular [NV, DV, DK] state, P Householder
// steps, decay_min, speculative tape replay/record, and GateBeforeNorm gating
// (`delta_product::gate_head`), with no window binding.
//
// For M < 3, `delta_product_step_convolved` stages each span's q/k/v/gates in
// threadgroup memory; for M >= 3, `delta_product_step_convolved_prepare`
// normalizes q/k and computes (decay, beta[0..P-1]) once per row into
// L2-resident scratch, and `delta_product_step_convolved_prepared` consumes
// them directly with zero staging memory and bit-identical arithmetic.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/recurrent/delta_product.h"

constant constexpr uint DPSC_LANE_ROWS = uint(SEISMIC_TUNE_ROWS) / 4u;
constant constexpr uint DPSC_ROW_FLOATS = (1u + uint(DP_P)) * uint(DP_DK) + uint(DP_P) * uint(SEISMIC_TUNE_ROWS)
    + uint(DP_P) + 1u;
constant constexpr uint DPSC_SPAN_RAW = 4096u / DPSC_ROW_FLOATS;
constant constexpr uint DPSC_SPAN = DPSC_SPAN_RAW < 1u ? 1u : (DPSC_SPAN_RAW > 8u ? 8u : DPSC_SPAN_RAW);

kernel void delta_product_step_convolved(
    device const delta_product::Storage *projection [[buffer(SEISMIC_BUFFER_PROJECTION)]],
    device const float *convolved [[buffer(SEISMIC_BUFFER_CONVOLVED)]],
    device const float *rate [[buffer(SEISMIC_BUFFER_RATE)]],
    device const float *time_bias [[buffer(SEISMIC_BUFFER_TIME_BIAS)]],
    device const uchar *recurrent_norm [[buffer(SEISMIC_BUFFER_RECURRENT_NORM)]],
    device const int *segments [[buffer(SEISMIC_BUFFER_SEGMENTS)]],
    device const int *stop [[buffer(SEISMIC_BUFFER_STOP)]],
    device const int *previous_bank [[buffer(SEISMIC_BUFFER_PREVIOUS_BANK)]],
    device const int *previous_tape [[buffer(SEISMIC_BUFFER_PREVIOUS_TAPE)]],
    device const int *following_bank [[buffer(SEISMIC_BUFFER_FOLLOWING_BANK)]],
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
    threadgroup float query_block[DPSC_SPAN * DP_DK];
    threadgroup float key_block[DPSC_SPAN * DP_P * DP_DK];
    threadgroup float value_block[DPSC_SPAN * DP_P * SEISMIC_TUNE_ROWS];
    threadgroup float beta_block[DPSC_SPAN * DP_P];
    threadgroup float decay_block[DPSC_SPAN];
    threadgroup uint last;

    const delta_product::Slot slot = versions::slot_of(
        {segments, stop, previous_bank, previous_tape, following_bank}, group.z, seismic_words);
    const ulong head = group.x;
    const ulong block_row0 = ulong(group.y) * SEISMIC_TUNE_ROWS;
    const ulong row0 = block_row0 + ulong(simdgroup) * DPSC_LANE_ROWS;

    if (slot.lo < slot.hi) {
        delta_product::advance_rows<DPSC_LANE_ROWS, SEISMIC_TUNE_ROWS, DPSC_SPAN>(
            delta_product::Convolved{convolved, SEISMIC_CONVOLVED_STRIDE_0},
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

// M >= 3 staging pass: L2-normalizes q and k[0..P-1] once per (row, key_head)
// into `qk_norm` and computes (decay, beta[0..P-1]) once per (row, value_head)
// into `gates`.
kernel void delta_product_step_convolved_prepare(
    device const delta_product::Storage *projection [[buffer(SEISMIC_BUFFER_PROJECTION)]],
    device const float *convolved [[buffer(SEISMIC_BUFFER_CONVOLVED)]],
    device const float *rate [[buffer(SEISMIC_BUFFER_RATE)]],
    device const float *time_bias [[buffer(SEISMIC_BUFFER_TIME_BIAS)]],
    device float *qk_norm [[buffer(SEISMIC_BUFFER_SCRATCH_QK_NORM)]],
    device float *gates [[buffer(SEISMIC_BUFFER_SCRATCH_GATES)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    delta_product::prepare_convolved(delta_product::Convolved{convolved, SEISMIC_CONVOLVED_STRIDE_0},
        projection, rate, time_bias, qk_norm, gates, group, thread_index, simdgroup, lane, seismic_words);
}

// M >= 3 step pass: consumes `qk_norm` and `gates` directly from L2-resident
// scratch with no q/k/v/gate threadgroup staging (4 bytes TG memory total).
kernel void delta_product_step_convolved_prepared(
    device const delta_product::Storage *projection [[buffer(SEISMIC_BUFFER_PROJECTION)]],
    device const float *convolved [[buffer(SEISMIC_BUFFER_CONVOLVED)]],
    device const uchar *recurrent_norm [[buffer(SEISMIC_BUFFER_RECURRENT_NORM)]],
    device const int *segments [[buffer(SEISMIC_BUFFER_SEGMENTS)]],
    device const int *stop [[buffer(SEISMIC_BUFFER_STOP)]],
    device const int *previous_bank [[buffer(SEISMIC_BUFFER_PREVIOUS_BANK)]],
    device const int *previous_tape [[buffer(SEISMIC_BUFFER_PREVIOUS_TAPE)]],
    device const int *following_bank [[buffer(SEISMIC_BUFFER_FOLLOWING_BANK)]],
    SEISMIC_OUT_DELTA_PARAM(delta),
    SEISMIC_OUT_TAPE_PARAM(tape),
    SEISMIC_RESULT_0_PARAM(gated),
    arrive::coherent_device<delta_product::Storage> mixed [[buffer(SEISMIC_BUFFER_SCRATCH_MIXED)]],
    arrive::coherent_device<atomic_uint> arrivals [[buffer(SEISMIC_BUFFER_SCRATCH_ARRIVALS)]],
    device const float *qk_norm [[buffer(SEISMIC_BUFFER_SCRATCH_QK_NORM)]],
    device const float *gates [[buffer(SEISMIC_BUFFER_SCRATCH_GATES)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint3 threadgroup_shape [[threads_per_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint last;

    const delta_product::Slot slot = versions::slot_of(
        {segments, stop, previous_bank, previous_tape, following_bank}, group.z, seismic_words);
    const ulong head = group.x;
    const ulong row0 = ulong(group.y) * SEISMIC_TUNE_ROWS + ulong(simdgroup) * DPSC_LANE_ROWS;

    if (slot.lo < slot.hi) {
        delta_product::advance_rows_prepared<DPSC_LANE_ROWS>(
            delta_product::PreparedConvolved{qk_norm, gates, convolved, SEISMIC_CONVOLVED_STRIDE_0},
            delta, tape, mixed, slot, slot.lo, head, row0, lane, seismic_words);
    }

    const uint expected = uint((DP_DV / SEISMIC_TUNE_ROWS) * SEISMIC_DIM_B);
    if (!arrive::last(arrivals + head, expected, &last, thread_index)) {
        return;
    }
    delta_product::gate_head(mixed, versions::covered_end(segments, seismic_words), projection,
        recurrent_norm, element::Out<activation::Act>(gated), head, thread_index, threadgroup_shape.x,
        seismic_words);
}
