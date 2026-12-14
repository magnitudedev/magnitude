// block_fwht_256: exact 256-lane block-diagonal randomized Walsh-Hadamard transform.
// One 32-lane simdgroup per (block, row) transforms 256 elements in registers (8 floats/lane,
// 0 shared memory): widen to FP32 -> multiply by SplitMix64 D -> 8-stage Sylvester butterfly
// -> multiply by 1/16 -> narrow to target activation dtype A.
#include "lib/core/activation.h"
#include "lib/core/rht.h"

typedef ELEMENT_OF(SEISMIC_INPUT) InputElem;
typedef ELEMENT_OF(SEISMIC_RESULT) ResultElem;

kernel void block_fwht_256(
    device const uchar *input [[buffer(SEISMIC_BUFFER_INPUT)]],
    SEISMIC_OUT_RESULT_PARAM(result_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const ulong block = ulong(group.x);
    const ulong row = ulong(group.y);
    const ulong col = block * 256ul + ulong(lane) * 8ul;
    const ulong in_row = row * SEISMIC_INPUT_STRIDE_0;
    const ulong out_row = row * SEISMIC_RESULT_STRIDE_0;

    float v[8];
    if (SEISMIC_INPUT_STRIDE_1 == 1ul) {
        device const InputElem::storage *base =
            reinterpret_cast<device const InputElem::storage *>(input) + in_row + col;
        const float4 lo = InputElem::load4(base);
        const float4 hi = InputElem::load4(base + 4ul);
        v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
        v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    } else {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            v[j] = element::at<InputElem>(input, in_row + (col + ulong(j)) * SEISMIC_INPUT_STRIDE_1);
        }
    }

    const ulong seed = SEISMIC_PARAM_SEED;
    const uint layer = uint(SEISMIC_PARAM_LAYER);
    const uint role = uint(SEISMIC_PARAM_ROLE);
    const uint block_idx = uint(SEISMIC_PARAM_BLOCK_OFFSET) + uint(block);
    rht::fwht_256_simdgroup(v, seed, layer, role, block_idx, lane);

    const element::Out<ResultElem> result(result_cells);
    if (SEISMIC_RESULT_STRIDE_1 == 1ul) {
        result.put4(out_row + col, float4(v[0], v[1], v[2], v[3]));
        result.put4(out_row + col + 4ul, float4(v[4], v[5], v[6], v[7]));
    } else {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            result.put(out_row + (col + ulong(j)) * SEISMIC_RESULT_STRIDE_1, v[j]);
        }
    }
}
