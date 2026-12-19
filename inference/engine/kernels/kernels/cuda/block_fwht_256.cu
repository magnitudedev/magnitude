// block_fwht_256: exact 256-lane block-diagonal randomized Walsh-Hadamard transform.
// One 32-lane warp per (block, row) transforms 256 elements in registers (8 floats/lane,
// 0 shared memory): widen to FP32 -> multiply by SplitMix64 D -> 8-stage Sylvester butterfly
// -> multiply by 1/16 -> narrow to target activation dtype A.
#include "lib/core/activation.cuh"
#include "lib/core/rht.cuh"

using element::u64;
using element::u8;

extern "C" __global__ void block_fwht_256(SEISMIC_KERNEL_PARAMS) {
    using InputElem = ELEMENT_OF(SEISMIC_INPUT);
    using ResultElem = ELEMENT_OF(SEISMIC_RESULT);
    const u64 block = blockIdx.x;
    const u64 row = blockIdx.y;
    const unsigned int lane = threadIdx.x;
    const u64 col = block * 256ull + static_cast<u64>(lane) * 8ull;
    const u8 *input = SEISMIC_PTR(SEISMIC_BUFFER_INPUT);
    const u64 in_row = row * SEISMIC_INPUT_STRIDE_0;
    const u8 *in_ptr = input + in_row * InputElem::bytes;

    float v[8];
    const bool in_vec = SEISMIC_INPUT_STRIDE_1 == 1ull &&
                        (reinterpret_cast<u64>(in_ptr) & (4ull * InputElem::bytes - 1ull)) == 0ull;
    if (in_vec) {
        float lo[4], hi[4];
        element::span<InputElem, 4, false>(in_ptr, col, lo);
        element::span<InputElem, 4, false>(in_ptr, col + 4ull, hi);
        #pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
            v[j] = lo[j];
            v[j + 4u] = hi[j];
        }
    } else {
        #pragma unroll
        for (unsigned int j = 0u; j < 8u; ++j) {
            v[j] = element::at<InputElem>(input, in_row + (col + static_cast<u64>(j)) * SEISMIC_INPUT_STRIDE_1);
        }
    }

    const unsigned long long seed = static_cast<unsigned long long>(SEISMIC_PARAM_SEED);
    const unsigned int layer = static_cast<unsigned int>(SEISMIC_PARAM_LAYER);
    const unsigned int role = static_cast<unsigned int>(SEISMIC_PARAM_ROLE);
    const unsigned int block_idx = static_cast<unsigned int>(SEISMIC_PARAM_BLOCK_OFFSET) + static_cast<unsigned int>(block);
    rht::fwht_256_warp(v, seed, layer, role, block_idx, lane);

    const auto result = SEISMIC_OUT_RESULT.offset(row * SEISMIC_RESULT_STRIDE_0);
    const bool out_vec = SEISMIC_RESULT_STRIDE_1 == 1ull &&
                         (reinterpret_cast<u64>(result.stored(0)) & (4ull * ResultElem::bytes - 1ull)) == 0ull;
    if (out_vec) {
        float lo[4], hi[4];
        #pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
            lo[j] = v[j];
            hi[j] = v[j + 4u];
        }
        result.template put_span<4>(col, lo);
        result.template put_span<4>(col + 4ull, hi);
    } else {
        #pragma unroll
        for (unsigned int j = 0u; j < 8u; ++j) {
            result.put((col + static_cast<u64>(j)) * SEISMIC_RESULT_STRIDE_1, v[j]);
        }
    }
}
