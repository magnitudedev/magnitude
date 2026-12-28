// vision_frame: four contiguous F32 columns per thread on a 2-D (column, row)
// grid, copying the projected cell row or learned framing row selected by
// layout[row] (or zero for padding rows).
#include <seismic/element.cuh>

using element::u64;

extern "C" __global__ void vision_frame(SEISMIC_KERNEL_PARAMS) {
    const u64 columns = SEISMIC_DIM_H;
    const u64 col = ((u64)blockIdx.x * blockDim.x + threadIdx.x) * 4ull;
    if (col >= columns)
        return;
    const float *cells = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_CELLS));
    const float *start = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_START));
    const float *row_end = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_ROW_END));
    const float *end = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_END));
    const int *layout = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_LAYOUT));
    const auto result = SEISMIC_RESULT_0_OUT;
    const u64 limit = col + 4ull < columns ? col + 4ull : columns;
    for (u64 row = blockIdx.y; row < SEISMIC_DIM_O; row += gridDim.y) {
        const int code = layout[row * SEISMIC_LAYOUT_STRIDE_0];
        const float *src = nullptr;
        u64 src_stride = 1ull;
        if (code >= 0) {
            src = cells + (u64)code * SEISMIC_CELLS_STRIDE_0;
            src_stride = SEISMIC_CELLS_STRIDE_1;
        } else if (code == -1 && SEISMIC_DIM_NS == 1) {
            src = start;
            src_stride = SEISMIC_START_STRIDE_1;
        } else if (code == -2 && SEISMIC_DIM_NR == 1) {
            src = row_end;
            src_stride = SEISMIC_ROW_END_STRIDE_1;
        } else if (code == -3 && SEISMIC_DIM_NE == 1) {
            src = end;
            src_stride = SEISMIC_END_STRIDE_1;
        }
        const u64 out_row = row * SEISMIC_RESULT_0_STRIDE_0;
        const bool full_vec = col + 4ull <= columns
            && src_stride == 1ull
            && SEISMIC_RESULT_0_STRIDE_1 == 1ull
            && ((reinterpret_cast<u64>(result.stored(out_row)) & 15ull) == 0ull)
            && (src == nullptr || (reinterpret_cast<u64>(src) & 15ull) == 0ull);
        if (full_vec) {
            float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (src != nullptr) {
                const float4 v = *reinterpret_cast<const float4 *>(src + col);
                out[0] = v.x;
                out[1] = v.y;
                out[2] = v.z;
                out[3] = v.w;
            }
            result.put_span<4>(out_row + col, out);
        } else {
            for (u64 c = col; c < limit; ++c) {
                const float v = src != nullptr ? src[c * src_stride] : 0.0f;
                result.put(out_row + c * SEISMIC_RESULT_0_STRIDE_1, v);
            }
        }
    }
}
