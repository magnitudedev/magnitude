// vision_frame: four contiguous F32 columns per thread on a 2-D (column, row)
// grid, copying the projected cell row or learned framing row selected by
// layout[row] (or zero for padding rows).
#include <seismic/element.h>

kernel void vision_frame(device const float *cells [[buffer(SEISMIC_BUFFER_CELLS)]],
    device const float *start [[buffer(SEISMIC_BUFFER_START)]],
    device const float *row_end [[buffer(SEISMIC_BUFFER_ROW_END)]],
    device const float *end [[buffer(SEISMIC_BUFFER_END)]],
    device const int *layout [[buffer(SEISMIC_BUFFER_LAYOUT)]],
    SEISMIC_RESULT_0_PARAM(result),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint2 position [[thread_position_in_grid]]) {
    const ulong columns = SEISMIC_DIM_H;
    const ulong col = ulong(position.x) * 4ul;
    const ulong row = ulong(position.y);
    if (col >= columns || row >= SEISMIC_DIM_O)
        return;
    const int code = layout[row * SEISMIC_LAYOUT_STRIDE_0];
    device const float *src = nullptr;
    ulong src_stride = 1ul;
    if (code >= 0) {
        src = cells + ulong(code) * SEISMIC_CELLS_STRIDE_0;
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
    const ulong out_row = row * SEISMIC_RESULT_0_STRIDE_0;
    const element::Out<element::F32> out(result);
    if (col + 4ul <= columns && src_stride == 1ul && SEISMIC_RESULT_0_STRIDE_1 == 1ul) {
        const float4 val = src != nullptr
            ? float4(*reinterpret_cast<device const packed_float4 *>(src + col))
            : float4(0.0f);
        out.put4(out_row + col, val);
    } else {
        const ulong limit = metal::min(col + 4ul, columns);
        for (ulong c = col; c < limit; ++c) {
            const float val = src != nullptr ? src[c * src_stride] : 0.0f;
            out.put(out_row + c * SEISMIC_RESULT_0_STRIDE_1, val);
        }
    }
}
