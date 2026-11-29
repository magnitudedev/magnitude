// causal_short_conv (contract and portable body in short_conv.seismic):
// generalized depthwise causal short convolution with residual add, optional
// per-head dynamic taps, and variance normalization:
//   y = residual_scale * (x + static_conv(x) + dyn_conv(x))

#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"
#include "lib/recurrent/versions.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

namespace causal_sconv {

typedef versions::u64 u64;
using element::u8;
using InElem = ELEMENT_OF(SEISMIC_INPUT);
using OutElem = ELEMENT_OF(SEISMIC_OUTPUT);

struct Operands {
    const u8 *input;
    const float *convolution;
    const float *dynamic_taps;
    element::SlabOut<element::F32> window;
    element::Out<OutElem> output;
    versions::Slots slots;
};

__device__ __forceinline__ void publish(const Operands &in, u64 index, u64 channel,
                                        const seismic_words_t &seismic_words_value) {
    const int taps = static_cast<int>(SEISMIC_DIM_C) - 1;
    const u64 bank_elements = SEISMIC_WINDOW_STRIDE_0;
    const versions::Slot slot = versions::slot_of(in.slots, index, seismic_words_value);
    if (slot.lo == slot.hi) return;
    const element::Stored<element::F32> source = versions::bank_view(in.window, slot.source, bank_elements, seismic_words_value);
    const element::Out<element::F32> target = versions::bank(in.window, slot.target, bank_elements, seismic_words_value);
    const int published = taps + versions::tape_rows(slot, static_cast<int>(SEISMIC_DIM_T));
    for (int tap = 0; tap < published; ++tap) {
        const int position = slot.stop + tap - taps;
        const u64 to = static_cast<u64>(tap) * SEISMIC_WINDOW_STRIDE_1 + channel * SEISMIC_WINDOW_STRIDE_2;
        if (position < 0)
            target.move_stored(to,
                               source.offset(static_cast<u64>(slot.taped + slot.stop + tap) * SEISMIC_WINDOW_STRIDE_1 +
                                             channel * SEISMIC_WINDOW_STRIDE_2));
        else
            target.put(to, element::at<InElem>(in.input,
                static_cast<u64>(slot.lo + position) * SEISMIC_INPUT_STRIDE_0 + channel * SEISMIC_INPUT_STRIDE_1));
    }
}

__device__ __forceinline__ void convolve(const Operands &in, int row, u64 channel, u64 head,
                                         bool has_c4, float c0, float c1, float c2, float c3,
                                         const seismic_words_t &seismic_words_value) {
    const int taps = static_cast<int>(SEISMIC_DIM_C) - 1;
    const u64 bank_elements = SEISMIC_WINDOW_STRIDE_0;
    const u64 slot_index = versions::slot_index_of_row(in.slots, row, seismic_words_value);
    const u64 out = static_cast<u64>(row) * SEISMIC_OUTPUT_STRIDE_0 + channel * SEISMIC_OUTPUT_STRIDE_1;
    const bool accumulate = SEISMIC_PARAM_ACCUMULATE != 0;
    if (slot_index == SEISMIC_DIM_B) {
        if (!accumulate)
            in.output.put(out, 0.0f);
        return;
    }
    const versions::Slot slot = versions::slot_of(in.slots, slot_index, seismic_words_value);
    const element::Stored<element::F32> source = versions::bank_view(in.window, slot.source, bank_elements, seismic_words_value);
    const int local = row - slot.lo;
    const u64 hd = SEISMIC_DIM_HD;
    const u64 conv_base = channel * SEISMIC_CONVOLUTION_STRIDE_0;
    const u64 dyn_base = static_cast<u64>(row) * SEISMIC_DYNAMIC_TAPS_STRIDE_0 + head * SEISMIC_DYNAMIC_TAPS_STRIDE_1;
    const u64 win_ch_off = channel * SEISMIC_WINDOW_STRIDE_2;
    const u64 in_ch_off = channel * SEISMIC_INPUT_STRIDE_1;
    float static_sum = 0.0f;
    float dyn_sum = 0.0f;
    if (has_c4) {
        const float c_past[3] = {c0, c1, c2};
#pragma unroll
        for (int tap = 0; tap < 3; ++tap) {
            const int position = local + tap - 3;
            const float value =
                position < 0 ? source.at(static_cast<u64>(slot.taped + 3 + position) * SEISMIC_WINDOW_STRIDE_1 + win_ch_off)
                             : element::at<InElem>(in.input, static_cast<u64>(slot.lo + position) * SEISMIC_INPUT_STRIDE_0 + in_ch_off);
            static_sum = __fmaf_rn(c_past[tap], value, static_sum);
            if (hd > 0) {
                dyn_sum = __fmaf_rn(
                    in.dynamic_taps[dyn_base + static_cast<u64>(3 - tap) * SEISMIC_DYNAMIC_TAPS_STRIDE_2],
                    value, dyn_sum);
            }
        }
        const float x = element::at<InElem>(in.input, static_cast<u64>(row) * SEISMIC_INPUT_STRIDE_0 + in_ch_off);
        static_sum = __fmaf_rn(c3, x, static_sum);
        if (hd > 0)
            dyn_sum = __fmaf_rn(in.dynamic_taps[dyn_base], x, dyn_sum);
        const float residual_scale = __uint_as_float((unsigned)SEISMIC_PARAM_RESIDUAL_SCALE);
        float y = __fmul_rn(x + static_sum + dyn_sum, residual_scale);
        if (accumulate)
            y = __fadd_rn(y, in.output.at(out));
        in.output.put(out, y);
        return;
    }
    for (int tap = 0; tap < taps; ++tap) {
        const int position = local + tap - taps;
        const float value =
            position < 0 ? source.at(static_cast<u64>(slot.taped + taps + position) * SEISMIC_WINDOW_STRIDE_1 + win_ch_off)
                         : element::at<InElem>(in.input, static_cast<u64>(slot.lo + position) * SEISMIC_INPUT_STRIDE_0 + in_ch_off);
        static_sum = __fmaf_rn(
            in.convolution[conv_base + static_cast<u64>(tap) * SEISMIC_CONVOLUTION_STRIDE_1],
            value, static_sum);
        if (hd > 0) {
            dyn_sum = __fmaf_rn(
                in.dynamic_taps[dyn_base + static_cast<u64>(taps - tap) * SEISMIC_DYNAMIC_TAPS_STRIDE_2],
                value, dyn_sum);
        }
    }
    // Final tap (tap == taps): position == local, so slot.lo + position == row.
    const float x = element::at<InElem>(in.input, static_cast<u64>(row) * SEISMIC_INPUT_STRIDE_0 + in_ch_off);
    static_sum = __fmaf_rn(
        in.convolution[conv_base + static_cast<u64>(taps) * SEISMIC_CONVOLUTION_STRIDE_1],
        x, static_sum);
    if (hd > 0)
        dyn_sum = __fmaf_rn(in.dynamic_taps[dyn_base], x, dyn_sum);
    const float residual_scale = __uint_as_float((unsigned)SEISMIC_PARAM_RESIDUAL_SCALE);
    float y = __fmul_rn(x + static_sum + dyn_sum, residual_scale);
    if (accumulate)
        y = __fadd_rn(y, in.output.at(out));
    in.output.put(out, y);
}

} // namespace causal_sconv

extern "C" __global__ void causal_short_conv(SEISMIC_KERNEL_PARAMS) {
    typedef versions::u64 u64;
    const causal_sconv::Operands in{
        SEISMIC_PTR(SEISMIC_BUFFER_INPUT),
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_CONVOLUTION)),
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_DYNAMIC_TAPS)),
        SEISMIC_OUT_WINDOW, SEISMIC_OUT_OUTPUT, VERSIONS_SLOTS()};
    const u64 channel = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 rows = SEISMIC_DIM_M;
    const u64 hd = SEISMIC_DIM_HD;
    const u64 head = (channel < SEISMIC_DIM_CH && hd > 0)
        ? static_cast<u64>(static_cast<unsigned>(channel) / static_cast<unsigned>(SEISMIC_DIM_CH / hd))
        : 0ull;
    const bool has_c4 = (SEISMIC_DIM_C == 4u) && (blockIdx.y < rows);
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    // Static convolution weights: overlap loads with predecessor tail before PDL wait.
    if (channel < SEISMIC_DIM_CH && blockIdx.y < rows) {
        const u64 conv_base = channel * SEISMIC_CONVOLUTION_STRIDE_0;
        if (has_c4) {
            c0 = in.convolution[conv_base];
            c1 = in.convolution[conv_base + SEISMIC_CONVOLUTION_STRIDE_1];
            c2 = in.convolution[conv_base + 2u * SEISMIC_CONVOLUTION_STRIDE_1];
            c3 = in.convolution[conv_base + 3u * SEISMIC_CONVOLUTION_STRIDE_1];
        } else {
            seismic_prefetch_l2(in.convolution + conv_base);
        }
    }
    seismic_dependency_start();
    if (channel >= SEISMIC_DIM_CH)
        return;
    for (u64 item = blockIdx.y; item < rows + SEISMIC_DIM_B; item += gridDim.y) {
        if (item >= rows)
            causal_sconv::publish(in, item - rows, channel, seismic_words_value);
        else
            causal_sconv::convolve(in, static_cast<int>(item), channel, head, has_c4, c0, c1, c2, c3, seismic_words_value);
    }
}
