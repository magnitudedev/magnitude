// causal_short_conv (contract and portable body in short_conv.seismic):
// generalized depthwise causal short convolution with residual add, optional
// per-head dynamic taps, and variance normalization:
//   y = residual_scale * (x + static_conv(x) + dyn_conv(x))
//
// Two CUDA launches:
// - `causal_short_conv_small` (M <= VERIFY_ROWS): one 128-thread CTA per
//   channel tile fuses all M rows and successor window publication into a
//   single pass, loading slot metadata once into shared memory, static weights
//   once via `float4` before the PDL wait, initial history once into registers,
//   and each input row once.
// - `causal_short_conv` (M > VERIFY_ROWS): prefill grid-stride over M + B
//   items with `float4` static/dynamic weight loads when C == 4.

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

__device__ __forceinline__ float4 load_f4_strided(const float *ptr, u64 stride) {
    if (stride == 1 && ((reinterpret_cast<u64>(ptr) & 15u) == 0))
        return *reinterpret_cast<const float4 *>(ptr);
    return make_float4(ptr[0], ptr[stride], ptr[2u * stride], ptr[3u * stride]);
}

__device__ __forceinline__ void publish_slot(const Operands &in, const versions::Slot &slot, u64 channel,
                                             const seismic_words_t &seismic_words_value) {
    if (slot.lo == slot.hi) return;
    const int taps = static_cast<int>(SEISMIC_DIM_C) - 1;
    const u64 bank_elements = SEISMIC_WINDOW_STRIDE_0;
    const element::Stored<element::F32> source =
        versions::bank_view(in.window, slot.source, bank_elements, seismic_words_value);
    const element::Out<element::F32> target =
        versions::bank(in.window, slot.target, bank_elements, seismic_words_value);
    const int published = taps + versions::tape_rows(slot, static_cast<int>(SEISMIC_DIM_T));
    const u64 win_ch_off = channel * SEISMIC_WINDOW_STRIDE_2;
    const u64 in_ch_off = channel * SEISMIC_INPUT_STRIDE_1;
    for (int tap = 0; tap < published; ++tap) {
        const int position = slot.stop + tap - taps;
        const u64 to = static_cast<u64>(tap) * SEISMIC_WINDOW_STRIDE_1 + win_ch_off;
        if (position < 0)
            target.move_stored(to,
                               source.offset(static_cast<u64>(slot.taped + slot.stop + tap) * SEISMIC_WINDOW_STRIDE_1 +
                                             win_ch_off));
        else
            target.put(to, element::at<InElem>(in.input,
                static_cast<u64>(slot.lo + position) * SEISMIC_INPUT_STRIDE_0 + in_ch_off));
    }
}

__device__ __forceinline__ void publish(const Operands &in, u64 index, u64 channel,
                                        const seismic_words_t &seismic_words_value) {
    const versions::Slot slot = versions::slot_of(in.slots, index, seismic_words_value);
    publish_slot(in, slot, channel, seismic_words_value);
}

__device__ __forceinline__ void convolve(const Operands &in, int row, u64 channel, u64 head,
                                         bool has_c4, float4 c,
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
        const float c_past[3] = {c.x, c.y, c.z};
        float4 d = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (hd > 0)
            d = load_f4_strided(in.dynamic_taps + dyn_base, SEISMIC_DYNAMIC_TAPS_STRIDE_2);
        const float d_past[3] = {d.w, d.z, d.y};
#pragma unroll
        for (int tap = 0; tap < 3; ++tap) {
            const int position = local + tap - 3;
            const float value =
                position < 0 ? source.at(static_cast<u64>(slot.taped + 3 + position) * SEISMIC_WINDOW_STRIDE_1 + win_ch_off)
                             : element::at<InElem>(in.input, static_cast<u64>(slot.lo + position) * SEISMIC_INPUT_STRIDE_0 + in_ch_off);
            static_sum = __fmaf_rn(c_past[tap], value, static_sum);
            if (hd > 0)
                dyn_sum = __fmaf_rn(d_past[tap], value, dyn_sum);
        }
        const float x = element::at<InElem>(in.input, static_cast<u64>(row) * SEISMIC_INPUT_STRIDE_0 + in_ch_off);
        static_sum = __fmaf_rn(c.w, x, static_sum);
        if (hd > 0)
            dyn_sum = __fmaf_rn(d.x, x, dyn_sum);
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

// Fused decode/verify pass (M <= VERIFY_ROWS): one CTA per 128-channel tile
// computes all M rows in registers and publishes every active slot's successor
// window without reloading static weights, past history, or input rows.
extern "C" __global__ void causal_short_conv_small(SEISMIC_KERNEL_PARAMS) {
    typedef versions::u64 u64;
    using InElem = causal_sconv::InElem;
    const causal_sconv::Operands in{
        SEISMIC_PTR(SEISMIC_BUFFER_INPUT),
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_CONVOLUTION)),
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_DYNAMIC_TAPS)),
        SEISMIC_OUT_WINDOW, SEISMIC_OUT_OUTPUT, VERSIONS_SLOTS()};
    const u64 channel = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool valid_ch = channel < SEISMIC_DIM_CH;
    const bool has_c4 = (SEISMIC_DIM_C == 4u);
    float4 c = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    // Static convolution weights: overlap float4 loads with predecessor tail before PDL wait.
    if (valid_ch) {
        const u64 conv_base = channel * SEISMIC_CONVOLUTION_STRIDE_0;
        if (has_c4)
            c = causal_sconv::load_f4_strided(in.convolution + conv_base, SEISMIC_CONVOLUTION_STRIDE_1);
        else
            seismic_prefetch_l2(in.convolution + conv_base);
    }

    seismic_dependency_start();

    // Load active slot metadata once per CTA into shared memory.
    // All threads participate in __syncthreads() before early-returning on !valid_ch.
    __shared__ versions::Slot s_slots[SEISMIC_CONST_VERIFY_ROWS];
    __shared__ int s_num_slots;
    if (SEISMIC_DIM_B <= static_cast<u64>(SEISMIC_CONST_VERIFY_ROWS)) {
        if (threadIdx.x < SEISMIC_DIM_B)
            s_slots[threadIdx.x] = versions::slot_of(in.slots, threadIdx.x, seismic_words_value);
        if (threadIdx.x == 0)
            s_num_slots = static_cast<int>(SEISMIC_DIM_B);
    } else if (threadIdx.x == 0) {
        int count = 0;
        for (u64 b = 0; b < SEISMIC_DIM_B; ++b) {
            const versions::Slot slot = versions::slot_of(in.slots, b, seismic_words_value);
            if (slot.lo < slot.hi && count < SEISMIC_CONST_VERIFY_ROWS)
                s_slots[count++] = slot;
        }
        s_num_slots = count;
    }
    __syncthreads();

    if (!valid_ch)
        return;

    const int rows = static_cast<int>(SEISMIC_DIM_M);
    const u64 hd = SEISMIC_DIM_HD;
    const u64 head_dyn_off = (hd > 0)
        ? static_cast<u64>(static_cast<unsigned>(channel) / static_cast<unsigned>(SEISMIC_DIM_CH / hd)) *
              SEISMIC_DYNAMIC_TAPS_STRIDE_1
        : 0ull;
    const bool accumulate = SEISMIC_PARAM_ACCUMULATE != 0;
    const float residual_scale = __uint_as_float((unsigned)SEISMIC_PARAM_RESIDUAL_SCALE);
    const u64 bank_elements = SEISMIC_WINDOW_STRIDE_0;
    const u64 win_s1 = SEISMIC_WINDOW_STRIDE_1;
    const u64 win_ch_off = channel * SEISMIC_WINDOW_STRIDE_2;
    const u64 in_s0 = SEISMIC_INPUT_STRIDE_0;
    const u64 in_ch_off = channel * SEISMIC_INPUT_STRIDE_1;
    const u64 out_s0 = SEISMIC_OUTPUT_STRIDE_0;
    const u64 out_ch_off = channel * SEISMIC_OUTPUT_STRIDE_1;

    const int num_slots = s_num_slots;
    int next_row = 0;
    for (int s = 0; s < num_slots; ++s) {
        const versions::Slot slot = s_slots[s];
        const int hi = slot.hi < rows ? slot.hi : rows;
        if (slot.lo >= hi)
            continue;
        if (!accumulate) {
            for (int r = next_row; r < slot.lo; ++r)
                in.output.put(static_cast<u64>(r) * out_s0 + out_ch_off, 0.0f);
        }

        const element::Stored<element::F32> source =
            versions::bank_view(in.window, slot.source, bank_elements, seismic_words_value);
        const element::Out<element::F32> target =
            versions::bank(in.window, slot.target, bank_elements, seismic_words_value);

        if (has_c4) {
            float w0 = source.at(static_cast<u64>(slot.taped + 0) * win_s1 + win_ch_off);
            float w1 = source.at(static_cast<u64>(slot.taped + 1) * win_s1 + win_ch_off);
            float w2 = source.at(static_cast<u64>(slot.taped + 2) * win_s1 + win_ch_off);

            const int published = 3 + versions::tape_rows(slot, static_cast<int>(SEISMIC_DIM_T));
            for (int tap = 0; tap < published && slot.stop + tap < 3; ++tap) {
                const int src_idx = slot.stop + tap;
                const float val = (src_idx == 0) ? w0 : (src_idx == 1 ? w1 : w2);
                target.put(static_cast<u64>(tap) * win_s1 + win_ch_off, val);
            }

            for (int row = slot.lo; row < hi; ++row) {
                const int local = row - slot.lo;
                const float x = element::at<InElem>(in.input, static_cast<u64>(row) * in_s0 + in_ch_off);

                const int pub_tap = local - slot.stop + 3;
                if (pub_tap >= 0 && pub_tap < published)
                    target.put(static_cast<u64>(pub_tap) * win_s1 + win_ch_off, x);

                float static_sum = 0.0f;
                static_sum = __fmaf_rn(c.x, w0, static_sum);
                static_sum = __fmaf_rn(c.y, w1, static_sum);
                static_sum = __fmaf_rn(c.z, w2, static_sum);
                static_sum = __fmaf_rn(c.w, x, static_sum);

                float dyn_sum = 0.0f;
                if (hd > 0) {
                    const u64 dyn_base = static_cast<u64>(row) * SEISMIC_DYNAMIC_TAPS_STRIDE_0 + head_dyn_off;
                    const float4 d =
                        causal_sconv::load_f4_strided(in.dynamic_taps + dyn_base, SEISMIC_DYNAMIC_TAPS_STRIDE_2);
                    dyn_sum = __fmaf_rn(d.w, w0, dyn_sum);
                    dyn_sum = __fmaf_rn(d.z, w1, dyn_sum);
                    dyn_sum = __fmaf_rn(d.y, w2, dyn_sum);
                    dyn_sum = __fmaf_rn(d.x, x, dyn_sum);
                }

                const u64 out = static_cast<u64>(row) * out_s0 + out_ch_off;
                float y = __fmul_rn(x + static_sum + dyn_sum, residual_scale);
                if (accumulate)
                    y = __fadd_rn(y, in.output.at(out));
                in.output.put(out, y);

                w0 = w1;
                w1 = w2;
                w2 = x;
            }
        } else {
            const int taps = static_cast<int>(SEISMIC_DIM_C) - 1;
            const u64 conv_base = channel * SEISMIC_CONVOLUTION_STRIDE_0;
            for (int row = slot.lo; row < hi; ++row) {
                const int local = row - slot.lo;
                const u64 dyn_base = static_cast<u64>(row) * SEISMIC_DYNAMIC_TAPS_STRIDE_0 + head_dyn_off;
                float static_sum = 0.0f;
                float dyn_sum = 0.0f;
                for (int tap = 0; tap < taps; ++tap) {
                    const int position = local + tap - taps;
                    const float value =
                        position < 0
                            ? source.at(static_cast<u64>(slot.taped + taps + position) * win_s1 + win_ch_off)
                            : element::at<InElem>(in.input, static_cast<u64>(slot.lo + position) * in_s0 + in_ch_off);
                    static_sum = __fmaf_rn(
                        in.convolution[conv_base + static_cast<u64>(tap) * SEISMIC_CONVOLUTION_STRIDE_1],
                        value, static_sum);
                    if (hd > 0) {
                        dyn_sum = __fmaf_rn(
                            in.dynamic_taps[dyn_base + static_cast<u64>(taps - tap) * SEISMIC_DYNAMIC_TAPS_STRIDE_2],
                            value, dyn_sum);
                    }
                }
                const float x = element::at<InElem>(in.input, static_cast<u64>(row) * in_s0 + in_ch_off);
                static_sum = __fmaf_rn(
                    in.convolution[conv_base + static_cast<u64>(taps) * SEISMIC_CONVOLUTION_STRIDE_1],
                    x, static_sum);
                if (hd > 0)
                    dyn_sum = __fmaf_rn(in.dynamic_taps[dyn_base], x, dyn_sum);
                const u64 out = static_cast<u64>(row) * out_s0 + out_ch_off;
                float y = __fmul_rn(x + static_sum + dyn_sum, residual_scale);
                if (accumulate)
                    y = __fadd_rn(y, in.output.at(out));
                in.output.put(out, y);
            }
            causal_sconv::publish_slot(in, slot, channel, seismic_words_value);
        }

        next_row = hi;
    }

    if (!accumulate) {
        for (int r = next_row; r < rows; ++r)
            in.output.put(static_cast<u64>(r) * out_s0 + out_ch_off, 0.0f);
    }
}

extern "C" __global__ void causal_short_conv(SEISMIC_KERNEL_PARAMS) {
    typedef versions::u64 u64;
    using InElem = causal_sconv::InElem;
    const causal_sconv::Operands in{
        SEISMIC_PTR(SEISMIC_BUFFER_INPUT),
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_CONVOLUTION)),
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_DYNAMIC_TAPS)),
        SEISMIC_OUT_WINDOW, SEISMIC_OUT_OUTPUT, VERSIONS_SLOTS()};
    const u64 channel = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 rows = SEISMIC_DIM_M;
    const u64 row_tiles = (rows + 31u) / 32u;
    const u64 hd = SEISMIC_DIM_HD;
    const u64 head = (channel < SEISMIC_DIM_CH && hd > 0)
        ? static_cast<u64>(static_cast<unsigned>(channel) / static_cast<unsigned>(SEISMIC_DIM_CH / hd))
        : 0ull;
    const bool has_c4 = (SEISMIC_DIM_C == 4u) && (blockIdx.y < row_tiles);
    float4 c = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    // Static convolution weights: overlap float4 loads with predecessor tail before PDL wait.
    if (channel < SEISMIC_DIM_CH && blockIdx.y < row_tiles) {
        const u64 conv_base = channel * SEISMIC_CONVOLUTION_STRIDE_0;
        if (has_c4)
            c = causal_sconv::load_f4_strided(in.convolution + conv_base, SEISMIC_CONVOLUTION_STRIDE_1);
        else
            seismic_prefetch_l2(in.convolution + conv_base);
    }
    seismic_dependency_start();
    if (channel >= SEISMIC_DIM_CH)
        return;

    const u64 total_items = row_tiles + SEISMIC_DIM_B;
    const bool accumulate = SEISMIC_PARAM_ACCUMULATE != 0;
    const float residual_scale = __uint_as_float((unsigned)SEISMIC_PARAM_RESIDUAL_SCALE);
    const u64 bank_elements = SEISMIC_WINDOW_STRIDE_0;
    const u64 win_s1 = SEISMIC_WINDOW_STRIDE_1;
    const u64 win_ch_off = channel * SEISMIC_WINDOW_STRIDE_2;
    const u64 in_s0 = SEISMIC_INPUT_STRIDE_0;
    const u64 in_ch_off = channel * SEISMIC_INPUT_STRIDE_1;
    const u64 out_s0 = SEISMIC_OUTPUT_STRIDE_0;
    const u64 out_ch_off = channel * SEISMIC_OUTPUT_STRIDE_1;
    const u64 head_dyn_off = head * SEISMIC_DYNAMIC_TAPS_STRIDE_1;

    for (u64 item = blockIdx.y; item < total_items; item += gridDim.y) {
        if (item >= row_tiles) {
            causal_sconv::publish(in, item - row_tiles, channel, seismic_words_value);
            continue;
        }
        const int r0 = static_cast<int>(item * 32u);
        const int r_end = static_cast<int>(min(item * 32u + 32u, rows));
        if (has_c4) {
            const u64 slot_index = versions::slot_index_of_row(in.slots, r0, seismic_words_value);
            if (slot_index < SEISMIC_DIM_B) {
                const versions::Slot slot = versions::slot_of(in.slots, slot_index, seismic_words_value);
                if (r_end <= slot.hi) {
                    // Entire 32-row tile lies in one slot: prime (w0, w1, w2) once and slide in registers.
                    const element::Stored<element::F32> source =
                        versions::bank_view(in.window, slot.source, bank_elements, seismic_words_value);
                    const int local0 = r0 - slot.lo;
                    auto load_hist = [&](int offset) -> float {
                        const int pos = local0 + offset;
                        return pos < 0
                            ? source.at(static_cast<u64>(slot.taped + 3 + pos) * win_s1 + win_ch_off)
                            : element::at<InElem>(in.input, static_cast<u64>(slot.lo + pos) * in_s0 + in_ch_off);
                    };
                    float w0 = load_hist(-3);
                    float w1 = load_hist(-2);
                    float w2 = load_hist(-1);
                    for (int row = r0; row < r_end; ++row) {
                        const float x = element::at<InElem>(in.input, static_cast<u64>(row) * in_s0 + in_ch_off);
                        float static_sum = 0.0f;
                        static_sum = __fmaf_rn(c.x, w0, static_sum);
                        static_sum = __fmaf_rn(c.y, w1, static_sum);
                        static_sum = __fmaf_rn(c.z, w2, static_sum);
                        static_sum = __fmaf_rn(c.w, x, static_sum);
                        float dyn_sum = 0.0f;
                        if (hd > 0) {
                            const u64 dyn_base = static_cast<u64>(row) * SEISMIC_DYNAMIC_TAPS_STRIDE_0 + head_dyn_off;
                            const float4 d =
                                causal_sconv::load_f4_strided(in.dynamic_taps + dyn_base, SEISMIC_DYNAMIC_TAPS_STRIDE_2);
                            dyn_sum = __fmaf_rn(d.w, w0, dyn_sum);
                            dyn_sum = __fmaf_rn(d.z, w1, dyn_sum);
                            dyn_sum = __fmaf_rn(d.y, w2, dyn_sum);
                            dyn_sum = __fmaf_rn(d.x, x, dyn_sum);
                        }
                        const u64 out = static_cast<u64>(row) * out_s0 + out_ch_off;
                        float y = __fmul_rn(x + static_sum + dyn_sum, residual_scale);
                        if (accumulate)
                            y = __fadd_rn(y, in.output.at(out));
                        in.output.put(out, y);
                        w0 = w1;
                        w1 = w2;
                        w2 = x;
                    }
                    continue;
                }
            }
        }
        for (int row = r0; row < r_end; ++row)
            causal_sconv::convolve(in, row, channel, head, has_c4, c, seismic_words_value);
    }
}
