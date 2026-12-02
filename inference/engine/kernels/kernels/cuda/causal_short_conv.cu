// causal_short_conv (contract and portable body in short_conv.seismic):
// generalized depthwise causal short convolution with residual add, optional
// per-head dynamic taps, and variance normalization:
//   y = residual_scale * (x + static_conv(x) + dyn_conv(x))
//
// Two CUDA launches:
// - `causal_short_conv_small` (M <= VERIFY_ROWS): one 128-thread CTA per
//   channel tile fuses all M rows and successor window publication into a
//   single pass, loading slot metadata once into shared memory, weights once
//   via `float4`, initial history once into registers, and each input row
//   once.
// - `causal_short_conv` (M > VERIFY_ROWS): 256-thread CTA over 256 channels x
//   32 rows (4 row-slices of 8 rows x 64 channel-groups of 4 contiguous
//   channels) with vectorized 16B/8B non-coherent input reads, vectorized
//   output reads/writes, and rolling register tap history across slot runs.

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
    if (stride == 1 && ((reinterpret_cast<u64>(ptr) & 15u) == 0)) {
        const uint4 w = seismic_ld_nc_v4(ptr);
        return make_float4(__uint_as_float(w.x), __uint_as_float(w.y), __uint_as_float(w.z), __uint_as_float(w.w));
    }
    return make_float4(ptr[0], ptr[stride], ptr[2u * stride], ptr[3u * stride]);
}

template <class E, bool NC>
__device__ __forceinline__ void load4_dense(const u8 *base, u64 idx, u64 stride1, u64 lanes, float (&out)[4]) {
    if (lanes == 4 && stride1 == 1) {
        constexpr u64 align_mask = static_cast<u64>(E::bytes) * 4u - 1u;
        if ((reinterpret_cast<u64>(base + idx * E::bytes) & align_mask) == 0) {
            element::span<E, 4, NC>(base, idx, out);
            return;
        }
    }
#pragma unroll
    for (u64 k = 0; k < 4; ++k)
        out[k] = (k < lanes) ? element::at<E>(base, idx + k * stride1) : 0.0f;
}

template <class E>
__device__ __forceinline__ void store4_dense(const element::Out<E> &out_t, u64 idx, u64 stride1, u64 lanes,
                                             const float (&vals)[4]) {
    if (lanes == 4 && stride1 == 1) {
        activation::put4_aligned(out_t, idx, vals);
        return;
    }
#pragma unroll
    for (u64 k = 0; k < 4; ++k) {
        if (k < lanes)
            out_t.put(idx + k * stride1, vals[k]);
    }
}

template <class E>
__device__ __forceinline__ void load4_in(const u8 *base, u64 row, u64 channel, u64 lanes, float (&out)[4],
                                         const seismic_words_t &seismic_words_value) {
    load4_dense<E, true>(base, row * SEISMIC_INPUT_STRIDE_0 + channel * SEISMIC_INPUT_STRIDE_1,
                         SEISMIC_INPUT_STRIDE_1, lanes, out);
}

template <class E>
__device__ __forceinline__ void load4_out(const element::Out<E> &out_t, u64 row, u64 channel, u64 lanes,
                                          float (&out)[4], const seismic_words_t &seismic_words_value) {
    load4_dense<E, false>(out_t.stored(0), row * SEISMIC_OUTPUT_STRIDE_0 + channel * SEISMIC_OUTPUT_STRIDE_1,
                          SEISMIC_OUTPUT_STRIDE_1, lanes, out);
}

template <class E>
__device__ __forceinline__ void store4_out(const element::Out<E> &out_t, u64 row, u64 channel, u64 lanes,
                                           const float (&vals)[4], const seismic_words_t &seismic_words_value) {
    store4_dense(out_t, row * SEISMIC_OUTPUT_STRIDE_0 + channel * SEISMIC_OUTPUT_STRIDE_1,
                 SEISMIC_OUTPUT_STRIDE_1, lanes, vals);
}

__device__ __forceinline__ void load4_window(const element::Stored<element::F32> &source, u64 tap_row, u64 channel,
                                             u64 lanes, float (&out)[4], const seismic_words_t &seismic_words_value) {
    load4_dense<element::F32, false>(
        source.bytes(0), tap_row * SEISMIC_WINDOW_STRIDE_1 + channel * SEISMIC_WINDOW_STRIDE_2,
        SEISMIC_WINDOW_STRIDE_2, lanes, out);
}

__device__ __forceinline__ void store4_window(const element::Out<element::F32> &target, u64 tap_row, u64 channel,
                                              u64 lanes, const float (&vals)[4],
                                              const seismic_words_t &seismic_words_value) {
    store4_dense(target, tap_row * SEISMIC_WINDOW_STRIDE_1 + channel * SEISMIC_WINDOW_STRIDE_2,
                 SEISMIC_WINDOW_STRIDE_2, lanes, vals);
}

__device__ __forceinline__ void publish_slot4(const Operands &in, u64 index, u64 channel, u64 lanes, u64 slice,
                                              const seismic_words_t &seismic_words_value) {
    const versions::Slot slot = versions::slot_of(in.slots, index, seismic_words_value);
    if (slot.lo == slot.hi)
        return;
    const int taps = static_cast<int>(SEISMIC_DIM_C) - 1;
    const u64 bank_elements = SEISMIC_WINDOW_STRIDE_0;
    const element::Stored<element::F32> source =
        versions::bank_view(in.window, slot.source, bank_elements, seismic_words_value);
    const element::Out<element::F32> target =
        versions::bank(in.window, slot.target, bank_elements, seismic_words_value);
    const int published = taps + versions::tape_rows(slot, static_cast<int>(SEISMIC_DIM_T));
    const u64 win_s1 = SEISMIC_WINDOW_STRIDE_1;
    const u64 win_s2 = SEISMIC_WINDOW_STRIDE_2;
    const u64 win_ch_off = channel * win_s2;
    for (int tap = static_cast<int>(slice); tap < published; tap += 4) {
        const int position = slot.stop + tap - taps;
        const u64 to = static_cast<u64>(tap) * win_s1 + win_ch_off;
        if (position < 0) {
            const u64 from = static_cast<u64>(slot.taped + slot.stop + tap) * win_s1 + win_ch_off;
            if (lanes == 4 && win_s2 == 1) {
                target.move_stored(to, source.offset(from), 4);
            } else {
#pragma unroll
                for (u64 k = 0; k < 4; ++k) {
                    if (k < lanes)
                        target.move_stored(to + k * win_s2, source.offset(from + k * win_s2));
                }
            }
        } else {
            float vals[4];
            load4_in<InElem>(in.input, static_cast<u64>(slot.lo + position), channel, lanes, vals,
                             seismic_words_value);
            store4_window(target, static_cast<u64>(tap), channel, lanes, vals, seismic_words_value);
        }
    }
}

__device__ __forceinline__ float convolve_channel_c4(float4 c, float4 d, bool has_dyn, float w0, float w1, float w2,
                                                     float x, float residual_scale, bool accumulate, float acc) {
    float static_sum = __fmaf_rn(c.x, w0, 0.0f);
    static_sum = __fmaf_rn(c.y, w1, static_sum);
    static_sum = __fmaf_rn(c.z, w2, static_sum);
    static_sum = __fmaf_rn(c.w, x, static_sum);
    float dyn_sum = 0.0f;
    if (has_dyn) {
        dyn_sum = __fmaf_rn(d.w, w0, dyn_sum);
        dyn_sum = __fmaf_rn(d.z, w1, dyn_sum);
        dyn_sum = __fmaf_rn(d.y, w2, dyn_sum);
        dyn_sum = __fmaf_rn(d.x, x, dyn_sum);
    }
    float y = __fmul_rn(x + static_sum + dyn_sum, residual_scale);
    if (accumulate)
        y = __fadd_rn(y, acc);
    return y;
}

template <bool HAS_DYN, bool ACCUMULATE>
__device__ __forceinline__ void convolve_run_c4(const Operands &in, const versions::Slot &slot, int row,
                                                int run_end, u64 channel, u64 lanes, const float4 (&c)[4],
                                                u64 head_width, bool uniform_head, u64 head_dyn_off,
                                                float residual_scale, u64 bank_elements,
                                                const seismic_words_t &seismic_words_value) {
    const element::Stored<element::F32> source =
        versions::bank_view(in.window, slot.source, bank_elements, seismic_words_value);
    const int local0 = row - slot.lo;
    float w0[4], w1[4], w2[4];
    auto load_hist4 = [&](int offset, float (&dst)[4]) {
        const int pos = local0 + offset;
        if (pos < 0)
            load4_window(source, static_cast<u64>(slot.taped + 3 + pos), channel, lanes, dst, seismic_words_value);
        else
            load4_in<InElem>(in.input, static_cast<u64>(slot.lo + pos), channel, lanes, dst, seismic_words_value);
    };
    load_hist4(-3, w0);
    load_hist4(-2, w1);
    load_hist4(-1, w2);

    for (int r = row; r < run_end; ++r) {
        float x4[4];
        load4_in<InElem>(in.input, static_cast<u64>(r), channel, lanes, x4, seismic_words_value);
        float acc4[4];
        if constexpr (ACCUMULATE)
            load4_out(in.output, static_cast<u64>(r), channel, lanes, acc4, seismic_words_value);

        float y4[4];
        if constexpr (!HAS_DYN) {
            const float4 zero_d = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int k = 0; k < 4; ++k)
                y4[k] = convolve_channel_c4(c[k], zero_d, false, w0[k], w1[k], w2[k], x4[k], residual_scale,
                                            ACCUMULATE, ACCUMULATE ? acc4[k] : 0.0f);
        } else if (uniform_head) {
            const u64 dyn_base = static_cast<u64>(r) * SEISMIC_DYNAMIC_TAPS_STRIDE_0 + head_dyn_off;
            const float4 d = load_f4_strided(in.dynamic_taps + dyn_base, SEISMIC_DYNAMIC_TAPS_STRIDE_2);
#pragma unroll
            for (int k = 0; k < 4; ++k)
                y4[k] = convolve_channel_c4(c[k], d, true, w0[k], w1[k], w2[k], x4[k], residual_scale,
                                            ACCUMULATE, ACCUMULATE ? acc4[k] : 0.0f);
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < lanes) {
                    const u64 head_k = (channel + static_cast<u64>(k)) / head_width;
                    const u64 dyn_base = static_cast<u64>(r) * SEISMIC_DYNAMIC_TAPS_STRIDE_0 +
                                         head_k * SEISMIC_DYNAMIC_TAPS_STRIDE_1;
                    const float4 d = load_f4_strided(in.dynamic_taps + dyn_base, SEISMIC_DYNAMIC_TAPS_STRIDE_2);
                    y4[k] = convolve_channel_c4(c[k], d, true, w0[k], w1[k], w2[k], x4[k], residual_scale,
                                                ACCUMULATE, ACCUMULATE ? acc4[k] : 0.0f);
                } else {
                    y4[k] = 0.0f;
                }
            }
        }
        store4_out(in.output, static_cast<u64>(r), channel, lanes, y4, seismic_words_value);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w0[k] = w1[k];
            w1[k] = w2[k];
            w2[k] = x4[k];
        }
    }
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

__device__ __forceinline__ void zero_rows4(const element::Out<OutElem> &out_t, int row, int end, u64 channel,
                                           u64 lanes, bool accumulate, const seismic_words_t &seismic_words_value) {
    if (accumulate)
        return;
    const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = row; r < end; ++r)
        store4_out(out_t, static_cast<u64>(r), channel, lanes, zero, seismic_words_value);
}

__device__ __forceinline__ bool row_in_slot(const Operands &in, int row, versions::Slot &slot_out,
                                            const seismic_words_t &seismic_words_value) {
    const u64 slot_index = versions::slot_index_of_row(in.slots, row, seismic_words_value);
    if (slot_index == SEISMIC_DIM_B)
        return false;
    slot_out = versions::slot_of(in.slots, slot_index, seismic_words_value);
    return row >= slot_out.lo;
}

__device__ __forceinline__ void convolve_general(const Operands &in, int row, u64 channel, u64 head,
                                                 const seismic_words_t &seismic_words_value) {
    const int taps = static_cast<int>(SEISMIC_DIM_C) - 1;
    const u64 bank_elements = SEISMIC_WINDOW_STRIDE_0;
    const u64 out = static_cast<u64>(row) * SEISMIC_OUTPUT_STRIDE_0 + channel * SEISMIC_OUTPUT_STRIDE_1;
    const bool accumulate = SEISMIC_PARAM_ACCUMULATE != 0;
    versions::Slot slot;
    if (!row_in_slot(in, row, slot, seismic_words_value)) {
        if (!accumulate)
            in.output.put(out, 0.0f);
        return;
    }
    const element::Stored<element::F32> source = versions::bank_view(in.window, slot.source, bank_elements, seismic_words_value);
    const int local = row - slot.lo;
    const u64 hd = SEISMIC_DIM_HD;
    const u64 conv_base = channel * SEISMIC_CONVOLUTION_STRIDE_0;
    const u64 dyn_base = static_cast<u64>(row) * SEISMIC_DYNAMIC_TAPS_STRIDE_0 + head * SEISMIC_DYNAMIC_TAPS_STRIDE_1;
    const u64 win_ch_off = channel * SEISMIC_WINDOW_STRIDE_2;
    const u64 in_ch_off = channel * SEISMIC_INPUT_STRIDE_1;
    float static_sum = 0.0f;
    float dyn_sum = 0.0f;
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
    seismic_dependency_start();

    float4 c = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (valid_ch) {
        const u64 conv_base = channel * SEISMIC_CONVOLUTION_STRIDE_0;
        if (has_c4)
            c = causal_sconv::load_f4_strided(in.convolution + conv_base, SEISMIC_CONVOLUTION_STRIDE_1);
        else
            seismic_prefetch_l2(in.convolution + conv_base);
    }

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
    const u64 rows = SEISMIC_DIM_M;
    const u64 row_tiles = (rows + 31u) / 32u;
    const u64 total_items = row_tiles + SEISMIC_DIM_B;
    const u64 hd = SEISMIC_DIM_HD;
    const bool has_c4 = (SEISMIC_DIM_C == 4u);
    const u64 ch_group = static_cast<u64>(threadIdx.x & 63u);
    const u64 slice = static_cast<u64>(threadIdx.x >> 6);
    const u64 channel = static_cast<u64>(blockIdx.x) * 256u + ch_group * 4u;
    const u64 channel_1 = static_cast<u64>(blockIdx.x) * 256u + static_cast<u64>(threadIdx.x);

    seismic_dependency_start();

    if (!has_c4) {
        if (blockIdx.y < row_tiles && channel_1 < SEISMIC_DIM_CH) {
            seismic_prefetch_l2(in.convolution + channel_1 * SEISMIC_CONVOLUTION_STRIDE_0);
        }
        const u64 head_1 = (channel_1 < SEISMIC_DIM_CH && hd > 0)
            ? static_cast<u64>(static_cast<unsigned>(channel_1) / static_cast<unsigned>(SEISMIC_DIM_CH / hd))
            : 0ull;
        const u64 remaining = channel < SEISMIC_DIM_CH ? SEISMIC_DIM_CH - channel : 0ull;
        const u64 lanes = remaining < 4 ? remaining : 4;
        for (u64 item = blockIdx.y; item < total_items; item += gridDim.y) {
            if (item >= row_tiles) {
                if (lanes > 0)
                    causal_sconv::publish_slot4(in, item - row_tiles, channel, lanes, slice, seismic_words_value);
                continue;
            }
            if (channel_1 < SEISMIC_DIM_CH) {
                const int r0 = static_cast<int>(item * 32u);
                const int r_end = static_cast<int>(min(item * 32u + 32u, rows));
                for (int row = r0; row < r_end; ++row)
                    causal_sconv::convolve_general(in, row, channel_1, head_1, seismic_words_value);
            }
        }
        return;
    }

    if (channel >= SEISMIC_DIM_CH)
        return;

    const u64 remaining = SEISMIC_DIM_CH - channel;
    const u64 lanes = remaining < 4 ? remaining : 4;

    float4 c[4];
    if (blockIdx.y < row_tiles) {
#pragma unroll
        for (u64 k = 0; k < 4; ++k) {
            if (k < lanes)
                c[k] = causal_sconv::load_f4_strided(
                    in.convolution + (channel + k) * SEISMIC_CONVOLUTION_STRIDE_0,
                    SEISMIC_CONVOLUTION_STRIDE_1);
            else
                c[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    const bool accumulate = SEISMIC_PARAM_ACCUMULATE != 0;
    const float residual_scale = __uint_as_float((unsigned)SEISMIC_PARAM_RESIDUAL_SCALE);
    const u64 bank_elements = SEISMIC_WINDOW_STRIDE_0;
    const u64 head_width = (hd > 0) ? (SEISMIC_DIM_CH / hd) : 0ull;
    const bool uniform_head = (hd > 0) && ((head_width & 3u) == 0u);
    const u64 head_dyn_off = uniform_head
        ? static_cast<u64>(static_cast<unsigned>(channel) / static_cast<unsigned>(head_width)) *
              SEISMIC_DYNAMIC_TAPS_STRIDE_1
        : 0ull;

    for (u64 item = blockIdx.y; item < total_items; item += gridDim.y) {
        if (item >= row_tiles) {
            causal_sconv::publish_slot4(in, item - row_tiles, channel, lanes, slice, seismic_words_value);
            continue;
        }
        const int r0 = static_cast<int>(item * 32u);
        const int r_end = static_cast<int>(min(item * 32u + 32u, rows));
        int row = r0 + static_cast<int>(slice * 8u);
        const int slice_hi = min(row + 8, r_end);
        if (row >= slice_hi)
            continue;

        u64 slot_index = versions::slot_index_of_row(in.slots, row, seismic_words_value);
        while (row < slice_hi) {
            if (slot_index == SEISMIC_DIM_B) {
                causal_sconv::zero_rows4(in.output, row, slice_hi, channel, lanes, accumulate, seismic_words_value);
                break;
            }
            const versions::Slot slot = versions::slot_of(in.slots, slot_index, seismic_words_value);
            if (row < slot.lo) {
                const int gap_end = slice_hi < slot.lo ? slice_hi : slot.lo;
                causal_sconv::zero_rows4(in.output, row, gap_end, channel, lanes, accumulate, seismic_words_value);
                row = gap_end;
                if (row >= slice_hi)
                    break;
            }
            const int run_end = slice_hi < slot.hi ? slice_hi : slot.hi;
            if (row < run_end) {
                if (hd == 0) {
                    if (accumulate) {
                        causal_sconv::convolve_run_c4<false, true>(
                            in, slot, row, run_end, channel, lanes, c, head_width, uniform_head, head_dyn_off,
                            residual_scale, bank_elements, seismic_words_value);
                    } else {
                        causal_sconv::convolve_run_c4<false, false>(
                            in, slot, row, run_end, channel, lanes, c, head_width, uniform_head, head_dyn_off,
                            residual_scale, bank_elements, seismic_words_value);
                    }
                } else {
                    if (accumulate) {
                        causal_sconv::convolve_run_c4<true, true>(
                            in, slot, row, run_end, channel, lanes, c, head_width, uniform_head, head_dyn_off,
                            residual_scale, bank_elements, seismic_words_value);
                    } else {
                        causal_sconv::convolve_run_c4<true, false>(
                            in, slot, row, run_end, channel, lanes, c, head_width, uniform_head, head_dyn_off,
                            residual_scale, bank_elements, seismic_words_value);
                    }
                }
                row = run_end;
            }
            if (row < slice_hi)
                slot_index = versions::slot_index_of_row(in.slots, row, seismic_words_value);
        }
    }
}
