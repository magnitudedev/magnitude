// Causal depthwise convolution and window publication for the Metal Gated
// DeltaProduct entries that bind the window arena (`delta_product_step`,
// `delta_product_chunk`), kept separate from `delta_product.h` because
// `delta_product_step_convolved` binds no window.

#include "delta_product.h"

namespace delta_product {

#define DP_TAPS SEISMIC_DIM_C

// Causal convolution taps for slot-local row `local`.
struct Taps {
    device const Storage *rows[DP_TAPS];
};

inline Taps taps(device const Storage *projection, device const slab::Table<activation::Act> *window, Slot slot,
    long local, constant ulong *seismic_words) {
    device const Storage *source = versions::bank_view(window, slot.source, SEISMIC_WINDOW_STRIDE_0, seismic_words);
    Taps t;
    DP_UNROLL for (uint tap = 0; tap < DP_TAPS; ++tap) {
        const long position = local + long(tap) - long(DP_TAPS - 1);
        t.rows[tap] = position < 0
            ? source + ulong(slot.taped + long(DP_TAPS) - 1 + position) * SEISMIC_WINDOW_STRIDE_1
            : projection + ulong(slot.lo + position) * SEISMIC_PROJECTION_STRIDE_0;
    }
    return t;
}

// SiLU of causal depthwise convolution (tap C-1 first, then 0..C-2, matching oracle).
inline float convolve(device const float *convolution, thread const Taps &t, ulong channel,
    constant ulong *seismic_words) {
    float sum = convolution[channel * SEISMIC_CONVOLUTION_STRIDE_0 + ulong(DP_TAPS - 1) * SEISMIC_CONVOLUTION_STRIDE_1]
        * activation::Act::load(t.rows[DP_TAPS - 1][channel]);
    DP_UNROLL for (uint tap = 0; tap < DP_TAPS - 1; ++tap) {
        sum = metal::fma(convolution[channel * SEISMIC_CONVOLUTION_STRIDE_0 + tap * SEISMIC_CONVOLUTION_STRIDE_1],
            activation::Act::load(t.rows[tap][channel]), sum);
    }
    return sum / (1.0f + metal::exp(-sum));
}

inline float4 convolve4(device const float *convolution, thread const Taps &t, ulong channel,
    constant ulong *seismic_words) {
    float4 w_last;
    DP_UNROLL for (uint e = 0; e < 4; ++e) {
        w_last[e] = convolution[(channel + e) * SEISMIC_CONVOLUTION_STRIDE_0
            + ulong(DP_TAPS - 1) * SEISMIC_CONVOLUTION_STRIDE_1];
    }
    float4 sum = w_last * activation::Act::load4(t.rows[DP_TAPS - 1] + channel);
    DP_UNROLL for (uint tap = 0; tap < DP_TAPS - 1; ++tap) {
        float4 weights;
        DP_UNROLL for (uint e = 0; e < 4; ++e) {
            weights[e] = convolution[(channel + e) * SEISMIC_CONVOLUTION_STRIDE_0
                + tap * SEISMIC_CONVOLUTION_STRIDE_1];
        }
        sum = metal::fma(weights, activation::Act::load4(t.rows[tap] + channel), sum);
    }
    return sum / (1.0f + metal::exp(-sum));
}

// Input source that convolves directly from projection and source window.
struct Convolving {
    device const Storage *projection;
    device const slab::Table<activation::Act> *window;
    device const float *convolution;
    Slot slot;
    struct Row {
        Taps taps;
        device const float *convolution;
        float at(ulong channel, constant ulong *seismic_words) const {
            const Taps held = taps;
            return convolve(convolution, held, channel, seismic_words);
        }
        float4 at4(ulong channel, constant ulong *seismic_words) const {
            const Taps held = taps;
            return convolve4(convolution, held, channel, seismic_words);
        }
    };
    Row row(long row, constant ulong *seismic_words) const {
        return Row{taps(projection, window, slot, row - slot.lo, seismic_words), convolution};
    }
};

// Publishes value head `head`'s share of the slot's successor window: its P
// value-head segments (width DV) and the (1 + P) q/k segments (width DK) of
// every key head congruent to `head` mod NV.
inline void publish_window(device const Storage *projection, device const slab::Table<activation::Act> *window,
    Slot slot, ulong head, uint thread_index, uint threads, constant ulong *seismic_words) {
    constexpr ulong VEC = 16 / activation::Act::bytes;
    static_assert(DP_DK % VEC == 0 && DP_DV % VEC == 0, "head widths divide into 16-byte chunks");
    const long tap_prefix = long(DP_TAPS) - 1;
    const long rows = tap_prefix + versions::tape_rows(slot, long(SEISMIC_DIM_T));
    if (rows <= 0) {
        return;
    }
    const element::Out<activation::Act> target_window =
        versions::bank(window, slot.target, SEISMIC_WINDOW_STRIDE_0, seismic_words);
    const element::Out<activation::Act> source_window =
        versions::bank(window, slot.source, SEISMIC_WINDOW_STRIDE_0, seismic_words);
    const ulong owned_kh = DP_NK > head ? (DP_NK - head - 1) / DP_NV + 1 : 0;
    const bool unit = (SEISMIC_WINDOW_STRIDE_2 == 1 && SEISMIC_PROJECTION_STRIDE_1 == 1);

    // Value head channels: P segments of width DV.
    {
        constexpr ulong V_CHUNKS = DP_DV / VEC;
        const ulong total = ulong(rows) * DP_P * (unit ? V_CHUNKS : DP_DV);
        for (ulong item = thread_index; item < total; item += threads) {
            const ulong per_row = DP_P * (unit ? V_CHUNKS : DP_DV);
            const ulong tap = item / per_row;
            const ulong rem = item % per_row;
            const ulong seg_width = unit ? V_CHUNKS : DP_DV;
            const ulong p = rem / seg_width;
            const ulong offset = unit ? (rem % V_CHUNKS) * VEC : (rem % DP_DV);
            const ulong channel = v_channel(p, head) + offset;
            const long position = slot.stop + long(tap) - tap_prefix;
            const ulong to = tap * SEISMIC_WINDOW_STRIDE_1 + (unit ? channel : channel * SEISMIC_WINDOW_STRIDE_2);
            if (position < 0) {
                target_window.move_stored(to, source_window,
                    ulong(slot.taped + slot.stop + long(tap)) * SEISMIC_WINDOW_STRIDE_1
                        + (unit ? channel : channel * SEISMIC_WINDOW_STRIDE_2),
                    unit ? VEC : 1ul);
            } else {
                target_window.copy_stored(to, projection,
                    ulong(slot.lo + position) * SEISMIC_PROJECTION_STRIDE_0
                        + (unit ? channel : channel * SEISMIC_PROJECTION_STRIDE_1),
                    unit ? VEC : 1ul);
            }
        }
    }

    // Owned key head channels: owned_kh * (1 + P) segments of width DK.
    if (owned_kh > 0) {
        constexpr ulong K_CHUNKS = DP_DK / VEC;
        const ulong k_segs = owned_kh * (1 + DP_P);
        const ulong seg_width = unit ? K_CHUNKS : DP_DK;
        const ulong per_row = k_segs * seg_width;
        const ulong total = ulong(rows) * per_row;
        for (ulong item = thread_index; item < total; item += threads) {
            const ulong tap = item / per_row;
            const ulong rem = item % per_row;
            const ulong seg = rem / seg_width;
            const ulong offset = unit ? (rem % K_CHUNKS) * VEC : (rem % DP_DK);
            const ulong kh = head + (seg / (1 + DP_P)) * DP_NV;
            const ulong part = seg % (1 + DP_P);
            const ulong channel = (part == 0 ? q_channel(kh) : k_channel(part - 1, kh)) + offset;
            const long position = slot.stop + long(tap) - tap_prefix;
            const ulong to = tap * SEISMIC_WINDOW_STRIDE_1 + (unit ? channel : channel * SEISMIC_WINDOW_STRIDE_2);
            if (position < 0) {
                target_window.move_stored(to, source_window,
                    ulong(slot.taped + slot.stop + long(tap)) * SEISMIC_WINDOW_STRIDE_1
                        + (unit ? channel : channel * SEISMIC_WINDOW_STRIDE_2),
                    unit ? VEC : 1ul);
            } else {
                target_window.copy_stored(to, projection,
                    ulong(slot.lo + position) * SEISMIC_PROJECTION_STRIDE_0
                        + (unit ? channel : channel * SEISMIC_PROJECTION_STRIDE_1),
                    unit ? VEC : 1ul);
            }
        }
    }
}

} // namespace delta_product
