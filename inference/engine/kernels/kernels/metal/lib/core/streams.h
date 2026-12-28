// The hyper-connection streams' Metal helpers (streams.seismic): a row's
// S streams collapsed into one by per-stream weights, shared by
// `stream_collapse` and `stream_mix_sinkhorn`.
//
// This file is independent of any entry ABI: a caller passes its views'
// strides.

#include <seismic/element.h>

namespace streams {

// out[c] = sum_s carried[s] x[s, c] in stream order, for the row's columns
// c = first, first + step, .. below h: x's stream s, column c at
// s * stream_stride + c * column_stride, out column c at c * out_stride.
// When `MEAN` is true, each collapsed sum is divided by `float(S)` before
// storing.
template <uint S, bool MEAN = false, bool DUAL = false>
inline void collapse_impl(device const float *x, ulong stream_stride, ulong column_stride, thread const float *carried,
    thread const float *carried2, element::Out<element::F32> out, ulong out_stride, element::Out<element::F32> out2,
    ulong out2_stride, uint h, uint first, uint step) {
    const bool unit_out = DUAL ? (out_stride == 1ul && out2_stride == 1ul) : (out_stride == 1ul);
    if (column_stride == 1ul && unit_out) {
        const uint vecs = h / 4u;
        for (uint v = first; v < vecs; v += step) {
            const ulong base = ulong(v) * 4ul;
            float4 sum = float4(0.0f);
            float4 sum2 = float4(0.0f);
            for (uint stream = 0; stream < S; ++stream) {
                const float4 vx = element::F32::load4(x + ulong(stream) * stream_stride + base);
                sum += carried[stream] * vx;
                if constexpr (DUAL)
                    sum2 += carried2[stream] * vx;
            }
            if constexpr (MEAN)
                sum /= float(S);
            out.put4(base, sum);
            if constexpr (DUAL)
                out2.put4(base, sum2);
        }
        for (uint column = vecs * 4u + first; column < h; column += step) {
            float sum = 0.0f;
            float sum2 = 0.0f;
            for (uint stream = 0; stream < S; ++stream) {
                const float vx = x[ulong(stream) * stream_stride + ulong(column)];
                sum += carried[stream] * vx;
                if constexpr (DUAL)
                    sum2 += carried2[stream] * vx;
            }
            if constexpr (MEAN)
                sum /= float(S);
            out.put(ulong(column), sum);
            if constexpr (DUAL)
                out2.put(ulong(column), sum2);
        }
        return;
    }
    for (uint column = first; column < h; column += step) {
        float sum = 0.0f;
        float sum2 = 0.0f;
        for (uint stream = 0; stream < S; ++stream) {
            const float vx = x[ulong(stream) * stream_stride + ulong(column) * column_stride];
            sum += carried[stream] * vx;
            if constexpr (DUAL)
                sum2 += carried2[stream] * vx;
        }
        if constexpr (MEAN)
            sum /= float(S);
        out.put(ulong(column) * out_stride, sum);
        if constexpr (DUAL)
            out2.put(ulong(column) * out2_stride, sum2);
    }
}

template <uint S, bool MEAN = false>
inline void collapse(device const float *x, ulong stream_stride, ulong column_stride, thread const float *carried,
    element::Out<element::F32> out, ulong out_stride, uint h, uint first, uint step) {
    collapse_impl<S, MEAN, false>(x, stream_stride, column_stride, carried, nullptr, out, out_stride, out, out_stride,
        h, first, step);
}

// As above, by the weights `weights` holds, weight s at s * weight_stride.
template <uint S, bool MEAN = false>
inline void collapse(device const float *x, ulong stream_stride, ulong column_stride, device const float *weights,
    ulong weight_stride, element::Out<element::F32> out, ulong out_stride, uint h, uint first, uint step) {
    float carried[S];
    for (uint stream = 0; stream < S; ++stream)
        carried[stream] = weights[ulong(stream) * weight_stride];
    collapse_impl<S, MEAN, false>(x, stream_stride, column_stride, carried, nullptr, out, out_stride, out, out_stride,
        h, first, step);
}

// Single-pass dual collapse of `x` by `weights` into `out` and `weights2` into
// `out2`, reading each stream element once.
template <uint S>
inline void collapse_dual(device const float *x, ulong stream_stride, ulong column_stride, device const float *weights,
    ulong weight_stride, device const float *weights2, ulong weight2_stride, element::Out<element::F32> out,
    ulong out_stride, element::Out<element::F32> out2, ulong out2_stride, uint h, uint first, uint step) {
    float carried[S], carried2[S];
    for (uint stream = 0; stream < S; ++stream) {
        carried[stream] = weights[ulong(stream) * weight_stride];
        carried2[stream] = weights2[ulong(stream) * weight2_stride];
    }
    collapse_impl<S, false, true>(x, stream_stride, column_stride, carried, carried2, out, out_stride, out2,
        out2_stride, h, first, step);
}

} // namespace streams
