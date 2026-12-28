// The residual streams' collapse on CUDA (`streams.seismic`): a row's S
// streams summed column by column, each weighted by the row's weight for it,
// in stream order. Shared by `stream_collapse`, `stream_read_static`, and
// `stream_mix_sinkhorn`'s sublayer input.
//
// This file is independent of any entry ABI.

#pragma once

#include <seismic/element.cuh>

namespace streams {

namespace detail {

template <unsigned S, bool MEAN, bool WEIGHTED, bool DUAL = false>
__device__ __forceinline__ void collapse_with(const float *x, unsigned long long stream_stride,
                                              unsigned long long column_stride, const float *carried,
                                              const float *carried2, const element::Out<element::F32> &out,
                                              unsigned long long out_stride, const element::Out<element::F32> &out2,
                                              unsigned long long out2_stride, unsigned h, unsigned first,
                                              unsigned step) {
    typedef unsigned long long u64;
    const u64 out_align =
        DUAL ? (reinterpret_cast<u64>(out.stored()) | reinterpret_cast<u64>(out2.stored()))
             : reinterpret_cast<u64>(out.stored());
    const bool unit_out = DUAL ? (out_stride == 1ull && out2_stride == 1ull) : (out_stride == 1ull);
    if (column_stride == 1ull && unit_out &&
        ((reinterpret_cast<u64>(x) | out_align) & 15ull) == 0ull &&
        (S == 1u || (stream_stride & 3ull) == 0ull)) {
        const unsigned vecs = h / 4u;
        for (unsigned v = first; v < vecs; v += step) {
            const u64 base = (u64)v * 4ull;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float sum2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (unsigned stream = 0u; stream < S; ++stream) {
                const float4 vx = *reinterpret_cast<const float4 *>(x + (u64)stream * stream_stride + base);
                if constexpr (WEIGHTED) {
                    const float w = carried[stream];
                    sum[0] += w * vx.x;
                    sum[1] += w * vx.y;
                    sum[2] += w * vx.z;
                    sum[3] += w * vx.w;
                } else {
                    sum[0] += vx.x;
                    sum[1] += vx.y;
                    sum[2] += vx.z;
                    sum[3] += vx.w;
                }
                if constexpr (DUAL) {
                    const float w2 = carried2[stream];
                    sum2[0] += w2 * vx.x;
                    sum2[1] += w2 * vx.y;
                    sum2[2] += w2 * vx.z;
                    sum2[3] += w2 * vx.w;
                }
            }
            if constexpr (MEAN) {
                sum[0] = __fdiv_rn(sum[0], float(S));
                sum[1] = __fdiv_rn(sum[1], float(S));
                sum[2] = __fdiv_rn(sum[2], float(S));
                sum[3] = __fdiv_rn(sum[3], float(S));
            }
            out.put_span<4>(base, sum);
            if constexpr (DUAL)
                out2.put_span<4>(base, sum2);
        }
        for (unsigned column = vecs * 4u + first; column < h; column += step) {
            float sum = 0.0f;
            float sum2 = 0.0f;
#pragma unroll
            for (unsigned stream = 0u; stream < S; ++stream) {
                const float vx = x[(u64)stream * stream_stride + (u64)column];
                if constexpr (WEIGHTED) {
                    sum += carried[stream] * vx;
                } else {
                    sum += vx;
                }
                if constexpr (DUAL)
                    sum2 += carried2[stream] * vx;
            }
            if constexpr (MEAN)
                sum = __fdiv_rn(sum, float(S));
            out.put((u64)column, sum);
            if constexpr (DUAL)
                out2.put((u64)column, sum2);
        }
        return;
    }
    for (unsigned column = first; column < h; column += step) {
        float sum = 0.0f;
        float sum2 = 0.0f;
#pragma unroll
        for (unsigned stream = 0u; stream < S; ++stream) {
            const float vx = x[(u64)stream * stream_stride + (u64)column * column_stride];
            if constexpr (WEIGHTED) {
                sum += carried[stream] * vx;
            } else {
                sum += vx;
            }
            if constexpr (DUAL)
                sum2 += carried2[stream] * vx;
        }
        if constexpr (MEAN)
            sum = __fdiv_rn(sum, float(S));
        out.put((u64)column * out_stride, sum);
        if constexpr (DUAL)
            out2.put((u64)column * out2_stride, sum2);
    }
}

}  // namespace detail

// Row `x`'s S streams (`stream_stride` apart, columns `column_stride` apart)
// collapsed by the per-stream weights `carried` a thread holds into the h
// columns of `out` (`out_stride` apart): columns first, first + step, ..
// below h. When `MEAN` is true, each collapsed sum is divided by `float(S)`
// before storing.
template <unsigned S, bool MEAN = false>
__device__ __forceinline__ void collapse(const float *x, unsigned long long stream_stride,
                                         unsigned long long column_stride, const float (&carried)[S],
                                         const element::Out<element::F32> &out, unsigned long long out_stride,
                                         unsigned h, unsigned first, unsigned step) {
    detail::collapse_with<S, MEAN, true, false>(x, stream_stride, column_stride, carried, nullptr, out, out_stride,
                                                out, out_stride, h, first, step);
}

// As above, by the weights `weights` holds (`weight_stride` apart).
template <unsigned S, bool MEAN = false>
__device__ __forceinline__ void collapse(const float *x, unsigned long long stream_stride,
                                         unsigned long long column_stride, const float *weights,
                                         unsigned long long weight_stride, const element::Out<element::F32> &out,
                                         unsigned long long out_stride, unsigned h, unsigned first, unsigned step) {
    float carried[S];
#pragma unroll
    for (unsigned stream = 0u; stream < S; ++stream)
        carried[stream] = weights[(unsigned long long)stream * weight_stride];
    detail::collapse_with<S, MEAN, true, false>(x, stream_stride, column_stride, carried, nullptr, out, out_stride,
                                                out, out_stride, h, first, step);
}

// Single-pass dual collapse of `x` by `weights` into `out` and `weights2` into
// `out2`, reading each stream element once.
template <unsigned S>
__device__ __forceinline__ void collapse_dual(const float *x, unsigned long long stream_stride,
                                              unsigned long long column_stride, const float *weights,
                                              unsigned long long weight_stride, const float *weights2,
                                              unsigned long long weight2_stride,
                                              const element::Out<element::F32> &out, unsigned long long out_stride,
                                              const element::Out<element::F32> &out2, unsigned long long out2_stride,
                                              unsigned h, unsigned first, unsigned step) {
    float carried[S], carried2[S];
#pragma unroll
    for (unsigned stream = 0u; stream < S; ++stream) {
        carried[stream] = weights[(unsigned long long)stream * weight_stride];
        carried2[stream] = weights2[(unsigned long long)stream * weight2_stride];
    }
    detail::collapse_with<S, false, true, true>(x, stream_stride, column_stride, carried, carried2, out, out_stride,
                                                out2, out2_stride, h, first, step);
}

// As above, unweighted sum (or mean when `MEAN` is true) in stream order.
template <unsigned S, bool MEAN = false>
__device__ __forceinline__ void sum(const float *x, unsigned long long stream_stride, unsigned long long column_stride,
                                    const element::Out<element::F32> &out, unsigned long long out_stride, unsigned h,
                                    unsigned first, unsigned step) {
    detail::collapse_with<S, MEAN, false, false>(x, stream_stride, column_stride, nullptr, nullptr, out, out_stride,
                                                 out, out_stride, h, first, step);
}

}  // namespace streams
