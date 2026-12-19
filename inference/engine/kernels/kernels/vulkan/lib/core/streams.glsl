// The residual streams' collapse on Vulkan (`streams.seismic`): a row's S
// streams summed column by column, each weighted by the row's weight for it,
// in stream order. Shared by `stream_collapse` and `stream_mix_sinkhorn`'s
// sublayer input. The counterpart of `cuda/lib/core/streams.cuh`.
//
// This file is independent of any entry ABI. Addresses are bytes; strides are
// in F32 elements.

// The collapse loop of every form, stream s contributing TERM(s, v) (with v a
// `vec4` on the unit-stride aligned fast path and a `float` on the scalar tail
// and strided fallback). When `MEAN` is true, each collapsed sum is divided by
// `float(streams)` via `seismic_div_rn` before storing.
#define STREAMS_COLLAPSE(TERM, MEAN)                                                                            \
    if (column_stride == 1ul && result_stride == 1ul && (x & 15ul) == 0ul                                       \
        && (streams == 1u || (stream_stride & 3ul) == 0ul)) {                                                   \
        const uint vecs = h >> 2u;                                                                              \
        for (uint v = first; v < vecs; v += step) {                                                             \
            const uint64_t base = uint64_t(v) * 4ul;                                                            \
            vec4 sum = vec4(0.0);                                                                               \
            for (uint stream = 0u; stream < streams; ++stream) {                                                \
                const vec4 vx = element_vec4_at(x + (uint64_t(stream) * stream_stride + base) * 4ul);           \
                sum += TERM(stream, vx);                                                                        \
            }                                                                                                   \
            if (MEAN) {                                                                                         \
                const float denom = float(streams);                                                             \
                sum = vec4(seismic_div_rn(sum.x, denom), seismic_div_rn(sum.y, denom),                          \
                    seismic_div_rn(sum.z, denom), seismic_div_rn(sum.w, denom));                                \
            }                                                                                                   \
            out_put2(result, base, sum.x, sum.y);                                                               \
            out_put2(result, base + 2ul, sum.z, sum.w);                                                         \
        }                                                                                                       \
        for (uint column = (vecs << 2u) + first; column < h; column += step) {                                  \
            float sum = 0.0;                                                                                    \
            for (uint stream = 0u; stream < streams; ++stream) {                                                \
                const float vx = element_f32_at(x + (uint64_t(stream) * stream_stride + uint64_t(column)) * 4ul); \
                sum += TERM(stream, vx);                                                                        \
            }                                                                                                   \
            if (MEAN)                                                                                           \
                sum = seismic_div_rn(sum, float(streams));                                                      \
            out_put(result, uint64_t(column), sum);                                                             \
        }                                                                                                       \
        return;                                                                                                 \
    }                                                                                                           \
    for (uint column = first; column < h; column += step) {                                                     \
        float sum = 0.0;                                                                                        \
        for (uint stream = 0u; stream < streams; ++stream) {                                                    \
            const float vx = element_f32_at(                                                                    \
                x + (uint64_t(stream) * stream_stride + uint64_t(column) * column_stride) * 4ul);               \
            sum += TERM(stream, vx);                                                                            \
        }                                                                                                       \
        if (MEAN)                                                                                               \
            sum = seismic_div_rn(sum, float(streams));                                                          \
        out_put(result, uint64_t(column) * result_stride, sum);                                                 \
    }

// Row `x`'s `streams` streams (`stream_stride` apart, columns `column_stride`
// apart) collapsed by the per-stream weights `carried` an invocation holds (to
// 8 streams) into the h columns of `result` (`result_stride` apart), the
// invocations taking every `step`-th column from `first`.
void streams_collapse(uint64_t x, uint64_t stream_stride, uint64_t column_stride, const float carried[8],
    Out result, uint64_t result_stride, const uint streams, uint h, uint first, uint step) {
#define STREAMS_CARRIED_TERM(s, v) (carried[s] * (v))
    STREAMS_COLLAPSE(STREAMS_CARRIED_TERM, false)
#undef STREAMS_CARRIED_TERM
}

// As above, by the weights `weights` holds (`weight_stride` apart): hoists
// weights into registers for up to 8 streams, falling back to memory loads
// above 8.
void streams_collapse(uint64_t x, uint64_t stream_stride, uint64_t column_stride, uint64_t weights,
    uint64_t weight_stride, Out result, uint64_t result_stride, const uint streams, uint h, uint first,
    uint step) {
    if (streams <= 8u) {
        float carried[8];
        for (uint stream = 0u; stream < streams; ++stream)
            carried[stream] = element_f32_at(weights + uint64_t(stream) * weight_stride * 4ul);
        streams_collapse(x, stream_stride, column_stride, carried, result, result_stride, streams, h, first, step);
        return;
    }
#define STREAMS_STORED_TERM(s, v) (element_f32_at(weights + uint64_t(s) * weight_stride * 4ul) * (v))
    STREAMS_COLLAPSE(STREAMS_STORED_TERM, false)
#undef STREAMS_STORED_TERM
}

// As above, every stream at weight 1 divided by `streams`: the streams' mean
// in stream order, fused into one pass.
void streams_mean(uint64_t x, uint64_t stream_stride, uint64_t column_stride, Out result,
    uint64_t result_stride, const uint streams, uint h, uint first, uint step) {
#define STREAMS_UNIT_TERM(s, v) (v)
    STREAMS_COLLAPSE(STREAMS_UNIT_TERM, true)
#undef STREAMS_UNIT_TERM
}

// As above, unweighted sum in stream order (`S` already factored into inputs).
void streams_sum(uint64_t x, uint64_t stream_stride, uint64_t column_stride, Out result,
    uint64_t result_stride, const uint streams, uint h, uint first, uint step) {
#define STREAMS_UNIT_TERM(s, v) (v)
    STREAMS_COLLAPSE(STREAMS_UNIT_TERM, false)
#undef STREAMS_UNIT_TERM
}

// Single-pass dual collapse of `x` by `weights` into `result` and `weights2`
// into `result2`, using vectorized vec4 loads when unit-strided and aligned.
void streams_collapse_dual(uint64_t x, uint64_t stream_stride, uint64_t column_stride, uint64_t weights,
    uint64_t weight_stride, uint64_t weights2, uint64_t weight2_stride, Out result, uint64_t result_stride,
    Out result2, uint64_t result2_stride, const uint streams, uint h, uint first, uint step) {
    float w1[8], w2[8];
    const bool cached = streams <= 8u;
    if (cached) {
        for (uint stream = 0u; stream < streams; ++stream) {
            w1[stream] = element_f32_at(weights + uint64_t(stream) * weight_stride * 4ul);
            w2[stream] = element_f32_at(weights2 + uint64_t(stream) * weight2_stride * 4ul);
        }
    }
    if (column_stride == 1ul && result_stride == 1ul && result2_stride == 1ul && (x & 15ul) == 0ul
        && (streams == 1u || (stream_stride & 3ul) == 0ul)) {
        const uint vecs = h >> 2u;
        for (uint v = first; v < vecs; v += step) {
            const uint64_t base = uint64_t(v) * 4ul;
            vec4 sum1 = vec4(0.0);
            vec4 sum2 = vec4(0.0);
            for (uint stream = 0u; stream < streams; ++stream) {
                const vec4 vx = element_vec4_at(x + (uint64_t(stream) * stream_stride + base) * 4ul);
                const float c1 = cached ? w1[stream] : element_f32_at(weights + uint64_t(stream) * weight_stride * 4ul);
                const float c2 = cached ? w2[stream] : element_f32_at(weights2 + uint64_t(stream) * weight2_stride * 4ul);
                sum1 += c1 * vx;
                sum2 += c2 * vx;
            }
            out_put2(result, base, sum1.x, sum1.y);
            out_put2(result, base + 2ul, sum1.z, sum1.w);
            out_put2(result2, base, sum2.x, sum2.y);
            out_put2(result2, base + 2ul, sum2.z, sum2.w);
        }
        for (uint column = (vecs << 2u) + first; column < h; column += step) {
            float sum1 = 0.0;
            float sum2 = 0.0;
            for (uint stream = 0u; stream < streams; ++stream) {
                const float vx = element_f32_at(x + (uint64_t(stream) * stream_stride + uint64_t(column)) * 4ul);
                const float c1 = cached ? w1[stream] : element_f32_at(weights + uint64_t(stream) * weight_stride * 4ul);
                const float c2 = cached ? w2[stream] : element_f32_at(weights2 + uint64_t(stream) * weight2_stride * 4ul);
                sum1 += c1 * vx;
                sum2 += c2 * vx;
            }
            out_put(result, uint64_t(column), sum1);
            out_put(result2, uint64_t(column), sum2);
        }
        return;
    }
    for (uint column = first; column < h; column += step) {
        float sum1 = 0.0;
        float sum2 = 0.0;
        for (uint stream = 0u; stream < streams; ++stream) {
            const float vx = element_f32_at(
                x + (uint64_t(stream) * stream_stride + uint64_t(column) * column_stride) * 4ul);
            const float c1 = cached ? w1[stream] : element_f32_at(weights + uint64_t(stream) * weight_stride * 4ul);
            const float c2 = cached ? w2[stream] : element_f32_at(weights2 + uint64_t(stream) * weight2_stride * 4ul);
            sum1 += c1 * vx;
            sum2 += c2 * vx;
        }
        out_put(result, uint64_t(column) * result_stride, sum1);
        out_put(result2, uint64_t(column) * result2_stride, sum2);
    }
}

#undef STREAMS_COLLAPSE
