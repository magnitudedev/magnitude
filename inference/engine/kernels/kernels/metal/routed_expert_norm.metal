// routed_expert_norm: per-expert RMSNorm over `[B, T, H]` rows in F32,
// writing `A(f32(rows[b, t, h]) * inverse * f32(norm[e, h]))` for `e = experts[b]`,
// or zeros when `e < 0 || e >= E`. One threadgroup of 256 threads per `(b, t)`.
// For unit-stride rows up to 8 float4 slots/thread (H <= 8192), Pass 1 caches
// the widened row in registers so Pass 2 avoids re-reading it.
#include "lib/core/activation.h"
#include "lib/core/reduce.h"
#include "lib/streaming/control.h"

typedef ELEMENT_OF(SEISMIC_ROWS) RowElem;
typedef ELEMENT_OF(SEISMIC_NORM) NormElem;
typedef ELEMENT_OF(SEISMIC_RESULT) ResultElem;

constant constexpr int CACHE_SLOTS = 8;
constant constexpr ulong STEP4 = 1024ul;

kernel void routed_expert_norm(
    device const uchar *rows [[buffer(SEISMIC_BUFFER_ROWS)]],
    device const int *experts [[buffer(SEISMIC_BUFFER_EXPERTS)]],
    device const int *used [[buffer(SEISMIC_BUFFER_USED)]],
    device const uchar *norm [[buffer(SEISMIC_BUFFER_NORM)]],
    device const int *map [[buffer(SEISMIC_BUFFER_MAP)]],
    device const int *step [[buffer(SEISMIC_BUFFER_STEP)]],
    SEISMIC_OUT_RESULT_PARAM(result_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const ulong b = group.y;
    const int used_blocks = used[0];
    if (used_blocks <= 0 || b >= ulong(used_blocks)) {
        return;
    }
    const int e = experts[b * SEISMIC_EXPERTS_STRIDE_0];
    if (SEISMIC_DIM_X > 0ul) {
        if (e < 0 || ulong(e) >= SEISMIC_DIM_X
            || streaming_held_input(map + ulong(e) * SEISMIC_MAP_STRIDE_0, SEISMIC_MAP_STRIDE_1,
                   streaming_step(step, SEISMIC_STEP_STRIDE_0)) == -1) {
            return;
        }
    }
    threadgroup float partials[8];
    const element::Out<ResultElem> result(result_cells);
    const ulong t = group.x;
    const ulong width = SEISMIC_DIM_H;
    const ulong width4 = width & ~3ul;
    const ulong base4 = ulong(thread_index) * 4ul;
    const ulong result_row = b * SEISMIC_RESULT_STRIDE_0 + t * SEISMIC_RESULT_STRIDE_1;
    if (e < 0 || ulong(e) >= SEISMIC_DIM_E) {
        if (SEISMIC_RESULT_STRIDE_2 == 1ul) {
            for (ulong i = base4; i < width4; i += STEP4) {
                result.put4(result_row + i, float4(0.0f));
            }
            for (ulong i = width4 + thread_index; i < width; i += 256u) {
                result.put(result_row + i, 0.0f);
            }
        } else {
            for (ulong i = thread_index; i < width; i += 256u) {
                result.put(result_row + i * SEISMIC_RESULT_STRIDE_2, 0.0f);
            }
        }
        return;
    }
    const float epsilon = as_type<float>(uint(SEISMIC_PARAM_EPSILON));
    const ulong row_offset = b * SEISMIC_ROWS_STRIDE_0 + t * SEISMIC_ROWS_STRIDE_1;
    const bool r_vec = SEISMIC_ROWS_STRIDE_2 == 1ul;
    const bool r_cache = r_vec && width <= STEP4 * ulong(CACHE_SLOTS);
    device const RowElem::storage *r_base = reinterpret_cast<device const RowElem::storage *>(rows) + row_offset;
    float4 r_buf[CACHE_SLOTS];
    float r_tail = 0.0f;
    float squares = 0.0f;
    if (r_cache) {
        #pragma unroll
        for (int k = 0; k < CACHE_SLOTS; ++k) {
            const ulong i = base4 + ulong(k) * STEP4;
            if (i < width4) {
                const float4 v = RowElem::load4(r_base + i);
                r_buf[k] = v;
                squares = metal::fma(v.x, v.x, squares);
                squares = metal::fma(v.y, v.y, squares);
                squares = metal::fma(v.z, v.z, squares);
                squares = metal::fma(v.w, v.w, squares);
            }
        }
        const ulong tail_i = width4 + thread_index;
        if (tail_i < width) {
            r_tail = RowElem::load(r_base[tail_i]);
            squares = metal::fma(r_tail, r_tail, squares);
        }
    } else if (r_vec) {
        for (ulong i = base4; i < width4; i += STEP4) {
            const float4 v = RowElem::load4(r_base + i);
            squares = metal::fma(v.x, v.x, squares);
            squares = metal::fma(v.y, v.y, squares);
            squares = metal::fma(v.z, v.z, squares);
            squares = metal::fma(v.w, v.w, squares);
        }
        for (ulong i = width4 + thread_index; i < width; i += 256u) {
            const float v = RowElem::load(r_base[i]);
            squares = metal::fma(v, v, squares);
        }
    } else {
        for (ulong i = thread_index; i < width; i += 256u) {
            const float v = element::at<RowElem>(rows, row_offset + i * SEISMIC_ROWS_STRIDE_2);
            squares = metal::fma(v, v, squares);
        }
    }
    const float total = reduce::group_sum<8>(squares, partials, sg, lane);
    const float inverse = metal::rsqrt(total / float(width) + epsilon);
    const ulong norm_offset = ulong(e) * SEISMIC_NORM_STRIDE_0;
    if (r_vec && SEISMIC_NORM_STRIDE_1 == 1ul && SEISMIC_RESULT_STRIDE_2 == 1ul) {
        device const NormElem::storage *n_base = reinterpret_cast<device const NormElem::storage *>(norm) + norm_offset;
        if (r_cache) {
            #pragma unroll
            for (int k = 0; k < CACHE_SLOTS; ++k) {
                const ulong i = base4 + ulong(k) * STEP4;
                if (i < width4) {
                    const float4 nv = NormElem::load4(n_base + i);
                    result.put4(result_row + i, (r_buf[k] * inverse) * nv);
                }
            }
            const ulong tail_i = width4 + thread_index;
            if (tail_i < width) {
                result.put(result_row + tail_i, r_tail * inverse * NormElem::load(n_base[tail_i]));
            }
        } else {
            for (ulong i = base4; i < width4; i += STEP4) {
                const float4 rv = RowElem::load4(r_base + i);
                const float4 nv = NormElem::load4(n_base + i);
                result.put4(result_row + i, (rv * inverse) * nv);
            }
            for (ulong i = width4 + thread_index; i < width; i += 256u) {
                const float rv = RowElem::load(r_base[i]);
                result.put(result_row + i, rv * inverse * NormElem::load(n_base[i]));
            }
        }
    } else {
        for (ulong i = thread_index; i < width; i += 256u) {
            const float rv = element::at<RowElem>(rows, row_offset + i * SEISMIC_ROWS_STRIDE_2);
            const float nv = element::at<NormElem>(norm, norm_offset + i * SEISMIC_NORM_STRIDE_1);
            result.put(result_row + i * SEISMIC_RESULT_STRIDE_2, rv * inverse * nv);
        }
    }
}
