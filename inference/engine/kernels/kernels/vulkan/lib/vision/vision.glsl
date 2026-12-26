// Shared pieces of the vision tower entries (`vision_*` in vision.seismic).
// The counterpart of `metal/lib/vision/vision.h`. The projections run on the
// projection library's GEMM (`projection_gemm_accumulate` over dense weight
// rows, 64 x 64 tiles) with the vision epilogues below; the row norm, the 2D
// rotary embedding and the full (non-causal) attention are the
// vision-specific launches.
//
// Every dense operand is bound canonically (row-major, unit innermost
// stride). The residual stream (stem output, block input and output, merger
// input) and the image features are F32; the published intermediates are
// the activation A (bf16 or f16, passed as `act`: the stem has no A); bias
// and norm vectors are any dense element. Values are rounded to A exactly
// where the portable bodies (`vision.seismic`) publish them.
//
// The attention reads its operands as f16 (there is no bf16 cooperative
// matrix): the prepare launch publishes the A-rounded rotated queries and
// keys, and the values, as f16 rows [3][H][padded rows][W], zero past the
// last row, so every attention tile reads whole contiguous rows.
//
// This file is independent of any entry ABI.

// The projections' GEMM shape (`projection.glsl`): 64 x 64 tiles of 32 x 32
// sub-tiles, 128 invocations.
#define VISION_TILE_M 64u
#define VISION_TILE_N 64u
#define PROJECTION_GEMM_TM 64
#define PROJECTION_GEMM_TN 64
#define PROJECTION_GEMM_WM 32
#define PROJECTION_GEMM_WN 32
#include "../projection/projection.glsl"
#include "../projection/gemm.glsl"
#include "../core/rotary.glsl"
#include "../core/norm.glsl"
#include "../attention/flash.glsl"
#include "../core/precise.glsl"

// Output columns per attention pass (`lib/attention/flash.glsl`).
#define VISION_WINDOW FLASH_WINDOW
// Shared bytes of a vision GEMM launch: (TM + TN) * 80.
#define VISION_GEMM_SHARED 10240u
// Query rows of one attention workgroup (16 per subgroup).
#define VISION_ATTEND_ROWS 64u
#define VISION_INF uintBitsToFloat(0x7f800000u)

// ---------------------------------------------------------------------------
// Scalar activation. All transcendental activations share a single
// `precise_exp` call so `inline_calls = true` drivers (Mesa ANV/RADV, Adreno)
// never multiply `precise_exp` across every activation branch (Issue #724).

float vision_activate(int code, float value) {
    if (code == 4) {
        const float positive = max(value, 0.0);
        return positive * positive;
    }
    float z = 0.0;
    float t = 0.0;
    float exp_arg;
    if (code == 1) {
        const float argument = 0.7978845608028654 * (value + 0.044715 * value * value * value);
        exp_arg = -2.0 * argument;
    } else if (code == 2) {
        // erf (the complementary form's Chebyshev fit, Numerical Recipes `erfcc`,
        // |error| < 1.2e-7).
        z = abs(value * 0.7071067811865476);
        t = seismic_div_rn(1.0, 1.0 + 0.5 * z);
        exp_arg = -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196
            + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587
            + t * (-0.82215223 + t * 0.17087277))))))));
    } else if (code == 3) {
        exp_arg = -1.702 * value;
    } else {
        exp_arg = -value;
    }
    const float e = precise_exp(exp_arg);
    if (code == 1) {
        const float hyperbolic = seismic_div_rn(2.0, 1.0 + e) - 1.0;
        return 0.5 * value * (1.0 + hyperbolic);
    }
    if (code == 2) {
        const float r = t * e;
        const float erf_val = (value * 0.7071067811865476) >= 0.0 ? 1.0 - r : r - 1.0;
        return 0.5 * value * (1.0 + erf_val);
    }
    return seismic_div_rn(value, 1.0 + e);
}

// ---------------------------------------------------------------------------
// GEMM epilogues (kept separate for Linear vs Stem so neither shader pulls in
// the other's loads or activations, and driven by a non-unrolled pair loop in
// `VISION_GEMM_EACH_PAIR` so `inline_calls = true` drivers never duplicate the
// epilogue 16x across the 32 x 32 sub-tile; Issue #724).
//   Linear  the projection is acc, plus bias[n] when `biased`, clamped to
//           [minimum, maximum] when `clamped`; with `activation` nonzero
//           y = Y(act(projection)); with a gate (A rows, 0: none)
//           y = Y(projection · gate[m, n]), rounded once; otherwise
//           y = Y(projection), plus residual[m, n] (F32) when bound
//   Stem    y = ((partial[m, n] when bound) + acc [+ bias[n]]) + blended,
//           F32, with blended the four table corners times their
//           coefficients summed in order (zero without a table)

struct vision_linear_out {
    int act;                // ELEMENT_* of A
    int activation;         // 0, 1 tanh GELU, 2 erf GELU, 3 quick GELU, 4 squared ReLU, 5 SiLU
    Out y;
    uint64_t y0;            // row stride of y, in elements
    uint64_t bias;
    int bias_kind;
    uint64_t residual;      // F32 rows
    uint64_t residual0;     // their row stride, in elements
    uint64_t gate;          // A rows
    uint64_t gate0;         // their row stride, in elements
    float minimum;
    float maximum;
};

struct vision_stem_out {
    Out y;
    uint64_t y0;            // row stride of y, in elements
    uint64_t bias;
    int bias_kind;
    uint64_t partial;       // F32 partial
    uint64_t columns;       // row stride of partial and table, in elements
    uint64_t table;         // position table [L, columns], or 0
    int table_kind;
    uint64_t indices;       // [M, 4] i32
    uint64_t coefficients;  // [M, 4] F32
};

vec2 vision_load2(const int kind, uint64_t base, uint64_t index) {
    if (kind == ELEMENT_F32) {
        const uint64_t address = base + index * 4ul;
        if ((address & 7ul) == 0ul)
            return uintBitsToFloat(element_uvec2_at(address));
    } else {
        const uint64_t address = base + index * 2ul;
        if ((address & 3ul) == 0ul)
            return element_unpack2(kind, element_u32_at(address));
    }
    return vec2(element_at(kind, base, index), element_at(kind, base, index + 1ul));
}

vec4 vision_load4(const int kind, uint64_t base, uint64_t index) {
    if (kind == ELEMENT_F32) {
        const uint64_t address = base + index * 4ul;
        if ((address & 15ul) == 0ul)
            return element_vec4_at(address);
    } else {
        const uint64_t address = base + index * 2ul;
        if ((address & 7ul) == 0ul) {
            const uvec2 raw = element_uvec2_at(address);
            return vec4(element_unpack2(kind, raw.x), element_unpack2(kind, raw.y));
        }
    }
    return vec4(element_at(kind, base, index), element_at(kind, base, index + 1ul),
        element_at(kind, base, index + 2ul), element_at(kind, base, index + 3ul));
}

ivec4 vision_load_ivec4(uint64_t address) {
    if ((address & 15ul) == 0ul)
        return ivec4(element_uvec4_at(address));
    return ivec4(element_i32_at(address), element_i32_at(address + 4ul),
        element_i32_at(address + 8ul), element_i32_at(address + 12ul));
}

vec4 vision_load_vec4(uint64_t address) {
    if ((address & 15ul) == 0ul)
        return element_vec4_at(address);
    return vec4(element_f32_at(address), element_f32_at(address + 4ul),
        element_f32_at(address + 8ul), element_f32_at(address + 12ul));
}

// Publish one or two adjacent columns (`paired == true` writes `(n, n + 1)`,
// `paired == false` writes `n` alone) of a `vision_linear` tile using a single
// activation site so `inline_calls = true` keeps only one `vision_activate`.
void vision_linear_store(vision_linear_out out_, const bool biased, const bool has_residual,
    const bool has_gate, const bool clamped, uint m, uint n, bool paired, float first, float second) {
    const uint64_t at = uint64_t(m) * out_.y0 + n;
    vec2 projected = vec2(first, second);
    if (biased) {
        if (paired)
            projected = projected + vision_load2(out_.bias_kind, out_.bias, uint64_t(n));
        else
            projected.x = projected.x + element_at(out_.bias_kind, out_.bias, n);
    }
    if (clamped)
        projected = min(max(projected, vec2(out_.minimum)), vec2(out_.maximum));
    vec2 published = projected;
    if (out_.activation != 0) {
        const uint count = paired ? 2u : 1u;
        for (uint e = 0u; e < count; ++e) {
            const float val = e == 0u ? projected.x : projected.y;
            const float act = vision_activate(out_.activation, val);
            if (e == 0u)
                published.x = act;
            else
                published.y = act;
        }
    } else if (has_gate) {
        const uint64_t g_at = uint64_t(m) * out_.gate0 + n;
        if (paired)
            published = projected * vision_load2(out_.act, out_.gate, g_at);
        else
            published.x = projected.x * element_at(out_.act, out_.gate, g_at);
    } else if (has_residual) {
        const uint64_t r_at = uint64_t(m) * out_.residual0 + n;
        if (paired)
            published = vision_load2(ELEMENT_F32, out_.residual, r_at) + projected;
        else
            published.x = element_f32_at(out_.residual + r_at * 4ul) + projected.x;
    }
    if (paired)
        out_put2(out_.y, at, published.x, published.y);
    else
        out_put(out_.y, at, published.x);
}

// Publish one or two adjacent columns of a `vision_patch_stem` tile.
void vision_stem_store(vision_stem_out out_, const bool biased, const bool has_partial,
    const bool has_table, uint m, uint n, bool paired, float first, float second) {
    const uint64_t at = uint64_t(m) * out_.y0 + n;
    vec2 projected = vec2(first, second);
    if (has_partial) {
        const uint64_t r_at = uint64_t(m) * out_.columns + n;
        if (paired)
            projected = vision_load2(ELEMENT_F32, out_.partial, r_at) + projected;
        else
            projected.x = element_f32_at(out_.partial + r_at * 4ul) + projected.x;
    }
    if (biased) {
        if (paired)
            projected = projected + vision_load2(out_.bias_kind, out_.bias, uint64_t(n));
        else
            projected.x = projected.x + element_at(out_.bias_kind, out_.bias, n);
    }
    vec2 blended = vec2(0.0);
    if (has_table) {
        const ivec4 idx = vision_load_ivec4(out_.indices + uint64_t(m) * 16ul);
        const vec4 coef = vision_load_vec4(out_.coefficients + uint64_t(m) * 16ul);
        for (uint i = 0u; i < 4u; ++i) {
            const int row_i = i == 0u ? idx.x : i == 1u ? idx.y : i == 2u ? idx.z : idx.w;
            const float c_i = i == 0u ? coef.x : i == 1u ? coef.y : i == 2u ? coef.z : coef.w;
            const uint64_t t_at = uint64_t(row_i) * out_.columns + n;
            if (paired) {
                const vec2 t = vision_load2(out_.table_kind, out_.table, t_at);
                blended += t * c_i;
            } else {
                blended.x += element_at(out_.table_kind, out_.table, t_at) * c_i;
            }
        }
    }
    if (paired)
        out_put2(out_.y, at, projected.x + blended.x, projected.y + blended.y);
    else
        out_put(out_.y, at, projected.x + blended.x);
}

// Non-unrolled pair traversal over the 32 x 32 sub-tile accumulators
// (`PROJECTION_GEMM_WM == 32`, `PROJECTION_GEMM_WN == 32`): every accumulator
// array access stays strictly constant-indexed (no dynamic register-file or
// cooperative-matrix indexing), while the epilogue body is emitted once rather
// than 16x (Issue #724).
#if SEISMIC_HAS_MATRIX
#define VISION_GEMM_EACH_PAIR(C_VAR, ROW_VAR, COL_VAR, BODY) \
    do { \
        const uint _vg_scratch = 256u * SEISMIC_SUBGROUP; \
        const uint _vg_row0 = projection_gemm_row0(); \
        const uint _vg_col0 = projection_gemm_column0(); \
        const uint _vg_fn = PROJECTION_WN / 16u; \
        for (uint _vg_f = 0u; _vg_f < PROJECTION_GEMM_ACCUMULATORS; ++_vg_f) { \
            subgroupBarrier(); \
            if (_vg_f == 0u) \
                coopMatStore(projection_gemm_c[0], seismic_shared_f32, _vg_scratch, 16u, \
                    gl_CooperativeMatrixLayoutRowMajor); \
            else if (_vg_f == 1u) \
                coopMatStore(projection_gemm_c[1], seismic_shared_f32, _vg_scratch, 16u, \
                    gl_CooperativeMatrixLayoutRowMajor); \
            else if (_vg_f == 2u) \
                coopMatStore(projection_gemm_c[2], seismic_shared_f32, _vg_scratch, 16u, \
                    gl_CooperativeMatrixLayoutRowMajor); \
            else \
                coopMatStore(projection_gemm_c[3], seismic_shared_f32, _vg_scratch, 16u, \
                    gl_CooperativeMatrixLayoutRowMajor); \
            subgroupMemoryBarrierShared(); \
            subgroupBarrier(); \
            const float _vg_scale = (_vg_f / _vg_fn) == 0u \
                ? projection_gemm_scale[0] : projection_gemm_scale[1]; \
            const uint _vg_fi = _vg_f / _vg_fn; \
            const uint _vg_fj = _vg_f % _vg_fn; \
            for (uint _vg_p = 0u; _vg_p < 4u; ++_vg_p) { \
                const uint _vg_pair = 4u * SEISMIC_LANE + _vg_p; \
                const vec2 C_VAR = _vg_scale \
                    * vec2(seismic_shared_f32[_vg_scratch + 2u * _vg_pair], \
                           seismic_shared_f32[_vg_scratch + 2u * _vg_pair + 1u]); \
                const uint ROW_VAR = _vg_row0 + 16u * _vg_fi + _vg_pair / 8u; \
                const uint COL_VAR = _vg_col0 + 16u * _vg_fj + 2u * (_vg_pair % 8u); \
                BODY \
            } \
        } \
    } while (false)
#else
vec2 vision_plain_pair(uint q) {
    const uint s_idx = q >> 2u;
    const float sc = s_idx == 0u ? projection_gemm_scale[0]
                   : s_idx == 1u ? projection_gemm_scale[1]
                   : s_idx == 2u ? projection_gemm_scale[2]
                                 : projection_gemm_scale[3];
    vec2 raw;
    switch (q) {
        case 0u: raw = vec2(projection_gemm_c[0], projection_gemm_c[1]); break;
        case 1u: raw = vec2(projection_gemm_c[2], projection_gemm_c[3]); break;
        case 2u: raw = vec2(projection_gemm_c[4], projection_gemm_c[5]); break;
        case 3u: raw = vec2(projection_gemm_c[6], projection_gemm_c[7]); break;
        case 4u: raw = vec2(projection_gemm_c[8], projection_gemm_c[9]); break;
        case 5u: raw = vec2(projection_gemm_c[10], projection_gemm_c[11]); break;
        case 6u: raw = vec2(projection_gemm_c[12], projection_gemm_c[13]); break;
        case 7u: raw = vec2(projection_gemm_c[14], projection_gemm_c[15]); break;
        case 8u: raw = vec2(projection_gemm_c[16], projection_gemm_c[17]); break;
        case 9u: raw = vec2(projection_gemm_c[18], projection_gemm_c[19]); break;
        case 10u: raw = vec2(projection_gemm_c[20], projection_gemm_c[21]); break;
        case 11u: raw = vec2(projection_gemm_c[22], projection_gemm_c[23]); break;
        case 12u: raw = vec2(projection_gemm_c[24], projection_gemm_c[25]); break;
        case 13u: raw = vec2(projection_gemm_c[26], projection_gemm_c[27]); break;
        case 14u: raw = vec2(projection_gemm_c[28], projection_gemm_c[29]); break;
        default: raw = vec2(projection_gemm_c[30], projection_gemm_c[31]); break;
    }
    return sc * raw;
}
#define VISION_GEMM_EACH_PAIR(C_VAR, ROW_VAR, COL_VAR, BODY) \
    do { \
        const uint _vg_lane = SEISMIC_LANE; \
        const uint _vg_row0 = projection_gemm_row0(); \
        const uint _vg_col0 = projection_gemm_column0(); \
        for (uint _vg_q = 0u; _vg_q < PROJECTION_GEMM_PAIRS; ++_vg_q) { \
            const vec2 C_VAR = vision_plain_pair(_vg_q); \
            const uint ROW_VAR = _vg_row0 + (_vg_lane / 4u) + 8u * (_vg_q / 4u); \
            const uint COL_VAR = _vg_col0 + 2u * (_vg_lane % 4u) + 8u * (_vg_q % 4u); \
            BODY \
        } \
    } while (false)
#endif

// One 64 x 64 GEMM tile of `vision_linear`: output rows tm_index * 64 ..,
// weight rows tn_index * 64 .. of `w` (N = rows, K = k).
void vision_linear_gemm(const int wk, projection_prologue in_, vision_linear_out out_,
    const bool biased, const bool has_residual, const bool has_gate, const bool clamped,
    projection_weights w, uint m_rows, uint rows, uint k, uint tm_index, uint tn_index) {
    const uint first = tn_index * VISION_TILE_N;
    projection_gemm_accumulate(wk, wk, false, in_, w, w, first, rows, tm_index * VISION_TILE_M, m_rows, k, 0u,
        (k + PROJECTION_GEMM_K - 1u) / PROJECTION_GEMM_K, m_rows);
    VISION_GEMM_EACH_PAIR(c, pr, pc, {
        const uint m = tm_index * VISION_TILE_M + pr;
        const uint n = first + pc;
        if (m < m_rows && n < rows)
            vision_linear_store(out_, biased, has_residual, has_gate, clamped, m, n, n + 1u < rows, c.x, c.y);
    });
}

// One 64 x 64 GEMM tile of `vision_patch_stem`: output rows tm_index * 64 ..,
// weight rows tn_index * 64 .. of `w` (N = rows, K = k).
void vision_stem_gemm(const int wk, projection_prologue in_, vision_stem_out out_,
    const bool biased, const bool has_partial, const bool has_table,
    projection_weights w, uint m_rows, uint rows, uint k, uint tm_index, uint tn_index) {
    const uint first = tn_index * VISION_TILE_N;
    projection_gemm_accumulate(wk, wk, false, in_, w, w, first, rows, tm_index * VISION_TILE_M, m_rows, k, 0u,
        (k + PROJECTION_GEMM_K - 1u) / PROJECTION_GEMM_K, m_rows);
    VISION_GEMM_EACH_PAIR(c, pr, pc, {
        const uint m = tm_index * VISION_TILE_M + pr;
        const uint n = first + pc;
        if (m < m_rows && n < rows)
            vision_stem_store(out_, biased, has_partial, has_table, m, n, n + 1u < rows, c.x, c.y);
    });
}

// Dense weight rows of a row-major matrix of `rows` (its slot's,
// <seismic/packets.glsl>).
projection_weights vision_weights(uint64_t base, packets_rows16 rows, uint k) {
    return projection_weights(base, rows, k, 0ul, 1ul, 0u);
}

void vision_norm_publish4(Out out_, uint64_t stride, const bool weighted, uint64_t weight, const int weight_kind,
    const bool biased, uint64_t bias, const int bias_kind, uint i, vec4 xv, float mean, float inverse,
    int activation) {
    const vec4 wv = weighted ? vision_load4(weight_kind, weight, uint64_t(i)) : vec4(0.0);
    const vec4 bv = biased ? vision_load4(bias_kind, bias, uint64_t(i)) : vec4(0.0);
    vec4 yv;
    yv.x = norm_apply(xv.x - mean, inverse, weighted, wv.x, biased, bv.x);
    yv.y = norm_apply(xv.y - mean, inverse, weighted, wv.y, biased, bv.y);
    yv.z = norm_apply(xv.z - mean, inverse, weighted, wv.z, biased, bv.z);
    yv.w = norm_apply(xv.w - mean, inverse, weighted, wv.w, biased, bv.w);
    if (activation != 0) {
        for (uint c = 0u; c < 4u; ++c) {
            const float val = c == 0u ? yv.x : c == 1u ? yv.y : c == 2u ? yv.z : yv.w;
            const float act = vision_activate(activation, val);
            if (c == 0u) yv.x = act;
            else if (c == 1u) yv.y = act;
            else if (c == 2u) yv.z = act;
            else yv.w = act;
        }
    }
    if (stride == 1ul) {
        out_put2(out_, uint64_t(i), yv.x, yv.y);
        out_put2(out_, uint64_t(i + 2u), yv.z, yv.w);
    } else {
        out_put(out_, uint64_t(i) * stride, yv.x);
        out_put(out_, uint64_t(i + 1u) * stride, yv.y);
        out_put(out_, uint64_t(i + 2u) * stride, yv.z);
        out_put(out_, uint64_t(i + 3u) * stride, yv.w);
    }
}

void vision_norm_publish1(Out out_, uint64_t stride, const bool weighted, uint64_t weight, const int weight_kind,
    const bool biased, uint64_t bias, const int bias_kind, uint i, float xv, float mean, float inverse,
    int activation) {
    const float w = weighted ? element_at(weight_kind, weight, i) : 0.0;
    const float b = biased ? element_at(bias_kind, bias, i) : 0.0;
    const float normalized = norm_apply(xv - mean, inverse, weighted, w, biased, b);
    out_put(out_, uint64_t(i) * stride, activation != 0 ? vision_activate(activation, normalized) : normalized);
}

// ---------------------------------------------------------------------------
// Norm of one F32 row of `width` values by the whole workgroup: `norm_*`'s
// two-pass statistics, centered (a layer norm) or not (the mean taken as 0, a
// root-mean-square norm), out[i * stride] = Y(centered * inverse [* weight]
// [+ bias]), the statistics spread by `SEISMIC_THREAD`, as their group sums
// need. Shared: one float per subgroup at float 0.
void vision_row_norm(uint64_t x, Out out_, uint64_t stride, const bool weighted, uint64_t weight,
    const int weight_kind, const bool biased, uint64_t bias, const int bias_kind, uint width, bool centered,
    float epsilon, int activation) {
    const uint tid = SEISMIC_THREAD;
    if ((x & 15ul) == 0ul && (width & 3u) == 0u) {
        const uint vecs = width / 4u;
        vec4 cached[2];
        float mean = 0.0;
        float squares = 0.0;
        if (centered) {
            float sum = 0.0;
            [[unroll]] for (uint slot = 0u; slot < 2u; ++slot) {
                const uint v = tid + slot * gl_WorkGroupSize.x;
                if (v < vecs) {
                    const vec4 xv = element_vec4_at(x + uint64_t(v) * 16ul);
                    cached[slot] = xv;
                    sum += (xv.x + xv.y) + (xv.z + xv.w);
                }
            }
            seismic_strided_from(uint, v, 2u * gl_WorkGroupSize.x, tid, vecs, gl_WorkGroupSize.x) {
                const vec4 xv = element_vec4_at(x + uint64_t(v) * 16ul);
                sum += (xv.x + xv.y) + (xv.z + xv.w);
            }
            mean = norm_mean(reduce_group_sum(sum, 0u), width);
            [[unroll]] for (uint slot = 0u; slot < 2u; ++slot) {
                const uint v = tid + slot * gl_WorkGroupSize.x;
                if (v < vecs) {
                    const vec4 cv = cached[slot] - mean;
                    squares = norm_square(cv.x, squares);
                    squares = norm_square(cv.y, squares);
                    squares = norm_square(cv.z, squares);
                    squares = norm_square(cv.w, squares);
                }
            }
        } else {
            [[unroll]] for (uint slot = 0u; slot < 2u; ++slot) {
                const uint v = tid + slot * gl_WorkGroupSize.x;
                if (v < vecs) {
                    const vec4 xv = element_vec4_at(x + uint64_t(v) * 16ul);
                    cached[slot] = xv;
                    squares = norm_square(xv.x, squares);
                    squares = norm_square(xv.y, squares);
                    squares = norm_square(xv.z, squares);
                    squares = norm_square(xv.w, squares);
                }
            }
        }
        seismic_strided_from(uint, v, 2u * gl_WorkGroupSize.x, tid, vecs, gl_WorkGroupSize.x) {
            const vec4 cv = element_vec4_at(x + uint64_t(v) * 16ul) - mean;
            squares = norm_square(cv.x, squares);
            squares = norm_square(cv.y, squares);
            squares = norm_square(cv.z, squares);
            squares = norm_square(cv.w, squares);
        }
        const float inverse = norm_inverse(reduce_group_sum(squares, 0u), width, epsilon);
        for (uint v = tid, slot = 0u; v < vecs; v += gl_WorkGroupSize.x, ++slot) {
            const vec4 xv = slot == 0u ? cached[0]
                          : slot == 1u ? cached[1]
                                       : element_vec4_at(x + uint64_t(v) * 16ul);
            vision_norm_publish4(out_, stride, weighted, weight, weight_kind, biased, bias, bias_kind,
                v * 4u, xv, mean, inverse, activation);
        }
        return;
    }

    float cached[8];
    float mean = 0.0;
    float squares = 0.0;
    if (centered) {
        float sum = 0.0;
        [[unroll]] for (uint slot = 0u; slot < 8u; ++slot) {
            const uint i = tid + slot * gl_WorkGroupSize.x;
            if (i < width) {
                const float xv = element_f32_at(x + uint64_t(i) * 4ul);
                cached[slot] = xv;
                sum += xv;
            }
        }
        seismic_strided_from(uint, i, 8u * gl_WorkGroupSize.x, tid, width, gl_WorkGroupSize.x)
            sum += element_f32_at(x + uint64_t(i) * 4ul);
        mean = norm_mean(reduce_group_sum(sum, 0u), width);
        [[unroll]] for (uint slot = 0u; slot < 8u; ++slot) {
            const uint i = tid + slot * gl_WorkGroupSize.x;
            if (i < width)
                squares = norm_square(cached[slot] - mean, squares);
        }
    } else {
        [[unroll]] for (uint slot = 0u; slot < 8u; ++slot) {
            const uint i = tid + slot * gl_WorkGroupSize.x;
            if (i < width) {
                const float xv = element_f32_at(x + uint64_t(i) * 4ul);
                cached[slot] = xv;
                squares = norm_square(xv, squares);
            }
        }
    }
    seismic_strided_from(uint, i, 8u * gl_WorkGroupSize.x, tid, width, gl_WorkGroupSize.x)
        squares = norm_square(element_f32_at(x + uint64_t(i) * 4ul) - mean, squares);
    const float inverse = norm_inverse(reduce_group_sum(squares, 0u), width, epsilon);
    for (uint i = tid, slot = 0u; i < width; i += gl_WorkGroupSize.x, ++slot) {
        const float xv = slot == 0u ? cached[0]
                       : slot == 1u ? cached[1]
                       : slot == 2u ? cached[2]
                       : slot == 3u ? cached[3]
                       : slot == 4u ? cached[4]
                       : slot == 5u ? cached[5]
                       : slot == 6u ? cached[6]
                       : slot == 7u ? cached[7]
                                    : element_f32_at(x + uint64_t(i) * 4ul);
        vision_norm_publish1(out_, stride, weighted, weight, weight_kind, biased, bias, bias_kind,
            i, xv, mean, inverse, activation);
    }
}

// ---------------------------------------------------------------------------
// One attention operand head row of width w = 4P, prepared by one subgroup
// (lane l owns columns l, l + 32, ...): RMS-normalized (`head_norm`:
// x · rsqrt(Σx² / w + epsilon) · norm[i], `norm` 0: unit weights) when
// `normed`, then, when `rotated`, the 2D rotary embedding: column i < 2P
// pairs with i + 2P; pair p = i % 2P turns by coordinates[p / P] ·
// base^(-(p % P) / P), `log_base` = ln(base). Values are rounded to A, then
// published as f16 at `target`, zero from column w to wp.
float vision_head_value(const int act, uint64_t source, bool normed, uint64_t norm, float inverse, uint i) {
    const float x = element_at(act, source, i);
    return normed ? (norm != 0ul ? x * inverse * element_f32_at(norm + uint64_t(i) * 4ul) : x * inverse) : x;
}

void vision_prepare_head(const int act, uint64_t source, uint64_t target, bool live, bool normed, uint64_t norm,
    float epsilon, bool rotated, uint64_t coordinates, float log_base, const uint w, const uint wp) {
    const uint lane = SEISMIC_LANE;
    const uint p = w / 4u;
    float inverse = 1.0;
    // The norm's sum is taken wherever a hardware subgroup holds a normed
    // row (its two logical subgroups on 64 lanes may hold rows of different
    // planes); a row without one keeps 1.
    bool summing;
    if (seismic_steer(summing, normed)) {
        float squares = 0.0;
        seismic_strided(uint, i, lane, w, 32u) {
            const float x = element_at(act, source, i);
            squares += x * x;
        }
        const float total = seismic_subgroup_sum_f32(squares);
        if (summing)
            inverse = inversesqrt(seismic_div_rn(total, float(w)) + epsilon);
    }
    if (!live)
        return;
    for (uint i = lane; i < w; i += 32u) {
        float x = vision_head_value(act, source, normed, norm, inverse, i);
        if (rotated) {
            const uint pair = i % (2u * p);
            const uint axis = pair / p;
            const float abs_log_base = abs(log_base);
            const float shift = (log_base < 0.0 && axis == 1u) ? 0.5 : 0.0;
            const float frequency = precise_exp(seismic_div_rn(-abs_log_base * (float(pair % p) + shift), float(p)));
            const float angle = float(element_i32_at(coordinates + uint64_t(axis) * 4ul)) * frequency;
            float c;
            const float s = rotary_sincos(angle, c);
            const float partner = vision_head_value(act, source, normed, norm, inverse, i < 2u * p ? i + 2u * p : i - 2u * p);
            x = i < 2u * p ? x * c - partner * s : x * c + partner * s;
        }
        element_put(ELEMENT_F16, target, i, element_round(act, x));
    }
    for (uint i = w + lane; i < wp; i += 32u)
        element_put(ELEMENT_F16, target, i, 0.0);
}

// ---------------------------------------------------------------------------
// Non-causal attention of one head: workgroup (tile of VISION_ATTEND_ROWS
// query rows, head), 16 query rows per subgroup, keys streamed in
// FLASH_KEYS-row tiles, one online-softmax pass of `lib/attention/flash.glsl`
// per VISION_WINDOW output columns. `operands` are the f16 rows
// [heads + 2 * (heads / group)][padded][wp]: the query, then key, then value
// head rows (zero past the head width w), query head h reading key and value
// head h / group; the output row r of
// head h is A at out_[r * heads * w + h * w ..], rounded from F32. Scores
// are scaled by `score_scale`. Without `spans` (0) every row attends to every
// row; with them row r attends to rows [spans[2r], spans[2r + 1]), the
// workgroup walking the union of its rows' spans. Shared: the K/V tile
// (FLASH_KEYS x (wp + 8) f16), then FLASH_SCRATCH_FLOATS floats per subgroup.
void vision_attend(const int act, uint64_t operands, Out out_, uint rows, uint padded, uint heads,
    const uint group, const uint w, const uint wp, float score_scale, bool has_spans, uint64_t spans, uint tile,
    uint head) {
    const uint lane = SEISMIC_LANE;
    const uint64_t head_bytes = uint64_t(padded) * wp * 2ul;   // bytes of one head's rows
    const uint64_t head_rows = uint64_t(head) * head_bytes;
    const uint64_t keys = operands + uint64_t(heads + head / group) * head_bytes;
    const uint64_t values = keys + uint64_t(heads / group) * head_bytes;
    const uint block_row = tile * VISION_ATTEND_ROWS + 16u * SEISMIC_SUBGROUP;
    const uint64_t block_queries = operands + head_rows + uint64_t(block_row) * wp * 2ul;
    const uint scratch = (FLASH_KEYS * flash_pitch(wp)) / 2u + SEISMIC_SUBGROUP * FLASH_SCRATCH_FLOATS;
    const float scale = score_scale * 1.4426950408889634;

    // The keys of this lane's row, and the keys the workgroup walks. Every
    // row in [tile * VISION_ATTEND_ROWS, min(tile * VISION_ATTEND_ROWS +
    // VISION_ATTEND_ROWS, rows)) is held by at least one lane, so reducing
    // the lanes' own bounds yields the tile's union with zero extra loads.
    uint row_first = 0u, row_end = rows, walk_first = 0u, walk_end = rows;
    if (has_spans) {
        const uint span_row = min(block_row + lane % 16u, rows - 1u);
        const uint64_t span_addr = spans + uint64_t(span_row) * 8ul;
        if ((span_addr & 7ul) == 0ul) {
            const uvec2 span = element_uvec2_at(span_addr);
            row_first = span.x;
            row_end = span.y;
        } else {
            row_first = uint(element_i32_at(span_addr));
            row_end = uint(element_i32_at(span_addr + 4ul));
        }
        const uint sg_first = seismic_redux_min_u32(row_first);
        const uint sg_end = seismic_redux_max_u32(row_end);
        if (lane == 0u) {
            seismic_shared_u32[SEISMIC_SUBGROUP] = sg_first;
            seismic_shared_u32[SEISMIC_SUBGROUPS + SEISMIC_SUBGROUP] = sg_end;
        }
        barrier();
        walk_first = seismic_shared_u32[0u];
        walk_end = seismic_shared_u32[SEISMIC_SUBGROUPS];
        for (uint s = 1u; s < SEISMIC_SUBGROUPS; ++s) {
            walk_first = min(walk_first, seismic_shared_u32[s]);
            walk_end = max(walk_end, seismic_shared_u32[SEISMIC_SUBGROUPS + s]);
        }
    }

    const uint64_t width = uint64_t(heads) * w;
    flash_output o;
    // One online-softmax pass per output window.
    const uint windows = (wp + VISION_WINDOW - 1u) / VISION_WINDOW;
    for (uint pass = 0u; pass < windows; ++pass) {
        const uint column0 = pass * VISION_WINDOW;
        const uint pass_w = min(VISION_WINDOW, wp - column0);
        flash_output_clear(pass_w, VISION_WINDOW, o);
        flash_softmax softmax = flash_softmax_start();
        for (uint first = walk_first; first < walk_end; first += FLASH_KEYS) {
            barrier();
            flash_stage(ELEMENT_F16, keys, uint64_t(wp), 0ul, int(first), int(rows), wp, 0u);
            barrier();
            flash_scores(block_queries, uint64_t(wp), wp, 0u, scratch);
            float s[16];
            flash_lane_scores(scratch, s);
            [[unroll]] for (uint j = 0u; j < 16u; ++j) {
                const uint key = first + 16u * (lane / 16u) + j;
                s[j] *= scale;
                if (key >= rows || key < row_first || key >= row_end)
                    s[j] = -VISION_INF;
            }
            const float alpha = flash_online(softmax, s);
            const uint p_half = flash_publish_probabilities(scratch, s);
            flash_rescale(scratch, alpha, pass_w, VISION_WINDOW, o);
            barrier();
            flash_stage(ELEMENT_F16, values, uint64_t(wp), 0ul, int(first), int(rows), wp, 0u);
            barrier();
            flash_accumulate(p_half, 0u, wp, pass_w, column0, o);
        }
        const float denominator = flash_denominator(softmax);

        barrier();
        // Unrolled, so every fragment index is a constant.
        [[unroll]] for (uint q = 0u; q < VISION_WINDOW / 2u; ++q) {
            if (q >= flash_window(pass_w, VISION_WINDOW) / 2u)
                break;
            const float value = flash_output_value(o, scratch, q);
            const uint r = flash_output_row(q);
            const float row_denominator = seismic_shuffle(denominator, r);
            const uint row = block_row + r;
            const uint column = flash_output_column(pass_w, VISION_WINDOW, column0, q);
            if (row < rows && column < w)
                out_put(out_, uint64_t(row) * width + uint64_t(head) * w + column,
                    seismic_div_rn(value, row_denominator));
        }
    }
}
