// stage shared projection mechanisms; included at the original declaration point.
// Single-block Workgroup shared memory helpers over `seismic_shared_u32`:
// storing floats as `floatBitsToUint` / `uintBitsToFloat` and 128-bit staged
// activation packets as 4 contiguous `u32` words eliminates cross-`OpVariable`
// `WorkgroupMemoryExplicitLayoutKHR` aliasing between `seismic_shared_f32` and
// `seismic_shared_uvec4` on Windows `AMD_PROPRIETARY` LLPC (#500, #716) while
// preserving arbitrary packed BF16/F16 bit patterns without float LDS NaN
// canonicalization.
#define PROJECTION_SH_F32_LOAD(IDX) uintBitsToFloat(seismic_shared_u32[(IDX)])
#define PROJECTION_SH_F32_STORE(IDX, VAL) (seismic_shared_u32[(IDX)] = floatBitsToUint(VAL))
#define PROJECTION_SH_UVEC4_LOAD(IDX4) uvec4( \
    seismic_shared_u32[4u * (IDX4)], \
    seismic_shared_u32[4u * (IDX4) + 1u], \
    seismic_shared_u32[4u * (IDX4) + 2u], \
    seismic_shared_u32[4u * (IDX4) + 3u])
#define PROJECTION_SH_UVEC4_STORE(IDX4, VEC) \
    do { \
        const uint _psu_b = 4u * (IDX4); \
        const uvec4 _psu_v = (VEC); \
        seismic_shared_u32[_psu_b] = _psu_v.x; \
        seismic_shared_u32[_psu_b + 1u] = _psu_v.y; \
        seismic_shared_u32[_psu_b + 2u] = _psu_v.z; \
        seismic_shared_u32[_psu_b + 3u] = _psu_v.w; \
    } while (false)

// ---------------------------------------------------------------------------
// Operands.

// Activation row m: AllRows (table 0) or SelectedRows.
uint projection_row(uint64_t table, uint m) {
    return table == 0ul ? m : uint(element_i32_at(table + uint64_t(m) * 4ul));
}

#define PROJECTION_PLAIN 0
#define PROJECTION_RMS 1
#define PROJECTION_GROUPED 2
#define PROJECTION_SUMMED 3
#define PROJECTION_ORDERED_RMS 4
#define PROJECTION_ORDERED_SUMMED 5

// The operand recipe of the weights a prologue's rows feed (the portable
// `operand_rows`): 0 = rounded A, 1 = NVFP4 amax/6, 2 = NVFP4 four-over-six
// MAE, 3 = OCP MXFP8. An entry reads its weights' recipe through their prefix
// (`PACKETS_OPERAND_RECIPE(W)`, <seismic/producers.glsl>).
#define PROJECTION_OPERANDS_ROUNDED 0
#define PROJECTION_OPERANDS_NVFP4 1
#define PROJECTION_OPERANDS_NVFP4_FOUROVERSIX_MAE 2
#define PROJECTION_OPERANDS_MXFP8 3

bool projection_operands_need_global(const int operands) {
    return operands == PROJECTION_OPERANDS_NVFP4
        || operands == PROJECTION_OPERANDS_NVFP4_FOUROVERSIX_MAE;
}

struct projection_prologue {
    int kind;
    int act;            // ELEMENT_* of the activation A (bf16 or f16)
    Stored x;           // Plain/Grouped: stored rows; Rms/Summed: F32 rows
    uint64_t x0;        // element strides of x
    uint64_t x1;
    uint columns;       // K
    uint64_t rows;      // row map (0: AllRows); Grouped: the order row (i32)
    uint64_t rows_stride;
    uint64_t norm;      // Rms: norm weights
    uint64_t norm_stride;
    int norm_kind;      // ELEMENT_* of the norm
    float eps;
    uint parts;         // Summed: the parts of a row, `columns` wide each
    int operands;       // PROJECTION_OPERANDS_*: how the GEMV staging and the stage launches form the rows
    int rht;            // Static 256-lane basis mode: 0 none, 1 fixed RHT256_NEG_MASK, 2 pure WHT256
};

projection_prologue projection_plain(const int act, Stored x, uint64_t stride0, uint64_t stride1, uint columns,
    uint64_t rows) {
    return projection_prologue(PROJECTION_PLAIN, act, x, stride0, stride1, columns, rows, 1ul, 0ul, 0ul,
        ELEMENT_F32, 0.0, 1u, PROJECTION_OPERANDS_ROUNDED, 0);
}

projection_prologue projection_plain(const int act, uint64_t x, uint64_t stride0, uint64_t stride1, uint columns,
    uint64_t rows) {
    return projection_plain(act, stored_at_buffer(act, x), stride0, stride1, columns, rows);
}

projection_prologue projection_rms(const int act, uint64_t x, uint64_t stride0, uint64_t stride1, uint64_t norm,
    uint64_t norm_stride, const int norm_kind, float eps, uint columns, uint64_t rows) {
    return projection_prologue(PROJECTION_RMS, act, stored_at_buffer(ELEMENT_F32, x), stride0, stride1, columns, rows,
        1ul, norm, norm_stride, norm_kind, eps, 1u, PROJECTION_OPERANDS_ROUNDED, 0);
}

// The sum in part order of the `parts` parts of an F32 row, a hyper-connection
// mix site's per-stream partials (`form_input` without a norm). Its square
// sums are zero and it ignores the inverse it is given.
projection_prologue projection_summed(const int act, uint64_t x, uint64_t stride0, uint64_t stride1, uint columns,
    uint64_t rows, uint parts) {
    return projection_prologue(PROJECTION_SUMMED, act, stored_at_buffer(ELEMENT_F32, x), stride0, stride1, columns,
        rows, 1ul, 0ul, 0ul, ELEMENT_F32, 0.0, parts, PROJECTION_OPERANDS_ROUNDED, 0);
}

// An entry's input prologue (`form_input`) by its norm's extent `norm_extent`:
// `projection_rms`, or without a norm `projection_summed` over `parts` parts.
projection_prologue projection_input(const int act, uint64_t x, uint64_t stride0, uint64_t stride1, uint64_t norm,
    uint64_t norm_stride, const int norm_kind, float eps, uint columns, uint64_t rows, const uint norm_extent,
    const uint parts) {
    return norm_extent == 0u
        ? projection_summed(act, x, stride0, stride1, columns, rows, parts)
        : projection_rms(act, x, stride0, stride1, norm, norm_stride, norm_kind, eps, columns, rows);
}

// Tile row m reads activation row order[m * order_stride]; -1 is padding.
projection_prologue projection_grouped(const int act, Stored x, uint64_t stride0, uint64_t stride1, uint columns,
    uint64_t order, uint64_t order_stride) {
    return projection_prologue(PROJECTION_GROUPED, act, x, stride0, stride1, columns, order, order_stride, 0ul,
        0ul, ELEMENT_F32, 0.0, 1u, PROJECTION_OPERANDS_ROUNDED, 0);
}

projection_prologue projection_grouped(const int act, uint64_t x, uint64_t stride0, uint64_t stride1, uint columns,
    uint64_t order, uint64_t order_stride) {
    return projection_grouped(act, stored_at_buffer(act, x), stride0, stride1, columns, order, order_stride);
}

// The prologue's rows as the operands of weights of recipe `operands`
// (PROJECTION_OPERANDS_*), which the GEMV staging and the stage launches
// form (`projection_operand_load8`); the GEMM bodies read rows as they are,
// so a GEMM over NVFP4 weights reads the rows a stage launch formed.
projection_prologue projection_operands(projection_prologue in_, const int operands) {
    in_.operands = operands;
    return in_;
}

projection_prologue projection_rht(projection_prologue in_, const int rht) {
    in_.rht = rht;
    return in_;
}

// Element k of a Summed row m: the sum in part order of its parts.
float projection_summed_at(projection_prologue in_, uint m, uint k) {
    const uint64_t row = uint64_t(projection_row(in_.rows, m)) * in_.x0;
    float sum = 0.0;
    for (uint part = 0u; part < in_.parts; ++part)
        sum = seismic_add_rn(sum, stored_at(in_.x, row + uint64_t(part * in_.columns + k) * in_.x1));
    return sum;
}

// Eight consecutive elements from element `index` of `source` with element
// stride `stride`, as (0,2,4,6), (1,3,5,7); elements past the first `valid`
// are zero. `vector` allows one aligned load.
void projection_load8_strided(Stored source, uint64_t index, uint64_t stride, uint valid,
    bool vector, out vec4 even, out vec4 odd) {
    if (vector && valid >= 8u) {
        stored_load8(source, index, even, odd);
        return;
    }
    even = vec4(
        0u < valid ? stored_at(source, index) : 0.0,
        2u < valid ? stored_at(source, index + 2ul * stride) : 0.0,
        4u < valid ? stored_at(source, index + 4ul * stride) : 0.0,
        6u < valid ? stored_at(source, index + 6ul * stride) : 0.0);
    odd = vec4(
        1u < valid ? stored_at(source, index + stride) : 0.0,
        3u < valid ? stored_at(source, index + 3ul * stride) : 0.0,
        5u < valid ? stored_at(source, index + 5ul * stride) : 0.0,
        7u < valid ? stored_at(source, index + 7ul * stride) : 0.0);
}

void projection_load8_strided(const int kind, uint64_t base, uint64_t index, uint64_t stride, uint valid,
    bool vector, out vec4 even, out vec4 odd) {
    projection_load8_strided(stored_at_buffer(kind, base), index, stride, valid, vector, even, odd);
}

// The input the Rms norm reduces: element i of row m.
float projection_norm_input(projection_prologue in_, uint m, uint i) {
    return stored_at(in_.x, uint64_t(projection_row(in_.rows, m)) * in_.x0 + uint64_t(i) * in_.x1);
}

float projection_silu_rounded(const int act, float gate) {
    return element_round(act, seismic_div_rn(gate, 1.0 + exp(-gate)));
}

// x[m, k..k+8) (k a multiple of 8) as (even, odd) given the norm inverse of
// row m (Plain and Grouped ignore it); elements at or past `columns` are zero.
void projection_load8(projection_prologue in_, uint m, uint k, float inverse, out vec4 even, out vec4 odd) {
    const uint valid = k < in_.columns ? min(8u, in_.columns - k) : 0u;
    if (in_.kind == PROJECTION_PLAIN || in_.kind == PROJECTION_GROUPED) {
        int row = int(m);
        if (in_.kind == PROJECTION_GROUPED)
            row = element_i32_at(in_.rows + uint64_t(m) * in_.rows_stride * 4ul);
        else if (in_.rows != 0ul)
            row = int(projection_row(in_.rows, m));
        if (row < 0) {
            even = vec4(0.0);
            odd = vec4(0.0);
            return;
        }
        projection_load8_strided(in_.x, uint64_t(row) * in_.x0 + uint64_t(k) * in_.x1, in_.x1, valid,
            in_.x1 == 1ul && (in_.x0 & 7ul) == 0ul && stored_aligned16(in_.x), even, odd);
    } else if (in_.kind == PROJECTION_SUMMED || in_.kind == PROJECTION_ORDERED_SUMMED) {
        even = vec4(
            0u < valid ? element_round(in_.act, projection_summed_at(in_, m, k)) : 0.0,
            2u < valid ? element_round(in_.act, projection_summed_at(in_, m, k + 2u)) : 0.0,
            4u < valid ? element_round(in_.act, projection_summed_at(in_, m, k + 4u)) : 0.0,
            6u < valid ? element_round(in_.act, projection_summed_at(in_, m, k + 6u)) : 0.0);
        odd = vec4(
            1u < valid ? element_round(in_.act, projection_summed_at(in_, m, k + 1u)) : 0.0,
            3u < valid ? element_round(in_.act, projection_summed_at(in_, m, k + 3u)) : 0.0,
            5u < valid ? element_round(in_.act, projection_summed_at(in_, m, k + 5u)) : 0.0,
            7u < valid ? element_round(in_.act, projection_summed_at(in_, m, k + 7u)) : 0.0);
    } else {
        const uint64_t row = uint64_t(projection_row(in_.rows, m)) * in_.x0;
        vec4 xe, xo;
        projection_load8_strided(in_.x, row + uint64_t(k) * in_.x1, in_.x1, valid,
            in_.x1 == 1ul && stored_aligned16(stored_offset(in_.x, row)), xe, xo);
        vec4 ne, no;
        projection_load8_strided(in_.norm_kind, in_.norm, uint64_t(k) * in_.norm_stride, in_.norm_stride, valid,
            in_.norm_stride == 1ul && (in_.norm & 15ul) == 0ul, ne, no);
        const vec4 e = xe * inverse * ne, o = xo * inverse * no;
        even = vec4(
            0u < valid ? element_round(in_.act, e.x) : 0.0,
            2u < valid ? element_round(in_.act, e.y) : 0.0,
            4u < valid ? element_round(in_.act, e.z) : 0.0,
            6u < valid ? element_round(in_.act, e.w) : 0.0);
        odd = vec4(
            1u < valid ? element_round(in_.act, o.x) : 0.0,
            3u < valid ? element_round(in_.act, o.y) : 0.0,
            5u < valid ? element_round(in_.act, o.z) : 0.0,
            7u < valid ? element_round(in_.act, o.w) : 0.0);
    }
}

// The Rms row norm's square sum is split into PROJECTION_RMS_PARTS fixed
// parts; one lane's share of `part`: columns 4c .. 4c + 3 for
// c = 32 * part + lane + 32 * parts * j, in order (`seismic_strided`: the
// caller reduces the shares over the subgroup).
#define PROJECTION_RMS_PARTS 8u

float projection_rms_squares(projection_prologue in_, uint m, uint part, uint lane) {
    if (in_.kind == PROJECTION_SUMMED)
        return 0.0;
    const uint64_t row = uint64_t(projection_row(in_.rows, m)) * in_.x0;
    const bool vector = in_.x1 == 1ul && (in_.x0 & 3ul) == 0ul && (in_.columns & 3u) == 0u;
    float sum = 0.0;
    seismic_strided(uint, c, 4u * (32u * part + lane), in_.columns, 128u * PROJECTION_RMS_PARTS) {
        vec4 v;
        if (vector) {
            v = stored_vec4_at(in_.x, row + uint64_t(c));
        } else {
            v = vec4(
                c + 0u < in_.columns ? stored_at(in_.x, row + uint64_t(c + 0u) * in_.x1) : 0.0,
                c + 1u < in_.columns ? stored_at(in_.x, row + uint64_t(c + 1u) * in_.x1) : 0.0,
                c + 2u < in_.columns ? stored_at(in_.x, row + uint64_t(c + 2u) * in_.x1) : 0.0,
                c + 3u < in_.columns ? stored_at(in_.x, row + uint64_t(c + 3u) * in_.x1) : 0.0);
        }
        sum = seismic_fma_rn(v.x, v.x, sum);
        sum = seismic_fma_rn(v.y, v.y, sum);
        sum = seismic_fma_rn(v.z, v.z, sum);
        sum = seismic_fma_rn(v.w, v.w, sum);
    }
    return sum;
}

#if PACKETS_ANY_OPERAND_RECIPE(2)
void projection_nvfp4_mae_elem(float x, float d6, float d4, inout float mae6, inout float mae4) {
    mae6 = seismic_add_rn(mae6, abs(nvfp4_value(x, d6) - x));
    mae4 = seismic_add_rn(mae4, abs(nvfp4_value(x, d4) - x));
}

void projection_nvfp4_mae8(vec4 e, vec4 o, float d6, float d4, inout float mae6, inout float mae4) {
    projection_nvfp4_mae_elem(e.x, d6, d4, mae6, mae4);
    projection_nvfp4_mae_elem(o.x, d6, d4, mae6, mae4);
    projection_nvfp4_mae_elem(e.y, d6, d4, mae6, mae4);
    projection_nvfp4_mae_elem(o.y, d6, d4, mae6, mae4);
    projection_nvfp4_mae_elem(e.z, d6, d4, mae6, mae4);
    projection_nvfp4_mae_elem(o.z, d6, d4, mae6, mae4);
    projection_nvfp4_mae_elem(e.w, d6, d4, mae6, mae4);
    projection_nvfp4_mae_elem(o.w, d6, d4, mae6, mae4);
}

// Per-16-value block scale for NVFP4 four-over-six MAE (recipe 2): picks
// d4 = g * s_4 iff MAE(4) < MAE(6) in exact sequential element order (ties
// keep d6 = g * s_6).
float nvfp4_fouroversix_scale(vec4 e0, vec4 o0, vec4 e1, vec4 o1, float g) {
    const float amax = max(nvfp4_magnitude(e0, o0), nvfp4_magnitude(e1, o1));
    const float d6 = nvfp4_scale(amax, g);
    const float d4 = nvfp4_scale_4(amax, g);
    float mae6 = 0.0, mae4 = 0.0;
    projection_nvfp4_mae8(e0, o0, d6, d4, mae6, mae4);
    projection_nvfp4_mae8(e1, o1, d6, d4, mae6, mae4);
    return mae4 < mae6 ? d4 : d6;
}
#endif

// x[m, k..k+8) as the operands the prologue's recipe forms, given the norm
// inverse of row m and, for NVFP4 recipes 1/2, its global scale g: the
// 16-value (NVFP4) or 32-value (MXFP8) block that holds k (K's tail past
// `columns` is zero, as `projection_load8` loads it).
void projection_operand_load8(projection_prologue in_, uint m, uint k, float inverse, float g, out vec4 even,
    out vec4 odd) {
    if (in_.operands == PROJECTION_OPERANDS_ROUNDED) {
        projection_load8(in_, m, k, inverse, even, odd);
        return;
    }
#if PACKETS_ANY_OPERAND_RECIPE(3)
    if (in_.operands == PROJECTION_OPERANDS_MXFP8) {
        const uint block = k & ~31u;
        vec4 e0, o0, e1, o1, e2, o2, e3, o3;
        projection_load8(in_, m, block, inverse, e0, o0);
        projection_load8(in_, m, block + 8u, inverse, e1, o1);
        projection_load8(in_, m, block + 16u, inverse, e2, o2);
        projection_load8(in_, m, block + 24u, inverse, e3, o3);
        uint amax = nvfp4_peak(0u, e0, o0);
        amax = nvfp4_peak(amax, e1, o1);
        amax = nvfp4_peak(amax, e2, o2);
        amax = nvfp4_peak(amax, e3, o3);
        const float s = mxfp8_block_scale(amax);
        const uint slot = (k >> 3u) & 3u;
        const vec4 se = slot == 0u ? e0 : (slot == 1u ? e1 : (slot == 2u ? e2 : e3));
        const vec4 so = slot == 0u ? o0 : (slot == 1u ? o1 : (slot == 2u ? o2 : o3));
        even = mxfp8_values(se, s);
        odd = mxfp8_values(so, s);
        return;
    }
#endif
#if PACKETS_ANY_OPERAND_RECIPE(1) || PACKETS_ANY_OPERAND_RECIPE(2)
    const uint block = k & ~15u;
    vec4 e0, o0, e1, o1;
    projection_load8(in_, m, block, inverse, e0, o0);
    projection_load8(in_, m, block + 8u, inverse, e1, o1);
    float d;
#if PACKETS_ANY_OPERAND_RECIPE(2)
    if (in_.operands == PROJECTION_OPERANDS_NVFP4_FOUROVERSIX_MAE)
        d = nvfp4_fouroversix_scale(e0, o0, e1, o1, g);
    else
#endif
        d = nvfp4_scale(max(nvfp4_magnitude(e0, o0), nvfp4_magnitude(e1, o1)), g);
    const bool upper = (k & 8u) != 0u;
    even = nvfp4_values(upper ? e1 : e0, d);
    odd = nvfp4_values(upper ? o1 : o0, d);
#else
    projection_load8(in_, m, k, inverse, even, odd);
#endif
}


// ---------------------------------------------------------------------------
// Reference-order prologues (`projection_ordered_rms`,
// `projection_ordered_summed`, `projection_ordered_input`): 8-lane reduction
// (`reduce_lanes_sum(v, 8u)` = xor 4, 2, 1) and `1 / sqrt(...)`.

projection_prologue projection_ordered_rms(const int act, uint64_t x, uint64_t stride0, uint64_t stride1,
    uint64_t norm, uint64_t norm_stride, const int norm_kind, float eps, uint columns, uint64_t rows) {
    return projection_prologue(PROJECTION_ORDERED_RMS, act, stored_at_buffer(ELEMENT_F32, x), stride0, stride1, columns,
        rows, 1ul, norm, norm_stride, norm_kind, eps, 1u, PROJECTION_OPERANDS_ROUNDED, 0);
}

projection_prologue projection_ordered_summed(const int act, uint64_t x, uint64_t stride0, uint64_t stride1,
    uint columns, uint64_t rows, uint parts) {
    return projection_prologue(PROJECTION_ORDERED_SUMMED, act, stored_at_buffer(ELEMENT_F32, x), stride0, stride1,
        columns, rows, 1ul, 0ul, 0ul, ELEMENT_F32, 0.0, parts, PROJECTION_OPERANDS_ROUNDED, 0);
}

projection_prologue projection_ordered_input(const int act, uint64_t x, uint64_t stride0, uint64_t stride1,
    uint64_t norm, uint64_t norm_stride, const int norm_kind, float eps, uint columns, uint64_t rows,
    const uint norm_extent, const uint parts) {
    return norm_extent == 0u
        ? projection_ordered_summed(act, x, stride0, stride1, columns, rows, parts)
        : projection_ordered_rms(act, x, stride0, stride1, norm, norm_stride, norm_kind, eps, columns, rows);
}

#define PROJECTION_ORDERED_COMBINE8_INLINE(VAL, OUT_SUM) \
    do { \
        float _poc_v = (VAL); \
        _poc_v = seismic_add_rn(_poc_v, subgroupShuffleXor(_poc_v, 4u)); \
        _poc_v = seismic_add_rn(_poc_v, subgroupShuffleXor(_poc_v, 2u)); \
        _poc_v = seismic_add_rn(_poc_v, subgroupShuffleXor(_poc_v, 1u)); \
        OUT_SUM = _poc_v; \
    } while (false)

// Accumulate `PROJECTION_SH_F32_LOAD(scratch_off + u), +8, ... < count` in exact
// 8-lane reference order. Expanded via macro so all Workgroup LDS reads stay in
// the entry function under `inline_calls = false` (`AMD_PROPRIETARY` LLPC, #716).
#define PROJECTION_ORDERED_ACCUMULATE_SRAM8_INLINE(SCRATCH_OFF, COUNT_ARG, U_ARG, SUM_VAR) \
    do { \
        const uint _poas_off = (SCRATCH_OFF), _poas_count = (COUNT_ARG), _poas_u = (U_ARG); \
        uint _poas_k0 = 0u; \
        for (; _poas_k0 + 64u <= _poas_count; _poas_k0 += 64u) { \
            const uint _poas_c = _poas_k0 + _poas_u; \
            const float _poas_v0 = PROJECTION_SH_F32_LOAD(_poas_off + _poas_c); \
            const float _poas_v1 = PROJECTION_SH_F32_LOAD(_poas_off + _poas_c + 8u); \
            const float _poas_v2 = PROJECTION_SH_F32_LOAD(_poas_off + _poas_c + 16u); \
            const float _poas_v3 = PROJECTION_SH_F32_LOAD(_poas_off + _poas_c + 24u); \
            const float _poas_v4 = PROJECTION_SH_F32_LOAD(_poas_off + _poas_c + 32u); \
            const float _poas_v5 = PROJECTION_SH_F32_LOAD(_poas_off + _poas_c + 40u); \
            const float _poas_v6 = PROJECTION_SH_F32_LOAD(_poas_off + _poas_c + 48u); \
            const float _poas_v7 = PROJECTION_SH_F32_LOAD(_poas_off + _poas_c + 56u); \
            (SUM_VAR) = seismic_fma_rn(_poas_v0, _poas_v0, (SUM_VAR)); \
            (SUM_VAR) = seismic_fma_rn(_poas_v1, _poas_v1, (SUM_VAR)); \
            (SUM_VAR) = seismic_fma_rn(_poas_v2, _poas_v2, (SUM_VAR)); \
            (SUM_VAR) = seismic_fma_rn(_poas_v3, _poas_v3, (SUM_VAR)); \
            (SUM_VAR) = seismic_fma_rn(_poas_v4, _poas_v4, (SUM_VAR)); \
            (SUM_VAR) = seismic_fma_rn(_poas_v5, _poas_v5, (SUM_VAR)); \
            (SUM_VAR) = seismic_fma_rn(_poas_v6, _poas_v6, (SUM_VAR)); \
            (SUM_VAR) = seismic_fma_rn(_poas_v7, _poas_v7, (SUM_VAR)); \
        } \
        seismic_strided_from(uint, _poas_c, _poas_k0, _poas_u, _poas_count, 8u) { \
            const float _poas_v = PROJECTION_SH_F32_LOAD(_poas_off + _poas_c); \
            (SUM_VAR) = seismic_fma_rn(_poas_v, _poas_v, (SUM_VAR)); \
        } \
    } while (false)

// Accumulate row `row_index`'s squared values in exact 8-lane reference order
// directly from global memory (pure arithmetic leaf helper so
// `projection_ordered_inverses` stays compact when expanded in mixed entries).
float projection_ordered_row_sq_sum(projection_prologue in_, uint row_index, uint u) {
    float sum = 0.0;
    const uint64_t row = uint64_t(projection_row(in_.rows, row_index)) * in_.x0;
    if (in_.x1 == 1ul) {
        uint k0 = 0u;
        for (; k0 + 64u <= in_.columns; k0 += 64u) {
            const uint c = k0 + u;
            const float v0 = stored_at(in_.x, row + uint64_t(c));
            const float v1 = stored_at(in_.x, row + uint64_t(c + 8u));
            const float v2 = stored_at(in_.x, row + uint64_t(c + 16u));
            const float v3 = stored_at(in_.x, row + uint64_t(c + 24u));
            const float v4 = stored_at(in_.x, row + uint64_t(c + 32u));
            const float v5 = stored_at(in_.x, row + uint64_t(c + 40u));
            const float v6 = stored_at(in_.x, row + uint64_t(c + 48u));
            const float v7 = stored_at(in_.x, row + uint64_t(c + 56u));
            sum = seismic_fma_rn(v0, v0, sum);
            sum = seismic_fma_rn(v1, v1, sum);
            sum = seismic_fma_rn(v2, v2, sum);
            sum = seismic_fma_rn(v3, v3, sum);
            sum = seismic_fma_rn(v4, v4, sum);
            sum = seismic_fma_rn(v5, v5, sum);
            sum = seismic_fma_rn(v6, v6, sum);
            sum = seismic_fma_rn(v7, v7, sum);
        }
        seismic_strided_from(uint, c, k0, u, in_.columns, 8u) {
            const float v = stored_at(in_.x, row + uint64_t(c));
            sum = seismic_fma_rn(v, v, sum);
        }
    } else {
        seismic_strided(uint, c, u, in_.columns, 8u) {
            const float v = stored_at(in_.x, row + uint64_t(c) * in_.x1);
            sum = seismic_fma_rn(v, v, sum);
        }
    }
    return sum;
}

// Entry-inlined macro so all `barrier()`s and subgroup shuffles stay in the
// entry function body on drivers with `inline_calls = false` (`AMD_PROPRIETARY`
// LLPC, Issue #716).
#define projection_ordered_inverses(IN_ARG, M_ROWS, INV_OFF, INV_STRIDE, FIRST_ROW, HAS_SCRATCH, SCRATCH_OFF) \
    do { \
        const projection_prologue _poi_in = (IN_ARG); \
        const uint _poi_m_rows = (M_ROWS); \
        const uint _poi_inv_off = (INV_OFF); \
        const uint _poi_inv_stride = (INV_STRIDE); \
        const uint _poi_first_row = (FIRST_ROW); \
        const bool _poi_has_scratch = (HAS_SCRATCH); \
        const uint _poi_scratch_off = (SCRATCH_OFF); \
        const uint _poi_tid = SEISMIC_THREAD, _poi_threads = SEISMIC_SUBGROUPS * 32u; \
        if (_poi_in.kind == PROJECTION_PLAIN) { \
        } else if (_poi_in.kind == PROJECTION_ORDERED_SUMMED) { \
            for (uint _poi_r = _poi_tid; _poi_r < _poi_m_rows; _poi_r += _poi_threads) \
                PROJECTION_SH_F32_STORE(_poi_inv_off + _poi_r * _poi_inv_stride, 1.0); \
            barrier(); \
        } else { \
            const uint _poi_group_id = _poi_tid >> 3u, _poi_u = _poi_tid & 7u, _poi_groups = _poi_threads >> 3u; \
            if (_poi_has_scratch && _poi_in.x1 == 1ul && _poi_m_rows == 1u) { \
                const uint64_t _poi_row = uint64_t(projection_row(_poi_in.rows, _poi_first_row)) * _poi_in.x0; \
                const bool _poi_aligned = stored_aligned16(stored_offset(_poi_in.x, _poi_row)); \
                float _poi_sum = 0.0; \
                for (uint _poi_k0 = 0u; _poi_k0 < _poi_in.columns; _poi_k0 += 512u) { \
                    if (_poi_k0 > 0u) \
                        barrier(); \
                    const uint _poi_chunk = min(512u, _poi_in.columns - _poi_k0); \
                    if (_poi_aligned) { \
                        const uint _poi_chunk4 = _poi_chunk & ~3u; \
                        for (uint _poi_c = _poi_tid * 4u; _poi_c < _poi_chunk4; _poi_c += _poi_threads * 4u) { \
                            const vec4 _poi_v = stored_vec4_at(_poi_in.x, _poi_row + uint64_t(_poi_k0 + _poi_c)); \
                            PROJECTION_SH_F32_STORE(_poi_scratch_off + _poi_c, _poi_v.x); \
                            PROJECTION_SH_F32_STORE(_poi_scratch_off + _poi_c + 1u, _poi_v.y); \
                            PROJECTION_SH_F32_STORE(_poi_scratch_off + _poi_c + 2u, _poi_v.z); \
                            PROJECTION_SH_F32_STORE(_poi_scratch_off + _poi_c + 3u, _poi_v.w); \
                        } \
                        for (uint _poi_c = _poi_chunk4 + _poi_tid; _poi_c < _poi_chunk; _poi_c += _poi_threads) \
                            PROJECTION_SH_F32_STORE(_poi_scratch_off + _poi_c, stored_at(_poi_in.x, _poi_row + uint64_t(_poi_k0 + _poi_c))); \
                    } else { \
                        for (uint _poi_c = _poi_tid; _poi_c < _poi_chunk; _poi_c += _poi_threads) \
                            PROJECTION_SH_F32_STORE(_poi_scratch_off + _poi_c, stored_at(_poi_in.x, _poi_row + uint64_t(_poi_k0 + _poi_c))); \
                    } \
                    barrier(); \
                    if (_poi_group_id == 0u) \
                        PROJECTION_ORDERED_ACCUMULATE_SRAM8_INLINE(_poi_scratch_off, _poi_chunk, _poi_u, _poi_sum); \
                } \
                float _poi_total_sq; \
                PROJECTION_ORDERED_COMBINE8_INLINE(_poi_sum, _poi_total_sq); \
                if (_poi_tid == 0u) \
                    PROJECTION_SH_F32_STORE(_poi_inv_off, \
                        seismic_div_rn(1.0, sqrt(seismic_div_rn(_poi_total_sq, float(_poi_in.columns)) + _poi_in.eps))); \
                barrier(); \
            } else { \
                for (uint _poi_base = 0u; _poi_base < _poi_m_rows; _poi_base += _poi_groups) { \
                    const uint _poi_r = _poi_base + _poi_group_id; \
                    const float _poi_sum = _poi_r < _poi_m_rows \
                        ? projection_ordered_row_sq_sum(_poi_in, _poi_first_row + _poi_r, _poi_u) \
                        : 0.0; \
                    float _poi_total_sq; \
                    PROJECTION_ORDERED_COMBINE8_INLINE(_poi_sum, _poi_total_sq); \
                    if (_poi_r < _poi_m_rows && _poi_u == 0u) \
                        PROJECTION_SH_F32_STORE(_poi_inv_off + _poi_r * _poi_inv_stride, \
                            seismic_div_rn(1.0, sqrt(seismic_div_rn(_poi_total_sq, float(_poi_in.columns)) + _poi_in.eps))); \
                } \
                barrier(); \
            } \
        } \
    } while (false)

float projection_ordered_at(projection_prologue in_, uint m, uint c, float inv) {
    if (in_.kind == PROJECTION_PLAIN)
        return stored_at(in_.x, uint64_t(projection_row(in_.rows, m)) * in_.x0 + uint64_t(c) * in_.x1);
    if (in_.kind == PROJECTION_ORDERED_SUMMED)
        return element_round(in_.act, projection_summed_at(in_, m, c));
    const uint64_t row = uint64_t(projection_row(in_.rows, m)) * in_.x0;
    const float v = stored_at(in_.x, row + uint64_t(c) * in_.x1);
    const float nw = element_at(in_.norm_kind, in_.norm, uint64_t(c) * in_.norm_stride);
    return element_round(in_.act, v * inv * nw);
}
