// Tile pieces of the streaming ("flash") attention bodies: the attention
// prefill (`attention_prefill`) and the vision full attention
// (`qwen_vision_block`). Each subgroup owns a block of 16 query rows of head
// width `w` (a multiple of 16, at most FLASH_MAX_W); keys stream through
// the shared region in tiles of FLASH_KEYS rows as f16 with rows padded to
// w + 8. Per tile the block's scores S = Q K^T are formed in F32 (16x16x16
// cooperative matrices under SEISMIC_HAS_MATRIX, FMAs otherwise) and passed
// through the subgroup's shared scratch to the scalar online softmax
// (`flash_online`), whose f16 probabilities multiply the staged V tile into
// F32 output accumulators. Callers make one pass over the keys per output
// window (a caller constant of at most FLASH_MAX_W columns); when a row's
// running maximum grows, its accumulated outputs are rescaled by a
// component-wise product with a fragment of per-row factors staged in the
// scratch (`flash_rescale`), since the cooperative-matrix fragment layout is
// opaque.
//
// Lane layout of the scalar softmax: lane l owns row l % 16 and keys
// 16 (l / 16) .. + 15 of the tile.
//
// The whole workgroup reaches every barrier.
//
// This file is independent of any entry ABI.
#include <seismic/element.glsl>
#include "../core/matrix.glsl"

#define FLASH_KEYS 32u
REQUIRE_DIVISOR_BELOW_2_16(flash_keys_below_2_16, FLASH_KEYS);
#define FLASH_MAX_W 256u
// Floats of shared scratch per subgroup: the scores 16 x 32; then the f16 P
// (16 x 32) in its first half, the rescale factors (16 x 16) in its second
// half; the output fragments reuse it.
#define FLASH_SCRATCH_FLOATS 512u
#define FLASH_FACTORS 256u
#define FLASH_INF uintBitsToFloat(0x7f800000u)
// The widest output window a device takes in one pass: the whole head (256
// columns) where cooperative matrices support wide accumulator arrays
// (`SEISMIC_HAS_MATRIX && SEISMIC_HAS_WIDE_ACCUMULATORS`) or on 32-lane
// non-matrix devices (`!SEISMIC_HAS_MATRIX && SEISMIC_SUBGROUP_LANES == 32`,
// where `float c[128]` fits in 256 VGPRs/lane without spilling on Wave32
// RDNA2/Pascal and halves wide-head K/V passes), or 64 columns on 64-lane
// (Wave64 / GCN) and narrow-accumulator devices (`float c[32]`).
#if (SEISMIC_HAS_MATRIX && SEISMIC_HAS_WIDE_ACCUMULATORS) || (!SEISMIC_HAS_MATRIX && SEISMIC_SUBGROUP_LANES == 32)
#define FLASH_WINDOW FLASH_MAX_W
#define FLASH_WIDE_WINDOW 1
#else
#define FLASH_WINDOW 64u
#define FLASH_WIDE_WINDOW 0
#endif

layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer flash_f16_rows { float16_t v[]; };

// Single-block Workgroup shared memory accessors on `!SEISMIC_HAS_MATRIX`
// (`seismic_shared_u32` only, avoiding multi-block aliasing hazards on LLPC,
// Issue #716).
#if SEISMIC_HAS_MATRIX
#define FLASH_SH_F32_STORE(IDX, VAL) (seismic_shared_f32[(IDX)] = (VAL))
#define FLASH_SH_UVEC4_LOAD(IDX) seismic_shared_uvec4[(IDX)]
#define FLASH_SH_UVEC4_STORE(IDX, VAL) (seismic_shared_uvec4[(IDX)] = (VAL))
#else
uvec4 flash_sh_uvec4_load(uint q) {
    const uint b = q * 4u;
    return uvec4(seismic_shared_u32[b], seismic_shared_u32[b + 1u],
                 seismic_shared_u32[b + 2u], seismic_shared_u32[b + 3u]);
}
void flash_sh_uvec4_store(uint q, uvec4 v) {
    const uint b = q * 4u;
    seismic_shared_u32[b] = v.x;
    seismic_shared_u32[b + 1u] = v.y;
    seismic_shared_u32[b + 2u] = v.z;
    seismic_shared_u32[b + 3u] = v.w;
}
#define FLASH_SH_F32_STORE(IDX, VAL) (seismic_shared_u32[(IDX)] = floatBitsToUint((VAL)))
#define FLASH_SH_UVEC4_LOAD(IDX) flash_sh_uvec4_load((IDX))
#define FLASH_SH_UVEC4_STORE(IDX, VAL) flash_sh_uvec4_store((IDX), (VAL))
#endif

// Zero-array 16-float lane vector (scores / probabilities for one softmax lane).
struct flash_lane16 {
    vec4 v0;
    vec4 v1;
    vec4 v2;
    vec4 v3;
};

// Row pitch of a staged tile, in f16 elements.
uint flash_pitch(const uint w) { return w + 8u; }

// Copies rows [first, first + FLASH_KEYS) of a plane of `kind` (bf16 or f16
// elements; row t at element t * row_stride + column, w contiguous) into the
// f16 tile at shared half `base`; rows at or past `end` are zero. Every
// invocation of the workgroup takes part.
void flash_stage(const int kind, uint64_t plane, uint64_t row_stride, uint64_t column, int first, int end, const uint w,
    uint base) {
    const uint pieces = w / 8u;
    for (uint item = SEISMIC_THREAD; item < FLASH_KEYS * pieces; item += gl_WorkGroupSize.x) {
        const uint k = item / pieces;
        const uint c = (item % pieces) * 8u;
        const int t = first + int(k);
        uvec4 bits = uvec4(0u);
        if (t < end) {
            bits = element_uvec4_at(plane + (uint64_t(t) * row_stride + column + c) * 2ul);
            if (kind == ELEMENT_BF16) {
                vec4 even, odd;
                element_split8(ELEMENT_BF16, bits, even, odd);
                bits = element_pack8(ELEMENT_F16, even, odd);
            }
        }
        FLASH_SH_UVEC4_STORE((base + k * flash_pitch(w) + c) / 8u, bits);
    }
}

// The block's scores S = Q K^T (16 rows x FLASH_KEYS keys, F32), held in
// registers while they accumulate: a head wider than FLASH_MAX_W is scored
// over column chunks staged in turn (`flash_scores_add` per chunk), then
// published to the block's shared scratch (row-major, 32 floats per row).
struct flash_scores_state {
#if SEISMIC_HAS_MATRIX
    MATRIX_FRAGMENT_C s0;
    MATRIX_FRAGMENT_C s1;
#else
    vec4 s0;
    vec4 s1;
    vec4 s2;
    vec4 s3;
#endif
};

void flash_scores_clear(out flash_scores_state state) {
#if SEISMIC_HAS_MATRIX
    state.s0 = matrix_zero();
    state.s1 = matrix_zero();
#else
    state.s0 = vec4(0.0);
    state.s1 = vec4(0.0);
    state.s2 = vec4(0.0);
    state.s3 = vec4(0.0);
#endif
}

#if !SEISMIC_HAS_MATRIX
vec4 flash_scores_row_fma(vec4 acc, vec2 x, vec2 k0, vec2 k1, vec2 k2, vec2 k3) {
    acc.x = seismic_fma_rn(x.y, k0.y, seismic_fma_rn(x.x, k0.x, acc.x));
    acc.y = seismic_fma_rn(x.y, k1.y, seismic_fma_rn(x.x, k1.x, acc.y));
    acc.z = seismic_fma_rn(x.y, k2.y, seismic_fma_rn(x.x, k2.x, acc.z));
    acc.w = seismic_fma_rn(x.y, k3.y, seismic_fma_rn(x.x, k3.x, acc.w));
    return acc;
}

void flash_scores_step_4x4(inout flash_scores_state state, vec2 x0, vec2 x1, vec2 x2, vec2 x3,
    vec2 k0, vec2 k1, vec2 k2, vec2 k3) {
    state.s0 = flash_scores_row_fma(state.s0, x0, k0, k1, k2, k3);
    state.s1 = flash_scores_row_fma(state.s1, x1, k0, k1, k2, k3);
    state.s2 = flash_scores_row_fma(state.s2, x2, k0, k1, k2, k3);
    state.s3 = flash_scores_row_fma(state.s3, x3, k0, k1, k2, k3);
}

void flash_scores_publish_body(flash_scores_state state, uint scratch) {
    const uint lane = SEISMIC_LANE;
    const uint rq = lane % 4u, kq = lane / 4u;
    const uint r0 = scratch + rq * 32u + kq;
    const uint r1 = scratch + (rq + 4u) * 32u + kq;
    const uint r2 = scratch + (rq + 8u) * 32u + kq;
    const uint r3 = scratch + (rq + 12u) * 32u + kq;
    FLASH_SH_F32_STORE(r0 + 0u, state.s0.x); FLASH_SH_F32_STORE(r0 + 8u, state.s0.y);
    FLASH_SH_F32_STORE(r0 + 16u, state.s0.z); FLASH_SH_F32_STORE(r0 + 24u, state.s0.w);
    FLASH_SH_F32_STORE(r1 + 0u, state.s1.x); FLASH_SH_F32_STORE(r1 + 8u, state.s1.y);
    FLASH_SH_F32_STORE(r1 + 16u, state.s1.z); FLASH_SH_F32_STORE(r1 + 24u, state.s1.w);
    FLASH_SH_F32_STORE(r2 + 0u, state.s2.x); FLASH_SH_F32_STORE(r2 + 8u, state.s2.y);
    FLASH_SH_F32_STORE(r2 + 16u, state.s2.z); FLASH_SH_F32_STORE(r2 + 24u, state.s2.w);
    FLASH_SH_F32_STORE(r3 + 0u, state.s3.x); FLASH_SH_F32_STORE(r3 + 8u, state.s3.y);
    FLASH_SH_F32_STORE(r3 + 16u, state.s3.z); FLASH_SH_F32_STORE(r3 + 24u, state.s3.w);
}
#endif

// Adds the products of w columns: `q` is the block's first query row at
// those columns (f16 elements, rows `q_stride` apart); their K tile is at
// shared half `k_base` (row pitch w + 8).
void flash_scores_add(uint64_t q, uint64_t q_stride, const uint w, uint k_base, inout flash_scores_state state) {
    const uint pitch = flash_pitch(w);
#if SEISMIC_HAS_MATRIX
    [[unroll]] for (uint d = 0u; d < FLASH_MAX_W; d += 16u) {
        if (d < w) {
            MATRIX_FRAGMENT_A a;
            coopMatLoad(a, flash_f16_rows(q).v, d, uint(q_stride), gl_CooperativeMatrixLayoutRowMajor);
            MATRIX_FRAGMENT_B b0, b1;
            coopMatLoad(b0, seismic_shared_f16, k_base + d, pitch, gl_CooperativeMatrixLayoutColumnMajor);
            state.s0 = coopMatMulAdd(a, b0, state.s0);
            coopMatLoad(b1, seismic_shared_f16, k_base + 16u * pitch + d, pitch, gl_CooperativeMatrixLayoutColumnMajor);
            state.s1 = coopMatMulAdd(a, b1, state.s1);
        }
    }
#else
    // 4 x 4 outer-product register tile: lane owns query rows rq + 4i and
    // keys kq + 8j (rq = lane % 4, kq = lane / 4), cutting LDS loads and
    // unpacks 4x with zero LDS bank conflicts and exact ascending-d order.
    const uint lane = SEISMIC_LANE;
    const uint rq = lane % 4u, kq = lane / 4u;
    for (uint d = 0u; d < w; d += 8u) {
        const uvec4 qv0 = element_uvec4_at(q + (uint64_t(rq + 0u) * q_stride + uint64_t(d)) * 2ul);
        const uvec4 qv1 = element_uvec4_at(q + (uint64_t(rq + 4u) * q_stride + uint64_t(d)) * 2ul);
        const uvec4 qv2 = element_uvec4_at(q + (uint64_t(rq + 8u) * q_stride + uint64_t(d)) * 2ul);
        const uvec4 qv3 = element_uvec4_at(q + (uint64_t(rq + 12u) * q_stride + uint64_t(d)) * 2ul);
        for (uint p = 0u; p < 4u; ++p) {
            const uint col = d + 2u * p;
            const uint w0 = p == 0u ? qv0.x : (p == 1u ? qv0.y : (p == 2u ? qv0.z : qv0.w));
            const uint w1 = p == 0u ? qv1.x : (p == 1u ? qv1.y : (p == 2u ? qv1.z : qv1.w));
            const uint w2 = p == 0u ? qv2.x : (p == 1u ? qv2.y : (p == 2u ? qv2.z : qv2.w));
            const uint w3 = p == 0u ? qv3.x : (p == 1u ? qv3.y : (p == 2u ? qv3.z : qv3.w));
            const vec2 k0 = seismic_unpack_f16x2(seismic_shared_u32[(k_base + (kq + 0u) * pitch + col) / 2u]);
            const vec2 k1 = seismic_unpack_f16x2(seismic_shared_u32[(k_base + (kq + 8u) * pitch + col) / 2u]);
            const vec2 k2 = seismic_unpack_f16x2(seismic_shared_u32[(k_base + (kq + 16u) * pitch + col) / 2u]);
            const vec2 k3 = seismic_unpack_f16x2(seismic_shared_u32[(k_base + (kq + 24u) * pitch + col) / 2u]);
            flash_scores_step_4x4(state,
                seismic_unpack_f16x2(w0), seismic_unpack_f16x2(w1),
                seismic_unpack_f16x2(w2), seismic_unpack_f16x2(w3),
                k0, k1, k2, k3);
        }
    }
#endif
}

void flash_scores_publish(flash_scores_state state, uint scratch) {
    subgroupBarrier();
#if SEISMIC_HAS_MATRIX
    coopMatStore(state.s0, seismic_shared_f32, scratch, 32u, gl_CooperativeMatrixLayoutRowMajor);
    coopMatStore(state.s1, seismic_shared_f32, scratch + 16u, 32u, gl_CooperativeMatrixLayoutRowMajor);
#else
    flash_scores_publish_body(state, scratch);
#endif
    subgroupMemoryBarrierShared();
    subgroupBarrier();
}

#if SEISMIC_HAS_MATRIX
#define FLASH_SCORES_PUBLISH_INLINE(STATE, SCRATCH)                          \
    do {                                                                     \
        const uint _fsp_sc = (SCRATCH);                                      \
        subgroupBarrier();                                                   \
        coopMatStore((STATE).s0, seismic_shared_f32, _fsp_sc, 32u, gl_CooperativeMatrixLayoutRowMajor); \
        coopMatStore((STATE).s1, seismic_shared_f32, _fsp_sc + 16u, 32u, gl_CooperativeMatrixLayoutRowMajor); \
        subgroupMemoryBarrierShared();                                       \
        subgroupBarrier();                                                   \
    } while (false)
#else
#define FLASH_SCORES_PUBLISH_INLINE(STATE, SCRATCH)                          \
    do {                                                                     \
        subgroupBarrier();                                                   \
        flash_scores_publish_body((STATE), (SCRATCH));                       \
        subgroupMemoryBarrierShared();                                       \
        subgroupBarrier();                                                   \
    } while (false)
#endif

// `flash_scores_add` with the block's query rows in shared memory: its first
// row's columns at shared half `q_half`, rows `q_pitch` halves apart (a
// multiple of 8).
void flash_scores_add_shared(uint q_half, uint q_pitch, const uint w, uint k_base, inout flash_scores_state state) {
    const uint pitch = flash_pitch(w);
#if SEISMIC_HAS_MATRIX
    [[unroll]] for (uint d = 0u; d < FLASH_MAX_W; d += 16u) {
        if (d < w) {
            MATRIX_FRAGMENT_A a;
            coopMatLoad(a, seismic_shared_f16, q_half + d, q_pitch, gl_CooperativeMatrixLayoutRowMajor);
            MATRIX_FRAGMENT_B b0, b1;
            coopMatLoad(b0, seismic_shared_f16, k_base + d, pitch, gl_CooperativeMatrixLayoutColumnMajor);
            state.s0 = coopMatMulAdd(a, b0, state.s0);
            coopMatLoad(b1, seismic_shared_f16, k_base + 16u * pitch + d, pitch, gl_CooperativeMatrixLayoutColumnMajor);
            state.s1 = coopMatMulAdd(a, b1, state.s1);
        }
    }
#else
    const uint lane = SEISMIC_LANE;
    const uint rq = lane % 4u, kq = lane / 4u;
    for (uint d = 0u; d < w; d += 2u) {
        const vec2 x0 = seismic_unpack_f16x2(seismic_shared_u32[(q_half + (rq + 0u) * q_pitch + d) / 2u]);
        const vec2 x1 = seismic_unpack_f16x2(seismic_shared_u32[(q_half + (rq + 4u) * q_pitch + d) / 2u]);
        const vec2 x2 = seismic_unpack_f16x2(seismic_shared_u32[(q_half + (rq + 8u) * q_pitch + d) / 2u]);
        const vec2 x3 = seismic_unpack_f16x2(seismic_shared_u32[(q_half + (rq + 12u) * q_pitch + d) / 2u]);
        const vec2 k0 = seismic_unpack_f16x2(seismic_shared_u32[(k_base + (kq + 0u) * pitch + d) / 2u]);
        const vec2 k1 = seismic_unpack_f16x2(seismic_shared_u32[(k_base + (kq + 8u) * pitch + d) / 2u]);
        const vec2 k2 = seismic_unpack_f16x2(seismic_shared_u32[(k_base + (kq + 16u) * pitch + d) / 2u]);
        const vec2 k3 = seismic_unpack_f16x2(seismic_shared_u32[(k_base + (kq + 24u) * pitch + d) / 2u]);
        flash_scores_step_4x4(state, x0, x1, x2, x3, k0, k1, k2, k3);
    }
#endif
}

// The scores of a head of w <= FLASH_MAX_W columns, published to `scratch`.
void flash_scores(uint64_t q, uint64_t q_stride, const uint w, uint k_base, uint scratch) {
    flash_scores_state state;
    flash_scores_clear(state);
    flash_scores_add(q, q_stride, w, k_base, state);
    flash_scores_publish(state, scratch);
}

// The lane's 16 raw scores of the last `flash_scores` (zero-array form).
flash_lane16 flash_lane_scores_lv(uint scratch) {
    const uint lane = SEISMIC_LANE;
    const uint base = (scratch + (lane % 16u) * 32u + 16u * (lane / 16u)) / 4u;
    return flash_lane16(
        uintBitsToFloat(FLASH_SH_UVEC4_LOAD(base + 0u)),
        uintBitsToFloat(FLASH_SH_UVEC4_LOAD(base + 1u)),
        uintBitsToFloat(FLASH_SH_UVEC4_LOAD(base + 2u)),
        uintBitsToFloat(FLASH_SH_UVEC4_LOAD(base + 3u)));
}

// The lane's 16 raw scores of the last `flash_scores`.
void flash_lane_scores(uint scratch, out float s[16]) {
    const flash_lane16 lv = flash_lane_scores_lv(scratch);
    s[0] = lv.v0.x;  s[1] = lv.v0.y;  s[2] = lv.v0.z;  s[3] = lv.v0.w;
    s[4] = lv.v1.x;  s[5] = lv.v1.y;  s[6] = lv.v1.z;  s[7] = lv.v1.w;
    s[8] = lv.v2.x;  s[9] = lv.v2.y;  s[10] = lv.v2.z; s[11] = lv.v2.w;
    s[12] = lv.v3.x; s[13] = lv.v3.y; s[14] = lv.v3.z; s[15] = lv.v3.w;
}

void flash_store_probabilities_lv(uint scratch, flash_lane16 p) {
    const uint lane = SEISMIC_LANE;
    const uint p_half = 2u * scratch;
    const uint base = (p_half + (lane % 16u) * 32u + 16u * (lane / 16u)) / 8u;
    FLASH_SH_UVEC4_STORE(base, element_pack8(ELEMENT_F16,
        vec4(p.v0.x, p.v0.z, p.v1.x, p.v1.z), vec4(p.v0.y, p.v0.w, p.v1.y, p.v1.w)));
    FLASH_SH_UVEC4_STORE(base + 1u, element_pack8(ELEMENT_F16,
        vec4(p.v2.x, p.v2.z, p.v3.x, p.v3.z), vec4(p.v2.y, p.v2.w, p.v3.y, p.v3.w)));
}

// Publishes the lane's 16 probabilities (f16) as the block's 16 x 32 P
// matrix over its scratch; returns P's shared half. Every lane must hold its
// scores already (`flash_lane_scores`).
uint flash_publish_probabilities(uint scratch, float p[16]) {
    const flash_lane16 lv = flash_lane16(
        vec4(p[0], p[1], p[2], p[3]),
        vec4(p[4], p[5], p[6], p[7]),
        vec4(p[8], p[9], p[10], p[11]),
        vec4(p[12], p[13], p[14], p[15]));
    subgroupBarrier();
    flash_store_probabilities_lv(scratch, lv);
    subgroupMemoryBarrierShared();
    subgroupBarrier();
    return 2u * scratch;
}

#define FLASH_PUBLISH_PROBABILITIES_INLINE(SCRATCH, P_LV, OUT_P_HALF)        \
    do {                                                                     \
        const uint _fpp_sc = (SCRATCH);                                      \
        subgroupBarrier();                                                   \
        flash_store_probabilities_lv(_fpp_sc, (P_LV));                       \
        subgroupMemoryBarrierShared();                                       \
        subgroupBarrier();                                                   \
        (OUT_P_HALF) = 2u * _fpp_sc;                                         \
    } while (false)

// The online softmax state of the lane's row: its running maximum (shared by
// both lanes of the row) and the lane's half of the running denominator.
struct flash_softmax {
    float maximum;
    float denominator;
};

flash_softmax flash_softmax_start() { return flash_softmax(-FLASH_INF, 0.0); }

float flash_lane16_max(flash_lane16 s) {
    const vec4 m01 = max(s.v0, s.v1);
    const vec4 m23 = max(s.v2, s.v3);
    const vec4 m = max(m01, m23);
    return max(max(m.x, m.y), max(m.z, m.w));
}

float flash_online_finish(inout flash_softmax state, inout flash_lane16 s, float tile) {
    const float next = max(state.maximum, tile);
    const bool seen = next > -FLASH_INF;
    const float alpha = seen ? exp2(state.maximum - next) : 1.0;
    if (seen) {
        s.v0 = exp2(s.v0 - next);
        s.v1 = exp2(s.v1 - next);
        s.v2 = exp2(s.v2 - next);
        s.v3 = exp2(s.v3 - next);
    } else {
        s.v0 = vec4(0.0);
        s.v1 = vec4(0.0);
        s.v2 = vec4(0.0);
        s.v3 = vec4(0.0);
    }
    const float sum = ((s.v0.x + s.v0.y) + (s.v0.z + s.v0.w))
                    + ((s.v1.x + s.v1.y) + (s.v1.z + s.v1.w))
                    + ((s.v2.x + s.v2.y) + (s.v2.z + s.v2.w))
                    + ((s.v3.x + s.v3.y) + (s.v3.z + s.v3.w));
    state.denominator = state.denominator * alpha + sum;
    state.maximum = next;
    return alpha;
}

#define FLASH_ONLINE_INLINE(STATE, S_LV, OUT_ALPHA)                          \
    do {                                                                     \
        float _foi_tile = flash_lane16_max((S_LV));                          \
        _foi_tile = max(_foi_tile, subgroupShuffleXor(_foi_tile, 16u));      \
        (OUT_ALPHA) = flash_online_finish((STATE), (S_LV), _foi_tile);       \
    } while (false)

// Turns the lane's 16 masked, scaled (log2) scores into probabilities
// exp2(s - m) against the row's new running maximum m, folds them into the
// denominator, and returns the factor exp2(m_old - m) that rescales the row's
// earlier accumulations (1 while nothing is seen).
float flash_online(inout flash_softmax state, inout float s[16]) {
    float tile = s[0];
    [[unroll]] for (uint j = 1u; j < 16u; ++j)
        tile = max(tile, s[j]);
    tile = max(tile, subgroupShuffleXor(tile, 16u));
    const float next = max(state.maximum, tile);
    const bool seen = next > -FLASH_INF;
    const float alpha = seen ? exp2(state.maximum - next) : 1.0;
    float sum = 0.0;
    [[unroll]] for (uint j = 0u; j < 16u; ++j) {
        s[j] = seen ? exp2(s[j] - next) : 0.0;
        sum += s[j];
    }
    state.denominator = state.denominator * alpha + sum;
    state.maximum = next;
    return alpha;
}

// The row's whole denominator (both lanes' halves), on both lanes.
float flash_denominator(flash_softmax state) {
    return state.denominator + subgroupShuffleXor(state.denominator, 16u);
}

#define FLASH_DENOMINATOR_INLINE(STATE, OUT_DEN)                             \
    do {                                                                     \
        const float _fdi_d = (STATE).denominator;                            \
        (OUT_DEN) = _fdi_d + subgroupShuffleXor(_fdi_d, 16u);                \
    } while (false)

// The output accumulators of a block over one window of `window` columns
// (columns [column0, column0 + window) of w; window a compile-time constant
// dividing w, at most FLASH_MAX_W): window / 16 fragments, or window / 2
// columns per lane (row lane % 16, columns (lane / 16) window / 2 ..). A
// window narrower than w costs one more score pass per extra window.
uint flash_window(const uint w, const uint window) { return min(window, w); }

#if !SEISMIC_HAS_MATRIX
struct flash_out_group {
    vec4 r01;
    vec4 r23;
};

flash_out_group flash_out_group_zero() {
    return flash_out_group(vec4(0.0), vec4(0.0));
}

void flash_out_group_scale(inout flash_out_group grp, vec4 a) {
    grp.r01 *= vec4(a.x, a.x, a.y, a.y);
    grp.r23 *= vec4(a.z, a.z, a.w, a.w);
}

void flash_out_group_fma(inout flash_out_group grp, vec2 p0, vec2 p1, vec2 p2, vec2 p3, vec2 v0, vec2 v1) {
    grp.r01.x = seismic_fma_rn(p0.y, v1.x, seismic_fma_rn(p0.x, v0.x, grp.r01.x));
    grp.r01.y = seismic_fma_rn(p0.y, v1.y, seismic_fma_rn(p0.x, v0.y, grp.r01.y));
    grp.r01.z = seismic_fma_rn(p1.y, v1.x, seismic_fma_rn(p1.x, v0.x, grp.r01.z));
    grp.r01.w = seismic_fma_rn(p1.y, v1.y, seismic_fma_rn(p1.x, v0.y, grp.r01.w));
    grp.r23.x = seismic_fma_rn(p2.y, v1.x, seismic_fma_rn(p2.x, v0.x, grp.r23.x));
    grp.r23.y = seismic_fma_rn(p2.y, v1.y, seismic_fma_rn(p2.x, v0.y, grp.r23.y));
    grp.r23.z = seismic_fma_rn(p3.y, v1.x, seismic_fma_rn(p3.x, v0.x, grp.r23.z));
    grp.r23.w = seismic_fma_rn(p3.y, v1.y, seismic_fma_rn(p3.x, v0.y, grp.r23.w));
}
#endif

struct flash_output {
#if SEISMIC_HAS_MATRIX
    MATRIX_FRAGMENT_C c0, c1, c2, c3;
#if FLASH_WIDE_WINDOW
    MATRIX_FRAGMENT_C c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15;
#endif
#else
    flash_out_group g0, g1, g2, g3;
#if FLASH_WIDE_WINDOW
    flash_out_group g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15;
#endif
#endif
};

#if !SEISMIC_HAS_MATRIX
vec2 flash_output_pair(flash_output o, uint g, uint i) {
    flash_out_group grp;
    switch (g) {
    case 0u: grp = o.g0; break;
    case 1u: grp = o.g1; break;
    case 2u: grp = o.g2; break;
    case 3u: grp = o.g3; break;
#if FLASH_WIDE_WINDOW
    case 4u: grp = o.g4; break;
    case 5u: grp = o.g5; break;
    case 6u: grp = o.g6; break;
    case 7u: grp = o.g7; break;
    case 8u: grp = o.g8; break;
    case 9u: grp = o.g9; break;
    case 10u: grp = o.g10; break;
    case 11u: grp = o.g11; break;
    case 12u: grp = o.g12; break;
    case 13u: grp = o.g13; break;
    case 14u: grp = o.g14; break;
    case 15u: grp = o.g15; break;
#endif
    default: grp = flash_out_group_zero(); break;
    }
    return i == 0u ? grp.r01.xy : (i == 1u ? grp.r01.zw : (i == 2u ? grp.r23.xy : grp.r23.zw));
}

void flash_rescale_apply(inout flash_output o, vec4 a, const uint w, const uint window) {
    const uint groups = flash_window(w, window) / 16u;
    if (0u < groups) flash_out_group_scale(o.g0, a);
    if (1u < groups) flash_out_group_scale(o.g1, a);
    if (2u < groups) flash_out_group_scale(o.g2, a);
    if (3u < groups) flash_out_group_scale(o.g3, a);
#if FLASH_WIDE_WINDOW
    if (4u < groups) flash_out_group_scale(o.g4, a);
    if (5u < groups) flash_out_group_scale(o.g5, a);
    if (6u < groups) flash_out_group_scale(o.g6, a);
    if (7u < groups) flash_out_group_scale(o.g7, a);
    if (8u < groups) flash_out_group_scale(o.g8, a);
    if (9u < groups) flash_out_group_scale(o.g9, a);
    if (10u < groups) flash_out_group_scale(o.g10, a);
    if (11u < groups) flash_out_group_scale(o.g11, a);
    if (12u < groups) flash_out_group_scale(o.g12, a);
    if (13u < groups) flash_out_group_scale(o.g13, a);
    if (14u < groups) flash_out_group_scale(o.g14, a);
    if (15u < groups) flash_out_group_scale(o.g15, a);
#endif
}

void flash_accum_group(inout flash_out_group grp, uint v_base, uint j, uint pitch, uint col,
    vec2 p0, vec2 p1, vec2 p2, vec2 p3) {
    const vec2 v0 = seismic_unpack_f16x2(seismic_shared_u32[(v_base + j * pitch + col) / 2u]);
    const vec2 v1 = seismic_unpack_f16x2(seismic_shared_u32[(v_base + (j + 1u) * pitch + col) / 2u]);
    flash_out_group_fma(grp, p0, p1, p2, p3, v0, v1);
}
#endif

// Clears the fragments (columns) a window uses; the others stay unused.
void flash_output_clear(const uint w, const uint window, inout flash_output o) {
#if SEISMIC_HAS_MATRIX
    const uint frags = flash_window(w, window) / 16u;
    const MATRIX_FRAGMENT_C z = matrix_zero();
    if (0u < frags) o.c0 = z;
    if (1u < frags) o.c1 = z;
    if (2u < frags) o.c2 = z;
    if (3u < frags) o.c3 = z;
#if FLASH_WIDE_WINDOW
    if (4u < frags) o.c4 = z;
    if (5u < frags) o.c5 = z;
    if (6u < frags) o.c6 = z;
    if (7u < frags) o.c7 = z;
    if (8u < frags) o.c8 = z;
    if (9u < frags) o.c9 = z;
    if (10u < frags) o.c10 = z;
    if (11u < frags) o.c11 = z;
    if (12u < frags) o.c12 = z;
    if (13u < frags) o.c13 = z;
    if (14u < frags) o.c14 = z;
    if (15u < frags) o.c15 = z;
#endif
#else
    const uint groups = flash_window(w, window) / 16u;
    const flash_out_group z = flash_out_group_zero();
    if (0u < groups) o.g0 = z;
    if (1u < groups) o.g1 = z;
    if (2u < groups) o.g2 = z;
    if (3u < groups) o.g3 = z;
#if FLASH_WIDE_WINDOW
    if (4u < groups) o.g4 = z;
    if (5u < groups) o.g5 = z;
    if (6u < groups) o.g6 = z;
    if (7u < groups) o.g7 = z;
    if (8u < groups) o.g8 = z;
    if (9u < groups) o.g9 = z;
    if (10u < groups) o.g10 = z;
    if (11u < groups) o.g11 = z;
    if (12u < groups) o.g12 = z;
    if (13u < groups) o.g13 = z;
    if (14u < groups) o.g14 = z;
    if (15u < groups) o.g15 = z;
#endif
#endif
}

// O <- diag(alpha) O for the lane rows' factors `alpha` (from
// `flash_online`). The product is skipped when no row's maximum grew, the
// barriers never: every subgroup passes them whatever its rows' maxima did.
// Every lane of the subgroup calls it, after `flash_publish_probabilities`.
void flash_rescale(uint scratch, float alpha, const uint w, const uint window, inout flash_output o) {
    const bool grew = !seismic_subgroup_all(alpha == 1.0);
#if SEISMIC_HAS_MATRIX
    // The factors as a 16 x 16 accumulator fragment, row r all alpha_r: each
    // lane writes half of its row.
    const uint lane = SEISMIC_LANE;
    if (grew) {
        const uvec4 a4 = uvec4(floatBitsToUint(alpha));
        const uint base = (scratch + FLASH_FACTORS + (lane % 16u) * 16u + 8u * (lane / 16u)) / 4u;
        seismic_shared_uvec4[base] = a4;
        seismic_shared_uvec4[base + 1u] = a4;
    }
    subgroupMemoryBarrierShared();
    subgroupBarrier();
    if (grew) {
        MATRIX_FRAGMENT_C factors;
        coopMatLoad(factors, seismic_shared_f32, scratch + FLASH_FACTORS, 16u, gl_CooperativeMatrixLayoutRowMajor);
        const uint frags = flash_window(w, window) / 16u;
        if (0u < frags) o.c0 = o.c0 * factors;
        if (1u < frags) o.c1 = o.c1 * factors;
        if (2u < frags) o.c2 = o.c2 * factors;
        if (3u < frags) o.c3 = o.c3 * factors;
#if FLASH_WIDE_WINDOW
        if (4u < frags) o.c4 = o.c4 * factors;
        if (5u < frags) o.c5 = o.c5 * factors;
        if (6u < frags) o.c6 = o.c6 * factors;
        if (7u < frags) o.c7 = o.c7 * factors;
        if (8u < frags) o.c8 = o.c8 * factors;
        if (9u < frags) o.c9 = o.c9 * factors;
        if (10u < frags) o.c10 = o.c10 * factors;
        if (11u < frags) o.c11 = o.c11 * factors;
        if (12u < frags) o.c12 = o.c12 * factors;
        if (13u < frags) o.c13 = o.c13 * factors;
        if (14u < frags) o.c14 = o.c14 * factors;
        if (15u < frags) o.c15 = o.c15 * factors;
#endif
    }
    subgroupBarrier();
#else
    // Shuffles stay outside `if (grew)` so both logical subgroups of a 64-lane
    // hardware wave always participate uniformly.
    const uint rq = SEISMIC_LANE % 4u;
    const vec4 a = vec4(
        seismic_shuffle(alpha, rq + 0u),
        seismic_shuffle(alpha, rq + 4u),
        seismic_shuffle(alpha, rq + 8u),
        seismic_shuffle(alpha, rq + 12u));
    if (grew)
        flash_rescale_apply(o, a, w, window);
#endif
}

#if SEISMIC_HAS_MATRIX
#if FLASH_WIDE_WINDOW
#define FLASH_RESCALE_WIDE_FRAGS(O, FRAGS, FAC)                              \
    if (4u < (FRAGS)) (O).c4 = (O).c4 * (FAC);                               \
    if (5u < (FRAGS)) (O).c5 = (O).c5 * (FAC);                               \
    if (6u < (FRAGS)) (O).c6 = (O).c6 * (FAC);                               \
    if (7u < (FRAGS)) (O).c7 = (O).c7 * (FAC);                               \
    if (8u < (FRAGS)) (O).c8 = (O).c8 * (FAC);                               \
    if (9u < (FRAGS)) (O).c9 = (O).c9 * (FAC);                               \
    if (10u < (FRAGS)) (O).c10 = (O).c10 * (FAC);                            \
    if (11u < (FRAGS)) (O).c11 = (O).c11 * (FAC);                            \
    if (12u < (FRAGS)) (O).c12 = (O).c12 * (FAC);                            \
    if (13u < (FRAGS)) (O).c13 = (O).c13 * (FAC);                            \
    if (14u < (FRAGS)) (O).c14 = (O).c14 * (FAC);                            \
    if (15u < (FRAGS)) (O).c15 = (O).c15 * (FAC);
#else
#define FLASH_RESCALE_WIDE_FRAGS(O, FRAGS, FAC)
#endif
#define FLASH_RESCALE_INLINE(SCRATCH, ALPHA, W, WINDOW, O)                   \
    do {                                                                     \
        const float _fri_alpha = (ALPHA);                                    \
        const bool _fri_grew = !seismic_subgroup_all(_fri_alpha == 1.0);     \
        const uint _fri_sc = (SCRATCH);                                      \
        const uint _fri_lane = SEISMIC_LANE;                                 \
        if (_fri_grew) {                                                     \
            const uvec4 _fri_a4 = uvec4(floatBitsToUint(_fri_alpha));        \
            const uint _fri_base = (_fri_sc + FLASH_FACTORS + (_fri_lane % 16u) * 16u + 8u * (_fri_lane / 16u)) / 4u; \
            seismic_shared_uvec4[_fri_base] = _fri_a4;                       \
            seismic_shared_uvec4[_fri_base + 1u] = _fri_a4;                  \
        }                                                                    \
        subgroupMemoryBarrierShared();                                       \
        subgroupBarrier();                                                   \
        if (_fri_grew) {                                                     \
            MATRIX_FRAGMENT_C _fri_fac;                                      \
            coopMatLoad(_fri_fac, seismic_shared_f32, _fri_sc + FLASH_FACTORS, 16u, gl_CooperativeMatrixLayoutRowMajor); \
            const uint _fri_frags = flash_window((W), (WINDOW)) / 16u;       \
            if (0u < _fri_frags) (O).c0 = (O).c0 * _fri_fac;                 \
            if (1u < _fri_frags) (O).c1 = (O).c1 * _fri_fac;                 \
            if (2u < _fri_frags) (O).c2 = (O).c2 * _fri_fac;                 \
            if (3u < _fri_frags) (O).c3 = (O).c3 * _fri_fac;                 \
            FLASH_RESCALE_WIDE_FRAGS((O), _fri_frags, _fri_fac)              \
        }                                                                    \
        subgroupBarrier();                                                   \
    } while (false)
#else
#define FLASH_RESCALE_INLINE(SCRATCH, ALPHA, W, WINDOW, O)                   \
    do {                                                                     \
        const float _fri_alpha = (ALPHA);                                    \
        const bool _fri_grew = !seismic_subgroup_all(_fri_alpha == 1.0);     \
        const uint _fri_rq = SEISMIC_LANE % 4u;                              \
        const vec4 _fri_a = vec4(                                            \
            seismic_shuffle(_fri_alpha, _fri_rq + 0u),                       \
            seismic_shuffle(_fri_alpha, _fri_rq + 4u),                       \
            seismic_shuffle(_fri_alpha, _fri_rq + 8u),                       \
            seismic_shuffle(_fri_alpha, _fri_rq + 12u));                     \
        if (_fri_grew)                                                       \
            flash_rescale_apply((O), _fri_a, (W), (WINDOW));                 \
    } while (false)
#endif

// O += P V over the window's columns of the V tile at shared half `v_base`;
// P at shared half `p_half` (row pitch 32).
void flash_accumulate(uint p_half, uint v_base, const uint w, const uint window, uint column0, inout flash_output o) {
    const uint pitch = flash_pitch(w);
    const uint width = flash_window(w, window);
#if SEISMIC_HAS_MATRIX
    MATRIX_FRAGMENT_A p0, p1;
    coopMatLoad(p0, seismic_shared_f16, p_half, 32u, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(p1, seismic_shared_f16, p_half + 16u, 32u, gl_CooperativeMatrixLayoutRowMajor);
    const uint frags = width / 16u;
#define FLASH_ACCUM_MAT_FRAG(D_LIT, C_FIELD)                                 \
    if ((D_LIT) < frags) {                                                   \
        MATRIX_FRAGMENT_B _fam_v0, _fam_v1;                                  \
        coopMatLoad(_fam_v0, seismic_shared_f16, v_base + column0 + 16u * (D_LIT), pitch, gl_CooperativeMatrixLayoutRowMajor); \
        C_FIELD = coopMatMulAdd(p0, _fam_v0, C_FIELD);                       \
        coopMatLoad(_fam_v1, seismic_shared_f16, v_base + 16u * pitch + column0 + 16u * (D_LIT), pitch, gl_CooperativeMatrixLayoutRowMajor); \
        C_FIELD = coopMatMulAdd(p1, _fam_v1, C_FIELD);                       \
    }
    FLASH_ACCUM_MAT_FRAG(0u, o.c0) FLASH_ACCUM_MAT_FRAG(1u, o.c1)
    FLASH_ACCUM_MAT_FRAG(2u, o.c2) FLASH_ACCUM_MAT_FRAG(3u, o.c3)
#if FLASH_WIDE_WINDOW
    FLASH_ACCUM_MAT_FRAG(4u, o.c4)   FLASH_ACCUM_MAT_FRAG(5u, o.c5)
    FLASH_ACCUM_MAT_FRAG(6u, o.c6)   FLASH_ACCUM_MAT_FRAG(7u, o.c7)
    FLASH_ACCUM_MAT_FRAG(8u, o.c8)   FLASH_ACCUM_MAT_FRAG(9u, o.c9)
    FLASH_ACCUM_MAT_FRAG(10u, o.c10) FLASH_ACCUM_MAT_FRAG(11u, o.c11)
    FLASH_ACCUM_MAT_FRAG(12u, o.c12) FLASH_ACCUM_MAT_FRAG(13u, o.c13)
    FLASH_ACCUM_MAT_FRAG(14u, o.c14) FLASH_ACCUM_MAT_FRAG(15u, o.c15)
#endif
#undef FLASH_ACCUM_MAT_FRAG
#else
    // 4-row x (width / 8)-column outer-product register tile: lane owns rows
    // rq + 4i and column pairs 16g + 2cq .. +1 (rq = lane % 4, cq = lane / 4),
    // stored in `o.g{g}`, cutting V LDS loads 4x with zero bank conflicts and
    // exact ascending-j FMA order.
    const uint lane = SEISMIC_LANE;
    const uint rq = lane % 4u, cq = lane / 4u;
    const uint groups = width / 16u;
    const uint col_base = column0 + 2u * cq;
    for (uint j = 0u; j < FLASH_KEYS; j += 2u) {
        const vec2 p0 = seismic_unpack_f16x2(seismic_shared_u32[(p_half + (rq + 0u) * 32u + j) / 2u]);
        const vec2 p1 = seismic_unpack_f16x2(seismic_shared_u32[(p_half + (rq + 4u) * 32u + j) / 2u]);
        const vec2 p2 = seismic_unpack_f16x2(seismic_shared_u32[(p_half + (rq + 8u) * 32u + j) / 2u]);
        const vec2 p3 = seismic_unpack_f16x2(seismic_shared_u32[(p_half + (rq + 12u) * 32u + j) / 2u]);
        if (0u < groups) flash_accum_group(o.g0, v_base, j, pitch, col_base + 0u, p0, p1, p2, p3);
        if (1u < groups) flash_accum_group(o.g1, v_base, j, pitch, col_base + 16u, p0, p1, p2, p3);
        if (2u < groups) flash_accum_group(o.g2, v_base, j, pitch, col_base + 32u, p0, p1, p2, p3);
        if (3u < groups) flash_accum_group(o.g3, v_base, j, pitch, col_base + 48u, p0, p1, p2, p3);
#if FLASH_WIDE_WINDOW
        if (4u < groups) flash_accum_group(o.g4, v_base, j, pitch, col_base + 64u, p0, p1, p2, p3);
        if (5u < groups) flash_accum_group(o.g5, v_base, j, pitch, col_base + 80u, p0, p1, p2, p3);
        if (6u < groups) flash_accum_group(o.g6, v_base, j, pitch, col_base + 96u, p0, p1, p2, p3);
        if (7u < groups) flash_accum_group(o.g7, v_base, j, pitch, col_base + 112u, p0, p1, p2, p3);
        if (8u < groups) flash_accum_group(o.g8, v_base, j, pitch, col_base + 128u, p0, p1, p2, p3);
        if (9u < groups) flash_accum_group(o.g9, v_base, j, pitch, col_base + 144u, p0, p1, p2, p3);
        if (10u < groups) flash_accum_group(o.g10, v_base, j, pitch, col_base + 160u, p0, p1, p2, p3);
        if (11u < groups) flash_accum_group(o.g11, v_base, j, pitch, col_base + 176u, p0, p1, p2, p3);
        if (12u < groups) flash_accum_group(o.g12, v_base, j, pitch, col_base + 192u, p0, p1, p2, p3);
        if (13u < groups) flash_accum_group(o.g13, v_base, j, pitch, col_base + 208u, p0, p1, p2, p3);
        if (14u < groups) flash_accum_group(o.g14, v_base, j, pitch, col_base + 224u, p0, p1, p2, p3);
        if (15u < groups) flash_accum_group(o.g15, v_base, j, pitch, col_base + 240u, p0, p1, p2, p3);
#endif
    }
#endif
}

// The lane's outputs of the window: value q (q < window / 2) sits at block
// row `flash_output_row(q)`, column `flash_output_column(w, window, column0,
// q)` (of w). The matrix path publishes each fragment through the subgroup's
// scratch: call `flash_output_value` for q = 0 .. window / 2 - 1 in order
// from every lane, after a barrier that frees the scratch.
uint flash_output_row(uint q) {
#if SEISMIC_HAS_MATRIX
    return (8u * SEISMIC_LANE + q % 8u) / 16u;
#else
    return (SEISMIC_LANE % 4u) + 4u * ((q % 8u) / 2u);
#endif
}

uint flash_output_column(const uint w, const uint window, uint column0, uint q) {
#if SEISMIC_HAS_MATRIX
    return column0 + 16u * (q / 8u) + (8u * SEISMIC_LANE + q % 8u) % 16u;
#else
    return column0 + 16u * (q / 8u) + 2u * (SEISMIC_LANE / 4u) + (q % 2u);
#endif
}

#if SEISMIC_HAS_MATRIX
#if FLASH_WIDE_WINDOW
#define FLASH_STORE_WIDE_FRAGMENTS(O, SCRATCH)                               \
    case 4u:  coopMatStore((O).c4,  seismic_shared_f32, (SCRATCH), 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
    case 5u:  coopMatStore((O).c5,  seismic_shared_f32, (SCRATCH), 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
    case 6u:  coopMatStore((O).c6,  seismic_shared_f32, (SCRATCH), 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
    case 7u:  coopMatStore((O).c7,  seismic_shared_f32, (SCRATCH), 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
    case 8u:  coopMatStore((O).c8,  seismic_shared_f32, (SCRATCH), 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
    case 9u:  coopMatStore((O).c9,  seismic_shared_f32, (SCRATCH), 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
    case 10u: coopMatStore((O).c10, seismic_shared_f32, (SCRATCH), 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
    case 11u: coopMatStore((O).c11, seismic_shared_f32, (SCRATCH), 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
    case 12u: coopMatStore((O).c12, seismic_shared_f32, (SCRATCH), 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
    case 13u: coopMatStore((O).c13, seismic_shared_f32, (SCRATCH), 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
    case 14u: coopMatStore((O).c14, seismic_shared_f32, (SCRATCH), 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
    case 15u: coopMatStore((O).c15, seismic_shared_f32, (SCRATCH), 16u, gl_CooperativeMatrixLayoutRowMajor); break;
#else
#define FLASH_STORE_WIDE_FRAGMENTS(O, SCRATCH)
#endif

#define FLASH_OUTPUT_VALUE_INLINE(O, SCRATCH, Q, OUT_VAL)                    \
    do {                                                                     \
        const uint _fov_sc = (SCRATCH);                                      \
        const uint _fov_q = (Q);                                             \
        if (_fov_q % 8u == 0u) {                                             \
            subgroupBarrier();                                               \
            switch (_fov_q / 8u) {                                           \
            case 0u: coopMatStore((O).c0, seismic_shared_f32, _fov_sc, 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
            case 1u: coopMatStore((O).c1, seismic_shared_f32, _fov_sc, 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
            case 2u: coopMatStore((O).c2, seismic_shared_f32, _fov_sc, 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
            case 3u: coopMatStore((O).c3, seismic_shared_f32, _fov_sc, 16u, gl_CooperativeMatrixLayoutRowMajor); break; \
            FLASH_STORE_WIDE_FRAGMENTS((O), _fov_sc)                         \
            default: break;                                                  \
            }                                                                \
            subgroupMemoryBarrierShared();                                   \
            subgroupBarrier();                                               \
        }                                                                    \
        (OUT_VAL) = seismic_shared_f32[_fov_sc + 8u * SEISMIC_LANE + _fov_q % 8u]; \
    } while (false)
#endif

float flash_output_value(inout flash_output o, uint scratch, uint q) {
#if SEISMIC_HAS_MATRIX
    float val;
    FLASH_OUTPUT_VALUE_INLINE(o, scratch, q, val);
    return val;
#else
    const vec2 pair = flash_output_pair(o, q / 8u, (q % 8u) / 2u);
    return (q & 1u) == 0u ? pair.x : pair.y;
#endif
}
