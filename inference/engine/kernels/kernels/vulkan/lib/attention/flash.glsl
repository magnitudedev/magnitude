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
#else
#define FLASH_WINDOW 64u
#endif

layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer flash_f16_rows { float16_t v[]; };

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
        seismic_shared_uvec4[(base + k * flash_pitch(w) + c) / 8u] = bits;
    }
}

// The block's scores S = Q K^T (16 rows x FLASH_KEYS keys, F32), held in
// registers while they accumulate: a head wider than FLASH_MAX_W is scored
// over column chunks staged in turn (`flash_scores_add` per chunk), then
// published to the block's shared scratch (row-major, 32 floats per row).
struct flash_scores_state {
#if SEISMIC_HAS_MATRIX
    MATRIX_FRAGMENT_C s[2];
#else
    float s[16];
#endif
};

void flash_scores_clear(out flash_scores_state state) {
#if SEISMIC_HAS_MATRIX
    state.s[0] = matrix_zero();
    state.s[1] = matrix_zero();
#else
    [[unroll]] for (uint j = 0u; j < 16u; ++j)
        state.s[j] = 0.0;
#endif
}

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
            [[unroll]] for (uint j = 0u; j < 2u; ++j) {
                MATRIX_FRAGMENT_B b;
                coopMatLoad(b, seismic_shared_f16, k_base + j * 16u * pitch + d, pitch, gl_CooperativeMatrixLayoutColumnMajor);
                state.s[j] = coopMatMulAdd(a, b, state.s[j]);
            }
        }
    }
#else
    // 4 x 4 outer-product register tile: lane owns query rows rq + 4i and
    // keys kq + 8j (rq = lane % 4, kq = lane / 4), cutting LDS loads and
    // unpacks 4x with zero LDS bank conflicts and exact ascending-d order.
    const uint lane = SEISMIC_LANE;
    const uint rq = lane % 4u, kq = lane / 4u;
    for (uint d = 0u; d < w; d += 8u) {
        uvec4 qv[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i)
            qv[i] = element_uvec4_at(q + (uint64_t(rq + 4u * i) * q_stride + uint64_t(d)) * 2ul);
        [[unroll]] for (uint p = 0u; p < 4u; ++p) {
            const uint col = d + 2u * p;
            vec2 x[4], k[4];
            [[unroll]] for (uint i = 0u; i < 4u; ++i)
                x[i] = seismic_unpack_f16x2(qv[i][p]);
            [[unroll]] for (uint j = 0u; j < 4u; ++j)
                k[j] = seismic_unpack_f16x2(seismic_shared_u32[(k_base + (kq + 8u * j) * pitch + col) / 2u]);
            [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                    const uint at = 4u * i + j;
                    state.s[at] = seismic_fma_rn(x[i].x, k[j].x, state.s[at]);
                    state.s[at] = seismic_fma_rn(x[i].y, k[j].y, state.s[at]);
                }
            }
        }
    }
#endif
}

void flash_scores_publish(flash_scores_state state, uint scratch) {
    subgroupBarrier();
#if SEISMIC_HAS_MATRIX
    coopMatStore(state.s[0], seismic_shared_f32, scratch, 32u, gl_CooperativeMatrixLayoutRowMajor);
    coopMatStore(state.s[1], seismic_shared_f32, scratch + 16u, 32u, gl_CooperativeMatrixLayoutRowMajor);
#else
    const uint lane = SEISMIC_LANE;
    const uint rq = lane % 4u, kq = lane / 4u;
    [[unroll]] for (uint i = 0u; i < 4u; ++i)
        [[unroll]] for (uint j = 0u; j < 4u; ++j)
            seismic_shared_f32[scratch + (rq + 4u * i) * 32u + kq + 8u * j] = state.s[4u * i + j];
#endif
    subgroupMemoryBarrierShared();
    subgroupBarrier();
}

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
            [[unroll]] for (uint j = 0u; j < 2u; ++j) {
                MATRIX_FRAGMENT_B b;
                coopMatLoad(b, seismic_shared_f16, k_base + j * 16u * pitch + d, pitch, gl_CooperativeMatrixLayoutColumnMajor);
                state.s[j] = coopMatMulAdd(a, b, state.s[j]);
            }
        }
    }
#else
    const uint lane = SEISMIC_LANE;
    const uint rq = lane % 4u, kq = lane / 4u;
    for (uint d = 0u; d < w; d += 2u) {
        vec2 x[4], k[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i)
            x[i] = seismic_unpack_f16x2(seismic_shared_u32[(q_half + (rq + 4u * i) * q_pitch + d) / 2u]);
        [[unroll]] for (uint j = 0u; j < 4u; ++j)
            k[j] = seismic_unpack_f16x2(seismic_shared_u32[(k_base + (kq + 8u * j) * pitch + d) / 2u]);
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                const uint at = 4u * i + j;
                state.s[at] = seismic_fma_rn(x[i].x, k[j].x, state.s[at]);
                state.s[at] = seismic_fma_rn(x[i].y, k[j].y, state.s[at]);
            }
        }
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

// The lane's 16 raw scores of the last `flash_scores`.
void flash_lane_scores(uint scratch, out float s[16]) {
    const uint lane = SEISMIC_LANE;
    const uint base = (scratch + (lane % 16u) * 32u + 16u * (lane / 16u)) / 4u;
    [[unroll]] for (uint g = 0u; g < 4u; ++g) {
        const uvec4 v = seismic_shared_uvec4[base + g];
        s[4u * g + 0u] = uintBitsToFloat(v.x);
        s[4u * g + 1u] = uintBitsToFloat(v.y);
        s[4u * g + 2u] = uintBitsToFloat(v.z);
        s[4u * g + 3u] = uintBitsToFloat(v.w);
    }
}

// Publishes the lane's 16 probabilities (f16) as the block's 16 x 32 P
// matrix over its scratch; returns P's shared half. Every lane must hold its
// scores already (`flash_lane_scores`).
uint flash_publish_probabilities(uint scratch, float p[16]) {
    const uint lane = SEISMIC_LANE;
    const uint p_half = 2u * scratch;
    const uint base = (p_half + (lane % 16u) * 32u + 16u * (lane / 16u)) / 8u;
    subgroupBarrier();
    seismic_shared_uvec4[base] = element_pack8(ELEMENT_F16,
        vec4(p[0], p[2], p[4], p[6]), vec4(p[1], p[3], p[5], p[7]));
    seismic_shared_uvec4[base + 1u] = element_pack8(ELEMENT_F16,
        vec4(p[8], p[10], p[12], p[14]), vec4(p[9], p[11], p[13], p[15]));
    subgroupMemoryBarrierShared();
    subgroupBarrier();
    return p_half;
}

// The online softmax state of the lane's row: its running maximum (shared by
// both lanes of the row) and the lane's half of the running denominator.
struct flash_softmax {
    float maximum;
    float denominator;
};

flash_softmax flash_softmax_start() { return flash_softmax(-FLASH_INF, 0.0); }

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

// The output accumulators of a block over one window of `window` columns
// (columns [column0, column0 + window) of w; window a compile-time constant
// dividing w, at most FLASH_MAX_W): window / 16 fragments, or window / 2
// columns per lane (row lane % 16, columns (lane / 16) window / 2 ..). A
// window narrower than w costs one more score pass per extra window.
uint flash_window(const uint w, const uint window) { return min(window, w); }

struct flash_output {
#if SEISMIC_HAS_MATRIX
    MATRIX_FRAGMENT_C c[FLASH_WINDOW / 16u];
#else
    float c[FLASH_WINDOW / 2u];
#endif
};

// Clears the fragments (columns) a window uses; the others stay unused.
void flash_output_clear(const uint w, const uint window, inout flash_output o) {
#if SEISMIC_HAS_MATRIX
    [[unroll]] for (uint d = 0u; d < FLASH_WINDOW / 16u; ++d)
        if (d < flash_window(w, window) / 16u)
            o.c[d] = matrix_zero();
#else
    [[unroll]] for (uint d = 0u; d < FLASH_WINDOW / 2u; ++d)
        if (d < flash_window(w, window) / 2u)
            o.c[d] = 0.0;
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
        [[unroll]] for (uint d = 0u; d < FLASH_WINDOW / 16u; ++d)
            if (d < flash_window(w, window) / 16u)
                o.c[d] = o.c[d] * factors;
    }
    subgroupBarrier();
#else
    // Shuffles stay outside `if (grew)` so both logical subgroups of a 64-lane
    // hardware wave always participate uniformly.
    const uint rq = SEISMIC_LANE % 4u;
    float a[4];
    [[unroll]] for (uint i = 0u; i < 4u; ++i)
        a[i] = seismic_shuffle(alpha, rq + 4u * i);
    if (grew) {
        const uint groups = flash_window(w, window) / 16u;
        [[unroll]] for (uint g = 0u; g < FLASH_WINDOW / 16u; ++g) {
            if (g < groups) {
                [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                    const uint at = 8u * g + 2u * i;
                    o.c[at] *= a[i];
                    o.c[at + 1u] *= a[i];
                }
            }
        }
    }
#endif
}

// O += P V over the window's columns of the V tile at shared half `v_base`;
// P at shared half `p_half` (row pitch 32).
void flash_accumulate(uint p_half, uint v_base, const uint w, const uint window, uint column0, inout flash_output o) {
    const uint pitch = flash_pitch(w);
    const uint width = flash_window(w, window);
#if SEISMIC_HAS_MATRIX
    MATRIX_FRAGMENT_A p[2];
    coopMatLoad(p[0], seismic_shared_f16, p_half, 32u, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(p[1], seismic_shared_f16, p_half + 16u, 32u, gl_CooperativeMatrixLayoutRowMajor);
    [[unroll]] for (uint d = 0u; d < FLASH_WINDOW / 16u; ++d) {
        if (d < width / 16u) {
            [[unroll]] for (uint j = 0u; j < 2u; ++j) {
                MATRIX_FRAGMENT_B v;
                coopMatLoad(v, seismic_shared_f16, v_base + j * 16u * pitch + column0 + 16u * d, pitch,
                    gl_CooperativeMatrixLayoutRowMajor);
                o.c[d] = coopMatMulAdd(p[j], v, o.c[d]);
            }
        }
    }
#else
    // 4-row x (width / 8)-column outer-product register tile: lane owns rows
    // rq + 4i and column pairs 16g + 2cq .. +1 (rq = lane % 4, cq = lane / 4),
    // stored at `o.c[8g + 2i + p]`, cutting V LDS loads 4x with zero bank
    // conflicts and exact ascending-j FMA order.
    const uint lane = SEISMIC_LANE;
    const uint rq = lane % 4u, cq = lane / 4u;
    const uint groups = width / 16u;
    for (uint j = 0u; j < FLASH_KEYS; j += 2u) {
        vec2 p[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i)
            p[i] = seismic_unpack_f16x2(seismic_shared_u32[(p_half + (rq + 4u * i) * 32u + j) / 2u]);
        [[unroll]] for (uint g = 0u; g < FLASH_WINDOW / 16u; ++g) {
            if (g < groups) {
                const uint col = column0 + 16u * g + 2u * cq;
                const vec2 v0 = seismic_unpack_f16x2(seismic_shared_u32[(v_base + j * pitch + col) / 2u]);
                const vec2 v1 = seismic_unpack_f16x2(seismic_shared_u32[(v_base + (j + 1u) * pitch + col) / 2u]);
                [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                    const uint at = 8u * g + 2u * i;
                    o.c[at] = seismic_fma_rn(p[i].x, v0.x, o.c[at]);
                    o.c[at + 1u] = seismic_fma_rn(p[i].x, v0.y, o.c[at + 1u]);
                    o.c[at] = seismic_fma_rn(p[i].y, v1.x, o.c[at]);
                    o.c[at + 1u] = seismic_fma_rn(p[i].y, v1.y, o.c[at + 1u]);
                }
            }
        }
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

float flash_output_value(inout flash_output o, uint scratch, uint q) {
#if SEISMIC_HAS_MATRIX
    if (q % 8u == 0u) {
        subgroupBarrier();
        // Each fragment by a constant index: indexed by q / 8 at run time
        // (the callers' value loops hold barriers, which the NVIDIA
        // proprietary compiler leaves rolled), the fragments, and every
        // multiply-add on them, sat in local memory (as the projection GEMM's
        // accumulators, `projection_gemm_pair`).
        switch (q / 8u) {
#define FLASH_STORE_FRAGMENT(f) \
        case f: \
            coopMatStore(o.c[f], seismic_shared_f32, scratch, 16u, gl_CooperativeMatrixLayoutRowMajor); \
            break;
        FLASH_STORE_FRAGMENT(0u) FLASH_STORE_FRAGMENT(1u) FLASH_STORE_FRAGMENT(2u) FLASH_STORE_FRAGMENT(3u)
#if SEISMIC_HAS_WIDE_ACCUMULATORS
        FLASH_STORE_FRAGMENT(4u) FLASH_STORE_FRAGMENT(5u) FLASH_STORE_FRAGMENT(6u) FLASH_STORE_FRAGMENT(7u)
        FLASH_STORE_FRAGMENT(8u) FLASH_STORE_FRAGMENT(9u) FLASH_STORE_FRAGMENT(10u) FLASH_STORE_FRAGMENT(11u)
        FLASH_STORE_FRAGMENT(12u) FLASH_STORE_FRAGMENT(13u) FLASH_STORE_FRAGMENT(14u) FLASH_STORE_FRAGMENT(15u)
#endif
#undef FLASH_STORE_FRAGMENT
        }
        subgroupMemoryBarrierShared();
        subgroupBarrier();
    }
    return seismic_shared_f32[scratch + 8u * SEISMIC_LANE + q % 8u];
#else
    return o.c[q];
#endif
}
