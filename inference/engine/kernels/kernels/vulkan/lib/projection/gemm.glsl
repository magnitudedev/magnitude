// The packed projection family's GEMM (M > 8), over `projection.glsl`'s
// prologues, weights and epilogues; its includer includes that file first.
// This file is independent of any entry ABI.
//
// A TM x TN output tile per workgroup of (TM / WM) x (TN / WN) subgroups, each
// owning a WM x WN sub-tile (WM, WN in {16, 32, 64}), stepping K by 64 when
// `PROJECTION_GEMM_WIDE_K` is defined and the 64-wide shared region fits the
// device's group shared memory (TM + TN <= 256 and (TM + TN) * 144 <=
// SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP), else 32. The shared region holds the
// A tile (TM rows) and the B tile (TN weight rows) as f16 with rows padded to
// K + 8 elements (40 or 72). While a step multiplies, every invocation already
// holds the next step's activation values and raw weight packets in registers,
// loaded before the multiply; it stores them after the step's barrier. Neither
// the tile nor the sub-tile shape changes a result: every output is the same
// ascending-K chain (16-deep matrix steps, or single FMAs on the plain path).
//
// Tiles past the last row (`m_rows`) are cheap: their activation rows are not
// read, and each subgroup multiplies only its 16-row fragment rows that hold a
// row before `live_rows`.
//
// Range: bf16 activations can exceed f16's range (a SiLU * up product reaches
// 1e5). Each tile first runs the unscaled K loop while tracking the tile's
// maximum activation magnitude. Whenever every value stays below 2^15
// (`32768.0`, matching `staging_f16_exponent`), the unscaled result is already
// bit-identical to scaled staging and skips the global-memory row scan. If any
// element reaches 2^15 (or is non-finite), the tile falls back to scanning its
// rows and staging each row scaled by 2^-e (e >= 0) so it stays below 2^15,
// then rescales the outputs by 2^e. The per-row scale and inverse scale sit in
// the pad words of the row's A tile slot (words K/2 and K/2 + 1), which the K
// loop never writes.
//
// A GEMM launch declares TM * TN * 32 / (WM * WN) invocations and (TM + TN) *
// 80 shared bytes; TM in {32, 64, 128}, TN in {64, 128}, WM <= TM, WN <= TN.
// The declarations default to 64 x 128 tiles of 32 x 32 sub-tiles (256
// invocations). On an RTX 3090 (NVIDIA 595.91.07, attention_project at
// Qwen3.6 35B prefill shapes) its pipelines' statistics separate the slow
// shapes: every 64 x 64 sub-tile reaches the 255-register ceiling and spills
// (6.2-7.1x the best), and 128 x 128 tiles of 32 x 32 sub-tiles take 128
// registers in each of 512 invocations, the whole register file (6.6x).
// 64 x 128 / 32 x 32 (128 registers, 256 invocations) is the best there, and
// on GB10 its recorded time is 1.12x the best of each GEMM entry (geometric
// mean), where 128 x 128 / 32 x 32 was 1.15x.

// The sub-tile (WM x WN) the template cannot run: the checker excludes it
// from every implementation that includes this template and tunes its
// sub-tile (SEISMIC_TUNE_SUB_M, SEISMIC_TUNE_SUB_N), whatever it declares.
#define PROJECTION_GEMM_SPILLING_SUB_M 64
#define PROJECTION_GEMM_SPILLING_SUB_N 64

// The tile shape is the pipeline's constant, which the includer defines
// before including this file: TM x TN tiles of WM x WN sub-tiles,
// PROJECTION_GEMM_TM, _TN, _WM and _WN (`operator.glsl`: the declaration's
// tuned TILE_M x TILE_N and SUB_M x SUB_N). Every register array of the GEMM
// is sized by it exactly and every loop over one runs to a literal bound, and
// the arrays are the invocation's private variables, read and written in
// place by every GEMM function, never an aggregate passed between functions.
// On the NVIDIA proprietary compiler (GB10) arrays sized for the largest shape
// and passed so (the staged weight packets, the accumulators) sat in 2 KiB of
// local memory an invocation.
#if !defined(PROJECTION_GEMM_TM) || !defined(PROJECTION_GEMM_TN) || !defined(PROJECTION_GEMM_WM) \
    || !defined(PROJECTION_GEMM_WN)
#error "gemm.glsl needs the GEMM shape, PROJECTION_GEMM_TM, _TN, _WM and _WN"
#endif
#if !SEISMIC_HAS_MATRIX && PROJECTION_GEMM_WM < 32
#error "plain GEMM requires PROJECTION_GEMM_WM >= 32"
#endif

#if defined(PROJECTION_GEMM_WIDE_K) && (PROJECTION_GEMM_TM + PROJECTION_GEMM_TN) <= 256 \
    && (PROJECTION_GEMM_TM + PROJECTION_GEMM_TN) * 144 <= SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP
#define PROJECTION_GEMM_STATIC_K 64
#define PROJECTION_GEMM_STATIC_PKTS 2
#define PROJECTION_GEMM_K 64u
#define PROJECTION_GEMM_LDA 72u
#define PROJECTION_GEMM_PKTS 2u
#else
#define PROJECTION_GEMM_STATIC_K 32
#define PROJECTION_GEMM_STATIC_PKTS 1
#define PROJECTION_GEMM_K 32u
#define PROJECTION_GEMM_LDA 40u
#define PROJECTION_GEMM_PKTS 1u
#endif
#if !SEISMIC_HAS_MATRIX && defined(PROJECTION_GEMM_USE_DP4A) && PROJECTION_GEMM_USE_DP4A == 1
#define PROJECTION_GEMM_DP4A 1
#define PROJECTION_GEMM_DP4A_LDA_V4 (PROJECTION_GEMM_PKTS == 2u ? 5u : 3u)
#define PROJECTION_GEMM_DP4A_LDA_U32 (PROJECTION_GEMM_DP4A_LDA_V4 * 4u)
#define PROJECTION_GEMM_DP4A_SCALE_U32 (PROJECTION_GEMM_PKTS * 8u)
#else
#define PROJECTION_GEMM_DP4A 0
#define PROJECTION_GEMM_DP4A_LDA_V4 0u
#endif
// The shape as unsigned constants.
#define PROJECTION_TM uint(PROJECTION_GEMM_TM)
#define PROJECTION_TN uint(PROJECTION_GEMM_TN)
#define PROJECTION_WM uint(PROJECTION_GEMM_WM)
#define PROJECTION_WN uint(PROJECTION_GEMM_WN)
// Invocations and subgroups of a GEMM workgroup. The staging spreads its items
// over them by `SEISMIC_THREAD`, never by the local invocation index: the
// matrix path's cooperative-matrix operations take what it stages (the
// prelude's rule).
#define PROJECTION_GEMM_STATIC_THREADS (PROJECTION_GEMM_TM * PROJECTION_GEMM_TN * 32 / (PROJECTION_GEMM_WM * PROJECTION_GEMM_WN))
#define PROJECTION_GEMM_THREADS (PROJECTION_TM * PROJECTION_TN * 32u / (PROJECTION_WM * PROJECTION_WN))
#define PROJECTION_GEMM_SUBGROUPS (PROJECTION_GEMM_THREADS / 32u)
// Staged items per invocation and step: activation items (8 columns of one
// tile row) and whole weight packets (PROJECTION_GEMM_PKTS 32-element packets
// per tile row: TN * PKTS unpaired, or (TN / 2) * PKTS gate + (TN / 2) * PKTS
// up paired = TN * PKTS total).
#define PROJECTION_GEMM_A_STRIDE (PROJECTION_GEMM_K / 8u)
#define PROJECTION_GEMM_STATIC_A_ITEMS (((PROJECTION_GEMM_STATIC_K / 8) * PROJECTION_GEMM_TM + PROJECTION_GEMM_STATIC_THREADS - 1) / PROJECTION_GEMM_STATIC_THREADS)
#define PROJECTION_GEMM_STATIC_B_ITEMS ((PROJECTION_GEMM_STATIC_PKTS * PROJECTION_GEMM_TN + PROJECTION_GEMM_STATIC_THREADS - 1) / PROJECTION_GEMM_STATIC_THREADS)
#define PROJECTION_GEMM_A_ITEMS uint(PROJECTION_GEMM_STATIC_A_ITEMS)
#define PROJECTION_GEMM_B_ITEMS uint(PROJECTION_GEMM_STATIC_B_ITEMS)
// Matrix fragments (16 x 16) of the sub-tile, or plain 32 x 32 blocks, and the
// lane's output rows that carry a scale.
#if SEISMIC_HAS_MATRIX
#define PROJECTION_GEMM_ACCUMULATORS ((PROJECTION_WM / 16u) * (PROJECTION_WN / 16u))
#define PROJECTION_GEMM_SCALES (PROJECTION_WM / 16u)
#else
#define PROJECTION_GEMM_ACCUMULATORS (32u * (PROJECTION_WM / 32u) * (PROJECTION_WN / 32u))
#define PROJECTION_GEMM_SCALES (PROJECTION_WM / 8u)
#endif
// u32 offsets, within a row's A slot, of its power-of-two rescale (2^e) and
// inverse staging scale (2^-e).
#define PROJECTION_GEMM_ROW_SCALE (PROJECTION_GEMM_K / 2u)
#define PROJECTION_GEMM_ROW_INV_SCALE (PROJECTION_GEMM_K / 2u + 1u)

// The accumulators of the subgroup's WM x WN sub-tile: (WM / 16) x (WN / 16)
// fragments (fragment (i, j) at i * (WN / 16) + j), or per 32 x 32 block
// (bi, bj) (block bi * (WN / 32) + bj) a 4 x 8 register tile per lane with
// bank-conflict-free striping: rows (lane / 4) + 8i (i = 0..3) and column
// pairs 2 (lane % 4) + 8p .. +1 (p = 0..3) of the block, preserving adjacent
// (gate, up) pairs while spreading every lane's 128-bit LDS loads across
// disjoint banks, and the scale 2^e of each of the lane's output rows.
#if SEISMIC_HAS_MATRIX
MATRIX_FRAGMENT_C projection_gemm_c[PROJECTION_GEMM_ACCUMULATORS];
#else
float projection_gemm_c[PROJECTION_GEMM_ACCUMULATORS];
#endif
float projection_gemm_scale[PROJECTION_GEMM_SCALES];
// One step's staged registers: activation item j as f16 words, and weight
// packet item j (one full 32-element packet per tile row; paired tiles split
// [0, TN/2) for gate and [TN/2, TN) for up so no thread loads a packet twice
// and no second packet array is needed).
uvec4 projection_gemm_a[PROJECTION_GEMM_A_ITEMS];
#if PROJECTION_GEMM_DP4A
float projection_gemm_a_scale[PROJECTION_GEMM_A_ITEMS];
#endif
packets_packet projection_gemm_w[PROJECTION_GEMM_B_ITEMS];
#if PROJECTION_GEMM_STATIC_B_ITEMS > 32
#error "projection_gemm_w_valid bitmask supports at most 32 B items per invocation"
#endif
// Bit j is set iff `projection_gemm_w[j]` holds a valid packet (avoids an
// `OpTypeArray` of `OpTypeBool` in Private storage across Vulkan drivers).
uint projection_gemm_w_valid;

// uvec4 index of tile row `row`'s pad word holding its power-of-two rescale
// (`.x` = 2^e) and inverse staging scale (`.y` = 2^-e). Storing all GEMM tile
// data and rescale words through `seismic_shared_u32` keeps non-matrix GEMM on
// the exact same single `Workgroup` block as `packets_stage_tables()`
// (eliminating `seismic_shared_u32` vs `seismic_shared_uvec4` aliasing for
// table-staged quants like `IQ4_XS`/`IQ2_XS` on Windows `AMD_PROPRIETARY` LLPC,
// Issue #716).
uint projection_gemm_row_pad(uint row) {
    return row * (PROJECTION_GEMM_LDA / 8u) + (PROJECTION_GEMM_K / 8u);
}

// The row scan of a bf16 activation: every tile row's exact power-of-two
// scale 2^e and inverse scale 2^-e (e = max(0, exponent(max |x|) - 14)),
// stored in its A slot pad uvec4. Expanded via macro so `barrier()` and
// `seismic_subgroup_max` stay in the entry function under `inline_calls = false`.
#define projection_gemm_scan_rows(IN_ARG, M0_ARG, M_ROWS_ARG) \
    do { \
        const projection_prologue _pgsr_in = (IN_ARG); \
        const uint _pgsr_m0 = (M0_ARG); \
        const uint _pgsr_m_rows = (M_ROWS_ARG); \
        const uint _pgsr_pieces = (_pgsr_in.columns + 7u) / 8u; \
        for (uint _pgsr_rb = 0u; _pgsr_rb < PROJECTION_TM; _pgsr_rb += PROJECTION_GEMM_SUBGROUPS) { \
            const uint _pgsr_row = _pgsr_rb + SEISMIC_SUBGROUP; \
            float _pgsr_lmax = 0.0; \
            bool _pgsr_live; \
            if (seismic_steer(_pgsr_live, _pgsr_row < PROJECTION_TM && _pgsr_m0 + _pgsr_row < _pgsr_m_rows)) { \
                seismic_strided(uint, _pgsr_p, SEISMIC_LANE, _pgsr_pieces, 32u) { \
                    if (_pgsr_live) { \
                        vec4 _pgsr_e, _pgsr_o; \
                        projection_load8(_pgsr_in, _pgsr_m0 + _pgsr_row, 8u * _pgsr_p, 0.0, _pgsr_e, _pgsr_o); \
                        const vec4 _pgsr_big = max(abs(_pgsr_e), abs(_pgsr_o)); \
                        _pgsr_lmax = max(_pgsr_lmax, max(max(_pgsr_big.x, _pgsr_big.y), max(_pgsr_big.z, _pgsr_big.w))); \
                    } \
                } \
            } \
            const float _pgsr_rmax = seismic_subgroup_max(_pgsr_lmax); \
            if (_pgsr_row < PROJECTION_TM && SEISMIC_LANE == 0u) { \
                const int _pgsr_e = staging_f16_exponent(_pgsr_rmax); \
                const uint _pgsr_pad = 4u * projection_gemm_row_pad(_pgsr_row); \
                PROJECTION_SH_F32_STORE(_pgsr_pad, staging_pow2(_pgsr_e)); \
                PROJECTION_SH_F32_STORE(_pgsr_pad + 1u, staging_pow2(-_pgsr_e)); \
            } \
        } \
        barrier(); \
    } while (false)

// The rescale 2^e and inverse staging scale 2^-e of tile row `row`.
float projection_gemm_row_scale(uint row) {
    return PROJECTION_SH_F32_LOAD(4u * projection_gemm_row_pad(row));
}

float projection_gemm_row_inv_scale(uint row) {
    return PROJECTION_SH_F32_LOAD(4u * projection_gemm_row_pad(row) + 1u);
}

// Stage one step's activation registers: item j is columns 8 (item % A_STRIDE)
// .. of tile row item / A_STRIDE, as f16 words. On the fast unscaled path
// (`!scaled`), tracks the sticky unsigned max of sign-cleared F32 bits in
// `tile_max_bits` (`0x47000000u == 32768.0`, and every Inf/NaN is
// `>= 0x7f800000u`) so BF16 tiles that stay below `32768.0` never run
// `projection_gemm_scan_rows` while NaNs can never be masked by `FMax`.
// Constant-index accessors for `projection_gemm_a` (`A_ITEMS <= 4`) so
// `projection_gemm_load_a` stays rolled (no `projection_load8` duplication)
// while avoiding dynamic Private-array `OpAccessChain` indexing.
void projection_gemm_a_set(uint j, uvec4 v) {
#if PROJECTION_GEMM_STATIC_A_ITEMS == 1
    projection_gemm_a[0] = v;
#elif PROJECTION_GEMM_STATIC_A_ITEMS == 2
    if (j == 0u) projection_gemm_a[0] = v; else projection_gemm_a[1] = v;
#elif PROJECTION_GEMM_STATIC_A_ITEMS == 3
    if (j == 0u) projection_gemm_a[0] = v;
    else if (j == 1u) projection_gemm_a[1] = v;
    else projection_gemm_a[2] = v;
#elif PROJECTION_GEMM_STATIC_A_ITEMS == 4
    if (j == 0u) projection_gemm_a[0] = v;
    else if (j == 1u) projection_gemm_a[1] = v;
    else if (j == 2u) projection_gemm_a[2] = v;
    else projection_gemm_a[3] = v;
#else
    projection_gemm_a[j] = v;
#endif
}

uvec4 projection_gemm_a_get(uint j) {
#if PROJECTION_GEMM_STATIC_A_ITEMS == 1
    return projection_gemm_a[0];
#elif PROJECTION_GEMM_STATIC_A_ITEMS == 2
    return j == 0u ? projection_gemm_a[0] : projection_gemm_a[1];
#elif PROJECTION_GEMM_STATIC_A_ITEMS == 3
    return j == 0u ? projection_gemm_a[0] : (j == 1u ? projection_gemm_a[1] : projection_gemm_a[2]);
#elif PROJECTION_GEMM_STATIC_A_ITEMS == 4
    return j < 2u ? (j == 0u ? projection_gemm_a[0] : projection_gemm_a[1])
                  : (j == 2u ? projection_gemm_a[2] : projection_gemm_a[3]);
#else
    return projection_gemm_a[j];
#endif
}

// Expand single-packet B staging (`B_ITEMS == 1`, the default for 64x128/32x32
// and 128x128/32x32 tiles) without a loop so `projection_gemm_w[0]` has zero
// dynamic Private-array `OpAccessChain` indexing and zero code duplication.
#if PROJECTION_GEMM_STATIC_B_ITEMS == 1
#define PROJECTION_GEMM_FOR_B(CALL) do { CALL(0u) } while (false)
#else
#define PROJECTION_GEMM_FOR_B(CALL) \
    [[unroll]] for (uint _pgfb_j = 0u; _pgfb_j < PROJECTION_GEMM_B_ITEMS; ++_pgfb_j) { CALL(_pgfb_j) }
#endif

#if PROJECTION_GEMM_DP4A
// Expanded via macro inside `projection_gemm_k_loop` so `subgroupShuffleXor`
// stays in the entry function under `inline_calls = false` (`AMD_PROPRIETARY`
// LLPC, Issue #716). `SCALED_ARG` and `TILE_MAX_BITS_VAR` are unused because
// DP4A reads FP32 directly with per-32-element dynamic scales. Non-finite
// groups write canonical quiet NaN (`0x7fc00000u`) so GLSL `max` dropping a
// NaN never zeroes the block scale. Even/odd lane pairs combine into `uvec4`
// so `projection_gemm_store_a()` writes through `PROJECTION_SH_UVEC4_STORE`.
#define projection_gemm_load_a(IN_ARG, M0_ARG, M_ROWS_ARG, K0_ARG, SCALED_ARG, TILE_MAX_BITS_VAR) \
    do { \
        const projection_prologue _pgla_in = (IN_ARG); \
        const uint _pgla_m0 = (M0_ARG), _pgla_m_rows = (M_ROWS_ARG), _pgla_k0 = (K0_ARG); \
        [[unroll]] for (uint _pgla_j = 0u; _pgla_j < PROJECTION_GEMM_A_ITEMS; ++_pgla_j) { \
            const uint _pgla_item = SEISMIC_THREAD + _pgla_j * PROJECTION_GEMM_THREADS; \
            const uint _pgla_row = _pgla_item / PROJECTION_GEMM_A_STRIDE; \
            const uint _pgla_col = _pgla_k0 + 8u * (_pgla_item % PROJECTION_GEMM_A_STRIDE); \
            vec4 _pgla_even = vec4(0.0), _pgla_odd = vec4(0.0); \
            if (_pgla_row < PROJECTION_TM && _pgla_m0 + _pgla_row < _pgla_m_rows && _pgla_col < _pgla_in.columns) { \
                projection_load8(_pgla_in, _pgla_m0 + _pgla_row, _pgla_col, 0.0, _pgla_even, _pgla_odd); \
            } \
            const vec4 _pgla_ab = max(abs(_pgla_even), abs(_pgla_odd)); \
            float _pgla_m = max(max(_pgla_ab.x, _pgla_ab.y), max(_pgla_ab.z, _pgla_ab.w)); \
            const bool _pgla_bad = any(isnan(_pgla_even)) || any(isnan(_pgla_odd)) \
                || any(isinf(_pgla_even)) || any(isinf(_pgla_odd)); \
            uint _pgla_bad_grp = _pgla_bad ? 1u : 0u; \
            _pgla_bad_grp |= subgroupShuffleXor(_pgla_bad_grp, 1u); \
            _pgla_bad_grp |= subgroupShuffleXor(_pgla_bad_grp, 2u); \
            _pgla_m = max(_pgla_m, subgroupShuffleXor(_pgla_m, 1u)); \
            _pgla_m = max(_pgla_m, subgroupShuffleXor(_pgla_m, 2u)); \
            const bool _pgla_ok = _pgla_bad_grp == 0u && _pgla_m >= 1.17549435e-38; \
            const float _pgla_pre = _pgla_m >= 8.507059e37 ? 0.25 : 1.0; \
            const float _pgla_inv = _pgla_ok ? seismic_div_rn(1.0, _pgla_m * _pgla_pre) : 0.0; \
            const uint _pgla_q0 = _pgla_ok ? packSnorm4x8((vec4(_pgla_even.x, _pgla_odd.x, _pgla_even.y, _pgla_odd.y) * _pgla_pre) * _pgla_inv) : 0u; \
            const uint _pgla_q1 = _pgla_ok ? packSnorm4x8((vec4(_pgla_even.z, _pgla_odd.z, _pgla_even.w, _pgla_odd.w) * _pgla_pre) * _pgla_inv) : 0u; \
            const uint _pgla_p0 = subgroupShuffleXor(_pgla_q0, 1u); \
            const uint _pgla_p1 = subgroupShuffleXor(_pgla_q1, 1u); \
            projection_gemm_a_set(_pgla_j, uvec4(_pgla_q0, _pgla_q1, _pgla_p0, _pgla_p1)); \
            projection_gemm_a_scale[_pgla_j] = _pgla_bad_grp != 0u ? uintBitsToFloat(0x7fc00000u) : (_pgla_m * (1.0 / 127.0)); \
        } \
    } while (false)
#else
void projection_gemm_load_a(projection_prologue in_, uint m0, uint m_rows, uint k0, const bool scaled,
    inout uint tile_max_bits) {
    [[unroll]] for (uint j = 0u; j < PROJECTION_GEMM_A_ITEMS; ++j) {
        const uint item = SEISMIC_THREAD + j * PROJECTION_GEMM_THREADS;
        const uint row = item / PROJECTION_GEMM_A_STRIDE;
        const uint column = k0 + 8u * (item % PROJECTION_GEMM_A_STRIDE);
        uvec4 packed = uvec4(0u);
        if (row < PROJECTION_TM && m0 + row < m_rows && column < in_.columns) {
            vec4 even;
            vec4 odd;
            projection_load8(in_, m0 + row, column, 0.0, even, odd);
            if (scaled) {
                const float inv = projection_gemm_row_inv_scale(row);
                even *= inv;
                odd *= inv;
            } else if (in_.act == ELEMENT_BF16) {
                const uvec4 ab = max(floatBitsToUint(even) & 0x7fffffffu, floatBitsToUint(odd) & 0x7fffffffu);
                tile_max_bits = max(tile_max_bits, max(max(ab.x, ab.y), max(ab.z, ab.w)));
            }
            packed = element_pack8(ELEMENT_F16, even, odd);
        }
        projection_gemm_a_set(j, packed);
    }
}
#endif

void projection_gemm_store_a() {
#if PROJECTION_GEMM_DP4A
    [[unroll]] for (uint j = 0u; j < PROJECTION_GEMM_A_ITEMS; ++j) {
        const uint item = SEISMIC_THREAD + j * PROJECTION_GEMM_THREADS;
        const uint row = item / PROJECTION_GEMM_A_STRIDE;
        if (row < PROJECTION_TM) {
            const uint chunk = item % PROJECTION_GEMM_A_STRIDE;
            const uint pkt = chunk / 4u;
            const uint in_pkt = chunk % 4u;
            if ((in_pkt & 1u) == 0u)
                PROJECTION_SH_UVEC4_STORE(row * PROJECTION_GEMM_DP4A_LDA_V4 + pkt * 2u + (in_pkt >> 1u), projection_gemm_a_get(j));
            if (in_pkt == 0u)
                PROJECTION_SH_F32_STORE(row * PROJECTION_GEMM_DP4A_LDA_U32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt, projection_gemm_a_scale[j]);
        }
    }
#else
    [[unroll]] for (uint j = 0u; j < PROJECTION_GEMM_A_ITEMS; ++j) {
        const uint item = SEISMIC_THREAD + j * PROJECTION_GEMM_THREADS;
        const uint row = item / PROJECTION_GEMM_A_STRIDE;
        if (row < PROJECTION_TM)
            PROJECTION_SH_UVEC4_STORE(row * (PROJECTION_GEMM_LDA / 8u) + item % PROJECTION_GEMM_A_STRIDE, projection_gemm_a_get(j));
    }
#endif
}

// Load one step's whole 32-element packets for tile items [item_begin, item_end)
// into `projection_gemm_w` (`PROJECTION_GEMM_PKTS` packets per tile row). Each
// packet is loaded by exactly one thread.
void projection_gemm_load_b_of(const int kind, projection_weights w, uint first, const uint item_begin,
    const uint item_end, uint rows, uint k0, uint k) {
    const uint p0 = k0 / 32u;
#if PACKETS_ANY_TRELLIS
#define PROJECTION_GEMM_LOAD_PKT(KIND, W, ROW, P, DST) \
    do { \
        if (PACKETS_IS_TRELLIS(KIND)) { \
            PACKETS_LOAD_TRELLIS_INLINE(KIND, projection_weights_row(W, ROW), (W).geometry, \
                (W).packet_first + (P), false, false, DST); \
        } else { \
            (DST) = projection_packet(KIND, W, ROW, P); \
        } \
    } while (false)
#else
#define PROJECTION_GEMM_LOAD_PKT(KIND, W, ROW, P, DST) \
    do { \
        (DST) = projection_packet(KIND, W, ROW, P); \
    } while (false)
#endif
#define PROJECTION_GEMM_LOAD_B_AT(J) \
    { \
        const uint item = SEISMIC_THREAD + (J) * PROJECTION_GEMM_THREADS; \
        if (item >= item_begin && item < item_end) { \
            const uint local = item - item_begin; \
            const uint block16 = local / (16u * PROJECTION_GEMM_PKTS); \
            const uint in_block = local % (16u * PROJECTION_GEMM_PKTS); \
            const uint pkt_local = in_block / 16u; \
            const uint row_local = block16 * 16u + (in_block % 16u); \
            const uint p = p0 + pkt_local; \
            const bool valid = 32u * p < k; \
            const uint mask = 1u << (J); \
            if (valid) { \
                projection_gemm_w_valid |= mask; \
                PROJECTION_GEMM_LOAD_PKT(kind, w, min(first + row_local, rows - 1u), p, projection_gemm_w[(J)]); \
            } else { \
                projection_gemm_w_valid &= ~mask; \
            } \
        } \
    }
    PROJECTION_GEMM_FOR_B(PROJECTION_GEMM_LOAD_B_AT);
#undef PROJECTION_GEMM_LOAD_B_AT
#undef PROJECTION_GEMM_LOAD_PKT
}

// Decode the staged whole packets for tile items [item_begin, item_end) into
// B rows `tile_row0 + row_local * spacing` at packet offset `pkt_local * 4`
// (all 32 weights = 4 uvec4s decoded once per packet).
void projection_gemm_store_b_of(const int kind, const uint item_begin, const uint item_end, uint tile_row0,
    uint spacing, uint b_word) {
#if PROJECTION_GEMM_DP4A
#define PROJECTION_GEMM_STORE_PKT(KIND, PKT, AT, SCALE_U32) \
    do { \
        uvec4 _pgdp_lo, _pgdp_hi; \
        float _pgdp_scale; \
        if (packets_raw_s8(KIND, PKT, _pgdp_lo, _pgdp_hi, _pgdp_scale)) { \
            PROJECTION_SH_UVEC4_STORE((AT), _pgdp_lo); \
            PROJECTION_SH_UVEC4_STORE((AT) + 1u, _pgdp_hi); \
            PROJECTION_SH_F32_STORE((SCALE_U32), _pgdp_scale); \
        } else { \
            float _pgdp_mb = 0.0; \
            bool _pgdp_bad = false; \
            [[unroll]] for (uint s = 0u; s < 4u; ++s) { \
                vec4 _pgdp_e, _pgdp_o; \
                packets_values(KIND, PKT, s, _pgdp_e, _pgdp_o); \
                if (any(isnan(_pgdp_e)) || any(isnan(_pgdp_o)) || any(isinf(_pgdp_e)) || any(isinf(_pgdp_o))) \
                    _pgdp_bad = true; \
                const vec4 _pgdp_ab = max(abs(_pgdp_e), abs(_pgdp_o)); \
                _pgdp_mb = max(_pgdp_mb, max(max(_pgdp_ab.x, _pgdp_ab.y), max(_pgdp_ab.z, _pgdp_ab.w))); \
            } \
            const bool _pgdp_ok = !_pgdp_bad && _pgdp_mb >= 1.17549435e-38; \
            const float _pgdp_pre = _pgdp_mb >= 8.507059e37 ? 0.25 : 1.0; \
            const float _pgdp_inv = _pgdp_ok ? seismic_div_rn(1.0, _pgdp_mb * _pgdp_pre) : 0.0; \
            uvec4 _pgdp_q0, _pgdp_q1; \
            [[unroll]] for (uint s = 0u; s < 4u; ++s) { \
                vec4 _pgdp_e, _pgdp_o; \
                packets_values(KIND, PKT, s, _pgdp_e, _pgdp_o); \
                const uint _pgdp_w0 = _pgdp_ok ? packSnorm4x8((vec4(_pgdp_e.x, _pgdp_o.x, _pgdp_e.y, _pgdp_o.y) * _pgdp_pre) * _pgdp_inv) : 0u; \
                const uint _pgdp_w1 = _pgdp_ok ? packSnorm4x8((vec4(_pgdp_e.z, _pgdp_o.z, _pgdp_e.w, _pgdp_o.w) * _pgdp_pre) * _pgdp_inv) : 0u; \
                if (s == 0u) { _pgdp_q0.x = _pgdp_w0; _pgdp_q0.y = _pgdp_w1; } \
                else if (s == 1u) { _pgdp_q0.z = _pgdp_w0; _pgdp_q0.w = _pgdp_w1; } \
                else if (s == 2u) { _pgdp_q1.x = _pgdp_w0; _pgdp_q1.y = _pgdp_w1; } \
                else { _pgdp_q1.z = _pgdp_w0; _pgdp_q1.w = _pgdp_w1; } \
            } \
            PROJECTION_SH_UVEC4_STORE((AT), _pgdp_q0); \
            PROJECTION_SH_UVEC4_STORE((AT) + 1u, _pgdp_q1); \
            PROJECTION_SH_F32_STORE((SCALE_U32), _pgdp_bad ? uintBitsToFloat(0x7fc00000u) : (_pgdp_mb * (1.0 / 127.0))); \
        } \
    } while (false)
#define PROJECTION_GEMM_STORE_B_AT(J) \
    { \
        const uint item = SEISMIC_THREAD + (J) * PROJECTION_GEMM_THREADS; \
        if (item >= item_begin && item < item_end) { \
            const uint local = item - item_begin; \
            const uint block16 = local / (16u * PROJECTION_GEMM_PKTS); \
            const uint in_block = local % (16u * PROJECTION_GEMM_PKTS); \
            const uint pkt_local = in_block / 16u; \
            const uint row_local = block16 * 16u + (in_block % 16u); \
            const uint row_v4 = b_word + (tile_row0 + row_local * spacing) * PROJECTION_GEMM_DP4A_LDA_V4; \
            const uint at = row_v4 + pkt_local * 2u; \
            const uint scale_u32 = row_v4 * 4u + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt_local; \
            if ((projection_gemm_w_valid & (1u << (J))) != 0u) { \
                PROJECTION_GEMM_STORE_PKT(kind, projection_gemm_w[(J)], at, scale_u32); \
            } else { \
                PROJECTION_SH_UVEC4_STORE(at, uvec4(0u)); \
                PROJECTION_SH_UVEC4_STORE(at + 1u, uvec4(0u)); \
                PROJECTION_SH_F32_STORE(scale_u32, 0.0); \
            } \
        } \
    }
#else
#if PACKETS_ANY_TRELLIS
#define PROJECTION_GEMM_STORE_PKT(KIND, PKT, AT) \
    do { \
        if (PACKETS_IS_TRELLIS(KIND)) { \
            [[unroll]] for (uint s = 0u; s < 4u; ++s) { \
                vec4 even; \
                vec4 odd; \
                PACKETS_TRELLIS_CODES_INLINE(KIND, PKT, s, even, odd); \
                PROJECTION_SH_UVEC4_STORE((AT) + s, \
                    element_pack8(ELEMENT_F16, even * (PKT).scale0, odd * (PKT).scale0)); \
            } \
        } else { \
            [[unroll]] for (uint s = 0u; s < 4u; ++s) { \
                vec4 even; \
                vec4 odd; \
                packets_values(KIND, PKT, s, even, odd); \
                PROJECTION_SH_UVEC4_STORE((AT) + s, element_pack8(ELEMENT_F16, even, odd)); \
            } \
        } \
    } while (false)
#else
#define PROJECTION_GEMM_STORE_PKT(KIND, PKT, AT) \
    do { \
        [[unroll]] for (uint s = 0u; s < 4u; ++s) { \
            vec4 even; \
            vec4 odd; \
            packets_values(KIND, PKT, s, even, odd); \
            PROJECTION_SH_UVEC4_STORE((AT) + s, element_pack8(ELEMENT_F16, even, odd)); \
        } \
    } while (false)
#endif
#define PROJECTION_GEMM_STORE_B_AT(J) \
    { \
        const uint item = SEISMIC_THREAD + (J) * PROJECTION_GEMM_THREADS; \
        if (item >= item_begin && item < item_end) { \
            const uint local = item - item_begin; \
            const uint block16 = local / (16u * PROJECTION_GEMM_PKTS); \
            const uint in_block = local % (16u * PROJECTION_GEMM_PKTS); \
            const uint pkt_local = in_block / 16u; \
            const uint row_local = block16 * 16u + (in_block % 16u); \
            const uint at = b_word + (tile_row0 + row_local * spacing) * (PROJECTION_GEMM_LDA / 8u) + pkt_local * 4u; \
            if ((projection_gemm_w_valid & (1u << (J))) != 0u) { \
                PROJECTION_GEMM_STORE_PKT(kind, projection_gemm_w[(J)], at); \
            } else { \
                [[unroll]] for (uint s = 0u; s < 4u; ++s) \
                    PROJECTION_SH_UVEC4_STORE(at + s, uvec4(0u)); \
            } \
        } \
    }
#endif
    PROJECTION_GEMM_FOR_B(PROJECTION_GEMM_STORE_B_AT);
#undef PROJECTION_GEMM_STORE_B_AT
#undef PROJECTION_GEMM_STORE_PKT
}
#undef PROJECTION_GEMM_FOR_B

// The weight staging of a kind that may be chosen per workgroup (a segmented
// launch, see the file header): one preprocessor group per distinct kind the
// slots bind, each a constant-kind staging.
#define PROJECTION_GEMM_LOAD_B(KIND) \
    else if (kind == KIND) { \
        projection_gemm_load_b_of(KIND, w, first, item_begin, item_end, rows, k0, k); \
    }
#define PROJECTION_GEMM_STORE_B(KIND) \
    else if (kind == KIND) { \
        projection_gemm_store_b_of(KIND, item_begin, item_end, tile_row0, spacing, b_word); \
    }

void projection_gemm_load_b(int kind, projection_weights w, uint first, const uint item_begin, const uint item_end,
    uint rows, uint k0, uint k) {
#if defined(KERNEL_W0)
    if (kind == PACKETS_W0) {
        projection_gemm_load_b_of(PACKETS_W0, w, first, item_begin, item_end, rows, k0, k);
    }
#if defined(KERNEL_W1) && PACKETS_W1 != PACKETS_W0
    PROJECTION_GEMM_LOAD_B(PACKETS_W1)
#endif
#if defined(KERNEL_W2) && PACKETS_W2 != PACKETS_W0 && PACKETS_W2 != PACKETS_W1
    PROJECTION_GEMM_LOAD_B(PACKETS_W2)
#endif
#if defined(KERNEL_W3) && PACKETS_W3 != PACKETS_W0 && PACKETS_W3 != PACKETS_W1 && PACKETS_W3 != PACKETS_W2
    PROJECTION_GEMM_LOAD_B(PACKETS_W3)
#endif
#if defined(KERNEL_W4) && PACKETS_W4 != PACKETS_W0 && PACKETS_W4 != PACKETS_W1 && PACKETS_W4 != PACKETS_W2 && PACKETS_W4 != PACKETS_W3
    PROJECTION_GEMM_LOAD_B(PACKETS_W4)
#endif
#if defined(KERNEL_W5) && PACKETS_W5 != PACKETS_W0 && PACKETS_W5 != PACKETS_W1 && PACKETS_W5 != PACKETS_W2 && PACKETS_W5 != PACKETS_W3 && PACKETS_W5 != PACKETS_W4
    PROJECTION_GEMM_LOAD_B(PACKETS_W5)
#endif
#if defined(KERNEL_W6) && PACKETS_W6 != PACKETS_W0 && PACKETS_W6 != PACKETS_W1 && PACKETS_W6 != PACKETS_W2 && PACKETS_W6 != PACKETS_W3 && PACKETS_W6 != PACKETS_W4 && PACKETS_W6 != PACKETS_W5
    PROJECTION_GEMM_LOAD_B(PACKETS_W6)
#endif
#if defined(KERNEL_W7) && PACKETS_W7 != PACKETS_W0 && PACKETS_W7 != PACKETS_W1 && PACKETS_W7 != PACKETS_W2 && PACKETS_W7 != PACKETS_W3 && PACKETS_W7 != PACKETS_W4 && PACKETS_W7 != PACKETS_W5 && PACKETS_W7 != PACKETS_W6
    PROJECTION_GEMM_LOAD_B(PACKETS_W7)
#endif
#endif
}

void projection_gemm_store_b(int kind, const uint item_begin, const uint item_end, uint tile_row0, uint spacing,
    uint b_word) {
#if defined(KERNEL_W0)
    if (kind == PACKETS_W0) {
        projection_gemm_store_b_of(PACKETS_W0, item_begin, item_end, tile_row0, spacing, b_word);
    }
#if defined(KERNEL_W1) && PACKETS_W1 != PACKETS_W0
    PROJECTION_GEMM_STORE_B(PACKETS_W1)
#endif
#if defined(KERNEL_W2) && PACKETS_W2 != PACKETS_W0 && PACKETS_W2 != PACKETS_W1
    PROJECTION_GEMM_STORE_B(PACKETS_W2)
#endif
#if defined(KERNEL_W3) && PACKETS_W3 != PACKETS_W0 && PACKETS_W3 != PACKETS_W1 && PACKETS_W3 != PACKETS_W2
    PROJECTION_GEMM_STORE_B(PACKETS_W3)
#endif
#if defined(KERNEL_W4) && PACKETS_W4 != PACKETS_W0 && PACKETS_W4 != PACKETS_W1 && PACKETS_W4 != PACKETS_W2 && PACKETS_W4 != PACKETS_W3
    PROJECTION_GEMM_STORE_B(PACKETS_W4)
#endif
#if defined(KERNEL_W5) && PACKETS_W5 != PACKETS_W0 && PACKETS_W5 != PACKETS_W1 && PACKETS_W5 != PACKETS_W2 && PACKETS_W5 != PACKETS_W3 && PACKETS_W5 != PACKETS_W4
    PROJECTION_GEMM_STORE_B(PACKETS_W5)
#endif
#if defined(KERNEL_W6) && PACKETS_W6 != PACKETS_W0 && PACKETS_W6 != PACKETS_W1 && PACKETS_W6 != PACKETS_W2 && PACKETS_W6 != PACKETS_W3 && PACKETS_W6 != PACKETS_W4 && PACKETS_W6 != PACKETS_W5
    PROJECTION_GEMM_STORE_B(PACKETS_W6)
#endif
#if defined(KERNEL_W7) && PACKETS_W7 != PACKETS_W0 && PACKETS_W7 != PACKETS_W1 && PACKETS_W7 != PACKETS_W2 && PACKETS_W7 != PACKETS_W3 && PACKETS_W7 != PACKETS_W4 && PACKETS_W7 != PACKETS_W5 && PACKETS_W7 != PACKETS_W6
    PROJECTION_GEMM_STORE_B(PACKETS_W7)
#endif
#endif
}

// The subgroup's sub-tile origin in the tile.
uint projection_gemm_row0() { return (SEISMIC_SUBGROUP / (PROJECTION_TN / PROJECTION_WN)) * PROJECTION_WM; }
uint projection_gemm_column0() { return (SEISMIC_SUBGROUP % (PROJECTION_TN / PROJECTION_WN)) * PROJECTION_WN; }

// The multiply of one staged step: `live` fragment rows (0 .. WM / 16) of 16.
void projection_gemm_multiply(uint live) {
    if (live == 0u)
        return;
    const uint row0 = projection_gemm_row0(), column0 = projection_gemm_column0();
    const uint b0 = PROJECTION_TM * PROJECTION_GEMM_LDA;   // B tile, in f16 elements
#if SEISMIC_HAS_MATRIX
#if (PROJECTION_GEMM_WM % 16) != 0 || (PROJECTION_GEMM_WN % 16) != 0
#error "matrix GEMM requires PROJECTION_GEMM_WM and PROJECTION_GEMM_WN to be multiples of 16"
#endif
#if PROJECTION_GEMM_WM > 64 || PROJECTION_GEMM_WN > 64
#error "matrix GEMM supports PROJECTION_GEMM_WM <= 64 and PROJECTION_GEMM_WN <= 64"
#endif
#if PROJECTION_GEMM_WN >= 32
#define PROJECTION_GEMM_MAT_MUL_COL1(I_LIT) \
    projection_gemm_c[(PROJECTION_GEMM_WN / 16) * (I_LIT) + 1] = coopMatMulAdd(a, b1_f, projection_gemm_c[(PROJECTION_GEMM_WN / 16) * (I_LIT) + 1]);
#else
#define PROJECTION_GEMM_MAT_MUL_COL1(I_LIT)
#endif
#if PROJECTION_GEMM_WN >= 48
#define PROJECTION_GEMM_MAT_MUL_COL2(I_LIT) \
    projection_gemm_c[(PROJECTION_GEMM_WN / 16) * (I_LIT) + 2] = coopMatMulAdd(a, b2_f, projection_gemm_c[(PROJECTION_GEMM_WN / 16) * (I_LIT) + 2]);
#else
#define PROJECTION_GEMM_MAT_MUL_COL2(I_LIT)
#endif
#if PROJECTION_GEMM_WN >= 64
#define PROJECTION_GEMM_MAT_MUL_COL3(I_LIT) \
    projection_gemm_c[(PROJECTION_GEMM_WN / 16) * (I_LIT) + 3] = coopMatMulAdd(a, b3_f, projection_gemm_c[(PROJECTION_GEMM_WN / 16) * (I_LIT) + 3]);
#else
#define PROJECTION_GEMM_MAT_MUL_COL3(I_LIT)
#endif
#define PROJECTION_GEMM_MAT_MUL_ROW(I_LIT) \
    if (uint(I_LIT) < live) { \
        MATRIX_FRAGMENT_A a; \
        coopMatLoad(a, seismic_shared_f16, (row0 + 16u * uint(I_LIT)) * PROJECTION_GEMM_LDA + kk, PROJECTION_GEMM_LDA, \
            gl_CooperativeMatrixLayoutRowMajor); \
        projection_gemm_c[(PROJECTION_GEMM_WN / 16) * (I_LIT) + 0] = coopMatMulAdd(a, b0_f, projection_gemm_c[(PROJECTION_GEMM_WN / 16) * (I_LIT) + 0]); \
        PROJECTION_GEMM_MAT_MUL_COL1(I_LIT) \
        PROJECTION_GEMM_MAT_MUL_COL2(I_LIT) \
        PROJECTION_GEMM_MAT_MUL_COL3(I_LIT) \
    }
    [[unroll]] for (uint kk = 0u; kk < PROJECTION_GEMM_K; kk += 16u) {
        MATRIX_FRAGMENT_B b0_f;
        coopMatLoad(b0_f, seismic_shared_f16, b0 + column0 * PROJECTION_GEMM_LDA + kk,
            PROJECTION_GEMM_LDA, gl_CooperativeMatrixLayoutColumnMajor);
#if PROJECTION_GEMM_WN >= 32
        MATRIX_FRAGMENT_B b1_f;
        coopMatLoad(b1_f, seismic_shared_f16, b0 + (column0 + 16u) * PROJECTION_GEMM_LDA + kk,
            PROJECTION_GEMM_LDA, gl_CooperativeMatrixLayoutColumnMajor);
#endif
#if PROJECTION_GEMM_WN >= 48
        MATRIX_FRAGMENT_B b2_f;
        coopMatLoad(b2_f, seismic_shared_f16, b0 + (column0 + 32u) * PROJECTION_GEMM_LDA + kk,
            PROJECTION_GEMM_LDA, gl_CooperativeMatrixLayoutColumnMajor);
#endif
#if PROJECTION_GEMM_WN >= 64
        MATRIX_FRAGMENT_B b3_f;
        coopMatLoad(b3_f, seismic_shared_f16, b0 + (column0 + 48u) * PROJECTION_GEMM_LDA + kk,
            PROJECTION_GEMM_LDA, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        PROJECTION_GEMM_MAT_MUL_ROW(0)
#if PROJECTION_GEMM_WM >= 32
        PROJECTION_GEMM_MAT_MUL_ROW(1)
#endif
#if PROJECTION_GEMM_WM >= 48
        PROJECTION_GEMM_MAT_MUL_ROW(2)
#endif
#if PROJECTION_GEMM_WM >= 64
        PROJECTION_GEMM_MAT_MUL_ROW(3)
#endif
    }
#undef PROJECTION_GEMM_MAT_MUL_ROW
#undef PROJECTION_GEMM_MAT_MUL_COL3
#undef PROJECTION_GEMM_MAT_MUL_COL2
#undef PROJECTION_GEMM_MAT_MUL_COL1
#elif PROJECTION_GEMM_DP4A
    const uint lane = SEISMIC_LANE;
    const uint lane_r = lane / 4u, lane_c = 2u * (lane % 4u);
    const uint lda_v4 = PROJECTION_GEMM_DP4A_LDA_V4;
    const uint lda_u32 = PROJECTION_GEMM_DP4A_LDA_U32;
    const uint b0_v4 = PROJECTION_TM * lda_v4;
    const uint b0_u32 = b0_v4 * 4u;
    const uint bn = PROJECTION_WN / 32u;
#if PROJECTION_GEMM_WM < 32 || PROJECTION_GEMM_WN < 32 \
    || (PROJECTION_GEMM_WM % 32) != 0 || (PROJECTION_GEMM_WN % 32) != 0 \
    || (PROJECTION_GEMM_WM / 32) * (PROJECTION_GEMM_WN / 32) > 4
#error "dp4a GEMM requires 32x32-aligned subgroup tiles (1..4 blocks per subgroup)"
#endif
    // Scalarized DP4A microkernel: no function-local arrays (`acc`/`aw`/`bw`/
    // `sa`/`sb`) and all shared loads go through `seismic_shared_u32` via
    // `PROJECTION_SH_UVEC4_LOAD`/`PROJECTION_SH_F32_LOAD` (Windows AMD LLPC,
    // Issue #716). Processing each 4-column half (`H = 0, 1`) sequentially
    // keeps at most 16 live `int` accumulators (8 for sparse half-tiles).
#define PROJECTION_GEMM_DP4A_DOT4(C0, C1, C2, C3, AW, BW0, BW1, BW2, BW3) \
    do { \
        (C0) = seismic_dp4a_s8(int((AW).x), int((BW0).x), (C0)); \
        (C1) = seismic_dp4a_s8(int((AW).x), int((BW1).x), (C1)); \
        (C2) = seismic_dp4a_s8(int((AW).x), int((BW2).x), (C2)); \
        (C3) = seismic_dp4a_s8(int((AW).x), int((BW3).x), (C3)); \
        (C0) = seismic_dp4a_s8(int((AW).y), int((BW0).y), (C0)); \
        (C1) = seismic_dp4a_s8(int((AW).y), int((BW1).y), (C1)); \
        (C2) = seismic_dp4a_s8(int((AW).y), int((BW2).y), (C2)); \
        (C3) = seismic_dp4a_s8(int((AW).y), int((BW3).y), (C3)); \
        (C0) = seismic_dp4a_s8(int((AW).z), int((BW0).z), (C0)); \
        (C1) = seismic_dp4a_s8(int((AW).z), int((BW1).z), (C1)); \
        (C2) = seismic_dp4a_s8(int((AW).z), int((BW2).z), (C2)); \
        (C3) = seismic_dp4a_s8(int((AW).z), int((BW3).z), (C3)); \
        (C0) = seismic_dp4a_s8(int((AW).w), int((BW0).w), (C0)); \
        (C1) = seismic_dp4a_s8(int((AW).w), int((BW1).w), (C1)); \
        (C2) = seismic_dp4a_s8(int((AW).w), int((BW2).w), (C2)); \
        (C3) = seismic_dp4a_s8(int((AW).w), int((BW3).w), (C3)); \
    } while (false)

#define PROJECTION_GEMM_DP4A_FLUSH_ROW(BLOCK, H, I, SA, C0, C1, C2, C3) \
    do { \
        const float _pgf_sa = (SA); \
        projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 0u] = seismic_fma_rn( \
            uintBitsToFloat(uint((C0) + 0x4b400000)) - 12582912.0, _pgf_sa * _pgd_sb0, \
            projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 0u]); \
        projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 1u] = seismic_fma_rn( \
            uintBitsToFloat(uint((C1) + 0x4b400000)) - 12582912.0, _pgf_sa * _pgd_sb1, \
            projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 1u]); \
        projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 2u] = seismic_fma_rn( \
            uintBitsToFloat(uint((C2) + 0x4b400000)) - 12582912.0, _pgf_sa * _pgd_sb2, \
            projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 2u]); \
        projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 3u] = seismic_fma_rn( \
            uintBitsToFloat(uint((C3) + 0x4b400000)) - 12582912.0, _pgf_sa * _pgd_sb3, \
            projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 3u]); \
    } while (false)

#define PROJECTION_GEMM_DP4A_HALF4(BLOCK, H) \
    do { \
        const uint _pgd_c0 = c0 + 16u * (H); \
        const uint _pgd_c1 = c0 + 16u * (H) + 8u; \
        int _pgd_00 = 0, _pgd_01 = 0, _pgd_02 = 0, _pgd_03 = 0; \
        int _pgd_10 = 0, _pgd_11 = 0, _pgd_12 = 0, _pgd_13 = 0; \
        int _pgd_20 = 0, _pgd_21 = 0, _pgd_22 = 0, _pgd_23 = 0; \
        int _pgd_30 = 0, _pgd_31 = 0, _pgd_32 = 0, _pgd_33 = 0; \
        [[unroll]] for (uint _pgd_k16 = 0u; _pgd_k16 < 2u; ++_pgd_k16) { \
            const uint _pgd_koff = pkt * 2u + _pgd_k16; \
            const uvec4 _pgd_aw0 = PROJECTION_SH_UVEC4_LOAD((r0 + 0u) * lda_v4 + _pgd_koff); \
            const uvec4 _pgd_aw1 = PROJECTION_SH_UVEC4_LOAD((r0 + 8u) * lda_v4 + _pgd_koff); \
            const uvec4 _pgd_aw2 = PROJECTION_SH_UVEC4_LOAD((r0 + 16u) * lda_v4 + _pgd_koff); \
            const uvec4 _pgd_aw3 = PROJECTION_SH_UVEC4_LOAD((r0 + 24u) * lda_v4 + _pgd_koff); \
            const uvec4 _pgd_bw0 = PROJECTION_SH_UVEC4_LOAD(b0_v4 + _pgd_c0 * lda_v4 + _pgd_koff); \
            const uvec4 _pgd_bw1 = PROJECTION_SH_UVEC4_LOAD(b0_v4 + (_pgd_c0 + 1u) * lda_v4 + _pgd_koff); \
            const uvec4 _pgd_bw2 = PROJECTION_SH_UVEC4_LOAD(b0_v4 + _pgd_c1 * lda_v4 + _pgd_koff); \
            const uvec4 _pgd_bw3 = PROJECTION_SH_UVEC4_LOAD(b0_v4 + (_pgd_c1 + 1u) * lda_v4 + _pgd_koff); \
            PROJECTION_GEMM_DP4A_DOT4(_pgd_00, _pgd_01, _pgd_02, _pgd_03, _pgd_aw0, _pgd_bw0, _pgd_bw1, _pgd_bw2, _pgd_bw3); \
            PROJECTION_GEMM_DP4A_DOT4(_pgd_10, _pgd_11, _pgd_12, _pgd_13, _pgd_aw1, _pgd_bw0, _pgd_bw1, _pgd_bw2, _pgd_bw3); \
            PROJECTION_GEMM_DP4A_DOT4(_pgd_20, _pgd_21, _pgd_22, _pgd_23, _pgd_aw2, _pgd_bw0, _pgd_bw1, _pgd_bw2, _pgd_bw3); \
            PROJECTION_GEMM_DP4A_DOT4(_pgd_30, _pgd_31, _pgd_32, _pgd_33, _pgd_aw3, _pgd_bw0, _pgd_bw1, _pgd_bw2, _pgd_bw3); \
        } \
        const float _pgd_sb0 = PROJECTION_SH_F32_LOAD(b0_u32 + _pgd_c0 * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
        const float _pgd_sb1 = PROJECTION_SH_F32_LOAD(b0_u32 + (_pgd_c0 + 1u) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
        const float _pgd_sb2 = PROJECTION_SH_F32_LOAD(b0_u32 + _pgd_c1 * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
        const float _pgd_sb3 = PROJECTION_SH_F32_LOAD(b0_u32 + (_pgd_c1 + 1u) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
        PROJECTION_GEMM_DP4A_FLUSH_ROW(BLOCK, H, 0u, _pgd_sa0, _pgd_00, _pgd_01, _pgd_02, _pgd_03); \
        PROJECTION_GEMM_DP4A_FLUSH_ROW(BLOCK, H, 1u, _pgd_sa1, _pgd_10, _pgd_11, _pgd_12, _pgd_13); \
        PROJECTION_GEMM_DP4A_FLUSH_ROW(BLOCK, H, 2u, _pgd_sa2, _pgd_20, _pgd_21, _pgd_22, _pgd_23); \
        PROJECTION_GEMM_DP4A_FLUSH_ROW(BLOCK, H, 3u, _pgd_sa3, _pgd_30, _pgd_31, _pgd_32, _pgd_33); \
    } while (false)

#define PROJECTION_GEMM_DP4A_HALF2(BLOCK, H) \
    do { \
        const uint _pgd_c0 = c0 + 16u * (H); \
        const uint _pgd_c1 = c0 + 16u * (H) + 8u; \
        int _pgd_00 = 0, _pgd_01 = 0, _pgd_02 = 0, _pgd_03 = 0; \
        int _pgd_10 = 0, _pgd_11 = 0, _pgd_12 = 0, _pgd_13 = 0; \
        [[unroll]] for (uint _pgd_k16 = 0u; _pgd_k16 < 2u; ++_pgd_k16) { \
            const uint _pgd_koff = pkt * 2u + _pgd_k16; \
            const uvec4 _pgd_aw0 = PROJECTION_SH_UVEC4_LOAD((r0 + 0u) * lda_v4 + _pgd_koff); \
            const uvec4 _pgd_aw1 = PROJECTION_SH_UVEC4_LOAD((r0 + 8u) * lda_v4 + _pgd_koff); \
            const uvec4 _pgd_bw0 = PROJECTION_SH_UVEC4_LOAD(b0_v4 + _pgd_c0 * lda_v4 + _pgd_koff); \
            const uvec4 _pgd_bw1 = PROJECTION_SH_UVEC4_LOAD(b0_v4 + (_pgd_c0 + 1u) * lda_v4 + _pgd_koff); \
            const uvec4 _pgd_bw2 = PROJECTION_SH_UVEC4_LOAD(b0_v4 + _pgd_c1 * lda_v4 + _pgd_koff); \
            const uvec4 _pgd_bw3 = PROJECTION_SH_UVEC4_LOAD(b0_v4 + (_pgd_c1 + 1u) * lda_v4 + _pgd_koff); \
            PROJECTION_GEMM_DP4A_DOT4(_pgd_00, _pgd_01, _pgd_02, _pgd_03, _pgd_aw0, _pgd_bw0, _pgd_bw1, _pgd_bw2, _pgd_bw3); \
            PROJECTION_GEMM_DP4A_DOT4(_pgd_10, _pgd_11, _pgd_12, _pgd_13, _pgd_aw1, _pgd_bw0, _pgd_bw1, _pgd_bw2, _pgd_bw3); \
        } \
        const float _pgd_sb0 = PROJECTION_SH_F32_LOAD(b0_u32 + _pgd_c0 * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
        const float _pgd_sb1 = PROJECTION_SH_F32_LOAD(b0_u32 + (_pgd_c0 + 1u) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
        const float _pgd_sb2 = PROJECTION_SH_F32_LOAD(b0_u32 + _pgd_c1 * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
        const float _pgd_sb3 = PROJECTION_SH_F32_LOAD(b0_u32 + (_pgd_c1 + 1u) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
        PROJECTION_GEMM_DP4A_FLUSH_ROW(BLOCK, H, 0u, _pgd_sa0, _pgd_00, _pgd_01, _pgd_02, _pgd_03); \
        PROJECTION_GEMM_DP4A_FLUSH_ROW(BLOCK, H, 1u, _pgd_sa1, _pgd_10, _pgd_11, _pgd_12, _pgd_13); \
    } while (false)

#define PROJECTION_GEMM_DP4A_BLOCK(BLOCK) \
    do { \
        const uint bi = (BLOCK) / bn, bj = (BLOCK) % bn; \
        if (live > 2u * bi + 1u) { \
            const uint r0 = row0 + 32u * bi + lane_r; \
            const uint c0 = column0 + 32u * bj + lane_c; \
            for (uint pkt = 0u; pkt < PROJECTION_GEMM_PKTS; ++pkt) { \
                const float _pgd_sa0 = PROJECTION_SH_F32_LOAD((r0 + 0u) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
                const float _pgd_sa1 = PROJECTION_SH_F32_LOAD((r0 + 8u) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
                const float _pgd_sa2 = PROJECTION_SH_F32_LOAD((r0 + 16u) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
                const float _pgd_sa3 = PROJECTION_SH_F32_LOAD((r0 + 24u) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
                PROJECTION_GEMM_DP4A_HALF4(BLOCK, 0u); \
                PROJECTION_GEMM_DP4A_HALF4(BLOCK, 1u); \
            } \
        } else if (live > 2u * bi) { \
            const uint r0 = row0 + 32u * bi + lane_r; \
            const uint c0 = column0 + 32u * bj + lane_c; \
            for (uint pkt = 0u; pkt < PROJECTION_GEMM_PKTS; ++pkt) { \
                const float _pgd_sa0 = PROJECTION_SH_F32_LOAD((r0 + 0u) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
                const float _pgd_sa1 = PROJECTION_SH_F32_LOAD((r0 + 8u) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt); \
                PROJECTION_GEMM_DP4A_HALF2(BLOCK, 0u); \
                PROJECTION_GEMM_DP4A_HALF2(BLOCK, 1u); \
            } \
        } \
    } while (false)
    PROJECTION_GEMM_DP4A_BLOCK(0u);
#if (PROJECTION_GEMM_WM / 32) * (PROJECTION_GEMM_WN / 32) > 1
    PROJECTION_GEMM_DP4A_BLOCK(1u);
#endif
#if (PROJECTION_GEMM_WM / 32) * (PROJECTION_GEMM_WN / 32) > 2
    PROJECTION_GEMM_DP4A_BLOCK(2u);
#endif
#if (PROJECTION_GEMM_WM / 32) * (PROJECTION_GEMM_WN / 32) > 3
    PROJECTION_GEMM_DP4A_BLOCK(3u);
#endif
#undef PROJECTION_GEMM_DP4A_BLOCK
#undef PROJECTION_GEMM_DP4A_HALF2
#undef PROJECTION_GEMM_DP4A_HALF4
#undef PROJECTION_GEMM_DP4A_FLUSH_ROW
#undef PROJECTION_GEMM_DP4A_DOT4
#else
    const uint lane = SEISMIC_LANE;
    const uint lane_r = lane / 4u, lane_c = 2u * (lane % 4u);
#if SEISMIC_HAS_WIDE_ACCUMULATORS
    const uint lda_v4 = PROJECTION_GEMM_LDA / 8u;
    const uint b0_v4 = PROJECTION_TM * lda_v4;
#else
    const uint lda_u32 = PROJECTION_GEMM_LDA / 2u;
    const uint b0_u32 = PROJECTION_TM * lda_u32;
#endif
    const uint bn = PROJECTION_WN / 32u;
#if (PROJECTION_GEMM_WM / 32) * (PROJECTION_GEMM_WN / 32) > 4
#error "plain GEMM supports at most 4 32x32 blocks per subgroup"
#endif
    // Expand each 32 x 32 accumulator block with a compile-time constant index:
    // Mesa NIR does not unroll an outer `[[unroll]]` loop wrapping the rolled
    // K loop (even at trip count 1), leaving `32u * block + 8u * i + j`
    // dynamic and lowering every FMA to a 32-way register-file mux tree on RADV.
    // On wide-register non-matrix devices (`SEISMIC_HAS_WIDE_ACCUMULATORS`, e.g.
    // RDNA2/Pascal), step 8-element `uvec4` slices (`k4`) for conflict-free
    // 128-bit LDS loads (with literal `.x/.y/.z/.w` unpacking for zero dynamic
    // vector `OpAccessChain`, #688); on narrow-register devices (Intel 128-GRF
    // SIMD32, Wave64 GCN/Adreno), step 2-element `u32` slices (`k2`) to cut live
    // inner temps from 48 to 16 scalar registers and shrink SPIR-V 4x with
    // identical ascending-K FMA order (Issues #356/#724).
#define PROJECTION_GEMM_PLAIN_FMA_ROW(BLOCK, H, I, A_VAL) \
    do { \
        const float _pgr_ax = (A_VAL).x, _pgr_ay = (A_VAL).y; \
        projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 0u] = seismic_fma_rn(_pgr_ax, _pgb_b0.x, projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 0u]); \
        projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 1u] = seismic_fma_rn(_pgr_ax, _pgb_b1.x, projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 1u]); \
        projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 2u] = seismic_fma_rn(_pgr_ax, _pgb_b2.x, projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 2u]); \
        projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 3u] = seismic_fma_rn(_pgr_ax, _pgb_b3.x, projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 3u]); \
        projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 0u] = seismic_fma_rn(_pgr_ay, _pgb_b0.y, projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 0u]); \
        projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 1u] = seismic_fma_rn(_pgr_ay, _pgb_b1.y, projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 1u]); \
        projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 2u] = seismic_fma_rn(_pgr_ay, _pgb_b2.y, projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 2u]); \
        projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 3u] = seismic_fma_rn(_pgr_ay, _pgb_b3.y, projection_gemm_c[32u * (BLOCK) + 8u * (I) + 4u * (H) + 3u]); \
    } while (false)

#if SEISMIC_HAS_WIDE_ACCUMULATORS
#define PROJECTION_GEMM_PLAIN_WORD(BLOCK, H, COMP) \
    do { \
        const vec2 _pgb_a0 = seismic_unpack_f16x2(_pgb_aw0.COMP); \
        const vec2 _pgb_a1 = seismic_unpack_f16x2(_pgb_aw1.COMP); \
        const vec2 _pgb_a2 = seismic_unpack_f16x2(_pgb_aw2.COMP); \
        const vec2 _pgb_a3 = seismic_unpack_f16x2(_pgb_aw3.COMP); \
        const vec2 _pgb_b0 = seismic_unpack_f16x2(_pgb_bw0.COMP); \
        const vec2 _pgb_b1 = seismic_unpack_f16x2(_pgb_bw1.COMP); \
        const vec2 _pgb_b2 = seismic_unpack_f16x2(_pgb_bw2.COMP); \
        const vec2 _pgb_b3 = seismic_unpack_f16x2(_pgb_bw3.COMP); \
        PROJECTION_GEMM_PLAIN_FMA_ROW(BLOCK, H, 0u, _pgb_a0); \
        PROJECTION_GEMM_PLAIN_FMA_ROW(BLOCK, H, 1u, _pgb_a1); \
        PROJECTION_GEMM_PLAIN_FMA_ROW(BLOCK, H, 2u, _pgb_a2); \
        PROJECTION_GEMM_PLAIN_FMA_ROW(BLOCK, H, 3u, _pgb_a3); \
    } while (false)

#define PROJECTION_GEMM_PLAIN_HALF(BLOCK, H) \
    do { \
        const uint _pgh_c0 = c0 + 16u * (H); \
        const uint _pgh_c1 = c0 + 16u * (H) + 8u; \
        const uvec4 _pgb_bw0 = PROJECTION_SH_UVEC4_LOAD(b0_v4 + _pgh_c0 * lda_v4 + k4); \
        const uvec4 _pgb_bw1 = PROJECTION_SH_UVEC4_LOAD(b0_v4 + (_pgh_c0 + 1u) * lda_v4 + k4); \
        const uvec4 _pgb_bw2 = PROJECTION_SH_UVEC4_LOAD(b0_v4 + _pgh_c1 * lda_v4 + k4); \
        const uvec4 _pgb_bw3 = PROJECTION_SH_UVEC4_LOAD(b0_v4 + (_pgh_c1 + 1u) * lda_v4 + k4); \
        PROJECTION_GEMM_PLAIN_WORD(BLOCK, H, x); \
        PROJECTION_GEMM_PLAIN_WORD(BLOCK, H, y); \
        PROJECTION_GEMM_PLAIN_WORD(BLOCK, H, z); \
        PROJECTION_GEMM_PLAIN_WORD(BLOCK, H, w); \
    } while (false)

#define PROJECTION_GEMM_PLAIN_BLOCK(BLOCK) \
    do { \
        const uint bi = (BLOCK) / bn, bj = (BLOCK) % bn; \
        if (live > 2u * bi) { \
            const uint r0 = row0 + 32u * bi + lane_r; \
            const uint c0 = column0 + 32u * bj + lane_c; \
            for (uint k4 = 0u; k4 < PROJECTION_GEMM_K / 8u; ++k4) { \
                const uvec4 _pgb_aw0 = PROJECTION_SH_UVEC4_LOAD((r0 + 0u) * lda_v4 + k4); \
                const uvec4 _pgb_aw1 = PROJECTION_SH_UVEC4_LOAD((r0 + 8u) * lda_v4 + k4); \
                const uvec4 _pgb_aw2 = PROJECTION_SH_UVEC4_LOAD((r0 + 16u) * lda_v4 + k4); \
                const uvec4 _pgb_aw3 = PROJECTION_SH_UVEC4_LOAD((r0 + 24u) * lda_v4 + k4); \
                PROJECTION_GEMM_PLAIN_HALF(BLOCK, 0u); \
                PROJECTION_GEMM_PLAIN_HALF(BLOCK, 1u); \
            } \
        } \
    } while (false)
#else
#define PROJECTION_GEMM_PLAIN_HALF(BLOCK, H) \
    do { \
        const uint _pgh_c0 = c0 + 16u * (H); \
        const uint _pgh_c1 = c0 + 16u * (H) + 8u; \
        const vec2 _pgb_b0 = seismic_unpack_f16x2(seismic_shared_u32[b0_u32 + _pgh_c0 * lda_u32 + k2]); \
        const vec2 _pgb_b1 = seismic_unpack_f16x2(seismic_shared_u32[b0_u32 + (_pgh_c0 + 1u) * lda_u32 + k2]); \
        const vec2 _pgb_b2 = seismic_unpack_f16x2(seismic_shared_u32[b0_u32 + _pgh_c1 * lda_u32 + k2]); \
        const vec2 _pgb_b3 = seismic_unpack_f16x2(seismic_shared_u32[b0_u32 + (_pgh_c1 + 1u) * lda_u32 + k2]); \
        PROJECTION_GEMM_PLAIN_FMA_ROW(BLOCK, H, 0u, _pgb_a0); \
        PROJECTION_GEMM_PLAIN_FMA_ROW(BLOCK, H, 1u, _pgb_a1); \
        PROJECTION_GEMM_PLAIN_FMA_ROW(BLOCK, H, 2u, _pgb_a2); \
        PROJECTION_GEMM_PLAIN_FMA_ROW(BLOCK, H, 3u, _pgb_a3); \
    } while (false)

#define PROJECTION_GEMM_PLAIN_BLOCK(BLOCK) \
    do { \
        const uint bi = (BLOCK) / bn, bj = (BLOCK) % bn; \
        if (live > 2u * bi) { \
            const uint r0 = row0 + 32u * bi + lane_r; \
            const uint c0 = column0 + 32u * bj + lane_c; \
            for (uint k2 = 0u; k2 < PROJECTION_GEMM_K / 2u; ++k2) { \
                const vec2 _pgb_a0 = seismic_unpack_f16x2(seismic_shared_u32[(r0 + 0u) * lda_u32 + k2]); \
                const vec2 _pgb_a1 = seismic_unpack_f16x2(seismic_shared_u32[(r0 + 8u) * lda_u32 + k2]); \
                const vec2 _pgb_a2 = seismic_unpack_f16x2(seismic_shared_u32[(r0 + 16u) * lda_u32 + k2]); \
                const vec2 _pgb_a3 = seismic_unpack_f16x2(seismic_shared_u32[(r0 + 24u) * lda_u32 + k2]); \
                PROJECTION_GEMM_PLAIN_HALF(BLOCK, 0u); \
                PROJECTION_GEMM_PLAIN_HALF(BLOCK, 1u); \
            } \
        } \
    } while (false)
#endif
    PROJECTION_GEMM_PLAIN_BLOCK(0u);
#if (PROJECTION_GEMM_WM / 32) * (PROJECTION_GEMM_WN / 32) > 1
    PROJECTION_GEMM_PLAIN_BLOCK(1u);
#endif
#if (PROJECTION_GEMM_WM / 32) * (PROJECTION_GEMM_WN / 32) > 2
    PROJECTION_GEMM_PLAIN_BLOCK(2u);
#endif
#if (PROJECTION_GEMM_WM / 32) * (PROJECTION_GEMM_WN / 32) > 3
    PROJECTION_GEMM_PLAIN_BLOCK(3u);
#endif
#undef PROJECTION_GEMM_PLAIN_BLOCK
#undef PROJECTION_GEMM_PLAIN_HALF
#if SEISMIC_HAS_WIDE_ACCUMULATORS
#undef PROJECTION_GEMM_PLAIN_WORD
#endif
#undef PROJECTION_GEMM_PLAIN_FMA_ROW
#endif
}

#if SEISMIC_HAS_MATRIX
#define PROJECTION_GEMM_ZERO_ACC() \
    do { \
        [[unroll]] for (uint _pgz_i = 0u; _pgz_i < PROJECTION_GEMM_ACCUMULATORS; ++_pgz_i) \
            projection_gemm_c[_pgz_i] = matrix_zero(); \
    } while (false)
#else
#define PROJECTION_GEMM_ZERO_ACC() \
    do { \
        [[unroll]] for (uint _pgz_i = 0u; _pgz_i < PROJECTION_GEMM_ACCUMULATORS; ++_pgz_i) \
            projection_gemm_c[_pgz_i] = 0.0; \
    } while (false)
#endif

// Inner K-loop over steps [step_begin, step_end), either unscaled (`!scaled`,
// tracking sticky `tile_max_bits` for BF16 overflow/NaN detection) or
// power-of-two scaled (`scaled`, after `projection_gemm_scan_rows`). Expanded
// via macro ONCE inside `projection_gemm_accumulate` so `barrier()` stays in
// the entry function without duplicating the K loop across fast/fallback paths.
#if SEISMIC_HAS_MATRIX || SEISMIC_HAS_WIDE_ACCUMULATORS
#define projection_gemm_k_loop(WK_ARG, UK_ARG, PAIRED_ARG, IN_ARG, W_ARG, U_ARG, FIRST_ARG, ROWS_ARG, M0_ARG, \
    M_ROWS_ARG, K_ARG, STEP_BEGIN_ARG, STEP_END_ARG, LIVE_ARG, SCALED_ARG, TILE_MAX_BITS_VAR) \
    do { \
        const int _pgk_wk = (WK_ARG), _pgk_uk = (UK_ARG); \
        const bool _pgk_scaled = (SCALED_ARG); \
        const projection_prologue _pgk_in = (IN_ARG); \
        const projection_weights _pgk_w = (W_ARG), _pgk_u = (U_ARG); \
        const uint _pgk_first = (FIRST_ARG), _pgk_rows = (ROWS_ARG), _pgk_m0 = (M0_ARG); \
        const uint _pgk_m_rows = (M_ROWS_ARG), _pgk_k = (K_ARG); \
        const uint _pgk_sb = (STEP_BEGIN_ARG), _pgk_se = (STEP_END_ARG), _pgk_live = (LIVE_ARG); \
        const uint _pgk_total = PROJECTION_GEMM_PKTS * PROJECTION_TN; \
        const uint _pgk_count = (PAIRED_ARG) ? _pgk_total / 2u : _pgk_total; \
        const uint _pgk_spacing = (PAIRED_ARG) ? 2u : 1u; \
        const uint _pgk_b_word = PROJECTION_GEMM_DP4A != 0 ? (PROJECTION_TM * PROJECTION_GEMM_DP4A_LDA_V4) : (PROJECTION_TM * (PROJECTION_GEMM_LDA / 8u)); \
        PROJECTION_GEMM_ZERO_ACC(); \
        projection_gemm_w_valid = 0u; \
        uint _pgk_k0 = _pgk_sb * PROJECTION_GEMM_K; \
        projection_gemm_load_a(_pgk_in, _pgk_m0, _pgk_m_rows, _pgk_k0, _pgk_scaled, TILE_MAX_BITS_VAR); \
        projection_gemm_load_b(_pgk_wk, _pgk_w, _pgk_first, 0u, _pgk_count, _pgk_rows, _pgk_k0, _pgk_k); \
        if (PAIRED_ARG) \
            projection_gemm_load_b(_pgk_uk, _pgk_u, _pgk_first, _pgk_count, _pgk_total, _pgk_rows, _pgk_k0, _pgk_k); \
        barrier(); \
        projection_gemm_store_a(); \
        projection_gemm_store_b(_pgk_wk, 0u, _pgk_count, 0u, _pgk_spacing, _pgk_b_word); \
        if (PAIRED_ARG) \
            projection_gemm_store_b(_pgk_uk, _pgk_count, _pgk_total, 1u, _pgk_spacing, _pgk_b_word); \
        barrier(); \
        for (uint _pgk_t = _pgk_sb; _pgk_t < _pgk_se; ++_pgk_t) { \
            const bool _pgk_more = _pgk_t + 1u < _pgk_se; \
            const uint _pgk_k1 = (_pgk_t + 1u) * PROJECTION_GEMM_K; \
            if (_pgk_more) { \
                projection_gemm_load_a(_pgk_in, _pgk_m0, _pgk_m_rows, _pgk_k1, _pgk_scaled, TILE_MAX_BITS_VAR); \
                projection_gemm_load_b(_pgk_wk, _pgk_w, _pgk_first, 0u, _pgk_count, _pgk_rows, _pgk_k1, _pgk_k); \
                if (PAIRED_ARG) \
                    projection_gemm_load_b(_pgk_uk, _pgk_u, _pgk_first, _pgk_count, _pgk_total, _pgk_rows, _pgk_k1, _pgk_k); \
            } \
            projection_gemm_multiply(_pgk_live); \
            barrier(); \
            if (_pgk_more) { \
                projection_gemm_store_a(); \
                projection_gemm_store_b(_pgk_wk, 0u, _pgk_count, 0u, _pgk_spacing, _pgk_b_word); \
                if (PAIRED_ARG) \
                    projection_gemm_store_b(_pgk_uk, _pgk_count, _pgk_total, 1u, _pgk_spacing, _pgk_b_word); \
            } \
            barrier(); \
        } \
    } while (false)
#else
// Without cooperative matrices or wide scalar registers (e.g. Intel 128-GRF
// SIMD32 or Wave64 GCN/Adreno), `projection_gemm_c` already holds 32+ scalar
// accumulators per lane; stage each step directly before multiplying so
// `projection_gemm_a/w` are never live across `projection_gemm_multiply`
// (Issues #314/#724). The trailing `barrier()` frees shared memory for the
// post-loop BF16 overflow check or row-scale epilogue.
#define projection_gemm_k_loop(WK_ARG, UK_ARG, PAIRED_ARG, IN_ARG, W_ARG, U_ARG, FIRST_ARG, ROWS_ARG, M0_ARG, \
    M_ROWS_ARG, K_ARG, STEP_BEGIN_ARG, STEP_END_ARG, LIVE_ARG, SCALED_ARG, TILE_MAX_BITS_VAR) \
    do { \
        const int _pgk_wk = (WK_ARG), _pgk_uk = (UK_ARG); \
        const bool _pgk_scaled = (SCALED_ARG); \
        const projection_prologue _pgk_in = (IN_ARG); \
        const projection_weights _pgk_w = (W_ARG), _pgk_u = (U_ARG); \
        const uint _pgk_first = (FIRST_ARG), _pgk_rows = (ROWS_ARG), _pgk_m0 = (M0_ARG); \
        const uint _pgk_m_rows = (M_ROWS_ARG), _pgk_k = (K_ARG); \
        const uint _pgk_sb = (STEP_BEGIN_ARG), _pgk_se = (STEP_END_ARG), _pgk_live = (LIVE_ARG); \
        const uint _pgk_total = PROJECTION_GEMM_PKTS * PROJECTION_TN; \
        const uint _pgk_count = (PAIRED_ARG) ? _pgk_total / 2u : _pgk_total; \
        const uint _pgk_spacing = (PAIRED_ARG) ? 2u : 1u; \
        const uint _pgk_b_word = PROJECTION_GEMM_DP4A != 0 ? (PROJECTION_TM * PROJECTION_GEMM_DP4A_LDA_V4) : (PROJECTION_TM * (PROJECTION_GEMM_LDA / 8u)); \
        PROJECTION_GEMM_ZERO_ACC(); \
        projection_gemm_w_valid = 0u; \
        for (uint _pgk_t = _pgk_sb; _pgk_t < _pgk_se; ++_pgk_t) { \
            const uint _pgk_kt = _pgk_t * PROJECTION_GEMM_K; \
            projection_gemm_load_a(_pgk_in, _pgk_m0, _pgk_m_rows, _pgk_kt, _pgk_scaled, TILE_MAX_BITS_VAR); \
            projection_gemm_load_b(_pgk_wk, _pgk_w, _pgk_first, 0u, _pgk_count, _pgk_rows, _pgk_kt, _pgk_k); \
            if (PAIRED_ARG) \
                projection_gemm_load_b(_pgk_uk, _pgk_u, _pgk_first, _pgk_count, _pgk_total, _pgk_rows, _pgk_kt, _pgk_k); \
            barrier(); \
            projection_gemm_store_a(); \
            projection_gemm_store_b(_pgk_wk, 0u, _pgk_count, 0u, _pgk_spacing, _pgk_b_word); \
            if (PAIRED_ARG) \
                projection_gemm_store_b(_pgk_uk, _pgk_count, _pgk_total, 1u, _pgk_spacing, _pgk_b_word); \
            barrier(); \
            projection_gemm_multiply(_pgk_live); \
        } \
        barrier(); \
    } while (false)
#endif

// Load each lane's power-of-two row rescaling factor from the A-tile pad words
// before the epilogue reuses the shared region.
#if SEISMIC_HAS_MATRIX
#define PROJECTION_GEMM_SCALE_ROW(ROW0, LANE, I) ((ROW0) + 16u * (I) + (LANE) / 2u)
#else
#define PROJECTION_GEMM_SCALE_ROW(ROW0, LANE, I) ((ROW0) + 32u * ((I) / 4u) + ((LANE) / 4u) + 8u * ((I) % 4u))
#endif

#define projection_gemm_load_row_scales() \
    do { \
        const uint _pgrs_row0 = projection_gemm_row0(), _pgrs_lane = SEISMIC_LANE; \
        [[unroll]] for (uint _pgrs_i = 0u; _pgrs_i < PROJECTION_GEMM_SCALES; ++_pgrs_i) \
            projection_gemm_scale[_pgrs_i] = projection_gemm_row_scale(PROJECTION_GEMM_SCALE_ROW(_pgrs_row0, _pgrs_lane, _pgrs_i)); \
        barrier(); \
    } while (false)

// The K loop over one TM x TN tile, steps [step_begin, step_end). Single
// expansion of `projection_gemm_k_loop` inside a 2-pass loop keeps SPIR-V size
// compact while keeping every `barrier()` and `seismic_uniform_any` in the
// entry function under `inline_calls = false` (`AMD_PROPRIETARY` LLPC, #716).
#define projection_gemm_accumulate(WK_ARG, UK_ARG, PAIRED_ARG, IN_ARG, W_ARG, U_ARG, FIRST_ARG, ROWS_ARG, M0_ARG, \
    M_ROWS_ARG, K_ARG, STEP_BEGIN_ARG, STEP_END_ARG, LIVE_ROWS_ARG) \
    do { \
        const int _pga_wk = (WK_ARG), _pga_uk = (UK_ARG); \
        const projection_prologue _pga_in = (IN_ARG); \
        const projection_weights _pga_w = (W_ARG), _pga_u = (U_ARG); \
        const uint _pga_first = (FIRST_ARG), _pga_rows = (ROWS_ARG), _pga_m0 = (M0_ARG); \
        const uint _pga_m_rows = (M_ROWS_ARG), _pga_k = (K_ARG); \
        const uint _pga_sb = (STEP_BEGIN_ARG), _pga_se = (STEP_END_ARG), _pga_live_rows = (LIVE_ROWS_ARG); \
        PROJECTION_GEMM_ZERO_ACC(); \
        [[unroll]] for (uint _pga_si = 0u; _pga_si < PROJECTION_GEMM_SCALES; ++_pga_si) \
            projection_gemm_scale[_pga_si] = 1.0; \
        const uint _pga_row_first = _pga_m0 + projection_gemm_row0(); \
        const uint _pga_live_limit = min(_pga_m_rows, _pga_live_rows); \
        const uint _pga_live = _pga_row_first >= _pga_live_limit ? 0u : min(PROJECTION_WM / 16u, (_pga_live_limit - _pga_row_first + 15u) / 16u); \
        if (_pga_sb < _pga_se) { \
            const bool _pga_whole_k = _pga_sb == 0u && _pga_se * PROJECTION_GEMM_K >= _pga_k; \
            bool _pga_scaled = (PROJECTION_GEMM_DP4A == 0) && (_pga_in.act == ELEMENT_BF16 && !_pga_whole_k); \
            for (uint _pga_pass = 0u; _pga_pass < 2u; ++_pga_pass) { \
                if (_pga_scaled) \
                    projection_gemm_scan_rows(_pga_in, _pga_m0, _pga_live_limit); \
                uint _pga_tile_max_bits = 0u; \
                projection_gemm_k_loop(_pga_wk, _pga_uk, (PAIRED_ARG), _pga_in, _pga_w, _pga_u, _pga_first, _pga_rows, \
                    _pga_m0, _pga_live_limit, _pga_k, _pga_sb, _pga_se, _pga_live, _pga_scaled, _pga_tile_max_bits); \
                if (PROJECTION_GEMM_DP4A != 0) \
                    break; \
                if (_pga_scaled) { \
                    projection_gemm_load_row_scales(); \
                    break; \
                } \
                if (_pga_in.act != ELEMENT_BF16) \
                    break; \
                const bool _pga_sg_ovf = seismic_uniform_any(_pga_tile_max_bits >= 0x47000000u); \
                if (SEISMIC_LANE == 0u) \
                    seismic_shared_u32[SEISMIC_SUBGROUP] = _pga_sg_ovf ? 1u : 0u; \
                barrier(); \
                uint _pga_any_ovf = 0u; \
                for (uint _pga_sg = 0u; _pga_sg < PROJECTION_GEMM_SUBGROUPS; ++_pga_sg) \
                    _pga_any_ovf |= seismic_shared_u32[_pga_sg]; \
                const bool _pga_need_rescale = _pga_any_ovf != 0u; \
                barrier(); \
                if (!_pga_need_rescale) \
                    break; \
                _pga_scaled = true; \
            } \
        } \
    } while (false)

// Hand every lane its sub-tile outputs in pairs of adjacent columns (c,
// c + 1), c even, so paired tiles see (gate, up). The matrix path publishes
// each 16 x 16 fragment directly by its `[[unroll]]` constant index `_pg_f`
// into the subgroup's 1 KiB of the (now free) tile region — keeping every
// `coopMatStore` directly constant-indexed without a 16-way switch inside an
// unrolled loop (which explodes RADV `nir_opt_copy_prop_vars` compile time).
// The plain path reads its 4 x 8 register tile directly.
#if SEISMIC_HAS_MATRIX
#define PROJECTION_GEMM_EACH_PAIR(C_VAR, ROW_VAR, COL_VAR, BODY) \
    do { \
        const uint _pg_scratch = 256u * SEISMIC_SUBGROUP; \
        const uint _pg_row0 = projection_gemm_row0(); \
        const uint _pg_col0 = projection_gemm_column0(); \
        const uint _pg_fn = PROJECTION_WN / 16u; \
        [[unroll]] for (uint _pg_f = 0u; _pg_f < PROJECTION_GEMM_ACCUMULATORS; ++_pg_f) { \
            subgroupBarrier(); \
            coopMatStore(projection_gemm_c[_pg_f], seismic_shared_f32, _pg_scratch, 16u, \
                gl_CooperativeMatrixLayoutRowMajor); \
            subgroupMemoryBarrierShared(); \
            subgroupBarrier(); \
            const float _pg_scale = projection_gemm_scale[_pg_f / _pg_fn]; \
            const uint _pg_fi = _pg_f / _pg_fn; \
            const uint _pg_fj = _pg_f % _pg_fn; \
            [[unroll]] for (uint _pg_p = 0u; _pg_p < 4u; ++_pg_p) { \
                const uint _pg_pair = 4u * SEISMIC_LANE + _pg_p; \
                const vec2 C_VAR = _pg_scale \
                    * vec2(seismic_shared_f32[_pg_scratch + 2u * _pg_pair], \
                           seismic_shared_f32[_pg_scratch + 2u * _pg_pair + 1u]); \
                const uint ROW_VAR = _pg_row0 + 16u * _pg_fi + _pg_pair / 8u; \
                const uint COL_VAR = _pg_col0 + 16u * _pg_fj + 2u * (_pg_pair % 8u); \
                BODY \
            } \
        } \
    } while (false)
#else
#define PROJECTION_GEMM_PAIRS (PROJECTION_WM * PROJECTION_WN / 64u)
#define PROJECTION_GEMM_EACH_PAIR(C_VAR, ROW_VAR, COL_VAR, BODY) \
    do { \
        const uint _pg_lane = SEISMIC_LANE; \
        const uint _pg_row0 = projection_gemm_row0(); \
        const uint _pg_col0 = projection_gemm_column0(); \
        const uint _pg_bn = PROJECTION_WN / 32u; \
        [[unroll]] for (uint _pg_q = 0u; _pg_q < PROJECTION_GEMM_PAIRS; ++_pg_q) { \
            const uint _pg_block = _pg_q / 16u, _pg_within = _pg_q % 16u; \
            const uint _pg_at = 2u * _pg_q; \
            const vec2 C_VAR = projection_gemm_scale[4u * (_pg_block / _pg_bn) + _pg_within / 4u] \
                * vec2(projection_gemm_c[_pg_at], projection_gemm_c[_pg_at + 1u]); \
            const uint ROW_VAR = _pg_row0 + 32u * (_pg_block / _pg_bn) + (_pg_lane / 4u) + 8u * (_pg_within / 4u); \
            const uint COL_VAR = _pg_col0 + 32u * (_pg_block % _pg_bn) + 2u * (_pg_lane % 4u) + 8u * (_pg_within % 4u); \
            BODY \
        } \
    } while (false)
#endif

// One GEMM tile of a plain (unpaired) projection: output rows tm_index * TM
// .., weight rows tn_index * TN .. of `w`. Rows at or past `live_rows` are
// known zero (padding): their products are skipped, and they store the
// epilogue of 0.
#define projection_gemm(WK_ARG, IN_ARG, OUT_ARG, W_ARG, M_ROWS_ARG, ROWS_ARG, K_ARG, TM_IDX_ARG, TN_IDX_ARG, LIVE_ROWS_ARG) \
    do { \
        const int _pgm_wk = (WK_ARG); \
        const projection_prologue _pgm_in = (IN_ARG); \
        const projection_epilogue _pgm_out = (OUT_ARG); \
        const projection_weights _pgm_w = (W_ARG); \
        const uint _pgm_m_rows = (M_ROWS_ARG), _pgm_rows = (ROWS_ARG), _pgm_k = (K_ARG); \
        const uint _pgm_first = (TN_IDX_ARG) * PROJECTION_TN; \
        const uint _pgm_m0 = (TM_IDX_ARG) * PROJECTION_TM; \
        projection_gemm_accumulate(_pgm_wk, _pgm_wk, false, _pgm_in, _pgm_w, _pgm_w, _pgm_first, _pgm_rows, _pgm_m0, \
            _pgm_m_rows, _pgm_k, 0u, (_pgm_k + PROJECTION_GEMM_K - 1u) / PROJECTION_GEMM_K, (LIVE_ROWS_ARG)); \
        bool _pgm_live_epilogue; \
        if (seismic_steer(_pgm_live_epilogue, _pgm_m0 + projection_gemm_row0() < _pgm_m_rows)) { \
            if (_pgm_out.unrounded == 0u) { \
                PROJECTION_GEMM_EACH_PAIR(_pgm_c, _pgm_pr, _pgm_pc, { \
                    const uint _pgm_m = _pgm_m0 + _pgm_pr; \
                    const uint _pgm_n = _pgm_first + _pgm_pc; \
                    if (_pgm_live_epilogue && _pgm_m < _pgm_m_rows && _pgm_n < _pgm_rows) \
                        projection_put_as(_pgm_out, false, _pgm_m, _pgm_n, _pgm_c.x); \
                    if (_pgm_live_epilogue && _pgm_m < _pgm_m_rows && _pgm_n + 1u < _pgm_rows) \
                        projection_put_as(_pgm_out, false, _pgm_m, _pgm_n + 1u, _pgm_c.y); \
                }); \
            } else { \
                PROJECTION_GEMM_EACH_PAIR(_pgm_c, _pgm_pr, _pgm_pc, { \
                    const uint _pgm_m = _pgm_m0 + _pgm_pr; \
                    const uint _pgm_n = _pgm_first + _pgm_pc; \
                    if (_pgm_live_epilogue && _pgm_m < _pgm_m_rows && _pgm_n < _pgm_rows) \
                        projection_put_as(_pgm_out, true, _pgm_m, _pgm_n, _pgm_c.x); \
                    if (_pgm_live_epilogue && _pgm_m < _pgm_m_rows && _pgm_n + 1u < _pgm_rows) \
                        projection_put_as(_pgm_out, true, _pgm_m, _pgm_n + 1u, _pgm_c.y); \
                }); \
            } \
        } \
    } while (false)

// Split-K. Part `part` of `split` runs the K steps [part * steps / split,
// (part + 1) * steps / split) of one plain GEMM tile and stores its raw F32
// sums to partials[(part * m_rows + m) * rows + n].
#define projection_gemm_part(WK_ARG, IN_ARG, PARTIALS_ARG, W_ARG, M_ROWS_ARG, ROWS_ARG, K_ARG, SPLIT_ARG, PART_ARG, \
    TM_IDX_ARG, TN_IDX_ARG) \
    do { \
        const int _pgmp_wk = (WK_ARG); \
        const projection_prologue _pgmp_in = (IN_ARG); \
        const uint64_t _pgmp_partials = (PARTIALS_ARG); \
        const projection_weights _pgmp_w = (W_ARG); \
        const uint _pgmp_m_rows = (M_ROWS_ARG), _pgmp_rows = (ROWS_ARG), _pgmp_k = (K_ARG); \
        const uint _pgmp_split = (SPLIT_ARG), _pgmp_part = (PART_ARG); \
        const uint _pgmp_m0 = (TM_IDX_ARG) * PROJECTION_TM; \
        const uint _pgmp_first = (TN_IDX_ARG) * PROJECTION_TN; \
        const uint _pgmp_steps = (_pgmp_k + PROJECTION_GEMM_K - 1u) / PROJECTION_GEMM_K; \
        projection_gemm_accumulate(_pgmp_wk, _pgmp_wk, false, _pgmp_in, _pgmp_w, _pgmp_w, _pgmp_first, _pgmp_rows, \
            _pgmp_m0, _pgmp_m_rows, _pgmp_k, _pgmp_part * _pgmp_steps / _pgmp_split, \
            (_pgmp_part + 1u) * _pgmp_steps / _pgmp_split, _pgmp_m_rows); \
        const uint64_t _pgmp_own = _pgmp_partials + uint64_t(_pgmp_part) * _pgmp_m_rows * _pgmp_rows * 4ul; \
        PROJECTION_GEMM_EACH_PAIR(_pgmp_c, _pgmp_pr, _pgmp_pc, { \
            const uint _pgmp_m = _pgmp_m0 + _pgmp_pr; \
            const uint _pgmp_n = _pgmp_first + _pgmp_pc; \
            if (_pgmp_m < _pgmp_m_rows && _pgmp_n < _pgmp_rows) \
                element_f32_put(_pgmp_own + (uint64_t(_pgmp_m) * _pgmp_rows + _pgmp_n) * 4ul, _pgmp_c.x); \
            if (_pgmp_m < _pgmp_m_rows && _pgmp_n + 1u < _pgmp_rows) \
                element_f32_put(_pgmp_own + (uint64_t(_pgmp_m) * _pgmp_rows + _pgmp_n + 1u) * 4ul, _pgmp_c.y); \
        }); \
    } while (false)

// The split-K finalize: output (m, n) sums its parts in order and applies the
// epilogue.
void projection_gemm_finalize(projection_epilogue out_, uint64_t partials, uint m_rows, uint rows, uint split, uint m, uint n) {
    if (m >= m_rows || n >= rows)
        return;
    const uint64_t index = uint64_t(m) * rows + n;
    float total = 0.0;
    for (uint part = 0u; part < split; ++part)
        total += element_f32_at(partials + (uint64_t(part) * m_rows * rows + index) * 4ul);
    if (out_.unrounded == 0u)
        projection_put_as(out_, false, m, n, total);
    else
        projection_put_as(out_, true, m, n, total);
}

// One GEMM tile of a paired projection: TN / 2 features of gate and up, the
// tile's weight rows interleaved (gate, up), so a lane's column pair is one
// feature. `live_rows` as for `projection_gemm`.
#define projection_gemm_paired(GK_ARG, UK_ARG, IN_ARG, OUT_ARG, GATE_ARG, UP_ARG, M_ROWS_ARG, ROWS_ARG, K_ARG, \
    TM_IDX_ARG, TN_IDX_ARG, LIVE_ROWS_ARG) \
    do { \
        const int _pgpr_gk = (GK_ARG), _pgpr_uk = (UK_ARG); \
        const projection_prologue _pgpr_in = (IN_ARG); \
        const projection_epilogue _pgpr_out = (OUT_ARG); \
        const projection_weights _pgpr_gate = (GATE_ARG), _pgpr_up = (UP_ARG); \
        const uint _pgpr_m_rows = (M_ROWS_ARG), _pgpr_rows = (ROWS_ARG), _pgpr_k = (K_ARG); \
        const uint _pgpr_first = (TN_IDX_ARG) * (PROJECTION_TN / 2u); \
        const uint _pgpr_m0 = (TM_IDX_ARG) * PROJECTION_TM; \
        projection_gemm_accumulate(_pgpr_gk, _pgpr_uk, true, _pgpr_in, _pgpr_gate, _pgpr_up, _pgpr_first, _pgpr_rows, \
            _pgpr_m0, _pgpr_m_rows, _pgpr_k, 0u, (_pgpr_k + PROJECTION_GEMM_K - 1u) / PROJECTION_GEMM_K, (LIVE_ROWS_ARG)); \
        bool _pgpr_live_epilogue; \
        if (seismic_steer(_pgpr_live_epilogue, _pgpr_m0 + projection_gemm_row0() < _pgpr_m_rows)) { \
            PROJECTION_GEMM_EACH_PAIR(_pgpr_c, _pgpr_pr, _pgpr_pc, { \
                const uint _pgpr_m = _pgpr_m0 + _pgpr_pr; \
                const uint _pgpr_n = _pgpr_first + _pgpr_pc / 2u; \
                if (_pgpr_live_epilogue && _pgpr_m < _pgpr_m_rows && _pgpr_n < _pgpr_rows) \
                    projection_put_pair(_pgpr_out, _pgpr_m, _pgpr_n, _pgpr_c.x, _pgpr_c.y); \
            }); \
        } \
    } while (false)
