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
#define PROJECTION_GEMM_K 64u
#define PROJECTION_GEMM_LDA 72u
#define PROJECTION_GEMM_PKTS 2u
#else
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
#define PROJECTION_GEMM_THREADS (PROJECTION_TM * PROJECTION_TN * 32u / (PROJECTION_WM * PROJECTION_WN))
#define PROJECTION_GEMM_SUBGROUPS (PROJECTION_GEMM_THREADS / 32u)
// Staged items per invocation and step: activation items (8 columns of one
// tile row) and whole weight packets (PROJECTION_GEMM_PKTS 32-element packets
// per tile row: TN * PKTS unpaired, or (TN / 2) * PKTS gate + (TN / 2) * PKTS
// up paired = TN * PKTS total).
#define PROJECTION_GEMM_A_STRIDE (PROJECTION_GEMM_K / 8u)
#define PROJECTION_GEMM_A_ITEMS ((PROJECTION_GEMM_A_STRIDE * PROJECTION_TM + PROJECTION_GEMM_THREADS - 1u) / PROJECTION_GEMM_THREADS)
#define PROJECTION_GEMM_B_ITEMS ((PROJECTION_GEMM_PKTS * PROJECTION_TN + PROJECTION_GEMM_THREADS - 1u) / PROJECTION_GEMM_THREADS)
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
#if PROJECTION_GEMM_DP4A
uvec2 projection_gemm_a[PROJECTION_GEMM_A_ITEMS];
uint projection_gemm_a_scale[PROJECTION_GEMM_A_ITEMS];
#else
uvec4 projection_gemm_a[PROJECTION_GEMM_A_ITEMS];
#endif
packets_packet projection_gemm_w[PROJECTION_GEMM_B_ITEMS];
bool projection_gemm_w_valid[PROJECTION_GEMM_B_ITEMS];

// The u32 index of word `word` of tile row `row`'s A slot.
uint projection_gemm_row_word(uint row, uint word) { return row * (PROJECTION_GEMM_LDA / 2u) + word; }

// The row scan of a bf16 activation: every tile row's exact power-of-two
// scale 2^e and inverse scale 2^-e (e = max(0, exponent(max |x|) - 14)),
// stored in its A slot. Each subgroup owns whole rows in uniform control flow
// so `subgroupMax` never mixes lanes from different rows and zero LDS atomics
// are issued.
void projection_gemm_scan_rows(projection_prologue in_, uint m0, uint m_rows) {
    const uint pieces = (in_.columns + 7u) / 8u;
    for (uint row_base = 0u; row_base < PROJECTION_TM; row_base += PROJECTION_GEMM_SUBGROUPS) {
        const uint row = row_base + SEISMIC_SUBGROUP;
        float local_max = 0.0;
        bool live_row;
        if (seismic_steer(live_row, row < PROJECTION_TM && m0 + row < m_rows)) {
            seismic_strided(uint, p, SEISMIC_LANE, pieces, 32u) {
                if (live_row) {
                    vec4 even, odd;
                    projection_load8(in_, m0 + row, 8u * p, 0.0, even, odd);
                    const vec4 largest = max(abs(even), abs(odd));
                    local_max = max(local_max, max(max(largest.x, largest.y), max(largest.z, largest.w)));
                }
            }
        }
        const float row_max = seismic_subgroup_max(local_max);
        if (row < PROJECTION_TM && SEISMIC_LANE == 0u) {
            const int e = staging_f16_exponent(row_max);
            seismic_shared_u32[projection_gemm_row_word(row, PROJECTION_GEMM_ROW_SCALE)] = floatBitsToUint(ldexp(1.0, e));
            seismic_shared_u32[projection_gemm_row_word(row, PROJECTION_GEMM_ROW_INV_SCALE)] = floatBitsToUint(ldexp(1.0, -e));
        }
    }
    barrier();
}

// The rescale 2^e and inverse staging scale 2^-e of tile row `row`.
float projection_gemm_row_scale(uint row) {
    return uintBitsToFloat(seismic_shared_u32[projection_gemm_row_word(row, PROJECTION_GEMM_ROW_SCALE)]);
}

float projection_gemm_row_inv_scale(uint row) {
    return uintBitsToFloat(seismic_shared_u32[projection_gemm_row_word(row, PROJECTION_GEMM_ROW_INV_SCALE)]);
}

// Stage one step's activation registers: item j is columns 8 (item % A_STRIDE)
// .. of tile row item / A_STRIDE, as f16 words. On the fast unscaled path
// (`!scaled`), tracks the sticky unsigned max of sign-cleared F32 bits in
// `tile_max_bits` (`0x47000000u == 32768.0`, and every Inf/NaN is
// `>= 0x7f800000u`) so BF16 tiles that stay below `32768.0` never run
// `projection_gemm_scan_rows` while NaNs can never be masked by `FMax`.
void projection_gemm_load_a(projection_prologue in_, uint m0, uint m_rows, uint k0, const bool scaled,
    inout uint tile_max_bits) {
#if PROJECTION_GEMM_DP4A
    [[unroll]] for (uint j = 0u; j < PROJECTION_GEMM_A_ITEMS; ++j) {
        const uint item = SEISMIC_THREAD + j * PROJECTION_GEMM_THREADS;
        const uint row = item / PROJECTION_GEMM_A_STRIDE, column = k0 + 8u * (item % PROJECTION_GEMM_A_STRIDE);
        vec4 even = vec4(0.0), odd = vec4(0.0);
        if (row < PROJECTION_TM && m0 + row < m_rows && column < in_.columns) {
            projection_load8(in_, m0 + row, column, 0.0, even, odd);
        }
        const vec4 ab = max(abs(even), abs(odd));
        float m = max(max(ab.x, ab.y), max(ab.z, ab.w));
        const bool bad_local = any(isnan(even)) || any(isnan(odd)) || any(isinf(even)) || any(isinf(odd));
        const uint bad_u = bad_local ? 1u : 0u;
        const uint bad_grp = bad_u | subgroupShuffleXor(bad_u, 1u) | subgroupShuffleXor(bad_u, 2u);
        m = max(m, subgroupShuffleXor(m, 1u));
        m = max(m, subgroupShuffleXor(m, 2u));
        const bool ok_nz = bad_grp == 0u && m >= 1.17549435e-38;
        const float inv = ok_nz ? seismic_div_rn(1.0, m) : 0.0;
        projection_gemm_a[j] = uvec2(
            packSnorm4x8(vec4(even.x, odd.x, even.y, odd.y) * inv),
            packSnorm4x8(vec4(even.z, odd.z, even.w, odd.w) * inv));
        projection_gemm_a_scale[j] = floatBitsToUint(bad_grp != 0u ? (m - m) : (m * (1.0 / 127.0)));
    }
#else
    [[unroll]] for (uint j = 0u; j < PROJECTION_GEMM_A_ITEMS; ++j) {
        const uint item = SEISMIC_THREAD + j * PROJECTION_GEMM_THREADS;
        const uint row = item / PROJECTION_GEMM_A_STRIDE, column = k0 + 8u * (item % PROJECTION_GEMM_A_STRIDE);
        projection_gemm_a[j] = uvec4(0u);
        if (row < PROJECTION_TM && m0 + row < m_rows && column < in_.columns) {
            vec4 even, odd;
            projection_load8(in_, m0 + row, column, 0.0, even, odd);
            if (scaled) {
                const float inv = projection_gemm_row_inv_scale(row);
                even *= inv;
                odd *= inv;
            } else if (in_.act == ELEMENT_BF16) {
                const uvec4 ab = max(floatBitsToUint(even) & 0x7fffffffu, floatBitsToUint(odd) & 0x7fffffffu);
                tile_max_bits = max(tile_max_bits, max(max(ab.x, ab.y), max(ab.z, ab.w)));
            }
            projection_gemm_a[j] = element_pack8(ELEMENT_F16, even, odd);
        }
    }
#endif
}

void projection_gemm_store_a() {
#if PROJECTION_GEMM_DP4A
    [[unroll]] for (uint j = 0u; j < PROJECTION_GEMM_A_ITEMS; ++j) {
        const uint item = SEISMIC_THREAD + j * PROJECTION_GEMM_THREADS;
        const uint row = item / PROJECTION_GEMM_A_STRIDE;
        if (row < PROJECTION_TM) {
            const uint chunk = item % PROJECTION_GEMM_A_STRIDE;
            const uint pkt = chunk / 4u;
            const uint in_pkt = chunk % 4u;
            const uint base = row * PROJECTION_GEMM_DP4A_LDA_U32;
            seismic_shared_u32[base + pkt * 8u + in_pkt * 2u] = projection_gemm_a[j].x;
            seismic_shared_u32[base + pkt * 8u + in_pkt * 2u + 1u] = projection_gemm_a[j].y;
            if (in_pkt == 0u)
                seismic_shared_u32[base + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt] = projection_gemm_a_scale[j];
        }
    }
#else
    [[unroll]] for (uint j = 0u; j < PROJECTION_GEMM_A_ITEMS; ++j) {
        const uint item = SEISMIC_THREAD + j * PROJECTION_GEMM_THREADS;
        const uint row = item / PROJECTION_GEMM_A_STRIDE;
        if (row < PROJECTION_TM)
            seismic_shared_uvec4[row * (PROJECTION_GEMM_LDA / 8u) + item % PROJECTION_GEMM_A_STRIDE] = projection_gemm_a[j];
    }
#endif
}

// Load one step's whole 32-element packets for tile items [item_begin, item_end)
// into `projection_gemm_w` (`PROJECTION_GEMM_PKTS` packets per tile row). Each
// packet is loaded by exactly one thread.
void projection_gemm_load_b_of(const int kind, projection_weights w, uint first, const uint item_begin,
    const uint item_end, uint rows, uint k0, uint k) {
    const uint p0 = k0 / 32u;
    [[unroll]] for (uint j = 0u; j < PROJECTION_GEMM_B_ITEMS; ++j) {
        const uint item = SEISMIC_THREAD + j * PROJECTION_GEMM_THREADS;
        if (item >= item_begin && item < item_end) {
            const uint local = item - item_begin;
            const uint block16 = local / (16u * PROJECTION_GEMM_PKTS);
            const uint in_block = local % (16u * PROJECTION_GEMM_PKTS);
            const uint pkt_local = in_block / 16u;
            const uint row_local = block16 * 16u + (in_block % 16u);
            const uint p = p0 + pkt_local;
            const bool valid = 32u * p < k;
            projection_gemm_w_valid[j] = valid;
            if (valid)
                projection_gemm_w[j] = projection_packet(kind, w, min(first + row_local, rows - 1u), p);
        }
    }
}

// Decode the staged whole packets for tile items [item_begin, item_end) into
// B rows `tile_row0 + row_local * spacing` at packet offset `pkt_local * 4`
// (all 32 weights = 4 uvec4s decoded once per packet).
void projection_gemm_store_b_of(const int kind, const uint item_begin, const uint item_end, uint tile_row0,
    uint spacing, uint b_word) {
    [[unroll]] for (uint j = 0u; j < PROJECTION_GEMM_B_ITEMS; ++j) {
        const uint item = SEISMIC_THREAD + j * PROJECTION_GEMM_THREADS;
        if (item < item_begin || item >= item_end)
            continue;
        const uint local = item - item_begin;
        const uint block16 = local / (16u * PROJECTION_GEMM_PKTS);
        const uint in_block = local % (16u * PROJECTION_GEMM_PKTS);
        const uint pkt_local = in_block / 16u;
        const uint row_local = block16 * 16u + (in_block % 16u);
#if PROJECTION_GEMM_DP4A
        const uint row_v4 = b_word + (tile_row0 + row_local * spacing) * PROJECTION_GEMM_DP4A_LDA_V4;
        const uint at = row_v4 + pkt_local * 2u;
        const uint scale_u32 = row_v4 * 4u + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt_local;
        if (projection_gemm_w_valid[j]) {
            uvec4 raw_lo, raw_hi;
            float raw_scale;
            if (packets_raw_s8(kind, projection_gemm_w[j], raw_lo, raw_hi, raw_scale)) {
                seismic_shared_uvec4[at] = raw_lo;
                seismic_shared_uvec4[at + 1u] = raw_hi;
                seismic_shared_u32[scale_u32] = floatBitsToUint(raw_scale);
            } else {
                // Zero-spill two-pass symmetric INT8 quantization for dense/biased/multi-group weights
                float mb = 0.0;
                bool bad_b = false;
                [[unroll]] for (uint s = 0u; s < 4u; ++s) {
                    vec4 e, o;
                    packets_values(kind, projection_gemm_w[j], s, e, o);
                    if (any(isnan(e)) || any(isnan(o)) || any(isinf(e)) || any(isinf(o)))
                        bad_b = true;
                    const vec4 ab = max(abs(e), abs(o));
                    mb = max(mb, max(max(ab.x, ab.y), max(ab.z, ab.w)));
                }
                const bool ok_b = !bad_b && mb >= 1.17549435e-38;
                const float invb = ok_b ? seismic_div_rn(1.0, mb) : 0.0;
                uvec4 q0, q1;
                [[unroll]] for (uint s = 0u; s < 4u; ++s) {
                    vec4 e, o;
                    packets_values(kind, projection_gemm_w[j], s, e, o);
                    const uint w0 = packSnorm4x8(vec4(e.x, o.x, e.y, o.y) * invb);
                    const uint w1 = packSnorm4x8(vec4(e.z, o.z, e.w, o.w) * invb);
                    if (s == 0u) { q0.x = w0; q0.y = w1; }
                    else if (s == 1u) { q0.z = w0; q0.w = w1; }
                    else if (s == 2u) { q1.x = w0; q1.y = w1; }
                    else { q1.z = w0; q1.w = w1; }
                }
                seismic_shared_uvec4[at] = q0;
                seismic_shared_uvec4[at + 1u] = q1;
                seismic_shared_u32[scale_u32] = floatBitsToUint(bad_b ? (mb - mb) : (mb * (1.0 / 127.0)));
            }
        } else {
            seismic_shared_uvec4[at] = uvec4(0u);
            seismic_shared_uvec4[at + 1u] = uvec4(0u);
            seismic_shared_u32[scale_u32] = 0u;
        }
#else
        const uint at = b_word + (tile_row0 + row_local * spacing) * (PROJECTION_GEMM_LDA / 8u) + pkt_local * 4u;
        if (projection_gemm_w_valid[j]) {
            [[unroll]] for (uint s = 0u; s < 4u; ++s) {
                vec4 even, odd;
                packets_values(kind, projection_gemm_w[j], s, even, odd);
                seismic_shared_uvec4[at + s] = element_pack8(ELEMENT_F16, even, odd);
            }
        } else {
            [[unroll]] for (uint s = 0u; s < 4u; ++s)
                seismic_shared_uvec4[at + s] = uvec4(0u);
        }
#endif
    }
}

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
    const uint fm = PROJECTION_WM / 16u, fn = PROJECTION_WN / 16u;
    [[unroll]] for (uint kk = 0u; kk < PROJECTION_GEMM_K; kk += 16u) {
        MATRIX_FRAGMENT_B b[PROJECTION_WN / 16u];
        [[unroll]] for (uint j = 0u; j < fn; ++j)
            coopMatLoad(b[j], seismic_shared_f16, b0 + (column0 + 16u * j) * PROJECTION_GEMM_LDA + kk,
                PROJECTION_GEMM_LDA, gl_CooperativeMatrixLayoutColumnMajor);
        [[unroll]] for (uint i = 0u; i < fm; ++i) {
            if (i < live) {
                MATRIX_FRAGMENT_A a;
                coopMatLoad(a, seismic_shared_f16, (row0 + 16u * i) * PROJECTION_GEMM_LDA + kk, PROJECTION_GEMM_LDA,
                    gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint j = 0u; j < fn; ++j)
                    projection_gemm_c[fn * i + j] = coopMatMulAdd(a, b[j], projection_gemm_c[fn * i + j]);
            }
        }
    }
#elif PROJECTION_GEMM_DP4A
    const uint lane = SEISMIC_LANE;
    const uint lane_r = lane / 4u, lane_c = 2u * (lane % 4u);
    const uint lda_v4 = PROJECTION_GEMM_DP4A_LDA_V4;
    const uint lda_u32 = PROJECTION_GEMM_DP4A_LDA_U32;
    const uint b0_v4 = PROJECTION_TM * lda_v4;
    const uint b0_u32 = b0_v4 * 4u;
    const uint bn = PROJECTION_WN / 32u;
#if (PROJECTION_GEMM_WM / 32) * (PROJECTION_GEMM_WN / 32) > 4
#error "dp4a GEMM supports at most 4 32x32 blocks per subgroup"
#endif
#define PROJECTION_GEMM_DP4A_BLOCK(BLOCK) \
    do { \
        const uint bi = (BLOCK) / bn, bj = (BLOCK) % bn; \
        if (live > 2u * bi + 1u) { \
            const uint r0 = row0 + 32u * bi + lane_r; \
            const uint c0 = column0 + 32u * bj + lane_c; \
            for (uint pkt = 0u; pkt < PROJECTION_GEMM_PKTS; ++pkt) { \
                int acc[32]; \
                [[unroll]] for (uint q = 0u; q < 32u; ++q) \
                    acc[q] = 0; \
                [[unroll]] for (uint k16 = 0u; k16 < 2u; ++k16) { \
                    uvec4 aw[4]; \
                    [[unroll]] for (uint i = 0u; i < 4u; ++i) \
                        aw[i] = seismic_shared_uvec4[(r0 + 8u * i) * lda_v4 + pkt * 2u + k16]; \
                    [[unroll]] for (uint h = 0u; h < 2u; ++h) { \
                        uvec4 bw[4]; \
                        [[unroll]] for (uint p = 0u; p < 2u; ++p) { \
                            const uint col = c0 + 8u * (2u * h + p); \
                            bw[2u * p] = seismic_shared_uvec4[b0_v4 + col * lda_v4 + pkt * 2u + k16]; \
                            bw[2u * p + 1u] = seismic_shared_uvec4[b0_v4 + (col + 1u) * lda_v4 + pkt * 2u + k16]; \
                        } \
                        [[unroll]] for (uint w = 0u; w < 4u; ++w) \
                            [[unroll]] for (uint i = 0u; i < 4u; ++i) \
                                [[unroll]] for (uint j = 0u; j < 4u; ++j) \
                                    acc[8u * i + 4u * h + j] = seismic_dp4a_s8(int(aw[i][w]), int(bw[j][w]), acc[8u * i + 4u * h + j]); \
                    } \
                } \
                float sa[4]; \
                [[unroll]] for (uint i = 0u; i < 4u; ++i) \
                    sa[i] = uintBitsToFloat(seismic_shared_u32[(r0 + 8u * i) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt]); \
                [[unroll]] for (uint h = 0u; h < 2u; ++h) { \
                    float sb[4]; \
                    [[unroll]] for (uint p = 0u; p < 2u; ++p) { \
                        const uint col = c0 + 8u * (2u * h + p); \
                        sb[2u * p] = uintBitsToFloat(seismic_shared_u32[b0_u32 + col * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt]); \
                        sb[2u * p + 1u] = uintBitsToFloat(seismic_shared_u32[b0_u32 + (col + 1u) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt]); \
                    } \
                    [[unroll]] for (uint i = 0u; i < 4u; ++i) \
                        [[unroll]] for (uint j = 0u; j < 4u; ++j) { \
                            const uint off = 8u * i + 4u * h + j; \
                            const float fdot = uintBitsToFloat(uint(acc[off] + 0x4b400000)) - 12582912.0; \
                            projection_gemm_c[32u * (BLOCK) + off] = seismic_fma_rn(fdot, sa[i] * sb[j], projection_gemm_c[32u * (BLOCK) + off]); \
                        } \
                } \
            } \
        } else if (live > 2u * bi) { \
            const uint r0 = row0 + 32u * bi + lane_r; \
            const uint c0 = column0 + 32u * bj + lane_c; \
            for (uint pkt = 0u; pkt < PROJECTION_GEMM_PKTS; ++pkt) { \
                int acc[16]; \
                [[unroll]] for (uint q = 0u; q < 16u; ++q) \
                    acc[q] = 0; \
                [[unroll]] for (uint k16 = 0u; k16 < 2u; ++k16) { \
                    uvec4 aw[2]; \
                    [[unroll]] for (uint i = 0u; i < 2u; ++i) \
                        aw[i] = seismic_shared_uvec4[(r0 + 8u * i) * lda_v4 + pkt * 2u + k16]; \
                    [[unroll]] for (uint h = 0u; h < 2u; ++h) { \
                        uvec4 bw[4]; \
                        [[unroll]] for (uint p = 0u; p < 2u; ++p) { \
                            const uint col = c0 + 8u * (2u * h + p); \
                            bw[2u * p] = seismic_shared_uvec4[b0_v4 + col * lda_v4 + pkt * 2u + k16]; \
                            bw[2u * p + 1u] = seismic_shared_uvec4[b0_v4 + (col + 1u) * lda_v4 + pkt * 2u + k16]; \
                        } \
                        [[unroll]] for (uint w = 0u; w < 4u; ++w) \
                            [[unroll]] for (uint i = 0u; i < 2u; ++i) \
                                [[unroll]] for (uint j = 0u; j < 4u; ++j) \
                                    acc[8u * i + 4u * h + j] = seismic_dp4a_s8(int(aw[i][w]), int(bw[j][w]), acc[8u * i + 4u * h + j]); \
                    } \
                } \
                float sa[2]; \
                [[unroll]] for (uint i = 0u; i < 2u; ++i) \
                    sa[i] = uintBitsToFloat(seismic_shared_u32[(r0 + 8u * i) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt]); \
                [[unroll]] for (uint h = 0u; h < 2u; ++h) { \
                    float sb[4]; \
                    [[unroll]] for (uint p = 0u; p < 2u; ++p) { \
                        const uint col = c0 + 8u * (2u * h + p); \
                        sb[2u * p] = uintBitsToFloat(seismic_shared_u32[b0_u32 + col * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt]); \
                        sb[2u * p + 1u] = uintBitsToFloat(seismic_shared_u32[b0_u32 + (col + 1u) * lda_u32 + PROJECTION_GEMM_DP4A_SCALE_U32 + pkt]); \
                    } \
                    [[unroll]] for (uint i = 0u; i < 2u; ++i) \
                        [[unroll]] for (uint j = 0u; j < 4u; ++j) { \
                            const uint off = 8u * i + 4u * h + j; \
                            const float fdot = uintBitsToFloat(uint(acc[off] + 0x4b400000)) - 12582912.0; \
                            projection_gemm_c[32u * (BLOCK) + off] = seismic_fma_rn(fdot, sa[i] * sb[j], projection_gemm_c[32u * (BLOCK) + off]); \
                        } \
                } \
            } \
        } \
    } while (false)
    PROJECTION_GEMM_DP4A_BLOCK(0u);
#if (PROJECTION_GEMM_WM / 32) * (PROJECTION_GEMM_WN / 32) >= 2
    PROJECTION_GEMM_DP4A_BLOCK(1u);
#endif
#if (PROJECTION_GEMM_WM / 32) * (PROJECTION_GEMM_WN / 32) >= 3
    PROJECTION_GEMM_DP4A_BLOCK(2u);
#endif
#if (PROJECTION_GEMM_WM / 32) * (PROJECTION_GEMM_WN / 32) >= 4
    PROJECTION_GEMM_DP4A_BLOCK(3u);
#endif
#undef PROJECTION_GEMM_DP4A_BLOCK
#else
    const uint lane = SEISMIC_LANE;
    const uint lane_r = lane / 4u, lane_c = 2u * (lane % 4u);
    const uint lda_v4 = PROJECTION_GEMM_LDA / 8u;
    const uint b0_v4 = PROJECTION_TM * lda_v4;
    const uint bn = PROJECTION_WN / 32u;
#if (PROJECTION_GEMM_WM / 32) * (PROJECTION_GEMM_WN / 32) > 4
#error "plain GEMM supports at most 4 32x32 blocks per subgroup"
#endif
    // Expand each 32 x 32 accumulator block with a compile-time constant index:
    // Mesa NIR does not unroll an outer `[[unroll]]` loop wrapping the rolled
    // `k4` loop (even at trip count 1), leaving `32u * block + 8u * i + j`
    // dynamic and lowering every FMA to a 32-way register-file mux tree on RADV.
    // The outer `k4` loop stays rolled (8-element 128-bit LDS slices) to keep
    // code size and pipeline compile times bounded while issuing conflict-free
    // `uvec4` (`ds_read_b128`) loads across both A and B tiles.
#define PROJECTION_GEMM_PLAIN_BLOCK(BLOCK) \
    do { \
        const uint bi = (BLOCK) / bn, bj = (BLOCK) % bn; \
        if (live > 2u * bi) { \
            const uint r0 = row0 + 32u * bi + lane_r; \
            const uint c0 = column0 + 32u * bj + lane_c; \
            for (uint k4 = 0u; k4 < PROJECTION_GEMM_K / 8u; ++k4) { \
                uvec4 aw[4]; \
                [[unroll]] for (uint i = 0u; i < 4u; ++i) \
                    aw[i] = seismic_shared_uvec4[(r0 + 8u * i) * lda_v4 + k4]; \
                [[unroll]] for (uint h = 0u; h < 2u; ++h) { \
                    uvec4 bw[4]; \
                    [[unroll]] for (uint p = 0u; p < 2u; ++p) { \
                        const uint col = c0 + 8u * (2u * h + p); \
                        bw[2u * p] = seismic_shared_uvec4[b0_v4 + col * lda_v4 + k4]; \
                        bw[2u * p + 1u] = seismic_shared_uvec4[b0_v4 + (col + 1u) * lda_v4 + k4]; \
                    } \
                    [[unroll]] for (uint w = 0u; w < 4u; ++w) { \
                        vec2 a[4], b[4]; \
                        [[unroll]] for (uint i = 0u; i < 4u; ++i) \
                            a[i] = seismic_unpack_f16x2(aw[i][w]); \
                        [[unroll]] for (uint j = 0u; j < 4u; ++j) \
                            b[j] = seismic_unpack_f16x2(bw[j][w]); \
                        [[unroll]] for (uint i = 0u; i < 4u; ++i) \
                            [[unroll]] for (uint j = 0u; j < 4u; ++j) { \
                                const uint at = 32u * (BLOCK) + 8u * i + 4u * h + j; \
                                projection_gemm_c[at] = seismic_fma_rn(a[i].x, b[j].x, projection_gemm_c[at]); \
                            } \
                        [[unroll]] for (uint i = 0u; i < 4u; ++i) \
                            [[unroll]] for (uint j = 0u; j < 4u; ++j) { \
                                const uint at = 32u * (BLOCK) + 8u * i + 4u * h + j; \
                                projection_gemm_c[at] = seismic_fma_rn(a[i].y, b[j].y, projection_gemm_c[at]); \
                            } \
                    } \
                } \
            } \
        } \
    } while (false)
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
#endif
}

// Inner K-loop over steps [step_begin, step_end), either unscaled (`!scaled`,
// tracking sticky `tile_max_bits` for BF16 overflow/NaN detection) or
// power-of-two scaled (`scaled`, after `projection_gemm_scan_rows`).
void projection_gemm_k_loop(const int wk, const int uk, const bool paired, projection_prologue in_,
    projection_weights w, projection_weights u, uint first, uint rows, uint m0, uint m_rows, uint k, uint step_begin,
    uint step_end, uint live, const bool scaled, inout uint tile_max_bits) {
    const uint total_items = PROJECTION_GEMM_PKTS * PROJECTION_TN;
    const uint count_items = paired ? total_items / 2u : total_items;
    const uint spacing = paired ? 2u : 1u;
#if PROJECTION_GEMM_DP4A
    const uint b_word = PROJECTION_TM * PROJECTION_GEMM_DP4A_LDA_V4;
#else
    const uint b_word = PROJECTION_TM * (PROJECTION_GEMM_LDA / 8u);
#endif
    [[unroll]] for (uint i = 0u; i < PROJECTION_GEMM_ACCUMULATORS; ++i) {
#if SEISMIC_HAS_MATRIX
        projection_gemm_c[i] = matrix_zero();
#else
        projection_gemm_c[i] = 0.0;
#endif
    }
    uint k0 = step_begin * PROJECTION_GEMM_K;
    projection_gemm_load_a(in_, m0, m_rows, k0, scaled, tile_max_bits);
    projection_gemm_load_b(wk, w, first, 0u, count_items, rows, k0, k);
    if (paired)
        projection_gemm_load_b(uk, u, first, count_items, total_items, rows, k0, k);
    // A previous tile's epilogue may still read the region.
    barrier();
    projection_gemm_store_a();
    projection_gemm_store_b(wk, 0u, count_items, 0u, spacing, b_word);
    if (paired)
        projection_gemm_store_b(uk, count_items, total_items, 1u, spacing, b_word);
    barrier();
    for (uint t = step_begin; t < step_end; ++t) {
        const bool more = t + 1u < step_end;
        const uint k1 = (t + 1u) * PROJECTION_GEMM_K;
        if (more) {
            projection_gemm_load_a(in_, m0, m_rows, k1, scaled, tile_max_bits);
            projection_gemm_load_b(wk, w, first, 0u, count_items, rows, k1, k);
            if (paired)
                projection_gemm_load_b(uk, u, first, count_items, total_items, rows, k1, k);
        }
        projection_gemm_multiply(live);
        barrier();
        if (more) {
            projection_gemm_store_a();
            projection_gemm_store_b(wk, 0u, count_items, 0u, spacing, b_word);
            if (paired)
                projection_gemm_store_b(uk, count_items, total_items, 1u, spacing, b_word);
        }
        barrier();
    }
}

// Load each lane's power-of-two row rescaling factor from the A-tile pad words
// before the epilogue reuses the shared region.
void projection_gemm_load_row_scales() {
    const uint row0 = projection_gemm_row0(), lane = SEISMIC_LANE;
    [[unroll]] for (uint i = 0u; i < PROJECTION_GEMM_SCALES; ++i) {
#if SEISMIC_HAS_MATRIX
        const uint row = row0 + 16u * i + lane / 2u;
#else
        const uint row = row0 + 32u * (i / 4u) + (lane / 4u) + 8u * (i % 4u);
#endif
        projection_gemm_scale[i] = projection_gemm_row_scale(row);
    }
    barrier();
}

// The K loop over one TM x TN tile, steps [step_begin, step_end): `uk` and
// `u` are the second weights of a paired tile (rows interleaved with w's).
// When the call covers all K columns (`whole_k`), BF16 uses the zero-scan fast
// path; split-K partials (`!whole_k`) run the whole-row pre-scan directly so
// every part of a row shares the exact same exponent `e`.
void projection_gemm_accumulate(const int wk, const int uk, const bool paired, projection_prologue in_,
    projection_weights w, projection_weights u, uint first, uint rows, uint m0, uint m_rows, uint k, uint step_begin,
    uint step_end, uint live_rows) {
    [[unroll]] for (uint i = 0u; i < PROJECTION_GEMM_ACCUMULATORS; ++i) {
#if SEISMIC_HAS_MATRIX
        projection_gemm_c[i] = matrix_zero();
#else
        projection_gemm_c[i] = 0.0;
#endif
    }
    [[unroll]] for (uint i = 0u; i < PROJECTION_GEMM_SCALES; ++i)
        projection_gemm_scale[i] = 1.0;
    const uint row_first = m0 + projection_gemm_row0();
    const uint live_limit = min(m_rows, live_rows);
    const uint live = row_first >= live_limit ? 0u : min(PROJECTION_WM / 16u, (live_limit - row_first + 15u) / 16u);
    if (step_begin >= step_end)
        return;
#if PROJECTION_GEMM_DP4A
    uint ignored = 0u;
    projection_gemm_k_loop(wk, uk, paired, in_, w, u, first, rows, m0, live_limit, k, step_begin, step_end, live,
        false, ignored);
    return;
#endif
    const bool whole_k = step_begin == 0u && step_end * PROJECTION_GEMM_K >= k;
    if (in_.act == ELEMENT_BF16 && !whole_k) {
        projection_gemm_scan_rows(in_, m0, live_limit);
        uint ignored = 0u;
        projection_gemm_k_loop(wk, uk, paired, in_, w, u, first, rows, m0, live_limit, k, step_begin, step_end, live,
            true, ignored);
        projection_gemm_load_row_scales();
        return;
    }
    // Fast unscaled pass (`whole_k`): avoids re-reading A from global memory in
    // `projection_gemm_scan_rows` whenever every BF16 activation in the tile
    // stays below `32768.0` (`0x47000000u`, the `staging_f16_exponent`
    // threshold where e == 0). On an overflow/non-finite tile, falls back to
    // `projection_gemm_scan_rows` + power-of-two rescaling so results stay
    // bit-exact across the full BF16 range.
    uint tile_max_bits = 0u;
    projection_gemm_k_loop(wk, uk, paired, in_, w, u, first, rows, m0, live_limit, k, step_begin, step_end, live, false,
        tile_max_bits);
    if (in_.act == ELEMENT_BF16) {
        if (SEISMIC_THREAD == 0u)
            seismic_shared_u32[0] = 0u;
        barrier();
        if (seismic_uniform_any(tile_max_bits >= 0x47000000u) && SEISMIC_LANE == 0u)
            atomicOr(seismic_shared_u32[0], 1u);
        barrier();
        const bool need_rescale = seismic_shared_u32[0] != 0u;
        barrier();
        if (need_rescale) {
            projection_gemm_scan_rows(in_, m0, live_limit);
            uint ignored = 0u;
            projection_gemm_k_loop(wk, uk, paired, in_, w, u, first, rows, m0, live_limit, k, step_begin, step_end, live,
                true, ignored);
            projection_gemm_load_row_scales();
        }
    }
}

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
void projection_gemm(const int wk, projection_prologue in_, projection_epilogue out_, projection_weights w,
    uint m_rows, uint rows, uint k, uint tm_index, uint tn_index, uint live_rows) {
    const uint first = tn_index * PROJECTION_TN;
    const uint m0 = tm_index * PROJECTION_TM;
    projection_gemm_accumulate(wk, wk, false, in_, w, w, first, rows, m0, m_rows, k, 0u,
        (k + PROJECTION_GEMM_K - 1u) / PROJECTION_GEMM_K, live_rows);
    bool live_epilogue;
    if (!seismic_steer(live_epilogue, m0 + projection_gemm_row0() < m_rows))
        return;
    if (!out_.unrounded) {
        PROJECTION_GEMM_EACH_PAIR(c, pr, pc, {
            const uint m = m0 + pr;
            const uint n = first + pc;
            if (live_epilogue && m < m_rows && n < rows)
                projection_put_as(out_, false, m, n, c.x);
            if (live_epilogue && m < m_rows && n + 1u < rows)
                projection_put_as(out_, false, m, n + 1u, c.y);
        });
    } else {
        PROJECTION_GEMM_EACH_PAIR(c, pr, pc, {
            const uint m = m0 + pr;
            const uint n = first + pc;
            if (live_epilogue && m < m_rows && n < rows)
                projection_put_as(out_, true, m, n, c.x);
            if (live_epilogue && m < m_rows && n + 1u < rows)
                projection_put_as(out_, true, m, n + 1u, c.y);
        });
    }
}

// Split-K. Part `part` of `split` runs the K steps [part * steps / split,
// (part + 1) * steps / split) of one plain GEMM tile and stores its raw F32
// sums to partials[(part * m_rows + m) * rows + n].
void projection_gemm_part(const int wk, projection_prologue in_, uint64_t partials, projection_weights w,
    uint m_rows, uint rows, uint k, uint split, uint part, uint tm_index, uint tn_index) {
    const uint first = tn_index * PROJECTION_TN;
    const uint steps = (k + PROJECTION_GEMM_K - 1u) / PROJECTION_GEMM_K;
    projection_gemm_accumulate(wk, wk, false, in_, w, w, first, rows, tm_index * PROJECTION_TM, m_rows, k,
        part * steps / split, (part + 1u) * steps / split, m_rows);
    const uint64_t own = partials + uint64_t(part) * m_rows * rows * 4ul;
    PROJECTION_GEMM_EACH_PAIR(c, pr, pc, {
        const uint m = tm_index * PROJECTION_TM + pr;
        const uint n = first + pc;
        if (m < m_rows && n < rows)
            element_f32_put(own + (uint64_t(m) * rows + n) * 4ul, c.x);
        if (m < m_rows && n + 1u < rows)
            element_f32_put(own + (uint64_t(m) * rows + n + 1u) * 4ul, c.y);
    });
}

// The split-K finalize: output (m, n) sums its parts in order and applies the
// epilogue.
void projection_gemm_finalize(projection_epilogue out_, uint64_t partials, uint m_rows, uint rows, uint split, uint m, uint n) {
    if (m >= m_rows || n >= rows)
        return;
    const uint64_t index = uint64_t(m) * rows + n;
    float total = 0.0;
    for (uint part = 0u; part < split; ++part)
        total += element_f32_at(partials + (uint64_t(part) * m_rows * rows + index) * 4ul);
    if (!out_.unrounded)
        projection_put_as(out_, false, m, n, total);
    else
        projection_put_as(out_, true, m, n, total);
}

// One GEMM tile of a paired projection: TN / 2 features of gate and up, the
// tile's weight rows interleaved (gate, up), so a lane's column pair is one
// feature. `live_rows` as for `projection_gemm`.
void projection_gemm_paired(const int gk, const int uk, projection_prologue in_, projection_epilogue out_,
    projection_weights gate, projection_weights up, uint m_rows, uint rows, uint k, uint tm_index, uint tn_index,
    uint live_rows) {
    const uint first = tn_index * (PROJECTION_TN / 2u);
    const uint m0 = tm_index * PROJECTION_TM;
    projection_gemm_accumulate(gk, uk, true, in_, gate, up, first, rows, m0, m_rows, k, 0u,
        (k + PROJECTION_GEMM_K - 1u) / PROJECTION_GEMM_K, live_rows);
    bool live_epilogue;
    if (!seismic_steer(live_epilogue, m0 + projection_gemm_row0() < m_rows))
        return;
    PROJECTION_GEMM_EACH_PAIR(c, pr, pc, {
        const uint m = m0 + pr;
        const uint n = first + pc / 2u;
        if (live_epilogue && m < m_rows && n < rows)
            projection_put_pair(out_, m, n, c.x, c.y);
    });
}
