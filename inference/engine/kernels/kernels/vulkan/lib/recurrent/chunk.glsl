// Device code of the Vulkan chunked delta-rule entries (`gated_delta_chunk`,
// `kimi_delta_chunk`; contracts in recurrent.seismic), over the rule's
// library (`recurrent.glsl`, or `kimi.glsl` for Kimi's gates), which the
// entry includes first. Two launches share the `inputs` scratch (f32, the
// chunked rows only), then the gate. The chunked rows of a slot are those
// before its stop row in a slot of more than CHUNK_SEQUENTIAL_ROWS rows; a
// shorter slot (an MTP verify) and a slot with a zero stop advance
// row-sequentially with the step's bits (`recurrent_sequential`), and the
// rows after a stop row advance row-sequentially from the published state,
// recording the tape. The scratch:
//   rows    [NK, M, 2W]   per key head: L2-normalized q (scaled by W^-1/2), k
//   values  [NV, M, W]    convolved v heads
//   gates   [NV, M * D + M]  per value head: decay factors [M, D], then beta
//                            [M] (D = RECURRENT_DECAYS)
//
// `chunk_inputs`: one subgroup per (row, channel head) convolves the row once
// with the step's arithmetic (so q, k, v, beta and the decay factors carry
// the step's bits), W / 32 channels per lane.
//
// `chunk_scan`: the workgroup geometry of the step, (value head, block of
// ROWS * WARPS state rows, slot), with the state transposed onto the lanes:
// each subgroup's ROWS state rows sit on groups of CHUNK_LANES = 8 adjacent
// lanes (groups past ROWS idle), lane j of a group holding columns j,
// j + CHUNK_LANES, ... of its row. A row's dot products are then a lane's
// short FMA chain and a butterfly over its group, and the rows' chains run in
// parallel instead of one reduction per state row. Per piece of
// RECURRENT_SPAN rows the workgroup stages the piece's q, k, v, decay factors
// and betas in the shared region, the next piece's loads in flight while the
// piece advances; a lane scales each of its columns by that column's factor.
// The raw outputs go to the `mixed` scratch. ROWS and WARPS never change
// result bits.
//
// The gate launch is `recurrent_gate(false)` (the staging launch's order).
#include "../core/reduce.glsl"

#if defined(CHUNK_WY) && CHUNK_WY

// Cooperative-matrix WY chunked delta-rule body (`gated_delta_chunk` when
// SEISMIC_TUNE_WY == 1, over pieces of VULKAN_CHUNK_PIECE = 16 rows).
// Mirrors `cuda/lib/recurrent/chunk.cuh` (`Decay<Rule, 1>`):
//   A[t][s] = beta_t sum_c k_tc k_sc exp(G_tc - G_sc) (s < t),
//   Tb = (I + A)^-1 diag(beta),
//   D[t][s] = sum_c q_tc k_sc exp(G_tc - G_sc) (s <= t),
//   U = Tb (V - (K o exp G) S^T),  O = (Q o exp G) S^T + D U,
//   S <- S exp(G_last) + U^T (K o exp(G_last - G)).
#include "../core/matrix.glsl"

#define WY_PIECE uint(SEISMIC_CONST_VULKAN_CHUNK_PIECE)
#define WY_GROUP (RECURRENT_NV / RECURRENT_NK)
#define WY_TILES (RECURRENT_W / 16u)
#define WY_OPERAND_WIDTH (3u * RECURRENT_W)
#define WY_OPERAND_BYTES (uint64_t(RECURRENT_NK) * uint64_t(WY_PIECE) * uint64_t(WY_OPERAND_WIDTH) * 2ul)
#define WY_RECORD_V 0ul
#define WY_RECORD_TB (uint64_t(WY_PIECE) * uint64_t(RECURRENT_W) * 2ul)
#define WY_RECORD_D (WY_RECORD_TB + uint64_t(WY_PIECE * WY_PIECE) * 2ul)
#define WY_RECORD_GATES (WY_RECORD_D + uint64_t(WY_PIECE * WY_PIECE) * 2ul)
#define WY_GATES (2u * WY_PIECE + 4u)
#define WY_RECORD_BYTES (WY_RECORD_GATES + uint64_t(WY_GATES) * 4ul)
#define WY_PIECE_BYTES (WY_OPERAND_BYTES + uint64_t(RECURRENT_NV) * WY_RECORD_BYTES)

#define WY_SEQUENTIAL_ROWS int(SEISMIC_CONST_SEQUENTIAL_ROWS)

uint wy_scratch_pieces(recurrent_slot slot) {
    if (slot.hi - slot.lo <= WY_SEQUENTIAL_ROWS || slot.stop <= 0)
        return 0u;
    return uint((slot.stop + int(WY_PIECE) - 1) / int(WY_PIECE));
}

uint wy_first_piece(uint64_t slot_index) {
    uint total = 0u;
    for (uint64_t s = 0ul; s < slot_index; ++s)
        total += wy_scratch_pieces(recurrent_slot_of(s));
    return total;
}

uint wy_member_head(recurrent_inputs in_, uint key_head, uint member) {
    return in_.grouped ? key_head * WY_GROUP + member : key_head + member * RECURRENT_NK;
}

uint64_t wy_operands_at(uint64_t pieces, uint piece, uint key_head) {
    return pieces + uint64_t(piece) * WY_PIECE_BYTES
        + uint64_t(key_head) * uint64_t(WY_PIECE) * uint64_t(WY_OPERAND_WIDTH) * 2ul;
}

uint64_t wy_record_at(uint64_t pieces, uint piece, uint head) {
    return pieces + uint64_t(piece) * WY_PIECE_BYTES + WY_OPERAND_BYTES
        + uint64_t(head) * WY_RECORD_BYTES;
}

void wy_store_f16_span(uint64_t dst, float values[RECURRENT_CPL]) {
#if (SEISMIC_STATIC_W / 32) == 4
    element_uvec2_put(dst, uvec2(
        packHalf2x16(vec2(values[0], values[1])),
        packHalf2x16(vec2(values[2], values[3]))));
#elif ((SEISMIC_STATIC_W / 32) & 1) == 0
    [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; c += 2u)
        element_u32_put(dst + uint64_t(c) * 2ul, packHalf2x16(vec2(values[c], values[c + 1u])));
#else
    [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c)
        element_put(ELEMENT_F16, dst, uint64_t(c), values[c]);
#endif
}

void wy_store_f16_split_span(uint64_t dst_hi, uint64_t dst_lo, float values[RECURRENT_CPL]) {
#if (SEISMIC_STATIC_W / 32) == 4
    const vec2 v0 = vec2(values[0], values[1]);
    const vec2 v1 = vec2(values[2], values[3]);
    const uint h0 = packHalf2x16(v0);
    const uint h1 = packHalf2x16(v1);
    element_uvec2_put(dst_hi, uvec2(h0, h1));
    element_uvec2_put(dst_lo, uvec2(
        packHalf2x16(v0 - seismic_unpack_f16x2(h0)),
        packHalf2x16(v1 - seismic_unpack_f16x2(h1))));
#elif ((SEISMIC_STATIC_W / 32) & 1) == 0
    [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; c += 2u) {
        const vec2 v = vec2(values[c], values[c + 1u]);
        const uint hi = packHalf2x16(v);
        const vec2 r = seismic_unpack_f16x2(hi);
        element_u32_put(dst_hi + uint64_t(c) * 2ul, hi);
        element_u32_put(dst_lo + uint64_t(c) * 2ul, packHalf2x16(v - r));
    }
#else
    [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c) {
        const uint16_t hi = seismic_f32_to_f16(values[c]);
        element_put(ELEMENT_F16, dst_hi, uint64_t(c), seismic_f16_to_f32(hi));
        element_put(ELEMENT_F16, dst_lo, uint64_t(c), values[c] - seismic_f16_to_f32(hi));
    }
#endif
}

#define WY_SH_Q_STRIDE (RECURRENT_W + 4u)
#define WY_SH_Q 0u
#define WY_SH_K (WY_PIECE * WY_SH_Q_STRIDE)
#define WY_SH_CUM (2u * WY_PIECE * WY_SH_Q_STRIDE)
#define WY_SH_BETA (WY_SH_CUM + WY_GROUP * WY_PIECE)
#define WY_SH_SYS (WY_SH_BETA + WY_GROUP * WY_PIECE)

void chunk_wy_prepare(uint64_t pieces) {
    const recurrent_inputs in_ = recurrent_inputs_of();
    const uint piece_id = gl_WorkGroupID.x;
    const uint key_head = gl_WorkGroupID.y;
    uint remaining = piece_id;
    recurrent_slot slot;
    int piece_first = 0;
    int piece_count = 0;
    bool owned = false;
    for (uint64_t s = 0ul; s < SEISMIC_DIM_B && !owned; ++s) {
        const recurrent_slot candidate = recurrent_slot_of(s);
        const uint count = wy_scratch_pieces(candidate);
        if (remaining < count) {
            slot = candidate;
            piece_first = candidate.lo + int(remaining * WY_PIECE);
            piece_count = min(int(WY_PIECE), candidate.lo + candidate.stop - piece_first);
            owned = true;
        } else {
            remaining -= count;
        }
    }
    if (!owned)
        return;

    const uint W = RECURRENT_W, C = RECURRENT_C, CPL = RECURRENT_CPL;
    const uint parts = 2u + WY_GROUP;
    const uint row_run = parts <= 4u ? 8u : 16u;
    const uint runs = WY_PIECE / row_run;
    const uint sg = SEISMIC_SUBGROUP;
    const uint lane = SEISMIC_LANE;
    const uint thread = SEISMIC_THREAD;
    const uint column = lane * CPL;
    const uint64_t operands = wy_operands_at(pieces, piece_id, key_head);

    for (uint item = sg; item < parts * runs; item += 8u) {
        const uint part = item % parts;
        const uint first_row = row_run * (item / parts);
        const uint channel0 = (part == 0u ? key_head * W
            : part == 1u                  ? (RECURRENT_NK + key_head) * W
                                          : (2u * RECURRENT_NK + wy_member_head(in_, key_head, part - 2u)) * W)
            + column;
        float weights[RECURRENT_MAX_C][RECURRENT_CPL];
        [[unroll]] for (uint c = 0u; c < CPL; ++c) {
            [[unroll]] for (uint tap = 0u; tap < RECURRENT_MAX_C; ++tap) {
                if (tap < C) {
                    weights[tap][c] = element_f32_at(in_.convolution
                        + (uint64_t(channel0 + c) * SEISMIC_CONVOLUTION_STRIDE_0
                              + uint64_t(tap) * SEISMIC_CONVOLUTION_STRIDE_1)
                            * 4ul);
                }
            }
        }
        const int local = piece_first - slot.lo + int(first_row);
        float inputs[RECURRENT_MAX_C][RECURRENT_CPL];
        [[unroll]] for (uint tap = 0u; tap + 1u < RECURRENT_MAX_C; ++tap) {
            if (tap + 1u < C) {
                if (int(first_row) < piece_count) {
                    const int pos = local + int(tap) - (int(C) - 1);
                    [[unroll]] for (uint c = 0u; c < CPL; ++c)
                        inputs[tap][c] = recurrent_raw_input(in_, slot, pos, channel0 + c);
                } else {
                    [[unroll]] for (uint c = 0u; c < CPL; ++c)
                        inputs[tap][c] = 0.0;
                }
            }
        }
        const uint64_t v_dst = part < 2u
            ? 0ul
            : wy_record_at(pieces, piece_id, wy_member_head(in_, key_head, part - 2u)) + WY_RECORD_V;
        const float scale = part == 0u ? inversesqrt(float(W)) : 1.0;
        for (uint i = 0u; i < row_run; ++i) {
            const uint t = first_row + i;
            if (int(t) < piece_count) {
                const int pos = local + int(i);
#if (SEISMIC_STATIC_W / 32) == 4
                if (pos >= 0 && ELEMENT_BYTES(ACTIVATION_A) == 2u
                    && (((in_.projection + (uint64_t(slot.lo + pos) * SEISMIC_PROJECTION_STRIDE_0 + uint64_t(channel0)) * 2ul) & 7ul) == 0ul)) {
                    const uvec2 words = element_uvec2_at(in_.projection
                        + (uint64_t(slot.lo + pos) * SEISMIC_PROJECTION_STRIDE_0 + uint64_t(channel0)) * 2ul);
                    const vec2 p0 = ACTIVATION_A == ELEMENT_BF16 ? seismic_unpack_bf16x2(words.x) : seismic_unpack_f16x2(words.x);
                    const vec2 p1 = ACTIVATION_A == ELEMENT_BF16 ? seismic_unpack_bf16x2(words.y) : seismic_unpack_f16x2(words.y);
                    inputs[C - 1u][0] = p0.x;
                    inputs[C - 1u][1] = p0.y;
                    inputs[C - 1u][2] = p1.x;
                    inputs[C - 1u][3] = p1.y;
                } else {
                    [[unroll]] for (uint c = 0u; c < CPL; ++c)
                        inputs[C - 1u][c] = recurrent_raw_input(in_, slot, pos, channel0 + c);
                }
#else
                [[unroll]] for (uint c = 0u; c < CPL; ++c)
                    inputs[C - 1u][c] = recurrent_raw_input(in_, slot, pos, channel0 + c);
#endif
            } else {
                [[unroll]] for (uint c = 0u; c < CPL; ++c)
                    inputs[C - 1u][c] = 0.0;
            }
            float values[RECURRENT_CPL];
            float squares = 0.0;
            [[unroll]] for (uint c = 0u; c < CPL; ++c) {
                float sum = weights[C - 1u][c] * inputs[C - 1u][c];
                [[unroll]] for (uint tap = 0u; tap + 1u < RECURRENT_MAX_C; ++tap)
                    if (tap + 1u < C)
                        sum = seismic_fma_rn(weights[tap][c], inputs[tap][c], sum);
                values[c] = int(t) < piece_count ? seismic_div_rn(sum, 1.0 + exp(-sum)) : 0.0;
                squares = seismic_fma_rn(values[c], values[c], squares);
            }
            [[unroll]] for (uint tap = 0u; tap + 1u < RECURRENT_MAX_C; ++tap)
                if (tap + 1u < C)
                    [[unroll]] for (uint c = 0u; c < CPL; ++c)
                        inputs[tap][c] = inputs[tap + 1u][c];
            if (part < 2u) {
                const float total = seismic_subgroup_sum_f32(squares);
                const float inverse = int(t) < piece_count ? inversesqrt(total + in_.epsilon) * scale : 0.0;
                const uint sh_base = (part == 0u ? WY_SH_Q : WY_SH_K) + t * WY_SH_Q_STRIDE + column;
#if (SEISMIC_STATIC_W / 32) == 4
                [[unroll]] for (uint c = 0u; c < 4u; ++c)
                    values[c] *= inverse;
                seismic_shared_uvec4[sh_base / 4u] = floatBitsToUint(vec4(values[0], values[1], values[2], values[3]));
#else
                [[unroll]] for (uint c = 0u; c < CPL; ++c) {
                    values[c] *= inverse;
                    seismic_shared_f32[sh_base + c] = values[c];
                }
#endif
                const uint64_t op_row = operands + uint64_t(t * WY_OPERAND_WIDTH + column) * 2ul;
                if (part == 0u) {
                    wy_store_f16_span(op_row, values);
                } else {
                    wy_store_f16_split_span(op_row + uint64_t(W) * 2ul, op_row + uint64_t(2u * W) * 2ul, values);
                }
            } else {
                wy_store_f16_span(v_dst + uint64_t(t * W + column) * 2ul, values);
            }
        }
    }

    if (sg < (WY_GROUP + 1u) / 2u) {
        const uint member = thread / WY_PIECE;
        const uint t = thread % WY_PIECE;
        float log_decay = 0.0, b = 0.0;
        if (member < WY_GROUP && int(t) < piece_count) {
            float dummy;
            recurrent_gates(in_, uint64_t(piece_first + int(t)), wy_member_head(in_, key_head, member), b, log_decay,
                dummy);
        }
        const uint half_base = lane & 16u;
        [[unroll]] for (uint offset = 1u; offset < WY_PIECE; offset <<= 1u) {
            const float up = seismic_shuffle(log_decay, half_base | ((t >= offset) ? (t - offset) : 0u));
            if (t >= offset)
                log_decay += up;
        }
        if (member < WY_GROUP) {
            seismic_shared_f32[WY_SH_CUM + member * WY_PIECE + t] = log_decay;
            seismic_shared_f32[WY_SH_BETA + member * WY_PIECE + t] = b;
        }
    }
    barrier();

    {
        const uint t = thread / WY_PIECE;
        const uint s = thread % WY_PIECE;
        vec4 kk = vec4(0.0), qk = vec4(0.0);
        if (s <= t && int(t) < piece_count) {
            const uint kt4 = (WY_SH_K + t * WY_SH_Q_STRIDE) / 4u;
            const uint ks4 = (WY_SH_K + s * WY_SH_Q_STRIDE) / 4u;
            const uint qt4 = (WY_SH_Q + t * WY_SH_Q_STRIDE) / 4u;
            for (uint c4 = 0u; c4 < W / 4u; ++c4) {
                const vec4 ks_v = uintBitsToFloat(seismic_shared_uvec4[ks4 + c4]);
                const vec4 kt_v = uintBitsToFloat(seismic_shared_uvec4[kt4 + c4]);
                const vec4 qt_v = uintBitsToFloat(seismic_shared_uvec4[qt4 + c4]);
                kk = fma(kt_v, ks_v, kk);
                qk = fma(qt_v, ks_v, qk);
            }
        }
        const float key_dot = (kk.x + kk.y) + (kk.z + kk.w);
        const float query_dot = (qk.x + qk.y) + (qk.z + qk.w);
        [[unroll]] for (uint member = 0u; member < WY_GROUP; ++member) {
            const uint cum_base = WY_SH_CUM + member * WY_PIECE;
            const float gt = seismic_shared_f32[cum_base + t];
            const float gs = seismic_shared_f32[cum_base + s];
            const float decay = (s <= t && int(t) < piece_count) ? (s < t ? exp(gt - gs) : 1.0) : 0.0;
            const float b = seismic_shared_f32[WY_SH_BETA + member * WY_PIECE + t];
            seismic_shared_f32[WY_SH_SYS + (member * WY_PIECE + t) * 17u + s] = s < t ? b * decay * key_dot : 0.0;
            const uint64_t rec = wy_record_at(pieces, piece_id, wy_member_head(in_, key_head, member));
            const float d_val = (s <= t && int(t) < piece_count) ? decay * query_dot : 0.0;
            const float d_peer = subgroupShuffleXor(d_val, 1u);
            if ((s & 1u) == 0u)
                element_u32_put(rec + WY_RECORD_D + uint64_t(t * WY_PIECE + s) * 2ul, packHalf2x16(vec2(d_val, d_peer)));
            if (thread < WY_PIECE) {
                const float last = seismic_shared_f32[cum_base + WY_PIECE - 1u];
                const uint64_t gdst = rec + WY_RECORD_GATES;
                element_f32_put(gdst + uint64_t(s) * 4ul, exp(gs));
                element_f32_put(gdst + uint64_t(WY_PIECE + s) * 4ul, exp(last - gs));
                if (s == 0u)
                    element_f32_put(gdst + uint64_t(2u * WY_PIECE) * 4ul, exp(last));
            }
        }
    }
    barrier();

    const uint member = thread / WY_PIECE;
    const uint lane16 = thread % WY_PIECE;
    if (member < WY_GROUP) {
        float x[16];
        [[unroll]] for (uint i = 0u; i < 16u; ++i) {
            float value = i == lane16 ? 1.0 : 0.0;
            [[unroll]] for (uint k = 0u; k < i; ++k)
                value = seismic_fma_rn(-seismic_shared_f32[WY_SH_SYS + (member * WY_PIECE + i) * 17u + k], x[k], value);
            x[i] = value;
        }
        const float b = seismic_shared_f32[WY_SH_BETA + member * WY_PIECE + lane16];
        [[unroll]] for (uint i = 0u; i < 16u; ++i)
            seismic_shared_f32[WY_SH_SYS + (member * WY_PIECE + i) * 17u + lane16] = x[i] * b;
    }
    subgroupMemoryBarrierShared();
    subgroupBarrier();
    if (member < WY_GROUP) {
        const uint64_t tb_dst = wy_record_at(pieces, piece_id, wy_member_head(in_, key_head, member)) + WY_RECORD_TB;
        const uint row_base = WY_SH_SYS + (member * WY_PIECE + lane16) * 17u;
        element_uvec4_put(tb_dst + uint64_t(lane16 * 16u) * 2ul, uvec4(
            packHalf2x16(vec2(seismic_shared_f32[row_base + 0u], seismic_shared_f32[row_base + 1u])),
            packHalf2x16(vec2(seismic_shared_f32[row_base + 2u], seismic_shared_f32[row_base + 3u])),
            packHalf2x16(vec2(seismic_shared_f32[row_base + 4u], seismic_shared_f32[row_base + 5u])),
            packHalf2x16(vec2(seismic_shared_f32[row_base + 6u], seismic_shared_f32[row_base + 7u]))));
        element_uvec4_put(tb_dst + uint64_t(lane16 * 16u + 8u) * 2ul, uvec4(
            packHalf2x16(vec2(seismic_shared_f32[row_base + 8u], seismic_shared_f32[row_base + 9u])),
            packHalf2x16(vec2(seismic_shared_f32[row_base + 10u], seismic_shared_f32[row_base + 11u])),
            packHalf2x16(vec2(seismic_shared_f32[row_base + 12u], seismic_shared_f32[row_base + 13u])),
            packHalf2x16(vec2(seismic_shared_f32[row_base + 14u], seismic_shared_f32[row_base + 15u]))));
    }
}

#define WY_ROWS uint(SEISMIC_TUNE_ROWS)
#define WY_QK_PITCH (WY_OPERAND_WIDTH + 8u)
#define WY_V_PITCH (WY_ROWS + 8u)
#define WY_SCAN_QK 0u
#define WY_SCAN_V (WY_PIECE * WY_QK_PITCH)
#define WY_SCAN_TB (WY_SCAN_V + WY_PIECE * WY_V_PITCH)
#define WY_SCAN_D (WY_SCAN_TB + WY_PIECE * WY_PIECE)
#define WY_SCAN_GATES ((WY_SCAN_D + WY_PIECE * WY_PIECE) / 2u)
#define WY_SCAN_SG_BASE (WY_SCAN_GATES + WY_GATES)
#define WY_SCAN_SG_FLOATS 512u

#define WY_STAGE_THREADS (2u * WY_ROWS)
#define WY_STAGE_QK_CHUNKS (WY_PIECE * (WY_OPERAND_WIDTH / 8u))
#define WY_STAGE_V_CHUNKS (WY_PIECE * (WY_ROWS / 8u))
#define WY_STAGE_TD_CHUNKS (2u * WY_PIECE * WY_PIECE / 8u)
#define WY_STAGE_GATE_CHUNKS (WY_GATES / 4u)
#define WY_STAGE_TOTAL (WY_STAGE_QK_CHUNKS + WY_STAGE_V_CHUNKS + WY_STAGE_TD_CHUNKS + WY_STAGE_GATE_CHUNKS)
#define WY_STAGE_PER_THREAD ((WY_STAGE_TOTAL + WY_STAGE_THREADS - 1u) / WY_STAGE_THREADS)
#define WY_PREFETCH_ENABLE ((((16 * (3 * SEISMIC_STATIC_W / 8) + 16 * (SEISMIC_TUNE_ROWS / 8) + 64 + 9) + (2 * SEISMIC_TUNE_ROWS) - 1) / (2 * SEISMIC_TUNE_ROWS)) <= 8)

#if WY_PREFETCH_ENABLE
struct wy_stage_buf {
    uvec4 v[WY_STAGE_PER_THREAD];
};

wy_stage_buf wy_load_piece(uint64_t pieces, uint piece, uint key_head, uint head, uint block_row0) {
    wy_stage_buf buf;
    const uint64_t qk_src = wy_operands_at(pieces, piece, key_head);
    const uint64_t rec = wy_record_at(pieces, piece, head);
    [[unroll]] for (uint i = 0u; i < WY_STAGE_PER_THREAD; ++i) {
        const uint idx = SEISMIC_THREAD + i * WY_STAGE_THREADS;
        buf.v[i] = uvec4(0u);
        if (idx < WY_STAGE_QK_CHUNKS) {
            const uint t = idx / (WY_OPERAND_WIDTH / 8u);
            const uint c = 8u * (idx % (WY_OPERAND_WIDTH / 8u));
            buf.v[i] = element_uvec4_at(qk_src + uint64_t(t * WY_OPERAND_WIDTH + c) * 2ul);
        } else if (idx < WY_STAGE_QK_CHUNKS + WY_STAGE_V_CHUNKS) {
            const uint local = idx - WY_STAGE_QK_CHUNKS;
            const uint t = local / (WY_ROWS / 8u);
            const uint c = 8u * (local % (WY_ROWS / 8u));
            buf.v[i] = element_uvec4_at(rec + WY_RECORD_V + uint64_t(t * RECURRENT_W + block_row0 + c) * 2ul);
        } else if (idx < WY_STAGE_QK_CHUNKS + WY_STAGE_V_CHUNKS + WY_STAGE_TD_CHUNKS) {
            const uint local = idx - WY_STAGE_QK_CHUNKS - WY_STAGE_V_CHUNKS;
            buf.v[i] = element_uvec4_at(rec + WY_RECORD_TB + uint64_t(local) * 16ul);
        } else if (idx < WY_STAGE_TOTAL) {
            const uint local = idx - WY_STAGE_QK_CHUNKS - WY_STAGE_V_CHUNKS - WY_STAGE_TD_CHUNKS;
            buf.v[i] = element_uvec4_at(rec + WY_RECORD_GATES + uint64_t(local) * 16ul);
        }
    }
    return buf;
}

void wy_store_piece(wy_stage_buf buf) {
    [[unroll]] for (uint i = 0u; i < WY_STAGE_PER_THREAD; ++i) {
        const uint idx = SEISMIC_THREAD + i * WY_STAGE_THREADS;
        if (idx < WY_STAGE_QK_CHUNKS) {
            const uint t = idx / (WY_OPERAND_WIDTH / 8u);
            const uint c = 8u * (idx % (WY_OPERAND_WIDTH / 8u));
            seismic_shared_uvec4[(WY_SCAN_QK + t * WY_QK_PITCH + c) / 8u] = buf.v[i];
        } else if (idx < WY_STAGE_QK_CHUNKS + WY_STAGE_V_CHUNKS) {
            const uint local = idx - WY_STAGE_QK_CHUNKS;
            const uint t = local / (WY_ROWS / 8u);
            const uint c = 8u * (local % (WY_ROWS / 8u));
            seismic_shared_uvec4[(WY_SCAN_V + t * WY_V_PITCH + c) / 8u] = buf.v[i];
        } else if (idx < WY_STAGE_QK_CHUNKS + WY_STAGE_V_CHUNKS + WY_STAGE_TD_CHUNKS) {
            const uint local = idx - WY_STAGE_QK_CHUNKS - WY_STAGE_V_CHUNKS;
            seismic_shared_uvec4[WY_SCAN_TB / 8u + local] = buf.v[i];
        } else if (idx < WY_STAGE_TOTAL) {
            const uint local = idx - WY_STAGE_QK_CHUNKS - WY_STAGE_V_CHUNKS - WY_STAGE_TD_CHUNKS;
            seismic_shared_uvec4[WY_SCAN_GATES / 4u + local] = buf.v[i];
        }
    }
}
#else
void wy_stage_piece(uint64_t pieces, uint piece, uint key_head, uint head, uint block_row0) {
    const uint64_t qk_src = wy_operands_at(pieces, piece, key_head);
    const uint64_t rec = wy_record_at(pieces, piece, head);
    for (uint idx = SEISMIC_THREAD; idx < WY_STAGE_TOTAL; idx += gl_WorkGroupSize.x) {
        if (idx < WY_STAGE_QK_CHUNKS) {
            const uint t = idx / (WY_OPERAND_WIDTH / 8u);
            const uint c = 8u * (idx % (WY_OPERAND_WIDTH / 8u));
            seismic_shared_uvec4[(WY_SCAN_QK + t * WY_QK_PITCH + c) / 8u] =
                element_uvec4_at(qk_src + uint64_t(t * WY_OPERAND_WIDTH + c) * 2ul);
        } else if (idx < WY_STAGE_QK_CHUNKS + WY_STAGE_V_CHUNKS) {
            const uint local = idx - WY_STAGE_QK_CHUNKS;
            const uint t = local / (WY_ROWS / 8u);
            const uint c = 8u * (local % (WY_ROWS / 8u));
            seismic_shared_uvec4[(WY_SCAN_V + t * WY_V_PITCH + c) / 8u] =
                element_uvec4_at(rec + WY_RECORD_V + uint64_t(t * RECURRENT_W + block_row0 + c) * 2ul);
        } else if (idx < WY_STAGE_QK_CHUNKS + WY_STAGE_V_CHUNKS + WY_STAGE_TD_CHUNKS) {
            const uint local = idx - WY_STAGE_QK_CHUNKS - WY_STAGE_V_CHUNKS;
            seismic_shared_uvec4[WY_SCAN_TB / 8u + local] =
                element_uvec4_at(rec + WY_RECORD_TB + uint64_t(local) * 16ul);
        } else {
            const uint local = idx - WY_STAGE_QK_CHUNKS - WY_STAGE_V_CHUNKS - WY_STAGE_TD_CHUNKS;
            seismic_shared_uvec4[WY_SCAN_GATES / 4u + local] =
                element_uvec4_at(rec + WY_RECORD_GATES + uint64_t(local) * 16ul);
        }
    }
}
#endif

bool wy_exceeds_f16(vec4 v) {
    return !(abs(v.x) <= 65504.0 && abs(v.y) <= 65504.0 && abs(v.z) <= 65504.0 && abs(v.w) <= 65504.0);
}

bool wy_split_sg_tile(uint sg_f32, uint sg_hi, uint sg_lo) {
    const uint lane = SEISMIC_LANE;
    const uvec4 v0 = seismic_shared_uvec4[sg_f32 / 4u + 2u * lane];
    const uvec4 v1 = seismic_shared_uvec4[sg_f32 / 4u + 2u * lane + 1u];
    const vec4 f0 = uintBitsToFloat(v0);
    const vec4 f1 = uintBitsToFloat(v1);
    const vec2 p0 = f0.xy;
    const vec2 p1 = f0.zw;
    const vec2 p2 = f1.xy;
    const vec2 p3 = f1.zw;
    const uint h0 = packHalf2x16(p0);
    const uint h1 = packHalf2x16(p1);
    const uint h2 = packHalf2x16(p2);
    const uint h3 = packHalf2x16(p3);
    seismic_shared_uvec4[sg_hi / 8u + lane] = uvec4(h0, h1, h2, h3);
    seismic_shared_uvec4[sg_lo / 8u + lane] = uvec4(
        packHalf2x16(p0 - seismic_unpack_f16x2(h0)),
        packHalf2x16(p1 - seismic_unpack_f16x2(h1)),
        packHalf2x16(p2 - seismic_unpack_f16x2(h2)),
        packHalf2x16(p3 - seismic_unpack_f16x2(h3)));
    return wy_exceeds_f16(f0) || wy_exceeds_f16(f1);
}

void wy_extract_seq_band(MATRIX_FRAGMENT_C state[WY_TILES], uint sg_f32, uint band,
    out recurrent_state seq_state) {
    const uint lane = SEISMIC_LANE;
    const uint col0 = lane * RECURRENT_CPL;
    seq_state = recurrent_state_zero();
    [[unroll]] for (uint c = 0u; c < WY_TILES; ++c) {
        coopMatStore(state[c], seismic_shared_f32, sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor);
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        [[unroll]] for (uint k = 0u; k < RECURRENT_CPL; ++k) {
            const uint col = col0 + k;
            if (col >= 16u * c && col < 16u * (c + 1u)) {
                const uint local_col = col - 16u * c;
                recurrent_lane_set(seq_state.r0, k, seismic_shared_f32[sg_f32 + (band + 0u) * 16u + local_col]);
                recurrent_lane_set(seq_state.r1, k, seismic_shared_f32[sg_f32 + (band + 1u) * 16u + local_col]);
                recurrent_lane_set(seq_state.r2, k, seismic_shared_f32[sg_f32 + (band + 2u) * 16u + local_col]);
                recurrent_lane_set(seq_state.r3, k, seismic_shared_f32[sg_f32 + (band + 3u) * 16u + local_col]);
            }
        }
        subgroupBarrier();
    }
}

void wy_store_mixed8(uint64_t mixed, uint64_t idx, float vals[8]) {
    if (ELEMENT_BYTES(ACTIVATION_A) == 2u && ((mixed + idx * 2ul) & 15ul) == 0ul) {
        element_uvec4_put(mixed + idx * 2ul, element_pack8(ACTIVATION_A,
            vec4(vals[0], vals[2], vals[4], vals[6]), vec4(vals[1], vals[3], vals[5], vals[7])));
    } else if (ELEMENT_BYTES(ACTIVATION_A) == 4u && ((mixed + idx * 4ul) & 15ul) == 0ul) {
        element_uvec4_put(mixed + idx * 4ul, floatBitsToUint(vec4(vals[0], vals[1], vals[2], vals[3])));
        element_uvec4_put(mixed + (idx + 4ul) * 4ul, floatBitsToUint(vec4(vals[4], vals[5], vals[6], vals[7])));
    } else {
        [[unroll]] for (uint k = 0u; k < 8u; ++k)
            element_put(ACTIVATION_A, mixed, idx + uint64_t(k), vals[k]);
    }
}

void chunk_wy_scan(uint64_t pieces) {
    const recurrent_inputs in_ = recurrent_inputs_of();
    const uint64_t mixed = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_MIXED);
    const uint block_row0 = gl_WorkGroupID.x * WY_ROWS;
    const uint head = gl_WorkGroupID.y;
    const uint64_t slot_index = gl_WorkGroupID.z;
    const uint sg = SEISMIC_SUBGROUP;
    const uint lane = SEISMIC_LANE;
    const uint sg_row0 = block_row0 + 16u * sg;
    const recurrent_slot slot = recurrent_slot_of(slot_index);
    if (slot.lo == slot.hi)
        return;

    recurrent_publish_window(in_, slot, head * gl_NumWorkGroups.x + gl_WorkGroupID.x,
        RECURRENT_NV * gl_NumWorkGroups.x);

    if (slot.hi - slot.lo <= WY_SEQUENTIAL_ROWS || slot.stop == 0) {
        for (uint band = 0u; band < 16u; band += 4u) {
            const uint first_row = sg_row0 + band;
            recurrent_state seq_state;
            recurrent_load_version(in_, slot, 4u, head, first_row, seq_state);
            recurrent_advance_rows(in_, slot, slot.lo, head, block_row0, WY_ROWS, 4u, first_row, seq_state, mixed);
        }
        return;
    }

    const uint key_head = recurrent_key_head(in_, head);
    const uint sg_f32 = WY_SCAN_SG_BASE + sg * WY_SCAN_SG_FLOATS;
    const uint sg_hi = (sg_f32 + 256u) * 2u;
    const uint sg_lo = sg_hi + 256u;

    MATRIX_FRAGMENT_C state[WY_TILES];
    {
        const uint r = lane / 2u;
        const uint col0 = (lane % 2u) * 8u;
        const Stored src_row = out_stored(recurrent_state_row(in_, slot.source, head, sg_row0 + r), 0ul);
        [[unroll]] for (uint c = 0u; c < WY_TILES; ++c) {
            const uint k0 = 16u * c + col0;
            vec4 v0 = stored_load4(src_row, uint64_t(k0));
            vec4 v1 = stored_load4(src_row, uint64_t(k0 + 4u));
            for (int entry = 0; entry < slot.taped; ++entry) {
                const Stored tape = out_stored(recurrent_tape_row(in_, slot.source, entry), 0ul);
                const float factor = stored_at(tape, recurrent_tape_factor(head, 0u));
                const float u = stored_at(tape, uint64_t(RECURRENT_TAPE_U + head * RECURRENT_W + sg_row0 + r));
                const vec4 k_lo = stored_load4(tape, uint64_t(RECURRENT_TAPE_K + key_head * RECURRENT_W + k0));
                const vec4 k_hi = stored_load4(tape, uint64_t(RECURRENT_TAPE_K + key_head * RECURRENT_W + k0 + 4u));
                [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                    v0[i] = seismic_fma_rn(u, k_lo[i], v0[i] * factor);
                    v1[i] = seismic_fma_rn(u, k_hi[i], v1[i] * factor);
                }
            }
            seismic_shared_uvec4[sg_f32 / 4u + 2u * lane] = floatBitsToUint(v0);
            seismic_shared_uvec4[sg_f32 / 4u + 2u * lane + 1u] = floatBitsToUint(v1);
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            coopMatLoad(state[c], seismic_shared_f32, sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor);
            subgroupBarrier();
        }
    }

    const uint count = wy_scratch_pieces(slot);
    const uint first_global = wy_first_piece(slot_index);
#if WY_PREFETCH_ENABLE
    wy_stage_buf staged;
    if (count > 0u)
        staged = wy_load_piece(pieces, first_global, key_head, head, block_row0);
#endif
    for (uint local = 0u; local < count; ++local) {
        const int piece_first = slot.lo + int(local * WY_PIECE);
        const int piece_count = min(int(WY_PIECE), slot.lo + slot.stop - piece_first);
#if WY_PREFETCH_ENABLE
        wy_store_piece(staged);
#else
        wy_stage_piece(pieces, first_global + local, key_head, head, block_row0);
#endif
        barrier();

        bool lane_overflow = false;
        MATRIX_FRAGMENT_C removed = matrix_zero();
        MATRIX_FRAGMENT_C removed_lo = matrix_zero();
        MATRIX_FRAGMENT_C removed_klo = matrix_zero();
        MATRIX_FRAGMENT_C output_m = matrix_zero();
        coopMatStore(state[0], seismic_shared_f32, sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor);
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        [[unroll]] for (uint c = 0u; c < WY_TILES; ++c) {
            lane_overflow = lane_overflow || wy_split_sg_tile(sg_f32, sg_hi, sg_lo);
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            MATRIX_FRAGMENT_A a_hi, a_lo;
            coopMatLoad(a_hi, seismic_shared_f16, sg_hi, 16u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(a_lo, seismic_shared_f16, sg_lo, 16u, gl_CooperativeMatrixLayoutRowMajor);
            if (c + 1u < WY_TILES)
                coopMatStore(state[c + 1u], seismic_shared_f32, sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor);
            MATRIX_FRAGMENT_B b_q, b_khi, b_klo;
            coopMatLoad(b_q, seismic_shared_f16, WY_SCAN_QK + 16u * c, WY_QK_PITCH,
                gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b_khi, seismic_shared_f16, WY_SCAN_QK + RECURRENT_W + 16u * c, WY_QK_PITCH,
                gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b_klo, seismic_shared_f16, WY_SCAN_QK + 2u * RECURRENT_W + 16u * c, WY_QK_PITCH,
                gl_CooperativeMatrixLayoutColumnMajor);
            removed = coopMatMulAdd(a_hi, b_khi, removed);
            output_m = coopMatMulAdd(a_hi, b_q, output_m);
            removed_lo = coopMatMulAdd(a_lo, b_khi, removed_lo);
            removed_klo = coopMatMulAdd(a_hi, b_klo, removed_klo);
            if (c + 1u < WY_TILES) {
                subgroupMemoryBarrierShared();
                subgroupBarrier();
            }
        }
        subgroupBarrier();
        removed = removed + removed_lo + removed_klo;

        coopMatStore(removed, seismic_shared_f32, sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor);
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        {
            const uint r = lane / 2u;
            const uint t0 = (lane % 2u) * 8u;
            const uint v_col = 16u * sg + r;
            const uvec4 x0 = seismic_shared_uvec4[sg_f32 / 4u + 2u * lane];
            const uvec4 x1 = seismic_shared_uvec4[sg_f32 / 4u + 2u * lane + 1u];
            float z[8];
            float g[8];
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                g[k] = seismic_shared_f32[WY_SCAN_GATES + t0 + k];
                const float vk = seismic_f16_to_f32(seismic_shared_u16[WY_SCAN_V + (t0 + k) * WY_V_PITCH + v_col]);
                z[k] = vk - uintBitsToFloat(x0[k]) * g[k];
                if (!(abs(vk) <= 65504.0))
                    lane_overflow = true;
            }
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                g[4u + k] = seismic_shared_f32[WY_SCAN_GATES + t0 + 4u + k];
                const float vk = seismic_f16_to_f32(seismic_shared_u16[WY_SCAN_V + (t0 + 4u + k) * WY_V_PITCH + v_col]);
                z[4u + k] = vk - uintBitsToFloat(x1[k]) * g[4u + k];
                if (!(abs(vk) <= 65504.0))
                    lane_overflow = true;
            }
            const vec4 zf0 = vec4(z[0], z[1], z[2], z[3]);
            const vec4 zf1 = vec4(z[4], z[5], z[6], z[7]);
            lane_overflow = lane_overflow || wy_exceeds_f16(zf0) || wy_exceeds_f16(zf1);
            const vec2 p0 = zf0.xy, p1 = zf0.zw;
            const vec2 p2 = zf1.xy, p3 = zf1.zw;
            const uint h0 = packHalf2x16(p0), h1 = packHalf2x16(p1);
            const uint h2 = packHalf2x16(p2), h3 = packHalf2x16(p3);
            seismic_shared_uvec4[sg_hi / 8u + lane] = uvec4(h0, h1, h2, h3);
            seismic_shared_uvec4[sg_lo / 8u + lane] = uvec4(
                packHalf2x16(p0 - seismic_unpack_f16x2(h0)),
                packHalf2x16(p1 - seismic_unpack_f16x2(h1)),
                packHalf2x16(p2 - seismic_unpack_f16x2(h2)),
                packHalf2x16(p3 - seismic_unpack_f16x2(h3)));
            seismic_shared_uvec4[sg_f32 / 4u + 2u * lane] = floatBitsToUint(vec4(g[0], g[1], g[2], g[3]));
            seismic_shared_uvec4[sg_f32 / 4u + 2u * lane + 1u] = floatBitsToUint(vec4(g[4], g[5], g[6], g[7]));
        }
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        MATRIX_FRAGMENT_A z_hi, z_lo;
        coopMatLoad(z_hi, seismic_shared_f16, sg_hi, 16u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(z_lo, seismic_shared_f16, sg_lo, 16u, gl_CooperativeMatrixLayoutRowMajor);
        MATRIX_FRAGMENT_C gamma_m;
        coopMatLoad(gamma_m, seismic_shared_f32, sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor);
        output_m = output_m * gamma_m;
        subgroupBarrier();

        MATRIX_FRAGMENT_B b_tb;
        coopMatLoad(b_tb, seismic_shared_f16, WY_SCAN_TB, 16u, gl_CooperativeMatrixLayoutColumnMajor);
        MATRIX_FRAGMENT_C update_m = matrix_zero();
        update_m = coopMatMulAdd(z_hi, b_tb, update_m);
        update_m = coopMatMulAdd(z_lo, b_tb, update_m);

        coopMatStore(update_m, seismic_shared_f32, sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor);
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        {
            const uint t0 = (lane % 2u) * 8u;
            const uvec4 u0 = seismic_shared_uvec4[sg_f32 / 4u + 2u * lane];
            const uvec4 u1 = seismic_shared_uvec4[sg_f32 / 4u + 2u * lane + 1u];
            const vec4 uf0 = uintBitsToFloat(u0);
            const vec4 uf1 = uintBitsToFloat(u1);
            lane_overflow = lane_overflow || wy_exceeds_f16(uf0) || wy_exceeds_f16(uf1);
            seismic_shared_uvec4[sg_hi / 8u + lane] = uvec4(
                packHalf2x16(uf0.xy), packHalf2x16(uf0.zw),
                packHalf2x16(uf1.xy), packHalf2x16(uf1.zw));
            const vec4 tl0 = vec4(
                seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + t0 + 0u],
                seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + t0 + 1u],
                seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + t0 + 2u],
                seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + t0 + 3u]);
            const vec4 tl1 = vec4(
                seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + t0 + 4u],
                seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + t0 + 5u],
                seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + t0 + 6u],
                seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + t0 + 7u]);
            seismic_shared_uvec4[sg_f32 / 4u + 2u * lane] = floatBitsToUint(uf0 * tl0);
            seismic_shared_uvec4[sg_f32 / 4u + 2u * lane + 1u] = floatBitsToUint(uf1 * tl1);
        }
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        MATRIX_FRAGMENT_A u_a;
        MATRIX_FRAGMENT_B b_d;
        coopMatLoad(u_a, seismic_shared_f16, sg_hi, 16u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(b_d, seismic_shared_f16, WY_SCAN_D, 16u, gl_CooperativeMatrixLayoutColumnMajor);
        output_m = coopMatMulAdd(u_a, b_d, output_m);
        subgroupBarrier();

        lane_overflow = lane_overflow || wy_split_sg_tile(sg_f32, sg_hi, sg_lo);
        const bool sg_overflow = seismic_ballot(lane_overflow) != 0u;
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        // Each subgroup uniquely owns sg_f32 (now dead after wy_split_sg_tile),
        // so one lane per subgroup writes a race-free, disjoint flag.
        if (lane == 0u)
            seismic_shared_u32[sg_f32] = sg_overflow ? 1u : 0u;
        barrier();
        uint any_overflow = 0u;
        for (uint s = 0u; s < SEISMIC_SUBGROUPS; ++s)
            any_overflow |= seismic_shared_u32[WY_SCAN_SG_BASE + s * WY_SCAN_SG_FLOATS];
        const bool overflow = any_overflow != 0u;
        barrier();
        if (overflow) {
            for (uint band = 0u; band < 16u; band += 4u) {
                const uint first_row = sg_row0 + band;
                recurrent_state seq_state;
                if (local == 0u)
                    recurrent_load_version(in_, slot, 4u, head, first_row, seq_state);
                else
                    wy_extract_seq_band(state, sg_f32, band, seq_state);
                barrier();
                recurrent_advance_rows(in_, slot, piece_first, head, block_row0, WY_ROWS, 4u, first_row, seq_state,
                    mixed);
            }
            return;
        }
        MATRIX_FRAGMENT_A w_hi, w_lo;
        coopMatLoad(w_hi, seismic_shared_f16, sg_hi, 16u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(w_lo, seismic_shared_f16, sg_lo, 16u, gl_CooperativeMatrixLayoutRowMajor);
        subgroupBarrier();

        coopMatStore(output_m, seismic_shared_f32, sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor);
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        {
            const uint t = lane / 2u;
            const uint r0 = (lane % 2u) * 8u;
            if (int(t) < piece_count) {
                float vals[8];
                [[unroll]] for (uint k = 0u; k < 8u; ++k)
                    vals[k] = seismic_shared_f32[sg_f32 + (r0 + k) * 16u + t];
                wy_store_mixed8(mixed, recurrent_raw_index(uint64_t(piece_first + int(t)), head, sg_row0 + r0), vals);
            }
        }

        const float last_factor = seismic_shared_f32[WY_SCAN_GATES + 2u * WY_PIECE];
#if WY_PREFETCH_ENABLE
        if (local + 1u < count)
            staged = wy_load_piece(pieces, first_global + local + 1u, key_head, head, block_row0);
#endif
        [[unroll]] for (uint c = 0u; c < WY_TILES; ++c) {
            state[c] *= last_factor;
            MATRIX_FRAGMENT_B b_khi, b_klo;
            coopMatLoad(b_khi, seismic_shared_f16, WY_SCAN_QK + RECURRENT_W + 16u * c, WY_QK_PITCH,
                gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b_klo, seismic_shared_f16, WY_SCAN_QK + 2u * RECURRENT_W + 16u * c, WY_QK_PITCH,
                gl_CooperativeMatrixLayoutRowMajor);
            state[c] = coopMatMulAdd(w_hi, b_khi, state[c]);
            state[c] = coopMatMulAdd(w_lo, b_khi, state[c]);
            state[c] = coopMatMulAdd(w_hi, b_klo, state[c]);
        }
        barrier();
    }

    {
        const uint r = lane / 2u;
        const uint col0 = (lane % 2u) * 8u;
        const Out dst_row = recurrent_state_row(in_, slot.target, head, sg_row0 + r);
        [[unroll]] for (uint c = 0u; c < WY_TILES; ++c) {
            coopMatStore(state[c], seismic_shared_f32, sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor);
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            const uint k0 = 16u * c + col0;
            const vec4 v0 = uintBitsToFloat(seismic_shared_uvec4[sg_f32 / 4u + 2u * lane]);
            const vec4 v1 = uintBitsToFloat(seismic_shared_uvec4[sg_f32 / 4u + 2u * lane + 1u]);
            out_put4(dst_row, uint64_t(k0), v0);
            out_put4(dst_row, uint64_t(k0 + 4u), v1);
            subgroupBarrier();
        }
    }

    if (slot.stop < slot.hi - slot.lo) {
        barrier();
        for (uint band = 0u; band < 16u; band += 4u) {
            const uint first_row = sg_row0 + band;
            recurrent_state seq_state;
            wy_extract_seq_band(state, sg_f32, band, seq_state);
            barrier();
            recurrent_advance_rows(in_, slot, slot.lo + slot.stop, head, block_row0, WY_ROWS, 4u, first_row, seq_state,
                mixed);
        }
    }
}

#else

#if SEISMIC_TUNE_ROWS > RECURRENT_MAX_ROWS
#error "the chunked entries hold at most RECURRENT_MAX_ROWS state rows per subgroup"
#endif

#define CHUNK_SEQUENTIAL_ROWS int(SEISMIC_CONST_SEQUENTIAL_ROWS)
#define CHUNK_ROWS uint(SEISMIC_TUNE_ROWS)
#define CHUNK_WARPS uint(SEISMIC_TUNE_WARPS)
#define CHUNK_BLOCK_ROWS (CHUNK_ROWS * CHUNK_WARPS)
#define CHUNK_THREADS (32u * CHUNK_WARPS)
// Lanes per state row, fixed so that ROWS never changes a row's summation
// order: groups of lanes past ROWS idle.
#define CHUNK_LANES 8u
#define CHUNK_COLUMNS (RECURRENT_W / CHUNK_LANES)
#define CHUNK_MAX_COLUMNS CHUNK_COLUMNS
// A piece's staged q, k and v rows, in float4 items, and the items each
// invocation carries between pieces.
#define CHUNK_PREPARED (2u * RECURRENT_W + CHUNK_BLOCK_ROWS)
#define CHUNK_ITEMS (RECURRENT_SPAN * CHUNK_PREPARED / 4u)
#define CHUNK_ITEMS_PER_THREAD ((CHUNK_ITEMS + CHUNK_THREADS - 1u) / CHUNK_THREADS)
// A piece's staged gates, decay factors [SPAN][DECAYS] then betas [SPAN],
// and the floats each invocation carries between pieces.
#define CHUNK_GATES (RECURRENT_SPAN * (RECURRENT_DECAYS + 1u))
#define CHUNK_GATES_PER_THREAD ((CHUNK_GATES + CHUNK_THREADS - 1u) / CHUNK_THREADS)

// Byte addresses of the scratch regions.
uint64_t chunk_rows_at(uint64_t inputs, uint key_head, uint64_t row) {
    return inputs + (uint64_t(key_head) * SEISMIC_DIM_M + row) * 2ul * RECURRENT_W * 4ul;
}

uint64_t chunk_values_at(uint64_t inputs, uint value_head, uint64_t row) {
    return inputs
        + (uint64_t(2u * RECURRENT_NK) * SEISMIC_DIM_M * RECURRENT_W
              + (uint64_t(value_head) * SEISMIC_DIM_M + row) * RECURRENT_W)
            * 4ul;
}

// A value head's gates: its rows' decay factors, then their betas.
uint64_t chunk_gates_at(uint64_t inputs, uint value_head) {
    return inputs
        + (uint64_t(2u * RECURRENT_NK + RECURRENT_NV) * SEISMIC_DIM_M * RECURRENT_W
              + uint64_t(value_head) * SEISMIC_DIM_M * (RECURRENT_DECAYS + 1u))
            * 4ul;
}

uint64_t chunk_betas_at(uint64_t inputs, uint value_head, uint64_t row) {
    return chunk_gates_at(inputs, value_head) + (SEISMIC_DIM_M * RECURRENT_DECAYS + row) * 4ul;
}

// The row's RECURRENT_DECAYS decay factors.
uint64_t chunk_decays_at(uint64_t inputs, uint value_head, uint64_t row) {
    return chunk_gates_at(inputs, value_head) + row * RECURRENT_DECAYS * 4ul;
}

bool chunk_long(recurrent_slot slot) { return slot.hi - slot.lo > CHUNK_SEQUENTIAL_ROWS && slot.stop > 0; }

// The slot containing `row`, or false when the row is not chunked: outside
// every slot, in a slot the scan advances row-sequentially, or after its
// slot's stop row.
bool chunk_row_slot(uint64_t row, out recurrent_slot slot) {
    for (uint64_t candidate = 0ul; candidate < SEISMIC_DIM_B; ++candidate) {
        const recurrent_slot s = recurrent_slot_of(candidate);
        if (int(row) >= s.lo && int(row) < s.hi) {
            slot = s;
            return chunk_long(s) && int(row) < s.lo + s.stop;
        }
    }
    return false;
}

// Convolve one lane's RECURRENT_CPL channels for `chunk_inputs`, returning the
// post-SiLU values in a `recurrent_lane_vec` (zero `Function`-class arrays).
recurrent_lane_vec chunk_convolve_lane(recurrent_inputs in_, recurrent_slot slot, int position, uint channel_head,
    uint lane) {
    const uint W = RECURRENT_W, C = RECURRENT_C, CPL = RECURRENT_CPL;
    recurrent_lane_vec values = recurrent_lane_zero();
    if (CPL == 4u && position >= int(C) - 1 && ELEMENT_BYTES(ACTIVATION_A) == 2u
        && (((in_.projection + (uint64_t(slot.lo + position) * SEISMIC_PROJECTION_STRIDE_0 + uint64_t(channel_head * W + lane * 4u)) * 2ul) & 7ul) == 0ul)
        && ((SEISMIC_PROJECTION_STRIDE_0 & 3ul) == 0ul)) {
        const uint ch0 = channel_head * W + lane * 4u;
        vec4 r0 = vec4(0.0), r1 = vec4(0.0), r2 = vec4(0.0), r3 = vec4(0.0);
        vec4 r4 = vec4(0.0), r5 = vec4(0.0), r6 = vec4(0.0), r7 = vec4(0.0);
#define CHUNK_LOAD_RAW(TAP, DEST) \
        if ((TAP) < C) { \
            const uint64_t _clr_row = uint64_t(slot.lo + position + int(TAP) - (int(C) - 1)); \
            const uvec2 _clr_w = element_uvec2_at(in_.projection + (_clr_row * SEISMIC_PROJECTION_STRIDE_0 + uint64_t(ch0)) * 2ul); \
            const vec2 _clr_p0 = ACTIVATION_A == ELEMENT_BF16 ? seismic_unpack_bf16x2(_clr_w.x) : seismic_unpack_f16x2(_clr_w.x); \
            const vec2 _clr_p1 = ACTIVATION_A == ELEMENT_BF16 ? seismic_unpack_bf16x2(_clr_w.y) : seismic_unpack_f16x2(_clr_w.y); \
            DEST = vec4(_clr_p0, _clr_p1); \
        }
        CHUNK_LOAD_RAW(0u, r0) CHUNK_LOAD_RAW(1u, r1) CHUNK_LOAD_RAW(2u, r2) CHUNK_LOAD_RAW(3u, r3)
        CHUNK_LOAD_RAW(4u, r4) CHUNK_LOAD_RAW(5u, r5) CHUNK_LOAD_RAW(6u, r6) CHUNK_LOAD_RAW(7u, r7)
#undef CHUNK_LOAD_RAW
        for (uint c = 0u; c < 4u; ++c) {
            const uint channel = ch0 + c;
            const vec4 c0 = vec4(recurrent_vec4_get(r0, c), recurrent_vec4_get(r1, c), recurrent_vec4_get(r2, c), recurrent_vec4_get(r3, c));
            const vec4 c1 = vec4(recurrent_vec4_get(r4, c), recurrent_vec4_get(r5, c), recurrent_vec4_get(r6, c), recurrent_vec4_get(r7, c));
            const float w_last = element_f32_at(in_.convolution + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0 + uint64_t(C - 1u) * SEISMIC_CONVOLUTION_STRIDE_1) * 4ul);
            float sum = w_last * recurrent_vec8_get(c0, c1, C - 1u);
            for (uint tap = 0u; tap + 1u < C; ++tap) {
                const float wt = element_f32_at(in_.convolution + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0 + uint64_t(tap) * SEISMIC_CONVOLUTION_STRIDE_1) * 4ul);
                sum = seismic_fma_rn(wt, recurrent_vec8_get(c0, c1, tap), sum);
            }
            recurrent_lane_set(values, c, seismic_div_rn(sum, 1.0 + exp(-sum)));
        }
    } else {
        for (uint c = 0u; c < CPL; ++c) {
            const uint channel = channel_head * W + lane * CPL + c;
            const float w_last = element_f32_at(in_.convolution + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0 + uint64_t(C - 1u) * SEISMIC_CONVOLUTION_STRIDE_1) * 4ul);
            float sum = w_last * recurrent_raw_input(in_, slot, position, channel);
            for (uint tap = 0u; tap + 1u < C; ++tap) {
                const float wt = element_f32_at(in_.convolution + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0 + uint64_t(tap) * SEISMIC_CONVOLUTION_STRIDE_1) * 4ul);
                sum = seismic_fma_rn(wt, recurrent_raw_input(in_, slot, position + int(tap) - (int(C) - 1), channel), sum);
            }
            recurrent_lane_set(values, c, seismic_div_rn(sum, 1.0 + exp(-sum)));
        }
    }
    return values;
}

void chunk_store_lane_f32(uint64_t at, recurrent_lane_vec values, float scale) {
    const uint CPL = RECURRENT_CPL;
    const vec4 a = values.a * scale;
    const vec4 b = values.b * scale;
    if (CPL == 4u && (at & 15ul) == 0ul) {
        element_uvec4_put(at, floatBitsToUint(a));
    } else if (CPL == 8u && (at & 15ul) == 0ul) {
        element_uvec4_put(at, floatBitsToUint(a));
        element_uvec4_put(at + 16ul, floatBitsToUint(b));
    } else {
        if (0u < CPL) element_f32_put(at + 0ul, a.x);
        if (1u < CPL) element_f32_put(at + 4ul, a.y);
        if (2u < CPL) element_f32_put(at + 8ul, a.z);
        if (3u < CPL) element_f32_put(at + 12ul, a.w);
        if (4u < CPL) element_f32_put(at + 16ul, b.x);
        if (5u < CPL) element_f32_put(at + 20ul, b.y);
        if (6u < CPL) element_f32_put(at + 24ul, b.z);
        if (7u < CPL) element_f32_put(at + 28ul, b.w);
    }
}

// The inputs launch: expanded via macro so the subgroup sum stays directly in
// the entry function under `inline_calls = false` (`AMD_PROPRIETARY` LLPC).
#define chunk_inputs() \
    do { \
        const recurrent_inputs _ci_in = recurrent_inputs_of(); \
        const uint64_t _ci_inputs = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_INPUTS); \
        const uint _ci_W = RECURRENT_W, _ci_CPL = RECURRENT_CPL; \
        const uint _ci_heads = 2u * RECURRENT_NK + RECURRENT_NV; \
        const uint _ci_placed = gl_WorkGroupID.y * SEISMIC_SUBGROUPS + SEISMIC_SUBGROUP; \
        const uint64_t _ci_row = gl_WorkGroupID.x; \
        bool _ci_live; \
        if (seismic_steer(_ci_live, _ci_placed < _ci_heads)) { \
            const uint _ci_ch = _ci_live ? _ci_placed : _ci_heads - 1u; \
            recurrent_slot _ci_slot; \
            if (chunk_row_slot(_ci_row, _ci_slot)) { \
                const uint _ci_lane = SEISMIC_LANE; \
                const int _ci_pos = int(_ci_row) - _ci_slot.lo; \
                const recurrent_lane_vec _ci_vals = chunk_convolve_lane(_ci_in, _ci_slot, _ci_pos, _ci_ch, _ci_lane); \
                const float _ci_sq = recurrent_lane_dot(_ci_vals, _ci_vals); \
                float _ci_total = 0.0; \
                bool _ci_normed; \
                if (seismic_steer(_ci_normed, _ci_ch < 2u * RECURRENT_NK)) \
                    REDUCE_SUBGROUP_SUM_F32_INLINE(_ci_sq, _ci_total); \
                if (_ci_live) { \
                    if (_ci_ch < 2u * RECURRENT_NK) { \
                        const bool _ci_key = _ci_ch >= RECURRENT_NK; \
                        const float _ci_inv = _ci_key ? inversesqrt(_ci_total + _ci_in.epsilon) \
                                                      : inversesqrt(_ci_total + _ci_in.epsilon) * inversesqrt(float(_ci_W)); \
                        const uint64_t _ci_at = chunk_rows_at(_ci_inputs, _ci_ch % RECURRENT_NK, _ci_row) \
                            + (uint64_t(_ci_key ? _ci_W : 0u) + uint64_t(_ci_lane * _ci_CPL)) * 4ul; \
                        chunk_store_lane_f32(_ci_at, _ci_vals, _ci_inv); \
                    } else { \
                        const uint _ci_head = _ci_ch - 2u * RECURRENT_NK; \
                        const uint64_t _ci_at = chunk_values_at(_ci_inputs, _ci_head, _ci_row) + uint64_t(_ci_lane * _ci_CPL) * 4ul; \
                        chunk_store_lane_f32(_ci_at, _ci_vals, 1.0); \
                        for (uint _ci_channel = _ci_lane; _ci_channel < RECURRENT_DECAYS; _ci_channel += 32u) { \
                            float _ci_b, _ci_d; \
                            recurrent_row_gates(_ci_in, _ci_row, _ci_head, _ci_channel, _ci_b, _ci_d); \
                            element_f32_put(chunk_decays_at(_ci_inputs, _ci_head, _ci_row) + uint64_t(_ci_channel) * 4ul, _ci_d); \
                            if (_ci_channel == 0u) \
                                element_f32_put(chunk_betas_at(_ci_inputs, _ci_head, _ci_row), _ci_b); \
                        } \
                    } \
                } \
            } \
        } \
    } while (false)

// This lane's state row (block-local) and column part.
uint chunk_row() { return SEISMIC_SUBGROUP * CHUNK_ROWS + SEISMIC_LANE / CHUNK_LANES; }
uint chunk_part() { return SEISMIC_LANE % CHUNK_LANES; }
// The lane's group holds one of the subgroup's ROWS state rows.
bool chunk_active() { return SEISMIC_LANE / CHUNK_LANES < CHUNK_ROWS; }

// Register-only state columns for one lane in chunked layout (up to 32 columns
// per lane -> W <= 256), avoiding `Function`-class arrays on LLPC (#716).
struct chunk_state {
    vec4 c0, c1, c2, c3;
    vec4 c4, c5, c6, c7;
};

chunk_state chunk_state_zero() {
    return chunk_state(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
}

float chunk_state_get(chunk_state s, uint k) {
    return k < 16u
        ? recurrent_vec16_get(s.c0, s.c1, s.c2, s.c3, k)
        : recurrent_vec16_get(s.c4, s.c5, s.c6, s.c7, k - 16u);
}

#define CHUNK_STATE_EACH_4(S_VAR, BASE_C, FN) \
    if ((BASE_C) + 0u < CHUNK_COLUMNS) { FN((BASE_C) + 0u, (S_VAR).x); } \
    if ((BASE_C) + 1u < CHUNK_COLUMNS) { FN((BASE_C) + 1u, (S_VAR).y); } \
    if ((BASE_C) + 2u < CHUNK_COLUMNS) { FN((BASE_C) + 2u, (S_VAR).z); } \
    if ((BASE_C) + 3u < CHUNK_COLUMNS) { FN((BASE_C) + 3u, (S_VAR).w); }

#define CHUNK_STATE_EACH(S_VAR, FN) \
    do { \
        CHUNK_STATE_EACH_4((S_VAR).c0, 0u, FN) \
        CHUNK_STATE_EACH_4((S_VAR).c1, 4u, FN) \
        CHUNK_STATE_EACH_4((S_VAR).c2, 8u, FN) \
        CHUNK_STATE_EACH_4((S_VAR).c3, 12u, FN) \
        if (CHUNK_COLUMNS > 16u) { \
            CHUNK_STATE_EACH_4((S_VAR).c4, 16u, FN) \
            CHUNK_STATE_EACH_4((S_VAR).c5, 20u, FN) \
            CHUNK_STATE_EACH_4((S_VAR).c6, 24u, FN) \
            CHUNK_STATE_EACH_4((S_VAR).c7, 28u, FN) \
        } \
    } while (false)

// The lane's columns of its state row in the slot's source version.
void chunk_load_version(recurrent_inputs in_, recurrent_slot slot, uint head, uint state_row, out chunk_state state) {
    const bool live = chunk_active();
    const uint part = chunk_part();
    const uint key = recurrent_key_head(in_, head);
    state = chunk_state_zero();
    if (live) {
        const Out source = recurrent_state_row(in_, slot.source, head, state_row);
#define CHUNK_LOAD_C(C_LIT, COMP) COMP = out_at(source, uint64_t(part + CHUNK_LANES * (C_LIT)))
        CHUNK_STATE_EACH(state, CHUNK_LOAD_C);
#undef CHUNK_LOAD_C
    }
    for (int entry = 0; entry < slot.taped; ++entry) {
        if (live) {
            const Out tape = recurrent_tape_row(in_, slot.source, entry);
            const float u = out_at(tape, uint64_t(RECURRENT_TAPE_U + head * RECURRENT_W + state_row));
            const float f0 = RECURRENT_DECAYS == 1u ? out_at(tape, recurrent_tape_factor(head, 0u)) : 0.0;
#define CHUNK_TAPE_C(C_LIT, COMP) \
            { \
                const uint _ctc_col = part + CHUNK_LANES * (C_LIT); \
                const float _ctc_f = RECURRENT_DECAYS == 1u ? f0 : out_at(tape, recurrent_tape_factor(head, _ctc_col)); \
                const float _ctc_k = out_at(tape, uint64_t(RECURRENT_TAPE_K + key * RECURRENT_W + _ctc_col)); \
                COMP = seismic_fma_rn(u, _ctc_k, COMP * _ctc_f); \
            }
            CHUNK_STATE_EACH(state, CHUNK_TAPE_C);
#undef CHUNK_TAPE_C
        }
    }
}

void chunk_store(recurrent_inputs in_, int bank, uint head, uint state_row, chunk_state state) {
    if (!chunk_active())
        return;
    const uint part = chunk_part();
    const Out target = recurrent_state_row(in_, bank, head, state_row);
#define CHUNK_STORE_C(C_LIT, COMP) out_put(target, uint64_t(part + CHUNK_LANES * (C_LIT)), COMP)
    CHUNK_STATE_EACH(state, CHUNK_STORE_C);
#undef CHUNK_STORE_C
}

// Shared floats of a staged piece: row r's q at r * CHUNK_PREPARED, its k at
// + W, the block's v at + 2W; then the decay factors [SPAN][DECAYS] and beta
// [SPAN].
#define CHUNK_DECAY (RECURRENT_SPAN * CHUNK_PREPARED)
#define CHUNK_BETA (CHUNK_DECAY + RECURRENT_SPAN * RECURRENT_DECAYS)

// Zero-array register container for staged piece items (up to 24 float4 items
// and 24 float gates per thread) so `inline_calls = false` never emits dynamic
// `OpAccessChain` into `Function`-class arrays (Issue #716).
struct chunk_stage {
    vec4 i0, i1, i2, i3, i4, i5, i6, i7;
    vec4 i8, i9, i10, i11, i12, i13, i14, i15;
    vec4 i16, i17, i18, i19, i20, i21, i22, i23;
    vec4 g0, g1, g2, g3, g4, g5;
};

chunk_stage chunk_stage_zero() {
    const vec4 z = vec4(0.0);
    return chunk_stage(
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z);
}

vec4 chunk_stage_item_get(chunk_stage s, uint i) {
    switch (i) {
    case 0u: return s.i0; case 1u: return s.i1; case 2u: return s.i2; case 3u: return s.i3;
    case 4u: return s.i4; case 5u: return s.i5; case 6u: return s.i6; case 7u: return s.i7;
    case 8u: return s.i8; case 9u: return s.i9; case 10u: return s.i10; case 11u: return s.i11;
    case 12u: return s.i12; case 13u: return s.i13; case 14u: return s.i14; case 15u: return s.i15;
    case 16u: return s.i16; case 17u: return s.i17; case 18u: return s.i18; case 19u: return s.i19;
    case 20u: return s.i20; case 21u: return s.i21; case 22u: return s.i22; default: return s.i23;
    }
}

void chunk_stage_item_set(inout chunk_stage s, uint i, vec4 v) {
    switch (i) {
    case 0u: s.i0 = v; break; case 1u: s.i1 = v; break; case 2u: s.i2 = v; break; case 3u: s.i3 = v; break;
    case 4u: s.i4 = v; break; case 5u: s.i5 = v; break; case 6u: s.i6 = v; break; case 7u: s.i7 = v; break;
    case 8u: s.i8 = v; break; case 9u: s.i9 = v; break; case 10u: s.i10 = v; break; case 11u: s.i11 = v; break;
    case 12u: s.i12 = v; break; case 13u: s.i13 = v; break; case 14u: s.i14 = v; break; case 15u: s.i15 = v; break;
    case 16u: s.i16 = v; break; case 17u: s.i17 = v; break; case 18u: s.i18 = v; break; case 19u: s.i19 = v; break;
    case 20u: s.i20 = v; break; case 21u: s.i21 = v; break; case 22u: s.i22 = v; break; default: s.i23 = v; break;
    }
}

float chunk_stage_gate_get(chunk_stage s, uint i) {
    const uint k = i & 3u;
    switch (i >> 2u) {
    case 0u: return recurrent_vec4_get(s.g0, k);
    case 1u: return recurrent_vec4_get(s.g1, k);
    case 2u: return recurrent_vec4_get(s.g2, k);
    case 3u: return recurrent_vec4_get(s.g3, k);
    case 4u: return recurrent_vec4_get(s.g4, k);
    default: return recurrent_vec4_get(s.g5, k);
    }
}

void chunk_vec4_set(inout vec4 v, uint k, float val) {
    if (k == 0u) v.x = val;
    else if (k == 1u) v.y = val;
    else if (k == 2u) v.z = val;
    else v.w = val;
}

void chunk_stage_gate_set(inout chunk_stage s, uint i, float v) {
    const uint k = i & 3u;
    switch (i >> 2u) {
    case 0u: chunk_vec4_set(s.g0, k, v); break;
    case 1u: chunk_vec4_set(s.g1, k, v); break;
    case 2u: chunk_vec4_set(s.g2, k, v); break;
    case 3u: chunk_vec4_set(s.g3, k, v); break;
    case 4u: chunk_vec4_set(s.g4, k, v); break;
    default: chunk_vec4_set(s.g5, k, v); break;
    }
}

chunk_stage chunk_load_piece(uint64_t inputs, uint head, uint key_head, uint block_row, int first, int count) {
    chunk_stage stage = chunk_stage_zero();
    for (uint i = 0u; i < CHUNK_ITEMS_PER_THREAD; ++i) {
        const uint item = SEISMIC_THREAD + i * CHUNK_THREADS;
        vec4 v = vec4(0.0);
        const uint r = item / (CHUNK_PREPARED / 4u), at = 4u * (item % (CHUNK_PREPARED / 4u));
        if (item < CHUNK_ITEMS && int(r) < count) {
            const uint64_t row = uint64_t(first + int(r));
            v = at < 2u * RECURRENT_W
                ? element_vec4_at(chunk_rows_at(inputs, key_head, row) + uint64_t(at) * 4ul)
                : element_vec4_at(chunk_values_at(inputs, head, row) + uint64_t(block_row + at - 2u * RECURRENT_W) * 4ul);
        }
        chunk_stage_item_set(stage, i, v);
    }
    for (uint i = 0u; i < CHUNK_GATES_PER_THREAD; ++i) {
        const uint item = SEISMIC_THREAD + i * CHUNK_THREADS;
        const bool decay = item < RECURRENT_SPAN * RECURRENT_DECAYS;
        const uint r = decay ? item / RECURRENT_DECAYS : item - RECURRENT_SPAN * RECURRENT_DECAYS;
        float g = 0.0;
        if (item < CHUNK_GATES && int(r) < count)
            g = element_f32_at(decay
                ? chunk_decays_at(inputs, head, uint64_t(first + int(r))) + uint64_t(item % RECURRENT_DECAYS) * 4ul
                : chunk_betas_at(inputs, head, uint64_t(first + int(r))));
        chunk_stage_gate_set(stage, i, g);
    }
    return stage;
}

// Writes exclusively through `seismic_shared_f32` so `gated_delta_chunk_scan`
// keeps a single `Workgroup` block with zero RAW aliasing on LLPC (#716).
void chunk_store_piece(chunk_stage stage) {
    for (uint i = 0u; i < CHUNK_ITEMS_PER_THREAD; ++i) {
        const uint item = SEISMIC_THREAD + i * CHUNK_THREADS;
        if (item < CHUNK_ITEMS) {
            const uint r = item / (CHUNK_PREPARED / 4u), at = 4u * (item % (CHUNK_PREPARED / 4u));
            const uint off = r * CHUNK_PREPARED + at;
            const vec4 v = chunk_stage_item_get(stage, i);
            seismic_shared_f32[off + 0u] = v.x;
            seismic_shared_f32[off + 1u] = v.y;
            seismic_shared_f32[off + 2u] = v.z;
            seismic_shared_f32[off + 3u] = v.w;
        }
    }
    for (uint i = 0u; i < CHUNK_GATES_PER_THREAD; ++i) {
        const uint item = SEISMIC_THREAD + i * CHUNK_THREADS;
        if (item < CHUNK_GATES)
            seismic_shared_f32[CHUNK_DECAY + item] = chunk_stage_gate_get(stage, i);
    }
}

// Per-row local dot products (pure leaf helpers, zero barriers/subgroups/arrays).
float chunk_scan_row_decay_dot(uint base, uint factors, uint part, inout chunk_state state, out chunk_state kv) {
    const uint W = RECURRENT_W, L = CHUNK_LANES;
    kv = chunk_state_zero();
    float remembered = 0.0;
    const float d0 = RECURRENT_DECAYS == 1u ? seismic_shared_f32[factors] : 0.0;
#define CHUNK_RD_STEP(C_LIT, S_COMP, K_COMP) \
    if ((C_LIT) < CHUNK_COLUMNS) { \
        const float _d = RECURRENT_DECAYS == 1u ? d0 : seismic_shared_f32[factors + RECURRENT_DECAY_COLUMN(part + L * (C_LIT))]; \
        S_COMP *= _d; \
        K_COMP = seismic_shared_f32[base + W + part + L * (C_LIT)]; \
        remembered = seismic_fma_rn(S_COMP, K_COMP, remembered); \
    }
#define CHUNK_RD_4(S_V, K_V, B) \
    CHUNK_RD_STEP((B) + 0u, (S_V).x, (K_V).x) CHUNK_RD_STEP((B) + 1u, (S_V).y, (K_V).y) \
    CHUNK_RD_STEP((B) + 2u, (S_V).z, (K_V).z) CHUNK_RD_STEP((B) + 3u, (S_V).w, (K_V).w)
    CHUNK_RD_4(state.c0, kv.c0, 0u) CHUNK_RD_4(state.c1, kv.c1, 4u)
    CHUNK_RD_4(state.c2, kv.c2, 8u) CHUNK_RD_4(state.c3, kv.c3, 12u)
    if (CHUNK_COLUMNS > 16u) {
        CHUNK_RD_4(state.c4, kv.c4, 16u) CHUNK_RD_4(state.c5, kv.c5, 20u)
        CHUNK_RD_4(state.c6, kv.c6, 24u) CHUNK_RD_4(state.c7, kv.c7, 28u)
    }
#undef CHUNK_RD_4
#undef CHUNK_RD_STEP
    return remembered;
}

float chunk_scan_row_update_dot(uint base, uint part, float residual, chunk_state kv, inout chunk_state state) {
    const uint L = CHUNK_LANES;
    float attended = 0.0;
#define CHUNK_UD_STEP(C_LIT, S_COMP, K_COMP) \
    if ((C_LIT) < CHUNK_COLUMNS) { \
        S_COMP = seismic_fma_rn(residual, K_COMP, S_COMP); \
        attended = seismic_fma_rn(S_COMP, seismic_shared_f32[base + part + L * (C_LIT)], attended); \
    }
#define CHUNK_UD_4(S_V, K_V, B) \
    CHUNK_UD_STEP((B) + 0u, (S_V).x, (K_V).x) CHUNK_UD_STEP((B) + 1u, (S_V).y, (K_V).y) \
    CHUNK_UD_STEP((B) + 2u, (S_V).z, (K_V).z) CHUNK_UD_STEP((B) + 3u, (S_V).w, (K_V).w)
    CHUNK_UD_4(state.c0, kv.c0, 0u) CHUNK_UD_4(state.c1, kv.c1, 4u)
    CHUNK_UD_4(state.c2, kv.c2, 8u) CHUNK_UD_4(state.c3, kv.c3, 12u)
    if (CHUNK_COLUMNS > 16u) {
        CHUNK_UD_4(state.c4, kv.c4, 16u) CHUNK_UD_4(state.c5, kv.c5, 20u)
        CHUNK_UD_4(state.c6, kv.c6, 24u) CHUNK_UD_4(state.c7, kv.c7, 28u)
    }
#undef CHUNK_UD_4
#undef CHUNK_UD_STEP
    return attended;
}

// Advance the lane's state row over the slot's rows [lo, lo + stop) and write
// their raw outputs. Expanded via macro so `barrier()` and `REDUCE_LANES_SUM_INLINE`
// stay in the entry function under `inline_calls = false` (#716).
#define CHUNK_SCAN_ROWS_INLINE(IN_ARG, SLOT_ARG, HEAD_ARG, BLOCK_ROW_ARG, MIXED_ARG, STATE_VAR) \
    do { \
        const recurrent_inputs _csr_in = (IN_ARG); \
        const recurrent_slot _csr_slot = (SLOT_ARG); \
        const uint _csr_head = (HEAD_ARG), _csr_brow = (BLOCK_ROW_ARG); \
        const uint64_t _csr_mixed = (MIXED_ARG); \
        const uint64_t _csr_inputs = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_INPUTS); \
        const uint _csr_W = RECURRENT_W, _csr_L = CHUNK_LANES; \
        const uint _csr_kh = recurrent_key_head(_csr_in, _csr_head); \
        const uint _csr_lrow = chunk_row(), _csr_part = chunk_part(); \
        const int _csr_end = _csr_slot.lo + _csr_slot.stop; \
        chunk_stage _csr_stage = chunk_load_piece(_csr_inputs, _csr_head, _csr_kh, _csr_brow, _csr_slot.lo, min(int(RECURRENT_SPAN), _csr_end - _csr_slot.lo)); \
        for (int _csr_first = _csr_slot.lo; _csr_first < _csr_end; _csr_first += int(RECURRENT_SPAN)) { \
            const int _csr_count = min(int(RECURRENT_SPAN), _csr_end - _csr_first); \
            barrier(); \
            chunk_store_piece(_csr_stage); \
            barrier(); \
            const int _csr_next = _csr_first + int(RECURRENT_SPAN); \
            if (_csr_next < _csr_end) \
                _csr_stage = chunk_load_piece(_csr_inputs, _csr_head, _csr_kh, _csr_brow, _csr_next, min(int(RECURRENT_SPAN), _csr_end - _csr_next)); \
            for (int _csr_r = 0; _csr_r < _csr_count; ++_csr_r) { \
                const uint _csr_base = uint(_csr_r) * CHUNK_PREPARED; \
                const uint _csr_factors = CHUNK_DECAY + uint(_csr_r) * RECURRENT_DECAYS; \
                const float _csr_beta = seismic_shared_f32[CHUNK_BETA + uint(_csr_r)]; \
                chunk_state _csr_kv; \
                float _csr_rem = chunk_scan_row_decay_dot(_csr_base, _csr_factors, _csr_part, STATE_VAR, _csr_kv); \
                REDUCE_LANES_SUM_INLINE(_csr_rem, _csr_L, _csr_rem); \
                const float _csr_res = (seismic_shared_f32[_csr_base + 2u * _csr_W + _csr_lrow] - _csr_rem) * _csr_beta; \
                float _csr_att = chunk_scan_row_update_dot(_csr_base, _csr_part, _csr_res, _csr_kv, STATE_VAR); \
                REDUCE_LANES_SUM_INLINE(_csr_att, _csr_L, _csr_att); \
                if (_csr_part == 0u && chunk_active()) \
                    element_put(ACTIVATION_A, _csr_mixed, recurrent_raw_index(uint64_t(_csr_first + _csr_r), _csr_head, _csr_brow + _csr_lrow), _csr_att); \
            } \
        } \
    } while (false)

#define CHUNK_SEQ_ROW_EXCHANGE(R_LIT, DST_LANE_VEC, STATE_VAR) \
    if ((R_LIT) < CHUNK_ROWS) { \
        for (uint _csre_c = 0u; _csre_c < RECURRENT_CPL; ++_csre_c) { \
            const uint _csre_col = _csqr_lane * RECURRENT_CPL + _csre_c; \
            const uint _csre_src = (R_LIT) * CHUNK_LANES + _csre_col % CHUNK_LANES; \
            const uint _csre_want = _csre_col / CHUNK_LANES; \
            float _csre_val = 0.0; \
            for (uint _csre_k = 0u; _csre_k < CHUNK_COLUMNS; ++_csre_k) { \
                const float _csre_sent = seismic_shuffle(chunk_state_get((STATE_VAR), _csre_k), _csre_src); \
                if (_csre_want == _csre_k) \
                    _csre_val = _csre_sent; \
            } \
            recurrent_lane_set(DST_LANE_VEC, _csre_c, _csre_val); \
        } \
    }

// Subgroup register transpose from chunked layout to row-sequential layout.
// Expanded via macro so `seismic_shuffle` stays in the entry function (#716).
#define CHUNK_SEQUENTIAL_ROWS_INLINE(STATE_VAR, ROWS_VAR) \
    do { \
        const uint _csqr_lane = SEISMIC_LANE; \
        ROWS_VAR = recurrent_state_zero(); \
        CHUNK_SEQ_ROW_EXCHANGE(0u, (ROWS_VAR).r0, STATE_VAR) \
        CHUNK_SEQ_ROW_EXCHANGE(1u, (ROWS_VAR).r1, STATE_VAR) \
        CHUNK_SEQ_ROW_EXCHANGE(2u, (ROWS_VAR).r2, STATE_VAR) \
        CHUNK_SEQ_ROW_EXCHANGE(3u, (ROWS_VAR).r3, STATE_VAR) \
    } while (false)

// The scan launch: unifies the short-slot sequential path and post-stop tail
// path into a single `recurrent_advance_rows` expansion so `gated_delta_chunk_scan`
// stays compact with 0 helper barriers, 0 helper subgroup ops, 0 dyn_arr, and
// 1 shared block (`seismic_shared_f32`).
#define chunk_scan() \
    do { \
        const uint64_t _cs_slot_idx = gl_WorkGroupID.z; \
        const recurrent_slot _cs_slot = recurrent_slot_of(_cs_slot_idx); \
        if (_cs_slot.lo == _cs_slot.hi) break; \
        const recurrent_inputs _cs_in = recurrent_inputs_of(); \
        const uint64_t _cs_mixed = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_MIXED); \
        const uint _cs_head = gl_WorkGroupID.x; \
        const uint _cs_brow = gl_WorkGroupID.y * CHUNK_BLOCK_ROWS; \
        const uint _cs_frow = _cs_brow + SEISMIC_SUBGROUP * CHUNK_ROWS; \
        bool _cs_run_adv = false; \
        int _cs_adv_begin = _cs_slot.lo; \
        recurrent_state _cs_rows = recurrent_state_zero(); \
        if (!chunk_long(_cs_slot)) { \
            recurrent_load_version(_cs_in, _cs_slot, CHUNK_ROWS, _cs_head, _cs_frow, _cs_rows); \
            recurrent_publish_window(_cs_in, _cs_slot, _cs_head * gl_NumWorkGroups.y + gl_WorkGroupID.y, RECURRENT_NV * gl_NumWorkGroups.y); \
            _cs_run_adv = true; \
            _cs_adv_begin = _cs_slot.lo; \
        } else { \
            chunk_state _cs_state; \
            chunk_load_version(_cs_in, _cs_slot, _cs_head, _cs_brow + chunk_row(), _cs_state); \
            recurrent_publish_window(_cs_in, _cs_slot, _cs_head * gl_NumWorkGroups.y + gl_WorkGroupID.y, RECURRENT_NV * gl_NumWorkGroups.y); \
            CHUNK_SCAN_ROWS_INLINE(_cs_in, _cs_slot, _cs_head, _cs_brow, _cs_mixed, _cs_state); \
            if (_cs_slot.stop == _cs_slot.hi - _cs_slot.lo) { \
                chunk_store(_cs_in, _cs_slot.target, _cs_head, _cs_brow + chunk_row(), _cs_state); \
            } else { \
                CHUNK_SEQUENTIAL_ROWS_INLINE(_cs_state, _cs_rows); \
                _cs_run_adv = true; \
                _cs_adv_begin = _cs_slot.lo + _cs_slot.stop; \
            } \
        } \
        if (_cs_run_adv) { \
            recurrent_advance_rows(_cs_in, _cs_slot, _cs_adv_begin, _cs_head, _cs_brow, CHUNK_BLOCK_ROWS, CHUNK_ROWS, _cs_frow, _cs_rows, _cs_mixed); \
        } \
    } while (false)

#endif
