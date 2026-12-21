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
#define WY_TILES (SEISMIC_STATIC_W / 16)
#define WY_STATIC_CPL (SEISMIC_STATIC_W / 32)
#define WY_OPERAND_WIDTH (3u * RECURRENT_W)
#define WY_OPERAND_BYTES (uint64_t(RECURRENT_NK) * uint64_t(WY_PIECE) * uint64_t(WY_OPERAND_WIDTH) * 2ul)
#define WY_RECORD_V 0ul
#define WY_RECORD_TB (uint64_t(WY_PIECE) * uint64_t(RECURRENT_W) * 2ul)
#define WY_RECORD_D (WY_RECORD_TB + uint64_t(WY_PIECE * WY_PIECE) * 2ul)
#define WY_RECORD_GATES (WY_RECORD_D + uint64_t(WY_PIECE * WY_PIECE) * 2ul)
#define WY_GATES (2u * WY_PIECE + 4u)
#define WY_RECORD_BYTES (WY_RECORD_GATES + uint64_t(WY_GATES) * 4ul)
#define WY_PIECE_BYTES (WY_OPERAND_BYTES + uint64_t(RECURRENT_NV) * WY_RECORD_BYTES)

#if (SEISMIC_STATIC_W % 16) != 0 || WY_TILES < 1 || WY_TILES > 16
#error "WY chunk requires W to be a multiple of 16, at most 256 (WY_TILES <= 16)"
#endif
#if WY_STATIC_CPL < 1 || WY_STATIC_CPL > 8
#error "WY chunk requires 1 <= W / 32 <= 8"
#endif
#if SEISMIC_STATIC_C < 1 || SEISMIC_STATIC_C > 8
#error "WY chunk requires 1 <= C <= 8"
#endif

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
    return in_.grouped != 0u ? key_head * WY_GROUP + member : key_head + member * RECURRENT_NK;
}

uint64_t wy_operands_at(uint64_t pieces, uint piece, uint key_head) {
    return pieces + uint64_t(piece) * WY_PIECE_BYTES
        + uint64_t(key_head) * uint64_t(WY_PIECE) * uint64_t(WY_OPERAND_WIDTH) * 2ul;
}

uint64_t wy_record_at(uint64_t pieces, uint piece, uint head) {
    return pieces + uint64_t(piece) * WY_PIECE_BYTES + WY_OPERAND_BYTES
        + uint64_t(head) * WY_RECORD_BYTES;
}

void wy_store_f16_span(uint64_t dst, recurrent_lane_vec values) {
#if WY_STATIC_CPL == 4
    element_uvec2_put(dst, uvec2(
        packHalf2x16(values.a.xy),
        packHalf2x16(values.a.zw)));
#elif (WY_STATIC_CPL & 1) == 0
    element_u32_put(dst + 0ul, packHalf2x16(values.a.xy));
#if WY_STATIC_CPL >= 4
    element_u32_put(dst + 4ul, packHalf2x16(values.a.zw));
#endif
#if WY_STATIC_CPL >= 6
    element_u32_put(dst + 8ul, packHalf2x16(values.b.xy));
#endif
#if WY_STATIC_CPL >= 8
    element_u32_put(dst + 12ul, packHalf2x16(values.b.zw));
#endif
#else
    element_put(ELEMENT_F16, dst, 0ul, values.a.x);
#if WY_STATIC_CPL > 1
    element_put(ELEMENT_F16, dst, 1ul, values.a.y);
#endif
#if WY_STATIC_CPL > 2
    element_put(ELEMENT_F16, dst, 2ul, values.a.z);
#endif
#if WY_STATIC_CPL > 3
    element_put(ELEMENT_F16, dst, 3ul, values.a.w);
#endif
#if WY_STATIC_CPL > 4
    element_put(ELEMENT_F16, dst, 4ul, values.b.x);
#endif
#if WY_STATIC_CPL > 5
    element_put(ELEMENT_F16, dst, 5ul, values.b.y);
#endif
#if WY_STATIC_CPL > 6
    element_put(ELEMENT_F16, dst, 6ul, values.b.z);
#endif
#if WY_STATIC_CPL > 7
    element_put(ELEMENT_F16, dst, 7ul, values.b.w);
#endif
#endif
}

void wy_store_f16_split_pair(uint64_t dst_hi, uint64_t dst_lo, uint64_t byte_off, vec2 v) {
    const uint hi = packHalf2x16(v);
    const vec2 r = seismic_unpack_f16x2(hi);
    element_u32_put(dst_hi + byte_off, hi);
    element_u32_put(dst_lo + byte_off, packHalf2x16(v - r));
}

void wy_store_f16_split_scalar(uint64_t dst_hi, uint64_t dst_lo, uint64_t idx, float v) {
    const uint16_t hi = seismic_f32_to_f16(v);
    element_put(ELEMENT_F16, dst_hi, idx, seismic_f16_to_f32(hi));
    element_put(ELEMENT_F16, dst_lo, idx, v - seismic_f16_to_f32(hi));
}

void wy_store_f16_split_span(uint64_t dst_hi, uint64_t dst_lo, recurrent_lane_vec values) {
#if WY_STATIC_CPL == 4
    const vec2 v0 = values.a.xy;
    const vec2 v1 = values.a.zw;
    const uint h0 = packHalf2x16(v0);
    const uint h1 = packHalf2x16(v1);
    element_uvec2_put(dst_hi, uvec2(h0, h1));
    element_uvec2_put(dst_lo, uvec2(
        packHalf2x16(v0 - seismic_unpack_f16x2(h0)),
        packHalf2x16(v1 - seismic_unpack_f16x2(h1))));
#elif (WY_STATIC_CPL & 1) == 0
    wy_store_f16_split_pair(dst_hi, dst_lo, 0ul, values.a.xy);
#if WY_STATIC_CPL >= 4
    wy_store_f16_split_pair(dst_hi, dst_lo, 4ul, values.a.zw);
#endif
#if WY_STATIC_CPL >= 6
    wy_store_f16_split_pair(dst_hi, dst_lo, 8ul, values.b.xy);
#endif
#if WY_STATIC_CPL >= 8
    wy_store_f16_split_pair(dst_hi, dst_lo, 12ul, values.b.zw);
#endif
#else
    wy_store_f16_split_scalar(dst_hi, dst_lo, 0ul, values.a.x);
#if WY_STATIC_CPL > 1
    wy_store_f16_split_scalar(dst_hi, dst_lo, 1ul, values.a.y);
#endif
#if WY_STATIC_CPL > 2
    wy_store_f16_split_scalar(dst_hi, dst_lo, 2ul, values.a.z);
#endif
#if WY_STATIC_CPL > 3
    wy_store_f16_split_scalar(dst_hi, dst_lo, 3ul, values.a.w);
#endif
#if WY_STATIC_CPL > 4
    wy_store_f16_split_scalar(dst_hi, dst_lo, 4ul, values.b.x);
#endif
#if WY_STATIC_CPL > 5
    wy_store_f16_split_scalar(dst_hi, dst_lo, 5ul, values.b.y);
#endif
#if WY_STATIC_CPL > 6
    wy_store_f16_split_scalar(dst_hi, dst_lo, 6ul, values.b.z);
#endif
#if WY_STATIC_CPL > 7
    wy_store_f16_split_scalar(dst_hi, dst_lo, 7ul, values.b.w);
#endif
#endif
}

#define WY_SH_Q_STRIDE (RECURRENT_W + 4u)
#define WY_SH_Q 0u
#define WY_SH_K (WY_PIECE * WY_SH_Q_STRIDE)
#define WY_SH_CUM (2u * WY_PIECE * WY_SH_Q_STRIDE)
#define WY_SH_BETA (WY_SH_CUM + WY_GROUP * WY_PIECE)
#define WY_SH_SYS (WY_SH_BETA + WY_GROUP * WY_PIECE)

// Register-only short-convolution window (`SEISMIC_STATIC_C` taps of
// `recurrent_lane_vec`, zero `Function`-class arrays for LLPC #716).
struct wy_conv_window {
    recurrent_lane_vec t0;
#if SEISMIC_STATIC_C > 1
    recurrent_lane_vec t1;
#endif
#if SEISMIC_STATIC_C > 2
    recurrent_lane_vec t2;
#endif
#if SEISMIC_STATIC_C > 3
    recurrent_lane_vec t3;
#endif
#if SEISMIC_STATIC_C > 4
    recurrent_lane_vec t4;
#endif
#if SEISMIC_STATIC_C > 5
    recurrent_lane_vec t5;
#endif
#if SEISMIC_STATIC_C > 6
    recurrent_lane_vec t6;
#endif
#if SEISMIC_STATIC_C > 7
    recurrent_lane_vec t7;
#endif
};

recurrent_lane_vec wy_load_conv_tap(recurrent_inputs in_, uint ch0, uint tap) {
    recurrent_lane_vec v = recurrent_lane_zero();
    const uint64_t tap_off = uint64_t(tap) * SEISMIC_CONVOLUTION_STRIDE_1;
    v.a.x = element_f32_at(in_.convolution + (uint64_t(ch0 + 0u) * SEISMIC_CONVOLUTION_STRIDE_0 + tap_off) * 4ul);
#if WY_STATIC_CPL > 1
    v.a.y = element_f32_at(in_.convolution + (uint64_t(ch0 + 1u) * SEISMIC_CONVOLUTION_STRIDE_0 + tap_off) * 4ul);
#endif
#if WY_STATIC_CPL > 2
    v.a.z = element_f32_at(in_.convolution + (uint64_t(ch0 + 2u) * SEISMIC_CONVOLUTION_STRIDE_0 + tap_off) * 4ul);
#endif
#if WY_STATIC_CPL > 3
    v.a.w = element_f32_at(in_.convolution + (uint64_t(ch0 + 3u) * SEISMIC_CONVOLUTION_STRIDE_0 + tap_off) * 4ul);
#endif
#if WY_STATIC_CPL > 4
    v.b.x = element_f32_at(in_.convolution + (uint64_t(ch0 + 4u) * SEISMIC_CONVOLUTION_STRIDE_0 + tap_off) * 4ul);
#endif
#if WY_STATIC_CPL > 5
    v.b.y = element_f32_at(in_.convolution + (uint64_t(ch0 + 5u) * SEISMIC_CONVOLUTION_STRIDE_0 + tap_off) * 4ul);
#endif
#if WY_STATIC_CPL > 6
    v.b.z = element_f32_at(in_.convolution + (uint64_t(ch0 + 6u) * SEISMIC_CONVOLUTION_STRIDE_0 + tap_off) * 4ul);
#endif
#if WY_STATIC_CPL > 7
    v.b.w = element_f32_at(in_.convolution + (uint64_t(ch0 + 7u) * SEISMIC_CONVOLUTION_STRIDE_0 + tap_off) * 4ul);
#endif
    return v;
}

wy_conv_window wy_load_conv_window(recurrent_inputs in_, uint ch0) {
    wy_conv_window w;
    w.t0 = wy_load_conv_tap(in_, ch0, 0u);
#if SEISMIC_STATIC_C > 1
    w.t1 = wy_load_conv_tap(in_, ch0, 1u);
#endif
#if SEISMIC_STATIC_C > 2
    w.t2 = wy_load_conv_tap(in_, ch0, 2u);
#endif
#if SEISMIC_STATIC_C > 3
    w.t3 = wy_load_conv_tap(in_, ch0, 3u);
#endif
#if SEISMIC_STATIC_C > 4
    w.t4 = wy_load_conv_tap(in_, ch0, 4u);
#endif
#if SEISMIC_STATIC_C > 5
    w.t5 = wy_load_conv_tap(in_, ch0, 5u);
#endif
#if SEISMIC_STATIC_C > 6
    w.t6 = wy_load_conv_tap(in_, ch0, 6u);
#endif
#if SEISMIC_STATIC_C > 7
    w.t7 = wy_load_conv_tap(in_, ch0, 7u);
#endif
    return w;
}

recurrent_lane_vec wy_load_raw_lane(recurrent_inputs in_, recurrent_slot slot, int pos, uint ch0, bool fast_vec) {
    recurrent_lane_vec v = recurrent_lane_zero();
#if WY_STATIC_CPL == 4
    if (fast_vec && pos >= 0 && ELEMENT_BYTES(ACTIVATION_A) == 2u
        && (((in_.projection + (uint64_t(slot.lo + pos) * SEISMIC_PROJECTION_STRIDE_0 + uint64_t(ch0)) * 2ul) & 7ul) == 0ul)) {
        const uvec2 w = element_uvec2_at(in_.projection
            + (uint64_t(slot.lo + pos) * SEISMIC_PROJECTION_STRIDE_0 + uint64_t(ch0)) * 2ul);
        const vec2 p0 = ACTIVATION_A == ELEMENT_BF16 ? seismic_unpack_bf16x2(w.x) : seismic_unpack_f16x2(w.x);
        const vec2 p1 = ACTIVATION_A == ELEMENT_BF16 ? seismic_unpack_bf16x2(w.y) : seismic_unpack_f16x2(w.y);
        v.a = vec4(p0, p1);
        return v;
    }
#endif
    v.a.x = recurrent_raw_input(in_, slot, pos, ch0 + 0u);
#if WY_STATIC_CPL > 1
    v.a.y = recurrent_raw_input(in_, slot, pos, ch0 + 1u);
#endif
#if WY_STATIC_CPL > 2
    v.a.z = recurrent_raw_input(in_, slot, pos, ch0 + 2u);
#endif
#if WY_STATIC_CPL > 3
    v.a.w = recurrent_raw_input(in_, slot, pos, ch0 + 3u);
#endif
#if WY_STATIC_CPL > 4
    v.b.x = recurrent_raw_input(in_, slot, pos, ch0 + 4u);
#endif
#if WY_STATIC_CPL > 5
    v.b.y = recurrent_raw_input(in_, slot, pos, ch0 + 5u);
#endif
#if WY_STATIC_CPL > 6
    v.b.z = recurrent_raw_input(in_, slot, pos, ch0 + 6u);
#endif
#if WY_STATIC_CPL > 7
    v.b.w = recurrent_raw_input(in_, slot, pos, ch0 + 7u);
#endif
    return v;
}

wy_conv_window wy_init_input_window(recurrent_inputs in_, recurrent_slot slot, int local_pos, uint frow, int pcount, uint ch0) {
    wy_conv_window inp;
    const bool live = int(frow) < pcount;
    inp.t0 = (live && SEISMIC_STATIC_C > 1) ? wy_load_raw_lane(in_, slot, local_pos + 0 - (SEISMIC_STATIC_C - 1), ch0, false) : recurrent_lane_zero();
#if SEISMIC_STATIC_C > 1
    inp.t1 = (live && SEISMIC_STATIC_C > 2) ? wy_load_raw_lane(in_, slot, local_pos + 1 - (SEISMIC_STATIC_C - 1), ch0, false) : recurrent_lane_zero();
#endif
#if SEISMIC_STATIC_C > 2
    inp.t2 = (live && SEISMIC_STATIC_C > 3) ? wy_load_raw_lane(in_, slot, local_pos + 2 - (SEISMIC_STATIC_C - 1), ch0, false) : recurrent_lane_zero();
#endif
#if SEISMIC_STATIC_C > 3
    inp.t3 = (live && SEISMIC_STATIC_C > 4) ? wy_load_raw_lane(in_, slot, local_pos + 3 - (SEISMIC_STATIC_C - 1), ch0, false) : recurrent_lane_zero();
#endif
#if SEISMIC_STATIC_C > 4
    inp.t4 = (live && SEISMIC_STATIC_C > 5) ? wy_load_raw_lane(in_, slot, local_pos + 4 - (SEISMIC_STATIC_C - 1), ch0, false) : recurrent_lane_zero();
#endif
#if SEISMIC_STATIC_C > 5
    inp.t5 = (live && SEISMIC_STATIC_C > 6) ? wy_load_raw_lane(in_, slot, local_pos + 5 - (SEISMIC_STATIC_C - 1), ch0, false) : recurrent_lane_zero();
#endif
#if SEISMIC_STATIC_C > 6
    inp.t6 = (live && SEISMIC_STATIC_C > 7) ? wy_load_raw_lane(in_, slot, local_pos + 6 - (SEISMIC_STATIC_C - 1), ch0, false) : recurrent_lane_zero();
#endif
#if SEISMIC_STATIC_C > 7
    inp.t7 = recurrent_lane_zero();
#endif
    return inp;
}

void wy_window_set_last(inout wy_conv_window inp, recurrent_lane_vec v) {
#if SEISMIC_STATIC_C == 1
    inp.t0 = v;
#elif SEISMIC_STATIC_C == 2
    inp.t1 = v;
#elif SEISMIC_STATIC_C == 3
    inp.t2 = v;
#elif SEISMIC_STATIC_C == 4
    inp.t3 = v;
#elif SEISMIC_STATIC_C == 5
    inp.t4 = v;
#elif SEISMIC_STATIC_C == 6
    inp.t5 = v;
#elif SEISMIC_STATIC_C == 7
    inp.t6 = v;
#else
    inp.t7 = v;
#endif
}

recurrent_lane_vec wy_lane_mul(recurrent_lane_vec w, recurrent_lane_vec x) {
    recurrent_lane_vec o = recurrent_lane_zero();
    o.a = w.a * x.a;
#if WY_STATIC_CPL > 4
    o.b = w.b * x.b;
#endif
    return o;
}

recurrent_lane_vec wy_lane_fma(recurrent_lane_vec w, recurrent_lane_vec x, recurrent_lane_vec acc) {
    recurrent_lane_vec o = acc;
    o.a.x = seismic_fma_rn(w.a.x, x.a.x, acc.a.x);
#if WY_STATIC_CPL > 1
    o.a.y = seismic_fma_rn(w.a.y, x.a.y, acc.a.y);
#endif
#if WY_STATIC_CPL > 2
    o.a.z = seismic_fma_rn(w.a.z, x.a.z, acc.a.z);
#endif
#if WY_STATIC_CPL > 3
    o.a.w = seismic_fma_rn(w.a.w, x.a.w, acc.a.w);
#endif
#if WY_STATIC_CPL > 4
    o.b.x = seismic_fma_rn(w.b.x, x.b.x, acc.b.x);
#endif
#if WY_STATIC_CPL > 5
    o.b.y = seismic_fma_rn(w.b.y, x.b.y, acc.b.y);
#endif
#if WY_STATIC_CPL > 6
    o.b.z = seismic_fma_rn(w.b.z, x.b.z, acc.b.z);
#endif
#if WY_STATIC_CPL > 7
    o.b.w = seismic_fma_rn(w.b.w, x.b.w, acc.b.w);
#endif
    return o;
}

recurrent_lane_vec wy_window_convolve_silu(wy_conv_window w, wy_conv_window inp, bool live) {
    if (!live)
        return recurrent_lane_zero();
#if SEISMIC_STATIC_C == 1
    recurrent_lane_vec s = wy_lane_mul(w.t0, inp.t0);
#elif SEISMIC_STATIC_C == 2
    recurrent_lane_vec s = wy_lane_mul(w.t1, inp.t1);
    s = wy_lane_fma(w.t0, inp.t0, s);
#elif SEISMIC_STATIC_C == 3
    recurrent_lane_vec s = wy_lane_mul(w.t2, inp.t2);
    s = wy_lane_fma(w.t0, inp.t0, s);
    s = wy_lane_fma(w.t1, inp.t1, s);
#elif SEISMIC_STATIC_C == 4
    recurrent_lane_vec s = wy_lane_mul(w.t3, inp.t3);
    s = wy_lane_fma(w.t0, inp.t0, s);
    s = wy_lane_fma(w.t1, inp.t1, s);
    s = wy_lane_fma(w.t2, inp.t2, s);
#elif SEISMIC_STATIC_C == 5
    recurrent_lane_vec s = wy_lane_mul(w.t4, inp.t4);
    s = wy_lane_fma(w.t0, inp.t0, s);
    s = wy_lane_fma(w.t1, inp.t1, s);
    s = wy_lane_fma(w.t2, inp.t2, s);
    s = wy_lane_fma(w.t3, inp.t3, s);
#elif SEISMIC_STATIC_C == 6
    recurrent_lane_vec s = wy_lane_mul(w.t5, inp.t5);
    s = wy_lane_fma(w.t0, inp.t0, s);
    s = wy_lane_fma(w.t1, inp.t1, s);
    s = wy_lane_fma(w.t2, inp.t2, s);
    s = wy_lane_fma(w.t3, inp.t3, s);
    s = wy_lane_fma(w.t4, inp.t4, s);
#elif SEISMIC_STATIC_C == 7
    recurrent_lane_vec s = wy_lane_mul(w.t6, inp.t6);
    s = wy_lane_fma(w.t0, inp.t0, s);
    s = wy_lane_fma(w.t1, inp.t1, s);
    s = wy_lane_fma(w.t2, inp.t2, s);
    s = wy_lane_fma(w.t3, inp.t3, s);
    s = wy_lane_fma(w.t4, inp.t4, s);
    s = wy_lane_fma(w.t5, inp.t5, s);
#else
    recurrent_lane_vec s = wy_lane_mul(w.t7, inp.t7);
    s = wy_lane_fma(w.t0, inp.t0, s);
    s = wy_lane_fma(w.t1, inp.t1, s);
    s = wy_lane_fma(w.t2, inp.t2, s);
    s = wy_lane_fma(w.t3, inp.t3, s);
    s = wy_lane_fma(w.t4, inp.t4, s);
    s = wy_lane_fma(w.t5, inp.t5, s);
    s = wy_lane_fma(w.t6, inp.t6, s);
#endif
    recurrent_lane_vec o = recurrent_lane_zero();
    o.a.x = seismic_div_rn(s.a.x, 1.0 + exp(-s.a.x));
#if WY_STATIC_CPL > 1
    o.a.y = seismic_div_rn(s.a.y, 1.0 + exp(-s.a.y));
#endif
#if WY_STATIC_CPL > 2
    o.a.z = seismic_div_rn(s.a.z, 1.0 + exp(-s.a.z));
#endif
#if WY_STATIC_CPL > 3
    o.a.w = seismic_div_rn(s.a.w, 1.0 + exp(-s.a.w));
#endif
#if WY_STATIC_CPL > 4
    o.b.x = seismic_div_rn(s.b.x, 1.0 + exp(-s.b.x));
#endif
#if WY_STATIC_CPL > 5
    o.b.y = seismic_div_rn(s.b.y, 1.0 + exp(-s.b.y));
#endif
#if WY_STATIC_CPL > 6
    o.b.z = seismic_div_rn(s.b.z, 1.0 + exp(-s.b.z));
#endif
#if WY_STATIC_CPL > 7
    o.b.w = seismic_div_rn(s.b.w, 1.0 + exp(-s.b.w));
#endif
    return o;
}

void wy_window_shift(inout wy_conv_window inp) {
#if SEISMIC_STATIC_C > 1
    inp.t0 = inp.t1;
#endif
#if SEISMIC_STATIC_C > 2
    inp.t1 = inp.t2;
#endif
#if SEISMIC_STATIC_C > 3
    inp.t2 = inp.t3;
#endif
#if SEISMIC_STATIC_C > 4
    inp.t3 = inp.t4;
#endif
#if SEISMIC_STATIC_C > 5
    inp.t4 = inp.t5;
#endif
#if SEISMIC_STATIC_C > 6
    inp.t5 = inp.t6;
#endif
#if SEISMIC_STATIC_C > 7
    inp.t6 = inp.t7;
#endif
}

void wy_prepare_store_sh_qk(uint sh_base, inout recurrent_lane_vec vals, float inv) {
    vals.a *= inv;
#if WY_STATIC_CPL > 4
    vals.b *= inv;
#endif
#if WY_STATIC_CPL == 4
    seismic_shared_uvec4[sh_base / 4u] = floatBitsToUint(vals.a);
#else
    seismic_shared_f32[sh_base + 0u] = vals.a.x;
#if WY_STATIC_CPL > 1
    seismic_shared_f32[sh_base + 1u] = vals.a.y;
#endif
#if WY_STATIC_CPL > 2
    seismic_shared_f32[sh_base + 2u] = vals.a.z;
#endif
#if WY_STATIC_CPL > 3
    seismic_shared_f32[sh_base + 3u] = vals.a.w;
#endif
#if WY_STATIC_CPL > 4
    seismic_shared_f32[sh_base + 4u] = vals.b.x;
#endif
#if WY_STATIC_CPL > 5
    seismic_shared_f32[sh_base + 5u] = vals.b.y;
#endif
#if WY_STATIC_CPL > 6
    seismic_shared_f32[sh_base + 6u] = vals.b.z;
#endif
#if WY_STATIC_CPL > 7
    seismic_shared_f32[sh_base + 7u] = vals.b.w;
#endif
#endif
}

// Forward-substitute one column `l16` of `(I + A)^-1 diag(beta)` in pure
// scalar registers (zero `Function`-class arrays for LLPC #716).
void wy_invert_tri16(uint sys_base, float b, uint l16) {
#define WY_TRI_A(R, K, XK) _v = seismic_fma_rn(-seismic_shared_f32[sys_base + (R) * 17u + (K)], (XK), _v)
    float x0 = (0u == l16) ? 1.0 : 0.0;
    float _v;
    _v = (1u == l16) ? 1.0 : 0.0; WY_TRI_A(1u, 0u, x0); float x1 = _v;
    _v = (2u == l16) ? 1.0 : 0.0; WY_TRI_A(2u, 0u, x0); WY_TRI_A(2u, 1u, x1); float x2 = _v;
    _v = (3u == l16) ? 1.0 : 0.0; WY_TRI_A(3u, 0u, x0); WY_TRI_A(3u, 1u, x1); WY_TRI_A(3u, 2u, x2); float x3 = _v;
    _v = (4u == l16) ? 1.0 : 0.0; WY_TRI_A(4u, 0u, x0); WY_TRI_A(4u, 1u, x1); WY_TRI_A(4u, 2u, x2); WY_TRI_A(4u, 3u, x3); float x4 = _v;
    _v = (5u == l16) ? 1.0 : 0.0; WY_TRI_A(5u, 0u, x0); WY_TRI_A(5u, 1u, x1); WY_TRI_A(5u, 2u, x2); WY_TRI_A(5u, 3u, x3); WY_TRI_A(5u, 4u, x4); float x5 = _v;
    _v = (6u == l16) ? 1.0 : 0.0; WY_TRI_A(6u, 0u, x0); WY_TRI_A(6u, 1u, x1); WY_TRI_A(6u, 2u, x2); WY_TRI_A(6u, 3u, x3); WY_TRI_A(6u, 4u, x4); WY_TRI_A(6u, 5u, x5); float x6 = _v;
    _v = (7u == l16) ? 1.0 : 0.0; WY_TRI_A(7u, 0u, x0); WY_TRI_A(7u, 1u, x1); WY_TRI_A(7u, 2u, x2); WY_TRI_A(7u, 3u, x3); WY_TRI_A(7u, 4u, x4); WY_TRI_A(7u, 5u, x5); WY_TRI_A(7u, 6u, x6); float x7 = _v;
    _v = (8u == l16) ? 1.0 : 0.0; WY_TRI_A(8u, 0u, x0); WY_TRI_A(8u, 1u, x1); WY_TRI_A(8u, 2u, x2); WY_TRI_A(8u, 3u, x3); WY_TRI_A(8u, 4u, x4); WY_TRI_A(8u, 5u, x5); WY_TRI_A(8u, 6u, x6); WY_TRI_A(8u, 7u, x7); float x8 = _v;
    _v = (9u == l16) ? 1.0 : 0.0; WY_TRI_A(9u, 0u, x0); WY_TRI_A(9u, 1u, x1); WY_TRI_A(9u, 2u, x2); WY_TRI_A(9u, 3u, x3); WY_TRI_A(9u, 4u, x4); WY_TRI_A(9u, 5u, x5); WY_TRI_A(9u, 6u, x6); WY_TRI_A(9u, 7u, x7); WY_TRI_A(9u, 8u, x8); float x9 = _v;
    _v = (10u == l16) ? 1.0 : 0.0; WY_TRI_A(10u, 0u, x0); WY_TRI_A(10u, 1u, x1); WY_TRI_A(10u, 2u, x2); WY_TRI_A(10u, 3u, x3); WY_TRI_A(10u, 4u, x4); WY_TRI_A(10u, 5u, x5); WY_TRI_A(10u, 6u, x6); WY_TRI_A(10u, 7u, x7); WY_TRI_A(10u, 8u, x8); WY_TRI_A(10u, 9u, x9); float x10 = _v;
    _v = (11u == l16) ? 1.0 : 0.0; WY_TRI_A(11u, 0u, x0); WY_TRI_A(11u, 1u, x1); WY_TRI_A(11u, 2u, x2); WY_TRI_A(11u, 3u, x3); WY_TRI_A(11u, 4u, x4); WY_TRI_A(11u, 5u, x5); WY_TRI_A(11u, 6u, x6); WY_TRI_A(11u, 7u, x7); WY_TRI_A(11u, 8u, x8); WY_TRI_A(11u, 9u, x9); WY_TRI_A(11u, 10u, x10); float x11 = _v;
    _v = (12u == l16) ? 1.0 : 0.0; WY_TRI_A(12u, 0u, x0); WY_TRI_A(12u, 1u, x1); WY_TRI_A(12u, 2u, x2); WY_TRI_A(12u, 3u, x3); WY_TRI_A(12u, 4u, x4); WY_TRI_A(12u, 5u, x5); WY_TRI_A(12u, 6u, x6); WY_TRI_A(12u, 7u, x7); WY_TRI_A(12u, 8u, x8); WY_TRI_A(12u, 9u, x9); WY_TRI_A(12u, 10u, x10); WY_TRI_A(12u, 11u, x11); float x12 = _v;
    _v = (13u == l16) ? 1.0 : 0.0; WY_TRI_A(13u, 0u, x0); WY_TRI_A(13u, 1u, x1); WY_TRI_A(13u, 2u, x2); WY_TRI_A(13u, 3u, x3); WY_TRI_A(13u, 4u, x4); WY_TRI_A(13u, 5u, x5); WY_TRI_A(13u, 6u, x6); WY_TRI_A(13u, 7u, x7); WY_TRI_A(13u, 8u, x8); WY_TRI_A(13u, 9u, x9); WY_TRI_A(13u, 10u, x10); WY_TRI_A(13u, 11u, x11); WY_TRI_A(13u, 12u, x12); float x13 = _v;
    _v = (14u == l16) ? 1.0 : 0.0; WY_TRI_A(14u, 0u, x0); WY_TRI_A(14u, 1u, x1); WY_TRI_A(14u, 2u, x2); WY_TRI_A(14u, 3u, x3); WY_TRI_A(14u, 4u, x4); WY_TRI_A(14u, 5u, x5); WY_TRI_A(14u, 6u, x6); WY_TRI_A(14u, 7u, x7); WY_TRI_A(14u, 8u, x8); WY_TRI_A(14u, 9u, x9); WY_TRI_A(14u, 10u, x10); WY_TRI_A(14u, 11u, x11); WY_TRI_A(14u, 12u, x12); WY_TRI_A(14u, 13u, x13); float x14 = _v;
    _v = (15u == l16) ? 1.0 : 0.0; WY_TRI_A(15u, 0u, x0); WY_TRI_A(15u, 1u, x1); WY_TRI_A(15u, 2u, x2); WY_TRI_A(15u, 3u, x3); WY_TRI_A(15u, 4u, x4); WY_TRI_A(15u, 5u, x5); WY_TRI_A(15u, 6u, x6); WY_TRI_A(15u, 7u, x7); WY_TRI_A(15u, 8u, x8); WY_TRI_A(15u, 9u, x9); WY_TRI_A(15u, 10u, x10); WY_TRI_A(15u, 11u, x11); WY_TRI_A(15u, 12u, x12); WY_TRI_A(15u, 13u, x13); WY_TRI_A(15u, 14u, x14); float x15 = _v;
#undef WY_TRI_A
    seismic_shared_f32[sys_base + 0u * 17u + l16] = x0 * b;
    seismic_shared_f32[sys_base + 1u * 17u + l16] = x1 * b;
    seismic_shared_f32[sys_base + 2u * 17u + l16] = x2 * b;
    seismic_shared_f32[sys_base + 3u * 17u + l16] = x3 * b;
    seismic_shared_f32[sys_base + 4u * 17u + l16] = x4 * b;
    seismic_shared_f32[sys_base + 5u * 17u + l16] = x5 * b;
    seismic_shared_f32[sys_base + 6u * 17u + l16] = x6 * b;
    seismic_shared_f32[sys_base + 7u * 17u + l16] = x7 * b;
    seismic_shared_f32[sys_base + 8u * 17u + l16] = x8 * b;
    seismic_shared_f32[sys_base + 9u * 17u + l16] = x9 * b;
    seismic_shared_f32[sys_base + 10u * 17u + l16] = x10 * b;
    seismic_shared_f32[sys_base + 11u * 17u + l16] = x11 * b;
    seismic_shared_f32[sys_base + 12u * 17u + l16] = x12 * b;
    seismic_shared_f32[sys_base + 13u * 17u + l16] = x13 * b;
    seismic_shared_f32[sys_base + 14u * 17u + l16] = x14 * b;
    seismic_shared_f32[sys_base + 15u * 17u + l16] = x15 * b;
}

// Macro-inlined WY prepare body so all `barrier()`, `subgroupBarrier()`,
// `REDUCE_SUBGROUP_SUM_F32_INLINE`, and shuffles stay in the entry function
// under `inline_calls = false` (Windows `AMD_PROPRIETARY` LLPC, Issue #716).
#define CHUNK_WY_PREPARE(PIECES_ARG) \
    do { \
        const uint64_t _cwp_pieces = (PIECES_ARG); \
        const recurrent_inputs _cwp_in = recurrent_inputs_of(); \
        const uint _cwp_pid = gl_WorkGroupID.x; \
        const uint _cwp_kh = gl_WorkGroupID.y; \
        uint _cwp_rem = _cwp_pid; \
        recurrent_slot _cwp_slot; \
        int _cwp_pfirst = 0; \
        int _cwp_pcount = 0; \
        bool _cwp_owned = false; \
        for (uint64_t _cwp_s = 0ul; _cwp_s < SEISMIC_DIM_B && !_cwp_owned; ++_cwp_s) { \
            const recurrent_slot _cwp_cand = recurrent_slot_of(_cwp_s); \
            const uint _cwp_cnt = wy_scratch_pieces(_cwp_cand); \
            if (_cwp_rem < _cwp_cnt) { \
                _cwp_slot = _cwp_cand; \
                _cwp_pfirst = _cwp_cand.lo + int(_cwp_rem * WY_PIECE); \
                _cwp_pcount = min(int(WY_PIECE), _cwp_cand.lo + _cwp_cand.stop - _cwp_pfirst); \
                _cwp_owned = true; \
            } else { \
                _cwp_rem -= _cwp_cnt; \
            } \
        } \
        if (!_cwp_owned) \
            break; \
        const uint _cwp_W = RECURRENT_W; \
        const uint _cwp_parts = 2u + WY_GROUP; \
        const uint _cwp_rrun = _cwp_parts <= 4u ? 8u : 16u; \
        const uint _cwp_runs = WY_PIECE / _cwp_rrun; \
        const uint _cwp_sg = SEISMIC_SUBGROUP; \
        const uint _cwp_lane = SEISMIC_LANE; \
        const uint _cwp_thread = SEISMIC_THREAD; \
        const uint _cwp_col = _cwp_lane * uint(WY_STATIC_CPL); \
        const uint64_t _cwp_ops = wy_operands_at(_cwp_pieces, _cwp_pid, _cwp_kh); \
        for (uint _cwp_item = _cwp_sg; _cwp_item < _cwp_parts * _cwp_runs; _cwp_item += 8u) { \
            const uint _cwp_part = _cwp_item % _cwp_parts; \
            const uint _cwp_frow = _cwp_rrun * (_cwp_item / _cwp_parts); \
            const uint _cwp_ch0 = (_cwp_part == 0u ? _cwp_kh * _cwp_W \
                : _cwp_part == 1u                  ? (RECURRENT_NK + _cwp_kh) * _cwp_W \
                                                   : (2u * RECURRENT_NK + wy_member_head(_cwp_in, _cwp_kh, _cwp_part - 2u)) * _cwp_W) \
                + _cwp_col; \
            const wy_conv_window _cwp_w = wy_load_conv_window(_cwp_in, _cwp_ch0); \
            const int _cwp_local = _cwp_pfirst - _cwp_slot.lo + int(_cwp_frow); \
            wy_conv_window _cwp_inp = wy_init_input_window(_cwp_in, _cwp_slot, _cwp_local, _cwp_frow, _cwp_pcount, _cwp_ch0); \
            const uint64_t _cwp_vdst = _cwp_part < 2u \
                ? 0ul \
                : wy_record_at(_cwp_pieces, _cwp_pid, wy_member_head(_cwp_in, _cwp_kh, _cwp_part - 2u)) + WY_RECORD_V; \
            const float _cwp_scale = _cwp_part == 0u ? inversesqrt(float(_cwp_W)) : 1.0; \
            for (uint _cwp_i = 0u; _cwp_i < _cwp_rrun; ++_cwp_i) { \
                const uint _cwp_t = _cwp_frow + _cwp_i; \
                const bool _cwp_live = int(_cwp_t) < _cwp_pcount; \
                wy_window_set_last(_cwp_inp, _cwp_live \
                    ? wy_load_raw_lane(_cwp_in, _cwp_slot, _cwp_local + int(_cwp_i), _cwp_ch0, true) \
                    : recurrent_lane_zero()); \
                recurrent_lane_vec _cwp_vals = wy_window_convolve_silu(_cwp_w, _cwp_inp, _cwp_live); \
                const float _cwp_sq = recurrent_lane_dot(_cwp_vals, _cwp_vals); \
                wy_window_shift(_cwp_inp); \
                if (_cwp_part < 2u) { \
                    float _cwp_tot; \
                    REDUCE_SUBGROUP_SUM_F32_INLINE(_cwp_sq, _cwp_tot); \
                    const float _cwp_inv = _cwp_live ? inversesqrt(_cwp_tot + _cwp_in.epsilon) * _cwp_scale : 0.0; \
                    const uint _cwp_sh = (_cwp_part == 0u ? WY_SH_Q : WY_SH_K) + _cwp_t * WY_SH_Q_STRIDE + _cwp_col; \
                    wy_prepare_store_sh_qk(_cwp_sh, _cwp_vals, _cwp_inv); \
                    const uint64_t _cwp_oprow = _cwp_ops + uint64_t(_cwp_t * WY_OPERAND_WIDTH + _cwp_col) * 2ul; \
                    if (_cwp_part == 0u) { \
                        wy_store_f16_span(_cwp_oprow, _cwp_vals); \
                    } else { \
                        wy_store_f16_split_span(_cwp_oprow + uint64_t(_cwp_W) * 2ul, _cwp_oprow + uint64_t(2u * _cwp_W) * 2ul, _cwp_vals); \
                    } \
                } else { \
                    wy_store_f16_span(_cwp_vdst + uint64_t(_cwp_t * _cwp_W + _cwp_col) * 2ul, _cwp_vals); \
                } \
            } \
        } \
        if (_cwp_sg < (WY_GROUP + 1u) / 2u) { \
            const uint _cwp_mem = _cwp_thread / WY_PIECE; \
            const uint _cwp_t = _cwp_thread % WY_PIECE; \
            float _cwp_ld = 0.0, _cwp_b = 0.0; \
            if (_cwp_mem < WY_GROUP && int(_cwp_t) < _cwp_pcount) { \
                float _cwp_dummy; \
                recurrent_gates(_cwp_in, uint64_t(_cwp_pfirst + int(_cwp_t)), wy_member_head(_cwp_in, _cwp_kh, _cwp_mem), _cwp_b, _cwp_ld, _cwp_dummy); \
            } \
            const uint _cwp_hbase = _cwp_lane & 16u; \
            [[unroll]] for (uint _cwp_off = 1u; _cwp_off < WY_PIECE; _cwp_off <<= 1u) { \
                const float _cwp_up = seismic_shuffle(_cwp_ld, _cwp_hbase | ((_cwp_t >= _cwp_off) ? (_cwp_t - _cwp_off) : 0u)); \
                if (_cwp_t >= _cwp_off) \
                    _cwp_ld += _cwp_up; \
            } \
            if (_cwp_mem < WY_GROUP) { \
                seismic_shared_f32[WY_SH_CUM + _cwp_mem * WY_PIECE + _cwp_t] = _cwp_ld; \
                seismic_shared_f32[WY_SH_BETA + _cwp_mem * WY_PIECE + _cwp_t] = _cwp_b; \
            } \
        } \
        barrier(); \
        { \
            const uint _cwp_t = _cwp_thread / WY_PIECE; \
            const uint _cwp_s = _cwp_thread % WY_PIECE; \
            vec4 _cwp_kk = vec4(0.0), _cwp_qk = vec4(0.0); \
            if (_cwp_s <= _cwp_t && int(_cwp_t) < _cwp_pcount) { \
                const uint _cwp_kt4 = (WY_SH_K + _cwp_t * WY_SH_Q_STRIDE) / 4u; \
                const uint _cwp_ks4 = (WY_SH_K + _cwp_s * WY_SH_Q_STRIDE) / 4u; \
                const uint _cwp_qt4 = (WY_SH_Q + _cwp_t * WY_SH_Q_STRIDE) / 4u; \
                for (uint _cwp_c4 = 0u; _cwp_c4 < _cwp_W / 4u; ++_cwp_c4) { \
                    const vec4 _cwp_ksv = uintBitsToFloat(seismic_shared_uvec4[_cwp_ks4 + _cwp_c4]); \
                    const vec4 _cwp_ktv = uintBitsToFloat(seismic_shared_uvec4[_cwp_kt4 + _cwp_c4]); \
                    const vec4 _cwp_qtv = uintBitsToFloat(seismic_shared_uvec4[_cwp_qt4 + _cwp_c4]); \
                    _cwp_kk = fma(_cwp_ktv, _cwp_ksv, _cwp_kk); \
                    _cwp_qk = fma(_cwp_qtv, _cwp_ksv, _cwp_qk); \
                } \
            } \
            const float _cwp_kdot = (_cwp_kk.x + _cwp_kk.y) + (_cwp_kk.z + _cwp_kk.w); \
            const float _cwp_qdot = (_cwp_qk.x + _cwp_qk.y) + (_cwp_qk.z + _cwp_qk.w); \
            [[unroll]] for (uint _cwp_mem = 0u; _cwp_mem < WY_GROUP; ++_cwp_mem) { \
                const uint _cwp_cbase = WY_SH_CUM + _cwp_mem * WY_PIECE; \
                const float _cwp_gt = seismic_shared_f32[_cwp_cbase + _cwp_t]; \
                const float _cwp_gs = seismic_shared_f32[_cwp_cbase + _cwp_s]; \
                const float _cwp_dec = (_cwp_s <= _cwp_t && int(_cwp_t) < _cwp_pcount) ? (_cwp_s < _cwp_t ? exp(_cwp_gt - _cwp_gs) : 1.0) : 0.0; \
                const float _cwp_b = seismic_shared_f32[WY_SH_BETA + _cwp_mem * WY_PIECE + _cwp_t]; \
                seismic_shared_f32[WY_SH_SYS + (_cwp_mem * WY_PIECE + _cwp_t) * 17u + _cwp_s] = _cwp_s < _cwp_t ? _cwp_b * _cwp_dec * _cwp_kdot : 0.0; \
                const uint64_t _cwp_rec = wy_record_at(_cwp_pieces, _cwp_pid, wy_member_head(_cwp_in, _cwp_kh, _cwp_mem)); \
                const float _cwp_dval = (_cwp_s <= _cwp_t && int(_cwp_t) < _cwp_pcount) ? _cwp_dec * _cwp_qdot : 0.0; \
                const float _cwp_dpeer = subgroupShuffleXor(_cwp_dval, 1u); \
                if ((_cwp_s & 1u) == 0u) \
                    element_u32_put(_cwp_rec + WY_RECORD_D + uint64_t(_cwp_t * WY_PIECE + _cwp_s) * 2ul, packHalf2x16(vec2(_cwp_dval, _cwp_dpeer))); \
                if (_cwp_thread < WY_PIECE) { \
                    const float _cwp_last = seismic_shared_f32[_cwp_cbase + WY_PIECE - 1u]; \
                    const uint64_t _cwp_gdst = _cwp_rec + WY_RECORD_GATES; \
                    element_f32_put(_cwp_gdst + uint64_t(_cwp_s) * 4ul, exp(_cwp_gs)); \
                    element_f32_put(_cwp_gdst + uint64_t(WY_PIECE + _cwp_s) * 4ul, exp(_cwp_last - _cwp_gs)); \
                    if (_cwp_s == 0u) \
                        element_f32_put(_cwp_gdst + uint64_t(2u * WY_PIECE) * 4ul, exp(_cwp_last)); \
                } \
            } \
        } \
        barrier(); \
        const uint _cwp_mem = _cwp_thread / WY_PIECE; \
        const uint _cwp_l16 = _cwp_thread % WY_PIECE; \
        if (_cwp_mem < WY_GROUP) { \
            const float _cwp_b = seismic_shared_f32[WY_SH_BETA + _cwp_mem * WY_PIECE + _cwp_l16]; \
            wy_invert_tri16(WY_SH_SYS + _cwp_mem * WY_PIECE * 17u, _cwp_b, _cwp_l16); \
        } \
        subgroupMemoryBarrierShared(); \
        subgroupBarrier(); \
        if (_cwp_mem < WY_GROUP) { \
            const uint64_t _cwp_tbdst = wy_record_at(_cwp_pieces, _cwp_pid, wy_member_head(_cwp_in, _cwp_kh, _cwp_mem)) + WY_RECORD_TB; \
            const uint _cwp_rbase = WY_SH_SYS + (_cwp_mem * WY_PIECE + _cwp_l16) * 17u; \
            element_uvec4_put(_cwp_tbdst + uint64_t(_cwp_l16 * 16u) * 2ul, uvec4( \
                packHalf2x16(vec2(seismic_shared_f32[_cwp_rbase + 0u], seismic_shared_f32[_cwp_rbase + 1u])), \
                packHalf2x16(vec2(seismic_shared_f32[_cwp_rbase + 2u], seismic_shared_f32[_cwp_rbase + 3u])), \
                packHalf2x16(vec2(seismic_shared_f32[_cwp_rbase + 4u], seismic_shared_f32[_cwp_rbase + 5u])), \
                packHalf2x16(vec2(seismic_shared_f32[_cwp_rbase + 6u], seismic_shared_f32[_cwp_rbase + 7u])))); \
            element_uvec4_put(_cwp_tbdst + uint64_t(_cwp_l16 * 16u + 8u) * 2ul, uvec4( \
                packHalf2x16(vec2(seismic_shared_f32[_cwp_rbase + 8u], seismic_shared_f32[_cwp_rbase + 9u])), \
                packHalf2x16(vec2(seismic_shared_f32[_cwp_rbase + 10u], seismic_shared_f32[_cwp_rbase + 11u])), \
                packHalf2x16(vec2(seismic_shared_f32[_cwp_rbase + 12u], seismic_shared_f32[_cwp_rbase + 13u])), \
                packHalf2x16(vec2(seismic_shared_f32[_cwp_rbase + 14u], seismic_shared_f32[_cwp_rbase + 15u])))); \
        } \
    } while (false)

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
#define WY_STAGE_STATIC_PER_THREAD (((16 * (3 * SEISMIC_STATIC_W / 8) + 16 * (SEISMIC_TUNE_ROWS / 8) + 64 + 9) + (2 * SEISMIC_TUNE_ROWS) - 1) / (2 * SEISMIC_TUNE_ROWS))
#define WY_PREFETCH_ENABLE (WY_STAGE_STATIC_PER_THREAD <= 8)

#if WY_PREFETCH_ENABLE
// `#if`-gated register staging buffer (zero `Function`-class arrays for LLPC #716).
struct wy_stage_buf {
    uvec4 v0;
#if WY_STAGE_STATIC_PER_THREAD > 1
    uvec4 v1;
#endif
#if WY_STAGE_STATIC_PER_THREAD > 2
    uvec4 v2;
#endif
#if WY_STAGE_STATIC_PER_THREAD > 3
    uvec4 v3;
#endif
#if WY_STAGE_STATIC_PER_THREAD > 4
    uvec4 v4;
#endif
#if WY_STAGE_STATIC_PER_THREAD > 5
    uvec4 v5;
#endif
#if WY_STAGE_STATIC_PER_THREAD > 6
    uvec4 v6;
#endif
#if WY_STAGE_STATIC_PER_THREAD > 7
    uvec4 v7;
#endif
};

uvec4 wy_load_chunk(uint64_t qk_src, uint64_t rec, uint block_row0, uint idx) {
    if (idx < WY_STAGE_QK_CHUNKS) {
        const uint t = idx / (WY_OPERAND_WIDTH / 8u);
        const uint c = 8u * (idx % (WY_OPERAND_WIDTH / 8u));
        return element_uvec4_at(qk_src + uint64_t(t * WY_OPERAND_WIDTH + c) * 2ul);
    }
    if (idx < WY_STAGE_QK_CHUNKS + WY_STAGE_V_CHUNKS) {
        const uint local = idx - WY_STAGE_QK_CHUNKS;
        const uint t = local / (WY_ROWS / 8u);
        const uint c = 8u * (local % (WY_ROWS / 8u));
        return element_uvec4_at(rec + WY_RECORD_V + uint64_t(t * RECURRENT_W + block_row0 + c) * 2ul);
    }
    if (idx < WY_STAGE_QK_CHUNKS + WY_STAGE_V_CHUNKS + WY_STAGE_TD_CHUNKS) {
        const uint local = idx - WY_STAGE_QK_CHUNKS - WY_STAGE_V_CHUNKS;
        return element_uvec4_at(rec + WY_RECORD_TB + uint64_t(local) * 16ul);
    }
    if (idx < WY_STAGE_TOTAL) {
        const uint local = idx - WY_STAGE_QK_CHUNKS - WY_STAGE_V_CHUNKS - WY_STAGE_TD_CHUNKS;
        return element_uvec4_at(rec + WY_RECORD_GATES + uint64_t(local) * 16ul);
    }
    return uvec4(0u);
}

void wy_store_chunk(uint idx, uvec4 val) {
    if (idx < WY_STAGE_QK_CHUNKS) {
        const uint t = idx / (WY_OPERAND_WIDTH / 8u);
        const uint c = 8u * (idx % (WY_OPERAND_WIDTH / 8u));
        seismic_shared_uvec4[(WY_SCAN_QK + t * WY_QK_PITCH + c) / 8u] = val;
    } else if (idx < WY_STAGE_QK_CHUNKS + WY_STAGE_V_CHUNKS) {
        const uint local = idx - WY_STAGE_QK_CHUNKS;
        const uint t = local / (WY_ROWS / 8u);
        const uint c = 8u * (local % (WY_ROWS / 8u));
        seismic_shared_uvec4[(WY_SCAN_V + t * WY_V_PITCH + c) / 8u] = val;
    } else if (idx < WY_STAGE_QK_CHUNKS + WY_STAGE_V_CHUNKS + WY_STAGE_TD_CHUNKS) {
        const uint local = idx - WY_STAGE_QK_CHUNKS - WY_STAGE_V_CHUNKS;
        seismic_shared_uvec4[WY_SCAN_TB / 8u + local] = val;
    } else if (idx < WY_STAGE_TOTAL) {
        const uint local = idx - WY_STAGE_QK_CHUNKS - WY_STAGE_V_CHUNKS - WY_STAGE_TD_CHUNKS;
        seismic_shared_uvec4[WY_SCAN_GATES / 4u + local] = val;
    }
}

wy_stage_buf wy_load_piece(uint64_t pieces, uint piece, uint key_head, uint head, uint block_row0) {
    wy_stage_buf buf;
    const uint64_t qk_src = wy_operands_at(pieces, piece, key_head);
    const uint64_t rec = wy_record_at(pieces, piece, head);
    buf.v0 = wy_load_chunk(qk_src, rec, block_row0, SEISMIC_THREAD + 0u * WY_STAGE_THREADS);
#if WY_STAGE_STATIC_PER_THREAD > 1
    buf.v1 = wy_load_chunk(qk_src, rec, block_row0, SEISMIC_THREAD + 1u * WY_STAGE_THREADS);
#endif
#if WY_STAGE_STATIC_PER_THREAD > 2
    buf.v2 = wy_load_chunk(qk_src, rec, block_row0, SEISMIC_THREAD + 2u * WY_STAGE_THREADS);
#endif
#if WY_STAGE_STATIC_PER_THREAD > 3
    buf.v3 = wy_load_chunk(qk_src, rec, block_row0, SEISMIC_THREAD + 3u * WY_STAGE_THREADS);
#endif
#if WY_STAGE_STATIC_PER_THREAD > 4
    buf.v4 = wy_load_chunk(qk_src, rec, block_row0, SEISMIC_THREAD + 4u * WY_STAGE_THREADS);
#endif
#if WY_STAGE_STATIC_PER_THREAD > 5
    buf.v5 = wy_load_chunk(qk_src, rec, block_row0, SEISMIC_THREAD + 5u * WY_STAGE_THREADS);
#endif
#if WY_STAGE_STATIC_PER_THREAD > 6
    buf.v6 = wy_load_chunk(qk_src, rec, block_row0, SEISMIC_THREAD + 6u * WY_STAGE_THREADS);
#endif
#if WY_STAGE_STATIC_PER_THREAD > 7
    buf.v7 = wy_load_chunk(qk_src, rec, block_row0, SEISMIC_THREAD + 7u * WY_STAGE_THREADS);
#endif
    return buf;
}

void wy_store_piece(wy_stage_buf buf) {
    wy_store_chunk(SEISMIC_THREAD + 0u * WY_STAGE_THREADS, buf.v0);
#if WY_STAGE_STATIC_PER_THREAD > 1
    wy_store_chunk(SEISMIC_THREAD + 1u * WY_STAGE_THREADS, buf.v1);
#endif
#if WY_STAGE_STATIC_PER_THREAD > 2
    wy_store_chunk(SEISMIC_THREAD + 2u * WY_STAGE_THREADS, buf.v2);
#endif
#if WY_STAGE_STATIC_PER_THREAD > 3
    wy_store_chunk(SEISMIC_THREAD + 3u * WY_STAGE_THREADS, buf.v3);
#endif
#if WY_STAGE_STATIC_PER_THREAD > 4
    wy_store_chunk(SEISMIC_THREAD + 4u * WY_STAGE_THREADS, buf.v4);
#endif
#if WY_STAGE_STATIC_PER_THREAD > 5
    wy_store_chunk(SEISMIC_THREAD + 5u * WY_STAGE_THREADS, buf.v5);
#endif
#if WY_STAGE_STATIC_PER_THREAD > 6
    wy_store_chunk(SEISMIC_THREAD + 6u * WY_STAGE_THREADS, buf.v6);
#endif
#if WY_STAGE_STATIC_PER_THREAD > 7
    wy_store_chunk(SEISMIC_THREAD + 7u * WY_STAGE_THREADS, buf.v7);
#endif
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

vec4 wy_fma4(float u, vec4 k, vec4 v, float fac) {
    return vec4(
        seismic_fma_rn(u, k.x, v.x * fac),
        seismic_fma_rn(u, k.y, v.y * fac),
        seismic_fma_rn(u, k.z, v.z * fac),
        seismic_fma_rn(u, k.w, v.w * fac));
}

#if WY_PREFETCH_ENABLE
#define WY_SCAN_PREFETCH_DECL(STAGED_VAR, COUNT_V, PIECES_V, FIRST_G, KH_V, HEAD_V, BROW0_V) \
    wy_stage_buf STAGED_VAR; \
    if ((COUNT_V) > 0u) \
        STAGED_VAR = wy_load_piece((PIECES_V), (FIRST_G), (KH_V), (HEAD_V), (BROW0_V));
#define WY_SCAN_STAGE_CURRENT(STAGED_VAR, PIECES_V, PIECE_IDX, KH_V, HEAD_V, BROW0_V) \
    wy_store_piece((STAGED_VAR));
#define WY_SCAN_PREFETCH_NEXT(STAGED_VAR, LOCAL_V, COUNT_V, PIECES_V, FIRST_G, KH_V, HEAD_V, BROW0_V) \
    if ((LOCAL_V) + 1u < (COUNT_V)) \
        (STAGED_VAR) = wy_load_piece((PIECES_V), (FIRST_G) + (LOCAL_V) + 1u, (KH_V), (HEAD_V), (BROW0_V));
#else
#define WY_SCAN_PREFETCH_DECL(STAGED_VAR, COUNT_V, PIECES_V, FIRST_G, KH_V, HEAD_V, BROW0_V)
#define WY_SCAN_STAGE_CURRENT(STAGED_VAR, PIECES_V, PIECE_IDX, KH_V, HEAD_V, BROW0_V) \
    wy_stage_piece((PIECES_V), (PIECE_IDX), (KH_V), (HEAD_V), (BROW0_V));
#define WY_SCAN_PREFETCH_NEXT(STAGED_VAR, LOCAL_V, COUNT_V, PIECES_V, FIRST_G, KH_V, HEAD_V, BROW0_V)
#endif

void wy_extract_tile_band(inout recurrent_state seq, uint sg_f32, uint band, uint tile_c, uint col0) {
#define WY_ETB_COL(K_LIT) \
    { \
        const uint _col = col0 + (K_LIT); \
        if (_col >= 16u * tile_c && _col < 16u * (tile_c + 1u)) { \
            const uint _lc = _col - 16u * tile_c; \
            recurrent_lane_set(seq.r0, (K_LIT), seismic_shared_f32[sg_f32 + (band + 0u) * 16u + _lc]); \
            recurrent_lane_set(seq.r1, (K_LIT), seismic_shared_f32[sg_f32 + (band + 1u) * 16u + _lc]); \
            recurrent_lane_set(seq.r2, (K_LIT), seismic_shared_f32[sg_f32 + (band + 2u) * 16u + _lc]); \
            recurrent_lane_set(seq.r3, (K_LIT), seismic_shared_f32[sg_f32 + (band + 3u) * 16u + _lc]); \
        } \
    }
    WY_ETB_COL(0u)
#if WY_STATIC_CPL > 1
    WY_ETB_COL(1u)
#endif
#if WY_STATIC_CPL > 2
    WY_ETB_COL(2u)
#endif
#if WY_STATIC_CPL > 3
    WY_ETB_COL(3u)
#endif
#if WY_STATIC_CPL > 4
    WY_ETB_COL(4u)
#endif
#if WY_STATIC_CPL > 5
    WY_ETB_COL(5u)
#endif
#if WY_STATIC_CPL > 6
    WY_ETB_COL(6u)
#endif
#if WY_STATIC_CPL > 7
    WY_ETB_COL(7u)
#endif
#undef WY_ETB_COL
}

// Statically expanded cooperative-matrix state tiles (1..16 tiles -> W <= 256,
// zero `Function`-class arrays for LLPC #716).
#if WY_TILES > 1
#define WY_STATE_DECL_1 MATRIX_FRAGMENT_C _cws_s1;
#define WY_STATE_EACH_1(FN) FN(1u, _cws_s1)
#else
#define WY_STATE_DECL_1
#define WY_STATE_EACH_1(FN)
#endif
#if WY_TILES > 2
#define WY_STATE_DECL_2 MATRIX_FRAGMENT_C _cws_s2;
#define WY_STATE_EACH_2(FN) FN(2u, _cws_s2)
#else
#define WY_STATE_DECL_2
#define WY_STATE_EACH_2(FN)
#endif
#if WY_TILES > 3
#define WY_STATE_DECL_3 MATRIX_FRAGMENT_C _cws_s3;
#define WY_STATE_EACH_3(FN) FN(3u, _cws_s3)
#else
#define WY_STATE_DECL_3
#define WY_STATE_EACH_3(FN)
#endif
#if WY_TILES > 4
#define WY_STATE_DECL_4 MATRIX_FRAGMENT_C _cws_s4;
#define WY_STATE_EACH_4(FN) FN(4u, _cws_s4)
#else
#define WY_STATE_DECL_4
#define WY_STATE_EACH_4(FN)
#endif
#if WY_TILES > 5
#define WY_STATE_DECL_5 MATRIX_FRAGMENT_C _cws_s5;
#define WY_STATE_EACH_5(FN) FN(5u, _cws_s5)
#else
#define WY_STATE_DECL_5
#define WY_STATE_EACH_5(FN)
#endif
#if WY_TILES > 6
#define WY_STATE_DECL_6 MATRIX_FRAGMENT_C _cws_s6;
#define WY_STATE_EACH_6(FN) FN(6u, _cws_s6)
#else
#define WY_STATE_DECL_6
#define WY_STATE_EACH_6(FN)
#endif
#if WY_TILES > 7
#define WY_STATE_DECL_7 MATRIX_FRAGMENT_C _cws_s7;
#define WY_STATE_EACH_7(FN) FN(7u, _cws_s7)
#else
#define WY_STATE_DECL_7
#define WY_STATE_EACH_7(FN)
#endif
#if WY_TILES > 8
#define WY_STATE_DECL_8 MATRIX_FRAGMENT_C _cws_s8;
#define WY_STATE_EACH_8(FN) FN(8u, _cws_s8)
#else
#define WY_STATE_DECL_8
#define WY_STATE_EACH_8(FN)
#endif
#if WY_TILES > 9
#define WY_STATE_DECL_9 MATRIX_FRAGMENT_C _cws_s9;
#define WY_STATE_EACH_9(FN) FN(9u, _cws_s9)
#else
#define WY_STATE_DECL_9
#define WY_STATE_EACH_9(FN)
#endif
#if WY_TILES > 10
#define WY_STATE_DECL_10 MATRIX_FRAGMENT_C _cws_s10;
#define WY_STATE_EACH_10(FN) FN(10u, _cws_s10)
#else
#define WY_STATE_DECL_10
#define WY_STATE_EACH_10(FN)
#endif
#if WY_TILES > 11
#define WY_STATE_DECL_11 MATRIX_FRAGMENT_C _cws_s11;
#define WY_STATE_EACH_11(FN) FN(11u, _cws_s11)
#else
#define WY_STATE_DECL_11
#define WY_STATE_EACH_11(FN)
#endif
#if WY_TILES > 12
#define WY_STATE_DECL_12 MATRIX_FRAGMENT_C _cws_s12;
#define WY_STATE_EACH_12(FN) FN(12u, _cws_s12)
#else
#define WY_STATE_DECL_12
#define WY_STATE_EACH_12(FN)
#endif
#if WY_TILES > 13
#define WY_STATE_DECL_13 MATRIX_FRAGMENT_C _cws_s13;
#define WY_STATE_EACH_13(FN) FN(13u, _cws_s13)
#else
#define WY_STATE_DECL_13
#define WY_STATE_EACH_13(FN)
#endif
#if WY_TILES > 14
#define WY_STATE_DECL_14 MATRIX_FRAGMENT_C _cws_s14;
#define WY_STATE_EACH_14(FN) FN(14u, _cws_s14)
#else
#define WY_STATE_DECL_14
#define WY_STATE_EACH_14(FN)
#endif
#if WY_TILES > 15
#define WY_STATE_DECL_15 MATRIX_FRAGMENT_C _cws_s15;
#define WY_STATE_EACH_15(FN) FN(15u, _cws_s15)
#else
#define WY_STATE_DECL_15
#define WY_STATE_EACH_15(FN)
#endif

#define WY_STATE_DECL \
    MATRIX_FRAGMENT_C _cws_s0; \
    WY_STATE_DECL_1 WY_STATE_DECL_2 WY_STATE_DECL_3 WY_STATE_DECL_4 \
    WY_STATE_DECL_5 WY_STATE_DECL_6 WY_STATE_DECL_7 WY_STATE_DECL_8 \
    WY_STATE_DECL_9 WY_STATE_DECL_10 WY_STATE_DECL_11 WY_STATE_DECL_12 \
    WY_STATE_DECL_13 WY_STATE_DECL_14 WY_STATE_DECL_15

#define WY_STATE_FOR_EACH(FN) \
    FN(0u, _cws_s0) \
    WY_STATE_EACH_1(FN) WY_STATE_EACH_2(FN) WY_STATE_EACH_3(FN) WY_STATE_EACH_4(FN) \
    WY_STATE_EACH_5(FN) WY_STATE_EACH_6(FN) WY_STATE_EACH_7(FN) WY_STATE_EACH_8(FN) \
    WY_STATE_EACH_9(FN) WY_STATE_EACH_10(FN) WY_STATE_EACH_11(FN) WY_STATE_EACH_12(FN) \
    WY_STATE_EACH_13(FN) WY_STATE_EACH_14(FN) WY_STATE_EACH_15(FN)

// Pipelined forward step over tiles `0 .. WY_TILES - 1` without a `coopmat` array.
#define WY_FWD_TILE_NEXT(C_LIT, NEXT_TILE) \
    { \
        _cws_lane_ovf = _cws_lane_ovf || wy_split_sg_tile(_cws_sg_f32, _cws_sg_hi, _cws_sg_lo); \
        subgroupMemoryBarrierShared(); \
        subgroupBarrier(); \
        MATRIX_FRAGMENT_A _cws_ahi, _cws_alo; \
        coopMatLoad(_cws_ahi, seismic_shared_f16, _cws_sg_hi, 16u, gl_CooperativeMatrixLayoutRowMajor); \
        coopMatLoad(_cws_alo, seismic_shared_f16, _cws_sg_lo, 16u, gl_CooperativeMatrixLayoutRowMajor); \
        coopMatStore((NEXT_TILE), seismic_shared_f32, _cws_sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor); \
        MATRIX_FRAGMENT_B _cws_bq, _cws_bkhi, _cws_bklo; \
        coopMatLoad(_cws_bq, seismic_shared_f16, WY_SCAN_QK + 16u * (C_LIT), WY_QK_PITCH, gl_CooperativeMatrixLayoutColumnMajor); \
        coopMatLoad(_cws_bkhi, seismic_shared_f16, WY_SCAN_QK + RECURRENT_W + 16u * (C_LIT), WY_QK_PITCH, gl_CooperativeMatrixLayoutColumnMajor); \
        coopMatLoad(_cws_bklo, seismic_shared_f16, WY_SCAN_QK + 2u * RECURRENT_W + 16u * (C_LIT), WY_QK_PITCH, gl_CooperativeMatrixLayoutColumnMajor); \
        _cws_rem = coopMatMulAdd(_cws_ahi, _cws_bkhi, _cws_rem); \
        _cws_out_m = coopMatMulAdd(_cws_ahi, _cws_bq, _cws_out_m); \
        _cws_rem_lo = coopMatMulAdd(_cws_alo, _cws_bkhi, _cws_rem_lo); \
        _cws_rem_klo = coopMatMulAdd(_cws_ahi, _cws_bklo, _cws_rem_klo); \
        subgroupMemoryBarrierShared(); \
        subgroupBarrier(); \
    }

#define WY_FWD_TILE_LAST(C_LIT) \
    { \
        _cws_lane_ovf = _cws_lane_ovf || wy_split_sg_tile(_cws_sg_f32, _cws_sg_hi, _cws_sg_lo); \
        subgroupMemoryBarrierShared(); \
        subgroupBarrier(); \
        MATRIX_FRAGMENT_A _cws_ahi, _cws_alo; \
        coopMatLoad(_cws_ahi, seismic_shared_f16, _cws_sg_hi, 16u, gl_CooperativeMatrixLayoutRowMajor); \
        coopMatLoad(_cws_alo, seismic_shared_f16, _cws_sg_lo, 16u, gl_CooperativeMatrixLayoutRowMajor); \
        MATRIX_FRAGMENT_B _cws_bq, _cws_bkhi, _cws_bklo; \
        coopMatLoad(_cws_bq, seismic_shared_f16, WY_SCAN_QK + 16u * (C_LIT), WY_QK_PITCH, gl_CooperativeMatrixLayoutColumnMajor); \
        coopMatLoad(_cws_bkhi, seismic_shared_f16, WY_SCAN_QK + RECURRENT_W + 16u * (C_LIT), WY_QK_PITCH, gl_CooperativeMatrixLayoutColumnMajor); \
        coopMatLoad(_cws_bklo, seismic_shared_f16, WY_SCAN_QK + 2u * RECURRENT_W + 16u * (C_LIT), WY_QK_PITCH, gl_CooperativeMatrixLayoutColumnMajor); \
        _cws_rem = coopMatMulAdd(_cws_ahi, _cws_bkhi, _cws_rem); \
        _cws_out_m = coopMatMulAdd(_cws_ahi, _cws_bq, _cws_out_m); \
        _cws_rem_lo = coopMatMulAdd(_cws_alo, _cws_bkhi, _cws_rem_lo); \
        _cws_rem_klo = coopMatMulAdd(_cws_ahi, _cws_bklo, _cws_rem_klo); \
    }

#if WY_TILES > 1
#define WY_FWD_0 WY_FWD_TILE_NEXT(0u, _cws_s1)
#else
#define WY_FWD_0 WY_FWD_TILE_LAST(0u)
#endif
#if WY_TILES > 2
#define WY_FWD_1 WY_FWD_TILE_NEXT(1u, _cws_s2)
#elif WY_TILES == 2
#define WY_FWD_1 WY_FWD_TILE_LAST(1u)
#else
#define WY_FWD_1
#endif
#if WY_TILES > 3
#define WY_FWD_2 WY_FWD_TILE_NEXT(2u, _cws_s3)
#elif WY_TILES == 3
#define WY_FWD_2 WY_FWD_TILE_LAST(2u)
#else
#define WY_FWD_2
#endif
#if WY_TILES > 4
#define WY_FWD_3 WY_FWD_TILE_NEXT(3u, _cws_s4)
#elif WY_TILES == 4
#define WY_FWD_3 WY_FWD_TILE_LAST(3u)
#else
#define WY_FWD_3
#endif
#if WY_TILES > 5
#define WY_FWD_4 WY_FWD_TILE_NEXT(4u, _cws_s5)
#elif WY_TILES == 5
#define WY_FWD_4 WY_FWD_TILE_LAST(4u)
#else
#define WY_FWD_4
#endif
#if WY_TILES > 6
#define WY_FWD_5 WY_FWD_TILE_NEXT(5u, _cws_s6)
#elif WY_TILES == 6
#define WY_FWD_5 WY_FWD_TILE_LAST(5u)
#else
#define WY_FWD_5
#endif
#if WY_TILES > 7
#define WY_FWD_6 WY_FWD_TILE_NEXT(6u, _cws_s7)
#elif WY_TILES == 7
#define WY_FWD_6 WY_FWD_TILE_LAST(6u)
#else
#define WY_FWD_6
#endif
#if WY_TILES > 8
#define WY_FWD_7 WY_FWD_TILE_NEXT(7u, _cws_s8)
#elif WY_TILES == 8
#define WY_FWD_7 WY_FWD_TILE_LAST(7u)
#else
#define WY_FWD_7
#endif
#if WY_TILES > 9
#define WY_FWD_8 WY_FWD_TILE_NEXT(8u, _cws_s9)
#elif WY_TILES == 9
#define WY_FWD_8 WY_FWD_TILE_LAST(8u)
#else
#define WY_FWD_8
#endif
#if WY_TILES > 10
#define WY_FWD_9 WY_FWD_TILE_NEXT(9u, _cws_s10)
#elif WY_TILES == 10
#define WY_FWD_9 WY_FWD_TILE_LAST(9u)
#else
#define WY_FWD_9
#endif
#if WY_TILES > 11
#define WY_FWD_10 WY_FWD_TILE_NEXT(10u, _cws_s11)
#elif WY_TILES == 11
#define WY_FWD_10 WY_FWD_TILE_LAST(10u)
#else
#define WY_FWD_10
#endif
#if WY_TILES > 12
#define WY_FWD_11 WY_FWD_TILE_NEXT(11u, _cws_s12)
#elif WY_TILES == 12
#define WY_FWD_11 WY_FWD_TILE_LAST(11u)
#else
#define WY_FWD_11
#endif
#if WY_TILES > 13
#define WY_FWD_12 WY_FWD_TILE_NEXT(12u, _cws_s13)
#elif WY_TILES == 13
#define WY_FWD_12 WY_FWD_TILE_LAST(12u)
#else
#define WY_FWD_12
#endif
#if WY_TILES > 14
#define WY_FWD_13 WY_FWD_TILE_NEXT(13u, _cws_s14)
#elif WY_TILES == 14
#define WY_FWD_13 WY_FWD_TILE_LAST(13u)
#else
#define WY_FWD_13
#endif
#if WY_TILES > 15
#define WY_FWD_14 WY_FWD_TILE_NEXT(14u, _cws_s15)
#elif WY_TILES == 15
#define WY_FWD_14 WY_FWD_TILE_LAST(14u)
#else
#define WY_FWD_14
#endif
#if WY_TILES == 16
#define WY_FWD_15 WY_FWD_TILE_LAST(15u)
#else
#define WY_FWD_15
#endif

#define WY_FWD_ALL \
    WY_FWD_0 WY_FWD_1 WY_FWD_2 WY_FWD_3 \
    WY_FWD_4 WY_FWD_5 WY_FWD_6 WY_FWD_7 \
    WY_FWD_8 WY_FWD_9 WY_FWD_10 WY_FWD_11 \
    WY_FWD_12 WY_FWD_13 WY_FWD_14 WY_FWD_15

// Macro-inlined band extraction so `subgroupMemoryBarrierShared()` and
// `subgroupBarrier()` stay in the entry function under `inline_calls = false`
// (Windows RDNA3/4 `AMD_PROPRIETARY` LLPC, Issue #716).
#define WY_EXTRACT_TILE_STEP(C_LIT, TILE_VAR) \
    { \
        coopMatStore((TILE_VAR), seismic_shared_f32, _wesb_sg, 16u, gl_CooperativeMatrixLayoutRowMajor); \
        subgroupMemoryBarrierShared(); \
        subgroupBarrier(); \
        wy_extract_tile_band(_cws_seq, _wesb_sg, _wesb_band, (C_LIT), _wesb_col0); \
        subgroupBarrier(); \
    }

#define WY_LOAD_TILE_STEP(C_LIT, TILE_VAR) \
    { \
        const uint _cws_k0 = 16u * (C_LIT) + _cws_col0; \
        vec4 _cws_v0 = stored_load4(_cws_srow, uint64_t(_cws_k0)); \
        vec4 _cws_v1 = stored_load4(_cws_srow, uint64_t(_cws_k0 + 4u)); \
        for (int _cws_e = 0; _cws_e < _cws_slot.taped; ++_cws_e) { \
            const Stored _cws_tape = out_stored(recurrent_tape_row(_cws_in, _cws_slot.source, _cws_e), 0ul); \
            const float _cws_fac = stored_at(_cws_tape, recurrent_tape_factor(_cws_head, 0u)); \
            const float _cws_u = stored_at(_cws_tape, uint64_t(RECURRENT_TAPE_U + _cws_head * RECURRENT_W + _cws_sg_row0 + _cws_r)); \
            const vec4 _cws_klo = stored_load4(_cws_tape, uint64_t(RECURRENT_TAPE_K + _cws_kh * RECURRENT_W + _cws_k0)); \
            const vec4 _cws_khi = stored_load4(_cws_tape, uint64_t(RECURRENT_TAPE_K + _cws_kh * RECURRENT_W + _cws_k0 + 4u)); \
            _cws_v0 = wy_fma4(_cws_u, _cws_klo, _cws_v0, _cws_fac); \
            _cws_v1 = wy_fma4(_cws_u, _cws_khi, _cws_v1, _cws_fac); \
        } \
        seismic_shared_uvec4[_cws_sg_f32 / 4u + 2u * _cws_lane] = floatBitsToUint(_cws_v0); \
        seismic_shared_uvec4[_cws_sg_f32 / 4u + 2u * _cws_lane + 1u] = floatBitsToUint(_cws_v1); \
        subgroupMemoryBarrierShared(); \
        subgroupBarrier(); \
        coopMatLoad((TILE_VAR), seismic_shared_f32, _cws_sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor); \
        subgroupBarrier(); \
    }

#define WY_UPDATE_TILE_STEP(C_LIT, TILE_VAR) \
    { \
        (TILE_VAR) *= _cws_lfac; \
        MATRIX_FRAGMENT_B _cws_bkhi, _cws_bklo; \
        coopMatLoad(_cws_bkhi, seismic_shared_f16, WY_SCAN_QK + RECURRENT_W + 16u * (C_LIT), WY_QK_PITCH, gl_CooperativeMatrixLayoutRowMajor); \
        coopMatLoad(_cws_bklo, seismic_shared_f16, WY_SCAN_QK + 2u * RECURRENT_W + 16u * (C_LIT), WY_QK_PITCH, gl_CooperativeMatrixLayoutRowMajor); \
        (TILE_VAR) = coopMatMulAdd(_cws_whi, _cws_bkhi, (TILE_VAR)); \
        (TILE_VAR) = coopMatMulAdd(_cws_wlo, _cws_bkhi, (TILE_VAR)); \
        (TILE_VAR) = coopMatMulAdd(_cws_whi, _cws_bklo, (TILE_VAR)); \
    }

#define WY_STORE_TILE_STEP(C_LIT, TILE_VAR) \
    { \
        coopMatStore((TILE_VAR), seismic_shared_f32, _cws_sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor); \
        subgroupMemoryBarrierShared(); \
        subgroupBarrier(); \
        const uint _cws_k0 = 16u * (C_LIT) + _cws_col0; \
        const vec4 _cws_v0 = uintBitsToFloat(seismic_shared_uvec4[_cws_sg_f32 / 4u + 2u * _cws_lane]); \
        const vec4 _cws_v1 = uintBitsToFloat(seismic_shared_uvec4[_cws_sg_f32 / 4u + 2u * _cws_lane + 1u]); \
        out_put4(_cws_drow, uint64_t(_cws_k0), _cws_v0); \
        out_put4(_cws_drow, uint64_t(_cws_k0 + 4u), _cws_v1); \
        subgroupBarrier(); \
    }

void wy_store_mixed8(uint64_t mixed, uint64_t idx, vec4 v0, vec4 v1) {
    if (ELEMENT_BYTES(ACTIVATION_A) == 2u && ((mixed + idx * 2ul) & 15ul) == 0ul) {
        element_uvec4_put(mixed + idx * 2ul, element_pack8(ACTIVATION_A,
            vec4(v0.x, v0.z, v1.x, v1.z), vec4(v0.y, v0.w, v1.y, v1.w)));
    } else if (ELEMENT_BYTES(ACTIVATION_A) == 4u && ((mixed + idx * 4ul) & 15ul) == 0ul) {
        element_uvec4_put(mixed + idx * 4ul, floatBitsToUint(v0));
        element_uvec4_put(mixed + (idx + 4ul) * 4ul, floatBitsToUint(v1));
    } else {
        element_put(ACTIVATION_A, mixed, idx + 0ul, v0.x);
        element_put(ACTIVATION_A, mixed, idx + 1ul, v0.y);
        element_put(ACTIVATION_A, mixed, idx + 2ul, v0.z);
        element_put(ACTIVATION_A, mixed, idx + 3ul, v0.w);
        element_put(ACTIVATION_A, mixed, idx + 4ul, v1.x);
        element_put(ACTIVATION_A, mixed, idx + 5ul, v1.y);
        element_put(ACTIVATION_A, mixed, idx + 6ul, v1.z);
        element_put(ACTIVATION_A, mixed, idx + 7ul, v1.w);
    }
}

// Macro-inlined WY scan body: keeps all `barrier()`, `subgroupBarrier()`,
// `subgroupMemoryBarrierShared()`, and band extraction in the entry function
// under `inline_calls = false` with zero `Function`-class arrays, and unifies
// the sequential short-slot / overflow / post-stop tail into a single
// `recurrent_advance_rows` expansion to prevent SPIR-V word-count bloat
// (#469/#473/#716).
#define CHUNK_WY_SCAN(PIECES_ARG) \
    do { \
        const uint64_t _cws_pieces = (PIECES_ARG); \
        const recurrent_inputs _cws_in = recurrent_inputs_of(); \
        const uint64_t _cws_mixed = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_MIXED); \
        const uint _cws_brow0 = gl_WorkGroupID.x * WY_ROWS; \
        const uint _cws_head = gl_WorkGroupID.y; \
        const uint64_t _cws_sidx = gl_WorkGroupID.z; \
        const uint _cws_sg = SEISMIC_SUBGROUP; \
        const uint _cws_lane = SEISMIC_LANE; \
        const uint _cws_sg_row0 = _cws_brow0 + 16u * _cws_sg; \
        const recurrent_slot _cws_slot = recurrent_slot_of(_cws_sidx); \
        if (_cws_slot.lo == _cws_slot.hi) \
            break; \
        recurrent_publish_window(_cws_in, _cws_slot, _cws_head * gl_NumWorkGroups.x + gl_WorkGroupID.x, \
            RECURRENT_NV * gl_NumWorkGroups.x); \
        const uint _cws_sg_f32 = WY_SCAN_SG_BASE + _cws_sg * WY_SCAN_SG_FLOATS; \
        WY_STATE_DECL \
        bool _cws_run_seq = false; \
        bool _cws_seq_from_ver = false; \
        int _cws_seq_begin = _cws_slot.lo; \
        if (_cws_slot.hi - _cws_slot.lo <= WY_SEQUENTIAL_ROWS || _cws_slot.stop == 0) { \
            _cws_run_seq = true; \
            _cws_seq_from_ver = true; \
            _cws_seq_begin = _cws_slot.lo; \
        } else { \
            const uint _cws_kh = recurrent_key_head(_cws_in, _cws_head); \
            const uint _cws_sg_hi = (_cws_sg_f32 + 256u) * 2u; \
            const uint _cws_sg_lo = _cws_sg_hi + 256u; \
            { \
                const uint _cws_r = _cws_lane / 2u; \
                const uint _cws_col0 = (_cws_lane % 2u) * 8u; \
                const Stored _cws_srow = out_stored(recurrent_state_row(_cws_in, _cws_slot.source, _cws_head, _cws_sg_row0 + _cws_r), 0ul); \
                WY_STATE_FOR_EACH(WY_LOAD_TILE_STEP) \
            } \
            const uint _cws_count = wy_scratch_pieces(_cws_slot); \
            const uint _cws_first_g = wy_first_piece(_cws_sidx); \
            WY_SCAN_PREFETCH_DECL(_cws_staged, _cws_count, _cws_pieces, _cws_first_g, _cws_kh, _cws_head, _cws_brow0) \
            for (uint _cws_local = 0u; _cws_local < _cws_count; ++_cws_local) { \
                const int _cws_pfirst = _cws_slot.lo + int(_cws_local * WY_PIECE); \
                const int _cws_pcount = min(int(WY_PIECE), _cws_slot.lo + _cws_slot.stop - _cws_pfirst); \
                WY_SCAN_STAGE_CURRENT(_cws_staged, _cws_pieces, _cws_first_g + _cws_local, _cws_kh, _cws_head, _cws_brow0) \
                barrier(); \
                bool _cws_lane_ovf = false; \
                MATRIX_FRAGMENT_C _cws_rem = matrix_zero(); \
                MATRIX_FRAGMENT_C _cws_rem_lo = matrix_zero(); \
                MATRIX_FRAGMENT_C _cws_rem_klo = matrix_zero(); \
                MATRIX_FRAGMENT_C _cws_out_m = matrix_zero(); \
                coopMatStore(_cws_s0, seismic_shared_f32, _cws_sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor); \
                subgroupMemoryBarrierShared(); \
                subgroupBarrier(); \
                WY_FWD_ALL \
                subgroupBarrier(); \
                _cws_rem = _cws_rem + _cws_rem_lo + _cws_rem_klo; \
                coopMatStore(_cws_rem, seismic_shared_f32, _cws_sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor); \
                subgroupMemoryBarrierShared(); \
                subgroupBarrier(); \
                { \
                    const uint _cws_r = _cws_lane / 2u; \
                    const uint _cws_t0 = (_cws_lane % 2u) * 8u; \
                    const uint _cws_vcol = 16u * _cws_sg + _cws_r; \
                    const vec4 _cws_xf0 = uintBitsToFloat(seismic_shared_uvec4[_cws_sg_f32 / 4u + 2u * _cws_lane]); \
                    const vec4 _cws_xf1 = uintBitsToFloat(seismic_shared_uvec4[_cws_sg_f32 / 4u + 2u * _cws_lane + 1u]); \
                    const vec4 _cws_g0 = vec4( \
                        seismic_shared_f32[WY_SCAN_GATES + _cws_t0 + 0u], \
                        seismic_shared_f32[WY_SCAN_GATES + _cws_t0 + 1u], \
                        seismic_shared_f32[WY_SCAN_GATES + _cws_t0 + 2u], \
                        seismic_shared_f32[WY_SCAN_GATES + _cws_t0 + 3u]); \
                    const vec4 _cws_g1 = vec4( \
                        seismic_shared_f32[WY_SCAN_GATES + _cws_t0 + 4u], \
                        seismic_shared_f32[WY_SCAN_GATES + _cws_t0 + 5u], \
                        seismic_shared_f32[WY_SCAN_GATES + _cws_t0 + 6u], \
                        seismic_shared_f32[WY_SCAN_GATES + _cws_t0 + 7u]); \
                    const vec4 _cws_vk0 = vec4( \
                        seismic_f16_to_f32(seismic_shared_u16[WY_SCAN_V + (_cws_t0 + 0u) * WY_V_PITCH + _cws_vcol]), \
                        seismic_f16_to_f32(seismic_shared_u16[WY_SCAN_V + (_cws_t0 + 1u) * WY_V_PITCH + _cws_vcol]), \
                        seismic_f16_to_f32(seismic_shared_u16[WY_SCAN_V + (_cws_t0 + 2u) * WY_V_PITCH + _cws_vcol]), \
                        seismic_f16_to_f32(seismic_shared_u16[WY_SCAN_V + (_cws_t0 + 3u) * WY_V_PITCH + _cws_vcol])); \
                    const vec4 _cws_vk1 = vec4( \
                        seismic_f16_to_f32(seismic_shared_u16[WY_SCAN_V + (_cws_t0 + 4u) * WY_V_PITCH + _cws_vcol]), \
                        seismic_f16_to_f32(seismic_shared_u16[WY_SCAN_V + (_cws_t0 + 5u) * WY_V_PITCH + _cws_vcol]), \
                        seismic_f16_to_f32(seismic_shared_u16[WY_SCAN_V + (_cws_t0 + 6u) * WY_V_PITCH + _cws_vcol]), \
                        seismic_f16_to_f32(seismic_shared_u16[WY_SCAN_V + (_cws_t0 + 7u) * WY_V_PITCH + _cws_vcol])); \
                    const vec4 _cws_zf0 = _cws_vk0 - _cws_xf0 * _cws_g0; \
                    const vec4 _cws_zf1 = _cws_vk1 - _cws_xf1 * _cws_g1; \
                    _cws_lane_ovf = _cws_lane_ovf || wy_exceeds_f16(_cws_vk0) || wy_exceeds_f16(_cws_vk1) \
                        || wy_exceeds_f16(_cws_zf0) || wy_exceeds_f16(_cws_zf1); \
                    const vec2 _cws_p0 = _cws_zf0.xy, _cws_p1 = _cws_zf0.zw; \
                    const vec2 _cws_p2 = _cws_zf1.xy, _cws_p3 = _cws_zf1.zw; \
                    const uint _cws_h0 = packHalf2x16(_cws_p0), _cws_h1 = packHalf2x16(_cws_p1); \
                    const uint _cws_h2 = packHalf2x16(_cws_p2), _cws_h3 = packHalf2x16(_cws_p3); \
                    seismic_shared_uvec4[_cws_sg_hi / 8u + _cws_lane] = uvec4(_cws_h0, _cws_h1, _cws_h2, _cws_h3); \
                    seismic_shared_uvec4[_cws_sg_lo / 8u + _cws_lane] = uvec4( \
                        packHalf2x16(_cws_p0 - seismic_unpack_f16x2(_cws_h0)), \
                        packHalf2x16(_cws_p1 - seismic_unpack_f16x2(_cws_h1)), \
                        packHalf2x16(_cws_p2 - seismic_unpack_f16x2(_cws_h2)), \
                        packHalf2x16(_cws_p3 - seismic_unpack_f16x2(_cws_h3))); \
                    seismic_shared_uvec4[_cws_sg_f32 / 4u + 2u * _cws_lane] = floatBitsToUint(_cws_g0); \
                    seismic_shared_uvec4[_cws_sg_f32 / 4u + 2u * _cws_lane + 1u] = floatBitsToUint(_cws_g1); \
                } \
                subgroupMemoryBarrierShared(); \
                subgroupBarrier(); \
                MATRIX_FRAGMENT_A _cws_zhi, _cws_zlo; \
                coopMatLoad(_cws_zhi, seismic_shared_f16, _cws_sg_hi, 16u, gl_CooperativeMatrixLayoutRowMajor); \
                coopMatLoad(_cws_zlo, seismic_shared_f16, _cws_sg_lo, 16u, gl_CooperativeMatrixLayoutRowMajor); \
                MATRIX_FRAGMENT_C _cws_gam; \
                coopMatLoad(_cws_gam, seismic_shared_f32, _cws_sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor); \
                _cws_out_m = _cws_out_m * _cws_gam; \
                subgroupBarrier(); \
                MATRIX_FRAGMENT_B _cws_btb; \
                coopMatLoad(_cws_btb, seismic_shared_f16, WY_SCAN_TB, 16u, gl_CooperativeMatrixLayoutColumnMajor); \
                MATRIX_FRAGMENT_C _cws_upd = matrix_zero(); \
                _cws_upd = coopMatMulAdd(_cws_zhi, _cws_btb, _cws_upd); \
                _cws_upd = coopMatMulAdd(_cws_zlo, _cws_btb, _cws_upd); \
                coopMatStore(_cws_upd, seismic_shared_f32, _cws_sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor); \
                subgroupMemoryBarrierShared(); \
                subgroupBarrier(); \
                { \
                    const uint _cws_t0 = (_cws_lane % 2u) * 8u; \
                    const uvec4 _cws_u0 = seismic_shared_uvec4[_cws_sg_f32 / 4u + 2u * _cws_lane]; \
                    const uvec4 _cws_u1 = seismic_shared_uvec4[_cws_sg_f32 / 4u + 2u * _cws_lane + 1u]; \
                    const vec4 _cws_uf0 = uintBitsToFloat(_cws_u0); \
                    const vec4 _cws_uf1 = uintBitsToFloat(_cws_u1); \
                    _cws_lane_ovf = _cws_lane_ovf || wy_exceeds_f16(_cws_uf0) || wy_exceeds_f16(_cws_uf1); \
                    seismic_shared_uvec4[_cws_sg_hi / 8u + _cws_lane] = uvec4( \
                        packHalf2x16(_cws_uf0.xy), packHalf2x16(_cws_uf0.zw), \
                        packHalf2x16(_cws_uf1.xy), packHalf2x16(_cws_uf1.zw)); \
                    const vec4 _cws_tl0 = vec4( \
                        seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + _cws_t0 + 0u], \
                        seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + _cws_t0 + 1u], \
                        seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + _cws_t0 + 2u], \
                        seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + _cws_t0 + 3u]); \
                    const vec4 _cws_tl1 = vec4( \
                        seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + _cws_t0 + 4u], \
                        seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + _cws_t0 + 5u], \
                        seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + _cws_t0 + 6u], \
                        seismic_shared_f32[WY_SCAN_GATES + WY_PIECE + _cws_t0 + 7u]); \
                    seismic_shared_uvec4[_cws_sg_f32 / 4u + 2u * _cws_lane] = floatBitsToUint(_cws_uf0 * _cws_tl0); \
                    seismic_shared_uvec4[_cws_sg_f32 / 4u + 2u * _cws_lane + 1u] = floatBitsToUint(_cws_uf1 * _cws_tl1); \
                } \
                subgroupMemoryBarrierShared(); \
                subgroupBarrier(); \
                MATRIX_FRAGMENT_A _cws_ua; \
                MATRIX_FRAGMENT_B _cws_bd; \
                coopMatLoad(_cws_ua, seismic_shared_f16, _cws_sg_hi, 16u, gl_CooperativeMatrixLayoutRowMajor); \
                coopMatLoad(_cws_bd, seismic_shared_f16, WY_SCAN_D, 16u, gl_CooperativeMatrixLayoutColumnMajor); \
                _cws_out_m = coopMatMulAdd(_cws_ua, _cws_bd, _cws_out_m); \
                subgroupBarrier(); \
                _cws_lane_ovf = _cws_lane_ovf || wy_split_sg_tile(_cws_sg_f32, _cws_sg_hi, _cws_sg_lo); \
                const bool _cws_sg_ovf = !seismic_subgroup_all(!_cws_lane_ovf); \
                subgroupMemoryBarrierShared(); \
                subgroupBarrier(); \
                if (_cws_lane == 0u) \
                    seismic_shared_u32[_cws_sg_f32] = _cws_sg_ovf ? 1u : 0u; \
                barrier(); \
                uint _cws_any_ovf = 0u; \
                for (uint _cws_s = 0u; _cws_s < SEISMIC_SUBGROUPS; ++_cws_s) \
                    _cws_any_ovf |= seismic_shared_u32[WY_SCAN_SG_BASE + _cws_s * WY_SCAN_SG_FLOATS]; \
                const bool _cws_ovf = _cws_any_ovf != 0u; \
                barrier(); \
                if (_cws_ovf) { \
                    _cws_run_seq = true; \
                    _cws_seq_from_ver = (_cws_local == 0u); \
                    _cws_seq_begin = _cws_pfirst; \
                    break; \
                } \
                MATRIX_FRAGMENT_A _cws_whi, _cws_wlo; \
                coopMatLoad(_cws_whi, seismic_shared_f16, _cws_sg_hi, 16u, gl_CooperativeMatrixLayoutRowMajor); \
                coopMatLoad(_cws_wlo, seismic_shared_f16, _cws_sg_lo, 16u, gl_CooperativeMatrixLayoutRowMajor); \
                subgroupBarrier(); \
                coopMatStore(_cws_out_m, seismic_shared_f32, _cws_sg_f32, 16u, gl_CooperativeMatrixLayoutRowMajor); \
                subgroupMemoryBarrierShared(); \
                subgroupBarrier(); \
                { \
                    const uint _cws_t = _cws_lane / 2u; \
                    const uint _cws_r0 = (_cws_lane % 2u) * 8u; \
                    if (int(_cws_t) < _cws_pcount) { \
                        const vec4 _cws_mv0 = vec4( \
                            seismic_shared_f32[_cws_sg_f32 + (_cws_r0 + 0u) * 16u + _cws_t], \
                            seismic_shared_f32[_cws_sg_f32 + (_cws_r0 + 1u) * 16u + _cws_t], \
                            seismic_shared_f32[_cws_sg_f32 + (_cws_r0 + 2u) * 16u + _cws_t], \
                            seismic_shared_f32[_cws_sg_f32 + (_cws_r0 + 3u) * 16u + _cws_t]); \
                        const vec4 _cws_mv1 = vec4( \
                            seismic_shared_f32[_cws_sg_f32 + (_cws_r0 + 4u) * 16u + _cws_t], \
                            seismic_shared_f32[_cws_sg_f32 + (_cws_r0 + 5u) * 16u + _cws_t], \
                            seismic_shared_f32[_cws_sg_f32 + (_cws_r0 + 6u) * 16u + _cws_t], \
                            seismic_shared_f32[_cws_sg_f32 + (_cws_r0 + 7u) * 16u + _cws_t]); \
                        wy_store_mixed8(_cws_mixed, recurrent_raw_index(uint64_t(_cws_pfirst + int(_cws_t)), _cws_head, _cws_sg_row0 + _cws_r0), _cws_mv0, _cws_mv1); \
                    } \
                } \
                const float _cws_lfac = seismic_shared_f32[WY_SCAN_GATES + 2u * WY_PIECE]; \
                WY_SCAN_PREFETCH_NEXT(_cws_staged, _cws_local, _cws_count, _cws_pieces, _cws_first_g, _cws_kh, _cws_head, _cws_brow0) \
                WY_STATE_FOR_EACH(WY_UPDATE_TILE_STEP) \
                barrier(); \
            } \
            if (!_cws_run_seq) { \
                { \
                    const uint _cws_r = _cws_lane / 2u; \
                    const uint _cws_col0 = (_cws_lane % 2u) * 8u; \
                    const Out _cws_drow = recurrent_state_row(_cws_in, _cws_slot.target, _cws_head, _cws_sg_row0 + _cws_r); \
                    WY_STATE_FOR_EACH(WY_STORE_TILE_STEP) \
                } \
                if (_cws_slot.stop < _cws_slot.hi - _cws_slot.lo) { \
                    _cws_run_seq = true; \
                    _cws_seq_from_ver = false; \
                    _cws_seq_begin = _cws_slot.lo + _cws_slot.stop; \
                } \
            } \
        } \
        if (_cws_run_seq) { \
            barrier(); \
            for (uint _cws_band = 0u; _cws_band < 16u; _cws_band += 4u) { \
                const uint _cws_frow = _cws_sg_row0 + _cws_band; \
                recurrent_state _cws_seq; \
                if (_cws_seq_from_ver) { \
                    recurrent_load_version(_cws_in, _cws_slot, 4u, _cws_head, _cws_frow, _cws_seq); \
                } else { \
                    const uint _wesb_col0 = _cws_lane * uint(WY_STATIC_CPL); \
                    const uint _wesb_sg = _cws_sg_f32; \
                    const uint _wesb_band = _cws_band; \
                    _cws_seq = recurrent_state_zero(); \
                    WY_STATE_FOR_EACH(WY_EXTRACT_TILE_STEP) \
                } \
                barrier(); \
                recurrent_advance_rows(_cws_in, _cws_slot, _cws_seq_begin, _cws_head, _cws_brow0, WY_ROWS, 4u, _cws_frow, _cws_seq, _cws_mixed); \
            } \
        } \
    } while (false)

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

#define CHUNK_STATIC_THREADS (32 * SEISMIC_TUNE_WARPS)
#define CHUNK_STATIC_PREPARED (2 * SEISMIC_STATIC_W + SEISMIC_TUNE_ROWS * SEISMIC_TUNE_WARPS)
#define CHUNK_STATIC_ITEMS (8 * CHUNK_STATIC_PREPARED / 4)
#define CHUNK_STATIC_ITEMS_PER_THREAD ((CHUNK_STATIC_ITEMS + CHUNK_STATIC_THREADS - 1) / CHUNK_STATIC_THREADS)
#define CHUNK_STATIC_GATES (8 * (RECURRENT_STATIC_DECAYS + 1))
#define CHUNK_STATIC_GATES_PER_THREAD ((CHUNK_STATIC_GATES + CHUNK_STATIC_THREADS - 1) / CHUNK_STATIC_THREADS)
#define CHUNK_STATIC_COLUMNS (SEISMIC_STATIC_W / 8)

#if CHUNK_STATIC_COLUMNS > 32
#error "chunk_state holds at most 32 columns per lane (W <= 256)"
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 24
#error "chunk_stage holds at most 24 float4 items per thread"
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 24
#error "chunk_stage holds at most 24 float gates per thread"
#endif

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
#if CHUNK_STATIC_COLUMNS > 16
    vec4 c4, c5, c6, c7;
#endif
};

chunk_state chunk_state_zero() {
    chunk_state s;
    s.c0 = vec4(0.0); s.c1 = vec4(0.0); s.c2 = vec4(0.0); s.c3 = vec4(0.0);
#if CHUNK_STATIC_COLUMNS > 16
    s.c4 = vec4(0.0); s.c5 = vec4(0.0); s.c6 = vec4(0.0); s.c7 = vec4(0.0);
#endif
    return s;
}

float chunk_state_get(chunk_state s, uint k) {
#if CHUNK_STATIC_COLUMNS > 16
    return k < 16u
        ? recurrent_vec16_get(s.c0, s.c1, s.c2, s.c3, k)
        : recurrent_vec16_get(s.c4, s.c5, s.c6, s.c7, k - 16u);
#else
    return recurrent_vec16_get(s.c0, s.c1, s.c2, s.c3, k);
#endif
}

#define CHUNK_STATE_EACH_4(S_VAR, BASE_C, FN) \
    if ((BASE_C) + 0u < CHUNK_COLUMNS) { FN((BASE_C) + 0u, (S_VAR).x); } \
    if ((BASE_C) + 1u < CHUNK_COLUMNS) { FN((BASE_C) + 1u, (S_VAR).y); } \
    if ((BASE_C) + 2u < CHUNK_COLUMNS) { FN((BASE_C) + 2u, (S_VAR).z); } \
    if ((BASE_C) + 3u < CHUNK_COLUMNS) { FN((BASE_C) + 3u, (S_VAR).w); }

#if CHUNK_STATIC_COLUMNS > 16
#define CHUNK_STATE_EACH_HI(S_VAR, FN) \
    CHUNK_STATE_EACH_4((S_VAR).c4, 16u, FN) \
    CHUNK_STATE_EACH_4((S_VAR).c5, 20u, FN) \
    CHUNK_STATE_EACH_4((S_VAR).c6, 24u, FN) \
    CHUNK_STATE_EACH_4((S_VAR).c7, 28u, FN)
#else
#define CHUNK_STATE_EACH_HI(S_VAR, FN)
#endif

#define CHUNK_STATE_EACH(S_VAR, FN) \
    do { \
        CHUNK_STATE_EACH_4((S_VAR).c0, 0u, FN) \
        CHUNK_STATE_EACH_4((S_VAR).c1, 4u, FN) \
        CHUNK_STATE_EACH_4((S_VAR).c2, 8u, FN) \
        CHUNK_STATE_EACH_4((S_VAR).c3, 12u, FN) \
        CHUNK_STATE_EACH_HI(S_VAR, FN) \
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
// and 24 float gates per thread), `#if`-gated to exact static item/gate counts
// so `chunk_load_piece` / `chunk_store_piece` keep minimum VGPR pressure under
// `inline_calls = false` while emitting zero `Function`-class arrays (#716).
struct chunk_stage {
    vec4 i0;
#if CHUNK_STATIC_ITEMS_PER_THREAD > 1
    vec4 i1;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 2
    vec4 i2;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 3
    vec4 i3;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 4
    vec4 i4;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 5
    vec4 i5;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 6
    vec4 i6;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 7
    vec4 i7;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 8
    vec4 i8;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 9
    vec4 i9;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 10
    vec4 i10;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 11
    vec4 i11;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 12
    vec4 i12;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 13
    vec4 i13;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 14
    vec4 i14;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 15
    vec4 i15;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 16
    vec4 i16;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 17
    vec4 i17;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 18
    vec4 i18;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 19
    vec4 i19;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 20
    vec4 i20;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 21
    vec4 i21;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 22
    vec4 i22;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 23
    vec4 i23;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD <= 1
    float g0;
#else
    vec4 g0;
#if CHUNK_STATIC_GATES_PER_THREAD > 4
    vec4 g1;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 8
    vec4 g2;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 12
    vec4 g3;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 16
    vec4 g4;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 20
    vec4 g5;
#endif
#endif
};

chunk_stage chunk_stage_zero() {
    const vec4 z = vec4(0.0);
    chunk_stage s;
    s.i0 = z;
#if CHUNK_STATIC_ITEMS_PER_THREAD > 1
    s.i1 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 2
    s.i2 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 3
    s.i3 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 4
    s.i4 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 5
    s.i5 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 6
    s.i6 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 7
    s.i7 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 8
    s.i8 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 9
    s.i9 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 10
    s.i10 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 11
    s.i11 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 12
    s.i12 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 13
    s.i13 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 14
    s.i14 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 15
    s.i15 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 16
    s.i16 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 17
    s.i17 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 18
    s.i18 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 19
    s.i19 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 20
    s.i20 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 21
    s.i21 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 22
    s.i22 = z;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 23
    s.i23 = z;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD <= 1
    s.g0 = 0.0;
#else
    s.g0 = z;
#if CHUNK_STATIC_GATES_PER_THREAD > 4
    s.g1 = z;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 8
    s.g2 = z;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 12
    s.g3 = z;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 16
    s.g4 = z;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 20
    s.g5 = z;
#endif
#endif
    return s;
}

vec4 chunk_stage_item_get(chunk_stage s, uint i) {
    switch (i) {
    case 0u: return s.i0;
#if CHUNK_STATIC_ITEMS_PER_THREAD > 1
    case 1u: return s.i1;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 2
    case 2u: return s.i2;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 3
    case 3u: return s.i3;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 4
    case 4u: return s.i4;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 5
    case 5u: return s.i5;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 6
    case 6u: return s.i6;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 7
    case 7u: return s.i7;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 8
    case 8u: return s.i8;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 9
    case 9u: return s.i9;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 10
    case 10u: return s.i10;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 11
    case 11u: return s.i11;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 12
    case 12u: return s.i12;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 13
    case 13u: return s.i13;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 14
    case 14u: return s.i14;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 15
    case 15u: return s.i15;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 16
    case 16u: return s.i16;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 17
    case 17u: return s.i17;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 18
    case 18u: return s.i18;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 19
    case 19u: return s.i19;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 20
    case 20u: return s.i20;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 21
    case 21u: return s.i21;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 22
    case 22u: return s.i22;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 23
    case 23u: return s.i23;
#endif
    default: return vec4(0.0);
    }
}

void chunk_stage_item_set(inout chunk_stage s, uint i, vec4 v) {
    switch (i) {
    case 0u: s.i0 = v; break;
#if CHUNK_STATIC_ITEMS_PER_THREAD > 1
    case 1u: s.i1 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 2
    case 2u: s.i2 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 3
    case 3u: s.i3 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 4
    case 4u: s.i4 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 5
    case 5u: s.i5 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 6
    case 6u: s.i6 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 7
    case 7u: s.i7 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 8
    case 8u: s.i8 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 9
    case 9u: s.i9 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 10
    case 10u: s.i10 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 11
    case 11u: s.i11 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 12
    case 12u: s.i12 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 13
    case 13u: s.i13 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 14
    case 14u: s.i14 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 15
    case 15u: s.i15 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 16
    case 16u: s.i16 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 17
    case 17u: s.i17 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 18
    case 18u: s.i18 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 19
    case 19u: s.i19 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 20
    case 20u: s.i20 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 21
    case 21u: s.i21 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 22
    case 22u: s.i22 = v; break;
#endif
#if CHUNK_STATIC_ITEMS_PER_THREAD > 23
    case 23u: s.i23 = v; break;
#endif
    default: break;
    }
}

#if CHUNK_STATIC_GATES_PER_THREAD <= 1
float chunk_stage_gate_get(chunk_stage s, uint i) {
    return s.g0;
}
void chunk_stage_gate_set(inout chunk_stage s, uint i, float v) {
    s.g0 = v;
}
#else
float chunk_stage_gate_get(chunk_stage s, uint i) {
    const uint k = i & 3u;
    switch (i >> 2u) {
    case 0u: return recurrent_vec4_get(s.g0, k);
#if CHUNK_STATIC_GATES_PER_THREAD > 4
    case 1u: return recurrent_vec4_get(s.g1, k);
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 8
    case 2u: return recurrent_vec4_get(s.g2, k);
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 12
    case 3u: return recurrent_vec4_get(s.g3, k);
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 16
    case 4u: return recurrent_vec4_get(s.g4, k);
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 20
    case 5u: return recurrent_vec4_get(s.g5, k);
#endif
    default: return 0.0;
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
#if CHUNK_STATIC_GATES_PER_THREAD > 4
    case 1u: chunk_vec4_set(s.g1, k, v); break;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 8
    case 2u: chunk_vec4_set(s.g2, k, v); break;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 12
    case 3u: chunk_vec4_set(s.g3, k, v); break;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 16
    case 4u: chunk_vec4_set(s.g4, k, v); break;
#endif
#if CHUNK_STATIC_GATES_PER_THREAD > 20
    case 5u: chunk_vec4_set(s.g5, k, v); break;
#endif
    default: break;
    }
}
#endif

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
#if CHUNK_STATIC_COLUMNS > 16
    CHUNK_RD_4(state.c4, kv.c4, 16u) CHUNK_RD_4(state.c5, kv.c5, 20u)
    CHUNK_RD_4(state.c6, kv.c6, 24u) CHUNK_RD_4(state.c7, kv.c7, 28u)
#endif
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
#if CHUNK_STATIC_COLUMNS > 16
    CHUNK_UD_4(state.c4, kv.c4, 16u) CHUNK_UD_4(state.c5, kv.c5, 20u)
    CHUNK_UD_4(state.c6, kv.c6, 24u) CHUNK_UD_4(state.c7, kv.c7, 28u)
#endif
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
