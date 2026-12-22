// Chunked Gated DeltaProduct (`delta_product_chunk`; contract in
// recurrent.seismic): WY form over pieces of `TOKENS = 16 / P` tokens
// (`TOKENS * P <= 16` Householder substeps per piece) using 16x16
// `simdgroup_float8x8` tiles over rectangular `[DV, DK]` state, in three
// launches:
//
// `delta_product_chunk_prepare` (256 threads per (piece, key head)):
// convolves the piece's q, k[0..P-1], and member value heads' v[0..P-1],
// L2-normalizes q (* rsqrt(DK)) and each k_p, computes per-token clamped log
// decay (shared across all P substeps of a token), builds the <= 16x16 WY
// inverse Tb = (I + A)^-1 diag(beta) and QK^T decay matrix D, and writes
// split-F16 K, F16 Q, F32 V, Tb, D, and F32 decay gates into `pieces`.
//
// `delta_product_chunk_scan` (2 * ROWS threads per (ROWS state rows, value
// head, slot)): keeps rectangular `[ROWS, DK]` state in `simdgroup_float8x8`
// registers, applies each WY piece via `simdgroup_multiply_accumulate`, and
// falls back to `delta_product::advance_rows` for slots of at most
// `SEQUENTIAL_ROWS` rows and post-stop rows.
//
// `delta_product_chunk_gate` (32 threads per (row, value head)): applies
// GateBeforeNorm per-head output gating into the result.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/recurrent/delta_product_convolution.h"

namespace dpc {

constant constexpr uint PIECE_DIM = 16u;
constant constexpr uint TOKENS = PIECE_DIM / uint(DP_P);
constant constexpr uint ACTIVE_MAX = TOKENS * uint(DP_P);
constant constexpr uint ROWS = uint(SEISMIC_TUNE_ROWS);
constant constexpr uint THREADS = 2u * ROWS;
constant constexpr uint DK_TILES = uint(DP_DK) / 8u;
constant constexpr uint DK_CPL = uint(DP_DK) / 32u;
constant constexpr uint DV_CPL = uint(DP_DV) / 32u;
constant constexpr uint GROUP = uint(DP_NV) / uint(DP_NK);
constant constexpr uint PREPARE_THREADS = 256u;
constant constexpr uint PREPARE_WARPS = 8u;
constant constexpr uint Q_ROWS = (DP_P == 1) ? 16u : 8u;
constant constexpr uint Q_TILES = (DP_P == 1) ? 2u : 1u;

constant constexpr uint PREP_STRIDE = (uint(DP_DK) % 32u == 8u || uint(DP_DK) % 32u == 24u)
    ? uint(DP_DK) : (uint(DP_DK) + 8u);
constant constexpr uint Q_STRIDE = uint(DP_DK) + 8u;
constant constexpr uint V_STRIDE = ROWS + 8u;

static_assert(DP_P >= 1 && DP_P <= 4, "DeltaProduct supports P in 1..4");
static_assert(DP_DK % 32 == 0 && DP_DK <= 128, "chunk DK geometry");
static_assert(DP_DV % 32 == 0 && DP_DV <= 256 && DP_DV % ROWS == 0 && ROWS % 16 == 0, "chunk DV geometry");
static_assert(DP_NV % DP_NK == 0 && GROUP <= 8, "chunk head grouping");

// Piece scratch layout matching recurrent.seismic:
//   NK * 96 * DK + NV * (64 * DV + 2304)
// Per key head: Q [16, DK] f16, K_hi [16, DK] f16, K_lo [16, DK] f16.
// Per value head: V [16, DV] f32, Tb [16, 16] f32, D [16, 16] f32, gates [64] f32 (36 used).
struct Layout {
    static constant constexpr ulong MATRIX_HALFS = ulong(PIECE_DIM) * ulong(DP_DK);
    static constant constexpr ulong OPERAND_BYTES = ulong(DP_NK) * 3ul * MATRIX_HALFS * 2ul;
    static constant constexpr ulong RECORD_V = 0ul;
    static constant constexpr ulong RECORD_TB = ulong(PIECE_DIM) * ulong(DP_DV) * 4ul;
    static constant constexpr ulong RECORD_D = RECORD_TB + ulong(PIECE_DIM) * ulong(PIECE_DIM) * 4ul;
    static constant constexpr ulong RECORD_GATES = RECORD_D + ulong(PIECE_DIM) * ulong(PIECE_DIM) * 4ul;
    static constant constexpr uint GATES_FLOATS = 36u;
    static constant constexpr ulong RECORD_BYTES = RECORD_GATES + 256ul;
    static constant constexpr ulong PIECE_BYTES = OPERAND_BYTES + ulong(DP_NV) * RECORD_BYTES;

    static_assert(OPERAND_BYTES == ulong(DP_NK) * 96ul * ulong(DP_DK), "DeltaProduct operand bytes");
    static_assert(RECORD_BYTES == 64ul * ulong(DP_DV) + 2304ul, "DeltaProduct record bytes");

    static inline device uchar *record(device uchar *pieces, uint piece, uint head) {
        return pieces + ulong(piece) * PIECE_BYTES + OPERAND_BYTES + ulong(head) * RECORD_BYTES;
    }
    static inline device half *operands(device uchar *pieces, uint piece, uint kh) {
        return reinterpret_cast<device half *>(pieces + ulong(piece) * PIECE_BYTES
            + ulong(kh) * 3ul * MATRIX_HALFS * 2ul);
    }
    static inline device half *q_ptr(device half *ops) { return ops; }
    static inline device half *k_hi_ptr(device half *ops) { return ops + MATRIX_HALFS; }
    static inline device half *k_lo_ptr(device half *ops) { return ops + 2ul * MATRIX_HALFS; }
};

inline uint pieces_before(delta_product::Slot slot) {
    return uint((slot.stop + long(TOKENS) - 1) / long(TOKENS));
}

inline void piece_of(delta_product::Slot slot, ulong piece, thread long &first, thread long &length) {
    first = slot.lo + long(piece) * long(TOKENS);
    length = metal::min(long(TOKENS), slot.stop - long(piece) * long(TOKENS));
}

inline uint scratch_pieces(delta_product::Slot slot) {
    return slot.hi - slot.lo <= DP_SEQUENTIAL_ROWS ? 0u : pieces_before(slot);
}

inline uint first_piece(device const int *segments, device const int *stop, device const int *previous_bank,
    device const int *previous_tape, device const int *following_bank, ulong slot_index,
    constant ulong *seismic_words) {
    uint total = 0u;
    for (ulong slot = 0; slot < slot_index; ++slot) {
        total += scratch_pieces(versions::slot_of({segments, stop, previous_bank, previous_tape, following_bank},
            slot, seismic_words));
    }
    return total;
}

inline uint member_head(uint kh, uint member, constant ulong *seismic_words) {
    return SEISMIC_PARAM_GROUPED != 0 ? kh * GROUP + member : kh + member * uint(DP_NK);
}

constexpr uint prepare_row_run(uint parts) {
    if (TOKENS == 5u) {
        return 5u;
    }
    uint best = TOKENS;
    for (uint run = TOKENS; run >= 1u; run >>= 1) {
        const uint runs = parts * (TOKENS / run);
        const uint rows = (runs + PREPARE_WARPS - 1u) / PREPARE_WARPS * run;
        const uint best_runs = parts * (TOKENS / best);
        if (rows < (best_runs + PREPARE_WARPS - 1u) / PREPARE_WARPS * best) {
            best = run;
        }
    }
    return best;
}

template <uint CPL>
inline void load_conv_input(device const delta_product::Storage *projection,
    device const slab::Table<activation::Act> *window, delta_product::Slot slot, long position, ulong channel,
    thread float (&out)[CPL], constant ulong *seismic_words) {
    device const delta_product::Storage *ptr = position < 0
        ? versions::bank_view(window, slot.source, SEISMIC_WINDOW_STRIDE_0, seismic_words)
            + ulong(slot.taped + long(DP_TAPS) - 1 + position) * SEISMIC_WINDOW_STRIDE_1 + channel
        : projection + ulong(slot.lo + position) * SEISMIC_PROJECTION_STRIDE_0 + channel;
    if constexpr (CPL % 4 == 0) {
        DP_UNROLL for (uint k = 0; k < CPL; k += 4) {
            const float4 v = activation::Act::load4(ptr + k);
            out[k + 0] = v.x;
            out[k + 1] = v.y;
            out[k + 2] = v.z;
            out[k + 3] = v.w;
        }
    } else {
        DP_UNROLL for (uint k = 0; k < CPL; ++k) {
            out[k] = activation::Act::load(ptr[k]);
        }
    }
}

template <uint CPL>
inline void store_half_cpl(device half *dst, thread const float (&values)[CPL]) {
    if constexpr (CPL % 4 == 0) {
        DP_UNROLL for (uint k = 0; k < CPL; k += 4) {
            *reinterpret_cast<device half4 *>(dst + k) =
                half4(half(values[k]), half(values[k + 1]), half(values[k + 2]), half(values[k + 3]));
        }
    } else if constexpr (CPL == 2) {
        *reinterpret_cast<device half2 *>(dst) = half2(half(values[0]), half(values[1]));
    } else {
        DP_UNROLL for (uint k = 0; k < CPL; ++k) dst[k] = half(values[k]);
    }
}

template <uint CPL>
inline void store_half_split_cpl(device half *dst_hi, device half *dst_lo, thread const float (&values)[CPL]) {
    if constexpr (CPL % 4 == 0) {
        DP_UNROLL for (uint k = 0; k < CPL; k += 4) {
            const half4 h = half4(half(values[k]), half(values[k + 1]), half(values[k + 2]), half(values[k + 3]));
            const half4 l = half4(half(values[k] - float(h.x)), half(values[k + 1] - float(h.y)),
                half(values[k + 2] - float(h.z)), half(values[k + 3] - float(h.w)));
            *reinterpret_cast<device half4 *>(dst_hi + k) = h;
            *reinterpret_cast<device half4 *>(dst_lo + k) = l;
        }
    } else if constexpr (CPL == 2) {
        const half2 h = half2(half(values[0]), half(values[1]));
        const half2 l = half2(half(values[0] - float(h.x)), half(values[1] - float(h.y)));
        *reinterpret_cast<device half2 *>(dst_hi) = h;
        *reinterpret_cast<device half2 *>(dst_lo) = l;
    } else {
        DP_UNROLL for (uint k = 0; k < CPL; ++k) {
            const half h = half(values[k]);
            dst_hi[k] = h;
            dst_lo[k] = half(values[k] - float(h));
        }
    }
}

template <uint CPL>
inline void store_float_cpl(device float *dst, thread const float (&values)[CPL]) {
    if constexpr (CPL % 4 == 0) {
        DP_UNROLL for (uint k = 0; k < CPL; k += 4) {
            *reinterpret_cast<device float4 *>(dst + k) =
                float4(values[k], values[k + 1], values[k + 2], values[k + 3]);
        }
    } else if constexpr (CPL == 2) {
        *reinterpret_cast<device float2 *>(dst) = float2(values[0], values[1]);
    } else {
        DP_UNROLL for (uint k = 0; k < CPL; ++k) dst[k] = values[k];
    }
}

// Convolves `row_run` tokens starting at `first_row` (0..TOKENS-1) for one
// channel group (`q`, `k[p]`, or `v[p]`), writing token `t` to destination row
// `dst_offset + t * dst_stride`.
template <uint CPL, uint WIDTH>
inline void convolve_run(device const delta_product::Storage *projection, device const float *convolution,
    device const slab::Table<activation::Act> *window, delta_product::Slot slot, long piece_first, long piece_len,
    uint first_row, uint row_run, ulong channel_base, uint column, uint dst_offset, uint dst_stride,
    bool normalize, bool is_query, threadgroup float *tg_dst, uint tg_stride, device half *dev_hi,
    device half *dev_lo, device float *dev_f32, constant ulong *seismic_words) {
    const ulong channel = channel_base + ulong(column);
    float weights[DP_TAPS][CPL];
    DP_UNROLL for (uint c = 0; c < CPL; ++c) {
        DP_UNROLL for (uint tap = 0; tap < DP_TAPS; ++tap) {
            weights[tap][c] = convolution[(channel + c) * SEISMIC_CONVOLUTION_STRIDE_0
                + tap * SEISMIC_CONVOLUTION_STRIDE_1];
        }
    }
    const long local = piece_first - slot.lo + long(first_row);
    float inputs[DP_TAPS][CPL];
    DP_UNROLL for (uint tap = 0; tap < DP_TAPS - 1; ++tap) {
        if (long(first_row) < piece_len) {
            load_conv_input<CPL>(projection, window, slot, local + long(tap) - long(DP_TAPS - 1), channel,
                inputs[tap], seismic_words);
        } else {
            DP_UNROLL for (uint c = 0; c < CPL; ++c) inputs[tap][c] = 0.0f;
        }
    }
    const float epsilon = as_type<float>(uint(SEISMIC_PARAM_NORM_EPSILON));
    const float scale = is_query ? metal::rsqrt(float(DP_DK)) : 1.0f;
    for (uint i = 0; i < row_run; ++i) {
        const uint t = first_row + i;
        const uint dst_row = dst_offset + t * dst_stride;
        if (long(t) < piece_len) {
            load_conv_input<CPL>(projection, window, slot, local + long(i), channel, inputs[DP_TAPS - 1],
                seismic_words);
        } else {
            DP_UNROLL for (uint c = 0; c < CPL; ++c) inputs[DP_TAPS - 1][c] = 0.0f;
        }
        float values[CPL];
        float squares = 0.0f;
        DP_UNROLL for (uint c = 0; c < CPL; ++c) {
            float sum = weights[DP_TAPS - 1][c] * inputs[DP_TAPS - 1][c];
            DP_UNROLL for (uint tap = 0; tap < DP_TAPS - 1; ++tap) {
                sum = metal::fma(weights[tap][c], inputs[tap][c], sum);
            }
            values[c] = long(t) < piece_len ? sum / (1.0f + metal::exp(-sum)) : 0.0f;
            squares = metal::fma(values[c], values[c], squares);
        }
        DP_UNROLL for (uint tap = 0; tap < DP_TAPS - 1; ++tap) {
            DP_UNROLL for (uint c = 0; c < CPL; ++c) inputs[tap][c] = inputs[tap + 1][c];
        }
        if (normalize) {
            const float inverse = long(t) < piece_len ? metal::rsqrt(simd_sum(squares) + epsilon) * scale : 0.0f;
            DP_UNROLL for (uint c = 0; c < CPL; ++c) {
                values[c] *= inverse;
                if (tg_dst != nullptr) {
                    tg_dst[dst_row * tg_stride + column + c] = values[c];
                }
            }
            if (dev_hi != nullptr) {
                if (dev_lo != nullptr) {
                    store_half_split_cpl<CPL>(dev_hi + ulong(dst_row) * WIDTH + column,
                        dev_lo + ulong(dst_row) * WIDTH + column, values);
                } else {
                    store_half_cpl<CPL>(dev_hi + ulong(dst_row) * WIDTH + column, values);
                }
            }
        } else {
            store_float_cpl<CPL>(dev_f32 + ulong(dst_row) * WIDTH + column, values);
        }
    }
}

inline void solve_tb(threadgroup const float (&system)[PIECE_DIM][PIECE_DIM + 1], float b,
    device float *tb, uint lane16) {
    float x[PIECE_DIM];
    DP_UNROLL for (uint i = 0; i < PIECE_DIM; ++i) {
        float val = (i == lane16) ? 1.0f : 0.0f;
        DP_UNROLL for (uint k = 0; k < i; ++k) {
            val = metal::fma(-system[i][k], x[k], val);
        }
        x[i] = val;
    }
    DP_UNROLL for (uint i = 0; i < PIECE_DIM; ++i) {
        tb[i * PIECE_DIM + lane16] = x[i] * b;
    }
}

struct PrepareShared {
    float keys[PIECE_DIM][PREP_STRIDE];
    float queries[Q_ROWS][PREP_STRIDE];
    float kk[PIECE_DIM][PIECE_DIM];
    float qk[Q_ROWS][PIECE_DIM];
    float cumulative[GROUP][PIECE_DIM];
    float beta[GROUP][PIECE_DIM];
    float system[GROUP][PIECE_DIM][PIECE_DIM + 1];
};

// Scan threadgroup memory: F32 staged piece operands aliased with sequential
// fallback buffers (`delta_product::advance_rows`).
constant constexpr uint STAGE_FLOATS = 2u * PIECE_DIM * Q_STRIDE + PIECE_DIM * V_STRIDE
    + 2u * PIECE_DIM * PIECE_DIM + Layout::GATES_FLOATS;
constant constexpr uint SEQ_ROW_FLOATS = (1u + uint(DP_P)) * uint(DP_DK) + uint(DP_P) * ROWS + uint(DP_P) + 1u;
constant constexpr uint SEQ_SPAN = (STAGE_FLOATS / SEQ_ROW_FLOATS) < 8u
    ? (STAGE_FLOATS / SEQ_ROW_FLOATS) : 8u;
static_assert(SEQ_SPAN >= 1u, "sequential fallback span fits in StageBuf");

struct StageBuf {
    float q[PIECE_DIM * Q_STRIDE];
    float k[PIECE_DIM * Q_STRIDE];
    float v[PIECE_DIM * V_STRIDE];
    float tb[PIECE_DIM * PIECE_DIM];
    float d[PIECE_DIM * PIECE_DIM];
    float gates[Layout::GATES_FLOATS];
};

struct SeqBuf {
    float queries[SEQ_SPAN * DP_DK];
    float keys[SEQ_SPAN * DP_P * DP_DK];
    float values[SEQ_SPAN * DP_P * ROWS];
    float beta[SEQ_SPAN * DP_P];
    float decay[SEQ_SPAN];
};

union ScanShared {
    StageBuf stage;
    SeqBuf seq;
};

static_assert(sizeof(StageBuf) == 2u * 16u * (uint(DP_DK) + 8u) * 4u + 16u * (ROWS + 8u) * 4u + 2048u + 144u,
    "StageBuf matches recurrent.seismic shared memory formula");
static_assert(sizeof(SeqBuf) <= sizeof(StageBuf), "SeqBuf fits inside StageBuf");

inline void stage_piece_f32(threadgroup StageBuf &st, device uchar *pieces, uint global_piece,
    uint kh, uint head, uint block_row0, uint thread_index) {
    device half *ops = Layout::operands(pieces, global_piece, kh);
    device const uchar *rec = Layout::record(pieces, global_piece, head);
    {
        device const half *q_src = Layout::q_ptr(ops);
        constexpr uint Q_QUADS = (Q_ROWS * uint(DP_DK)) / 4u;
        constexpr uint ROW_QUADS = uint(DP_DK) / 4u;
        for (uint item = thread_index; item < Q_QUADS; item += THREADS) {
            const uint r = item / ROW_QUADS;
            const uint c = 4u * (item % ROW_QUADS);
            *reinterpret_cast<threadgroup float4 *>(st.q + r * Q_STRIDE + c) =
                float4(*reinterpret_cast<device const half4 *>(q_src + ulong(r) * DP_DK + c));
        }
    }
    {
        device const half *k_hi = Layout::k_hi_ptr(ops);
        device const half *k_lo = Layout::k_lo_ptr(ops);
        constexpr uint K_QUADS = (PIECE_DIM * uint(DP_DK)) / 4u;
        constexpr uint ROW_QUADS = uint(DP_DK) / 4u;
        for (uint item = thread_index; item < K_QUADS; item += THREADS) {
            const uint r = item / ROW_QUADS;
            const uint c = 4u * (item % ROW_QUADS);
            const ulong off = ulong(r) * DP_DK + c;
            const float4 hi = float4(*reinterpret_cast<device const half4 *>(k_hi + off));
            const float4 lo = float4(*reinterpret_cast<device const half4 *>(k_lo + off));
            *reinterpret_cast<threadgroup float4 *>(st.k + r * Q_STRIDE + c) = hi + lo;
        }
    }
    {
        device const float *v_src = reinterpret_cast<device const float *>(rec + Layout::RECORD_V) + block_row0;
        constexpr uint V_QUADS = (PIECE_DIM * ROWS) / 4u;
        constexpr uint ROW_QUADS = ROWS / 4u;
        for (uint item = thread_index; item < V_QUADS; item += THREADS) {
            const uint r = item / ROW_QUADS;
            const uint c = 4u * (item % ROW_QUADS);
            *reinterpret_cast<threadgroup float4 *>(st.v + r * V_STRIDE + c) =
                *reinterpret_cast<device const float4 *>(v_src + ulong(r) * DP_DV + c);
        }
    }
    {
        device const float4 *tb_src = reinterpret_cast<device const float4 *>(rec + Layout::RECORD_TB);
        device const float4 *d_src = reinterpret_cast<device const float4 *>(rec + Layout::RECORD_D);
        constexpr uint SQ_QUADS = (PIECE_DIM * PIECE_DIM) / 4u;
        for (uint item = thread_index; item < SQ_QUADS; item += THREADS) {
            reinterpret_cast<threadgroup float4 *>(st.tb)[item] = tb_src[item];
            reinterpret_cast<threadgroup float4 *>(st.d)[item] = d_src[item];
        }
    }
    {
        device const float4 *g_src = reinterpret_cast<device const float4 *>(rec + Layout::RECORD_GATES);
        constexpr uint G_QUADS = Layout::GATES_FLOATS / 4u;
        for (uint item = thread_index; item < G_QUADS; item += THREADS) {
            reinterpret_cast<threadgroup float4 *>(st.gates)[item] = g_src[item];
        }
    }
}

} // namespace dpc

kernel void delta_product_chunk_prepare(
    device const delta_product::Storage *projection [[buffer(SEISMIC_BUFFER_PROJECTION)]],
    device const float *convolution [[buffer(SEISMIC_BUFFER_CONVOLUTION)]],
    device const float *rate [[buffer(SEISMIC_BUFFER_RATE)]],
    device const float *time_bias [[buffer(SEISMIC_BUFFER_TIME_BIAS)]],
    device const int *segments [[buffer(SEISMIC_BUFFER_SEGMENTS)]],
    device const int *stop [[buffer(SEISMIC_BUFFER_STOP)]],
    device const int *previous_bank [[buffer(SEISMIC_BUFFER_PREVIOUS_BANK)]],
    device const int *previous_tape [[buffer(SEISMIC_BUFFER_PREVIOUS_TAPE)]],
    device const int *following_bank [[buffer(SEISMIC_BUFFER_FOLLOWING_BANK)]],
    SEISMIC_OUT_WINDOW_PARAM(window),
    device uchar *pieces [[buffer(SEISMIC_BUFFER_SCRATCH_PIECES)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup dpc::PrepareShared sh;

    uint remaining = group.x;
    delta_product::Slot slot;
    long piece_first = 0;
    long piece_len = 0;
    bool owned = false;
    for (ulong index = 0; index < SEISMIC_DIM_B && !owned; ++index) {
        const delta_product::Slot candidate = versions::slot_of(
            {segments, stop, previous_bank, previous_tape, following_bank}, index, seismic_words);
        const uint count = dpc::scratch_pieces(candidate);
        if (remaining < count) {
            slot = candidate;
            dpc::piece_of(candidate, remaining, piece_first, piece_len);
            owned = true;
        } else {
            remaining -= count;
        }
    }
    if (!owned) return;

    const uint global_piece = group.x;
    const uint kh = group.y;
    device half *ops = dpc::Layout::operands(pieces, global_piece, kh);
    const uint k_col = lane * dpc::DK_CPL;
    const uint v_col = lane * dpc::DV_CPL;

    // Main convolution pass: q (1 part), k[0..P-1] (P parts), v[0..P-1] for each member (P * GROUP parts).
    constexpr uint MAIN_PARTS = 1u + uint(DP_P) * (1u + dpc::GROUP);
    constexpr uint ROW_RUN = dpc::prepare_row_run(MAIN_PARTS);
    constexpr uint RUNS = dpc::TOKENS / ROW_RUN;
    for (uint item = simdgroup; item < MAIN_PARTS * RUNS; item += dpc::PREPARE_WARPS) {
        const uint part = item % MAIN_PARTS;
        const uint first_row = ROW_RUN * (item / MAIN_PARTS);
        if (part == 0u) {
            dpc::convolve_run<dpc::DK_CPL, uint(DP_DK)>(projection, convolution, window, slot, piece_first,
                piece_len, first_row, ROW_RUN, delta_product::q_channel(kh), k_col, 0u, 1u, true, true,
                &sh.queries[0][0], dpc::PREP_STRIDE, dpc::Layout::q_ptr(ops), nullptr, nullptr, seismic_words);
        } else if (part <= uint(DP_P)) {
            const uint p = part - 1u;
            dpc::convolve_run<dpc::DK_CPL, uint(DP_DK)>(projection, convolution, window, slot, piece_first,
                piece_len, first_row, ROW_RUN, delta_product::k_channel(p, kh), k_col, p, uint(DP_P), true, false,
                &sh.keys[0][0], dpc::PREP_STRIDE, dpc::Layout::k_hi_ptr(ops), dpc::Layout::k_lo_ptr(ops), nullptr,
                seismic_words);
        } else {
            const uint v_idx = part - 1u - uint(DP_P);
            const uint member = v_idx / uint(DP_P);
            const uint p = v_idx % uint(DP_P);
            const uint vh = dpc::member_head(kh, member, seismic_words);
            device float *v_dst = reinterpret_cast<device float *>(
                dpc::Layout::record(pieces, global_piece, vh) + dpc::Layout::RECORD_V);
            dpc::convolve_run<dpc::DV_CPL, uint(DP_DV)>(projection, convolution, window, slot, piece_first,
                piece_len, first_row, ROW_RUN, delta_product::v_channel(p, vh), v_col, p, uint(DP_P), false, false,
                nullptr, 0u, nullptr, nullptr, v_dst, seismic_words);
        }
    }

    // Zero padded rows (TOKENS..Q_ROWS-1 / TOKENS..15 for Q; ACTIVE_MAX..15 for K and V when P == 3).
    if constexpr (dpc::TOKENS < dpc::Q_ROWS) {
        for (uint idx = thread_index; idx < (dpc::Q_ROWS - dpc::TOKENS) * uint(DP_DK); idx += dpc::PREPARE_THREADS) {
            const uint r = dpc::TOKENS + idx / uint(DP_DK);
            const uint c = idx % uint(DP_DK);
            sh.queries[r][c] = 0.0f;
        }
    }
    if constexpr (dpc::TOKENS < dpc::PIECE_DIM) {
        device half *q_dst = dpc::Layout::q_ptr(ops);
        for (uint idx = thread_index; idx < (dpc::PIECE_DIM - dpc::TOKENS) * uint(DP_DK); idx += dpc::PREPARE_THREADS) {
            const uint r = dpc::TOKENS + idx / uint(DP_DK);
            const uint c = idx % uint(DP_DK);
            q_dst[ulong(r) * DP_DK + c] = half(0.0f);
        }
    }
    if constexpr (dpc::ACTIVE_MAX < dpc::PIECE_DIM) {
        device half *k_hi = dpc::Layout::k_hi_ptr(ops);
        device half *k_lo = dpc::Layout::k_lo_ptr(ops);
        for (uint idx = thread_index; idx < (dpc::PIECE_DIM - dpc::ACTIVE_MAX) * uint(DP_DK);
             idx += dpc::PREPARE_THREADS) {
            const uint r = dpc::ACTIVE_MAX + idx / uint(DP_DK);
            const uint c = idx % uint(DP_DK);
            sh.keys[r][c] = 0.0f;
            k_hi[ulong(r) * DP_DK + c] = half(0.0f);
            k_lo[ulong(r) * DP_DK + c] = half(0.0f);
        }
        DP_UNROLL for (uint member = 0; member < dpc::GROUP; ++member) {
            const uint vh = dpc::member_head(kh, member, seismic_words);
            device float *v_dst = reinterpret_cast<device float *>(
                dpc::Layout::record(pieces, global_piece, vh) + dpc::Layout::RECORD_V);
            for (uint idx = thread_index; idx < (dpc::PIECE_DIM - dpc::ACTIVE_MAX) * uint(DP_DV);
                 idx += dpc::PREPARE_THREADS) {
                const uint r = dpc::ACTIVE_MAX + idx / uint(DP_DV);
                const uint c = idx % uint(DP_DV);
                v_dst[ulong(r) * DP_DV + c] = 0.0f;
            }
        }
    }

    // Per-token clamped log decay prefix sum, broadcast to all P substeps of each token, and per-substep beta.
    if (simdgroup < (dpc::GROUP + 1u) / 2u) {
        const uint member = thread_index / dpc::PIECE_DIM;
        const uint lane16 = thread_index % dpc::PIECE_DIM;
        const float decay_min = as_type<float>(uint(SEISMIC_PARAM_DECAY_MIN));
        float log_decay = 0.0f;
        float b = 0.0f;
        if (member < dpc::GROUP) {
            const uint vh = dpc::member_head(kh, member, seismic_words);
            if (long(lane16) < piece_len) {
                log_decay = delta_product::log_decay_of(projection, rate, time_bias,
                    ulong(piece_first) + lane16, vh, decay_min, seismic_words);
            }
            if (lane16 < uint(piece_len) * uint(DP_P)) {
                b = delta_product::beta_of(projection, ulong(piece_first) + lane16 / uint(DP_P),
                    lane16 % uint(DP_P), vh, seismic_words);
            }
        }
        DP_UNROLL for (ushort offset = 1; offset < dpc::PIECE_DIM; offset <<= 1) {
            const float up = simd_shuffle_up(log_decay, offset);
            if (lane16 >= offset) log_decay += up;
        }
        const uint tok_lane = (lane16 < dpc::ACTIVE_MAX) ? (lane16 / uint(DP_P)) : (dpc::TOKENS - 1u);
        const float g_sub = simd_shuffle(log_decay, ushort((member & 1u) * dpc::PIECE_DIM + tok_lane));
        if (member < dpc::GROUP) {
            sh.cumulative[member][lane16] = g_sub;
            sh.beta[member][lane16] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute lower-triangle 8x8 tiles of K K^T (simdgroups 0..2) and needed tiles of Q K^T.
    constexpr uint QK_TILES = (DP_P == 1) ? 3u : 2u;
    if (simdgroup < 3u + QK_TILES) {
        const bool is_q = simdgroup >= 3u;
        const uint tile_id = is_q ? (simdgroup - 3u) : simdgroup;
        uint row_tile, col_tile;
        if (!is_q || DP_P == 1) {
            row_tile = (tile_id == 0u) ? 0u : 1u;
            col_tile = (tile_id == 2u) ? 1u : 0u;
        } else {
            row_tile = 0u;
            col_tile = tile_id;
        }
        threadgroup const float *left_base = (is_q ? &sh.queries[0][0] : &sh.keys[0][0])
            + (8u * row_tile) * dpc::PREP_STRIDE;
        threadgroup const float *right_base = &sh.keys[0][0] + (8u * col_tile) * dpc::PREP_STRIDE;
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        DP_UNROLL for (uint c = 0; c < dpc::DK_TILES; ++c) {
            simdgroup_float8x8 a_tile, b_tile;
            simdgroup_load(a_tile, left_base + 8u * c, dpc::PREP_STRIDE);
            simdgroup_load(b_tile, right_base + 8u * c, dpc::PREP_STRIDE, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, a_tile, b_tile, acc);
        }
        threadgroup float *dst = (is_q ? &sh.qk[0][0] : &sh.kk[0][0])
            + (8u * row_tile) * dpc::PIECE_DIM + 8u * col_tile;
        simdgroup_store(acc, dst, dpc::PIECE_DIM);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_index / dpc::PIECE_DIM;
    const uint s = thread_index % dpc::PIECE_DIM;
    const uint active_substeps = uint(piece_len) * uint(DP_P);
    const float key_dot = (s < t && t < active_substeps) ? sh.kk[t][s] : 0.0f;
    const bool q_valid = (long(t) < piece_len && s < (t + 1u) * uint(DP_P));
    const float query_dot = q_valid ? sh.qk[t][s] : 0.0f;

    DP_UNROLL for (uint member = 0; member < dpc::GROUP; ++member) {
        const uint vh = dpc::member_head(kh, member, seismic_words);
        device uchar *rec = dpc::Layout::record(pieces, global_piece, vh);
        const float gt_sub = sh.cumulative[member][t];
        const float gs_sub = sh.cumulative[member][s];
        const float k_decay = (s < t && t < active_substeps)
            ? ((s / uint(DP_P) < t / uint(DP_P)) ? metal::exp(gt_sub - gs_sub) : 1.0f)
            : 0.0f;
        sh.system[member][t][s] = (s < t && t < active_substeps) ? sh.beta[member][t] * k_decay * key_dot : 0.0f;

        float d_val = 0.0f;
        if (q_valid) {
            const float gt_tok = sh.cumulative[member][t * uint(DP_P)];
            const float q_decay = (s / uint(DP_P) < t) ? metal::exp(gt_tok - gs_sub) : 1.0f;
            d_val = q_decay * query_dot;
        }
        reinterpret_cast<device float *>(rec + dpc::Layout::RECORD_D)[t * dpc::PIECE_DIM + s] = d_val;

        if (thread_index < dpc::PIECE_DIM) {
            const float last = sh.cumulative[member][dpc::PIECE_DIM - 1u];
            device float *gates = reinterpret_cast<device float *>(rec + dpc::Layout::RECORD_GATES);
            gates[s] = metal::exp(gs_sub);
            gates[dpc::PIECE_DIM + s] = metal::exp(last - gs_sub);
            if (s == 0u) gates[2u * dpc::PIECE_DIM] = metal::exp(last);
            if (s < 3u) gates[2u * dpc::PIECE_DIM + 1u + s] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Solve Tb = (I + A)^-1 diag(beta) for all member value heads in parallel.
    const uint member = thread_index / dpc::PIECE_DIM;
    const uint lane16 = thread_index % dpc::PIECE_DIM;
    if (member < dpc::GROUP) {
        const uint vh = dpc::member_head(kh, member, seismic_words);
        device float *tb = reinterpret_cast<device float *>(
            dpc::Layout::record(pieces, global_piece, vh) + dpc::Layout::RECORD_TB);
        dpc::solve_tb(sh.system[member], sh.beta[member][lane16], tb, lane16);
    }
}

kernel void delta_product_chunk_scan(
    device const delta_product::Storage *projection [[buffer(SEISMIC_BUFFER_PROJECTION)]],
    device const float *convolution [[buffer(SEISMIC_BUFFER_CONVOLUTION)]],
    device const float *rate [[buffer(SEISMIC_BUFFER_RATE)]],
    device const float *time_bias [[buffer(SEISMIC_BUFFER_TIME_BIAS)]],
    device const int *segments [[buffer(SEISMIC_BUFFER_SEGMENTS)]],
    device const int *stop [[buffer(SEISMIC_BUFFER_STOP)]],
    device const int *previous_bank [[buffer(SEISMIC_BUFFER_PREVIOUS_BANK)]],
    device const int *previous_tape [[buffer(SEISMIC_BUFFER_PREVIOUS_TAPE)]],
    device const int *following_bank [[buffer(SEISMIC_BUFFER_FOLLOWING_BANK)]],
    SEISMIC_OUT_WINDOW_PARAM(window),
    SEISMIC_OUT_DELTA_PARAM(delta),
    SEISMIC_OUT_TAPE_PARAM(tape),
    device uchar *pieces [[buffer(SEISMIC_BUFFER_SCRATCH_PIECES)]],
    device delta_product::Storage *mixed [[buffer(SEISMIC_BUFFER_SCRATCH_MIXED)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane_index [[thread_index_in_simdgroup]]) {
    threadgroup dpc::ScanShared shared;

    const ulong head = group.y;
    const ulong slot = group.z;
    const ulong block_row0 = ulong(group.x) * dpc::ROWS;
    const ulong row0 = block_row0 + ulong(simdgroup) * 16ul;
    const ulong kh = delta_product::key_head(head, seismic_words);
    const delta_product::Slot geometry = versions::slot_of(
        {segments, stop, previous_bank, previous_tape, following_bank}, slot, seismic_words);
    if (geometry.lo == geometry.hi) return;
    const ulong source = geometry.source;
    const ulong target = geometry.target;

    if (group.x == 0) {
        delta_product::publish_window(projection, window, geometry, head, thread_index, dpc::THREADS, seismic_words);
    }

#define DPC_SEQUENTIAL(begin)                                                                               \
    delta_product::advance_rows<16, dpc::ROWS, dpc::SEQ_SPAN>(                                              \
        delta_product::Convolving{projection, window, convolution, geometry}, projection, rate, time_bias,  \
        delta, tape, mixed, geometry, begin, head, block_row0, row0, shared.seq.queries,                    \
        shared.seq.keys, shared.seq.values, shared.seq.beta, shared.seq.decay, thread_index, dpc::THREADS,  \
        simdgroup, lane_index, seismic_words)

    if (geometry.hi - geometry.lo <= DP_SEQUENTIAL_ROWS) {
        DPC_SEQUENTIAL(geometry.lo);
        return;
    }

    const ulong state_stride = SEISMIC_DELTA_STRIDE_2;
    const ulong lane_state = head * SEISMIC_DELTA_STRIDE_1 + row0 * state_stride;
    const element::Out<element::F32> published = versions::bank(delta, target, SEISMIC_DELTA_STRIDE_0,
        seismic_words).offset(lane_state);
    device const float *initial = versions::bank_view(delta, source, SEISMIC_DELTA_STRIDE_0, seismic_words)
        + lane_state;
    const uint first_global = dpc::first_piece(segments, stop, previous_bank, previous_tape, following_bank,
        slot, seismic_words);
    const ulong n_pieces = dpc::pieces_before(geometry);

    const ushort lane = ushort(lane_index);
    const ushort quad = lane / 4;
    const ushort row = (quad & 4) + ((lane / 2) % 4);
    const ushort column = (quad & 2) * 2 + (lane % 2) * 2;

    simdgroup_float8x8 state[2][dpc::DK_TILES];
    DP_UNROLL for (uint h = 0; h < 2; ++h) {
        DP_UNROLL for (uint c = 0; c < dpc::DK_TILES; ++c) {
            simdgroup_load(state[h][c], initial + 8 * h * state_stride + 8 * c, state_stride, ulong2(0), true);
        }
    }
    for (long entry = 0; entry < geometry.taped; ++entry) {
        device const float *tape_row = delta_product::tape_view(tape, source, entry, seismic_words);
        const float factor = tape_row[delta_product::tape_d(head)];
        DP_UNROLL for (uint c = 0; c < dpc::DK_TILES; ++c) {
            DP_UNROLL for (uint h = 0; h < 2; ++h) {
                state[h][c].thread_elements()[0] *= factor;
                state[h][c].thread_elements()[1] *= factor;
            }
        }
        DP_UNROLL for (uint p = 0; p < DP_P; ++p) {
            float2 innovation[2];
            DP_UNROLL for (uint h = 0; h < 2; ++h) {
                innovation[h] = float2(*reinterpret_cast<device const packed_float2 *>(
                    tape_row + delta_product::tape_u(p, head, row0 + 8 * h + column)));
            }
            DP_UNROLL for (uint c = 0; c < dpc::DK_TILES; ++c) {
                const float key_value = tape_row[delta_product::tape_k(p, kh, 8 * c + row)];
                DP_UNROLL for (uint h = 0; h < 2; ++h) {
                    state[h][c].thread_elements()[0] = metal::fma(innovation[h].x, key_value,
                        state[h][c].thread_elements()[0]);
                    state[h][c].thread_elements()[1] = metal::fma(innovation[h].y, key_value,
                        state[h][c].thread_elements()[1]);
                }
            }
        }
    }
    if (geometry.stop == 0) {
        DP_UNROLL for (uint h = 0; h < 2; ++h) {
            DP_UNROLL for (uint c = 0; c < dpc::DK_TILES; ++c) {
                published.put_tile(8 * h * state_stride + 8 * c, state[h][c], state_stride, true);
            }
        }
    }

    for (ulong piece = 0; piece < n_pieces; ++piece) {
        long first;
        long length;
        dpc::piece_of(geometry, piece, first, length);
        const uint global_piece = first_global + uint(piece);

        dpc::stage_piece_f32(shared.stage, pieces, global_piece, uint(kh), uint(head),
            uint(block_row0), thread_index);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // X = K S^T ([2][2] 8x8 tiles) and Y = Q S^T ([Q_TILES][2] 8x8 tiles).
        simdgroup_float8x8 removed[2][2];
        simdgroup_float8x8 output[dpc::Q_TILES][2];
        DP_UNROLL for (uint p = 0; p < 2; ++p) {
            DP_UNROLL for (uint h = 0; h < 2; ++h) {
                removed[p][h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        DP_UNROLL for (uint p = 0; p < dpc::Q_TILES; ++p) {
            DP_UNROLL for (uint h = 0; h < 2; ++h) {
                output[p][h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        DP_UNROLL for (uint c = 0; c < dpc::DK_TILES; ++c) {
            DP_UNROLL for (uint p = 0; p < 2; ++p) {
                simdgroup_float8x8 k_tile;
                const uint off = (8u * p) * dpc::Q_STRIDE + 8u * c;
                simdgroup_load(k_tile, shared.stage.k + off, dpc::Q_STRIDE);
                DP_UNROLL for (uint h = 0; h < 2; ++h) {
                    simdgroup_multiply_accumulate(removed[p][h], k_tile, state[h][c], removed[p][h]);
                }
            }
            DP_UNROLL for (uint p = 0; p < dpc::Q_TILES; ++p) {
                simdgroup_float8x8 q_tile;
                const uint off = (8u * p) * dpc::Q_STRIDE + 8u * c;
                simdgroup_load(q_tile, shared.stage.q + off, dpc::Q_STRIDE);
                DP_UNROLL for (uint h = 0; h < 2; ++h) {
                    simdgroup_multiply_accumulate(output[p][h], q_tile, state[h][c], output[p][h]);
                }
            }
        }

        // Z = V - diag(gamma_sub) X; Y <- diag(gamma_tok) Y.
        DP_UNROLL for (uint p = 0; p < 2; ++p) {
            const float g_sub = shared.stage.gates[8u * p + row];
            DP_UNROLL for (uint h = 0; h < 2; ++h) {
                simdgroup_float8x8 val;
                simdgroup_load(val, shared.stage.v + (8u * p) * dpc::V_STRIDE + simdgroup * 16u + 8u * h,
                    dpc::V_STRIDE);
                DP_UNROLL for (ushort e = 0; e < 2; ++e) {
                    removed[p][h].thread_elements()[e] = val.thread_elements()[e]
                        - removed[p][h].thread_elements()[e] * g_sub;
                }
            }
        }
        DP_UNROLL for (uint p = 0; p < dpc::Q_TILES; ++p) {
            const uint tok = 8u * p + row;
            const float g_tok = (tok < dpc::TOKENS) ? shared.stage.gates[tok * uint(DP_P)] : 0.0f;
            DP_UNROLL for (uint h = 0; h < 2; ++h) {
                DP_UNROLL for (ushort e = 0; e < 2; ++e) {
                    output[p][h].thread_elements()[e] *= g_tok;
                }
            }
        }

        // U = Tb Z.
        simdgroup_float8x8 update[2][2];
        DP_UNROLL for (uint p = 0; p < 2; ++p) {
            DP_UNROLL for (uint h = 0; h < 2; ++h) {
                update[p][h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        DP_UNROLL for (uint q = 0; q < 2; ++q) {
            DP_UNROLL for (uint p = 0; p < 2; ++p) {
                simdgroup_float8x8 tb_tile;
                simdgroup_load(tb_tile, shared.stage.tb + (8u * p) * dpc::PIECE_DIM + 8u * q, dpc::PIECE_DIM);
                DP_UNROLL for (uint h = 0; h < 2; ++h) {
                    simdgroup_multiply_accumulate(update[p][h], tb_tile, removed[q][h], update[p][h]);
                }
            }
        }

        // O = diag(gamma_tok) Y + D U.
        DP_UNROLL for (uint q = 0; q < 2; ++q) {
            DP_UNROLL for (uint p = 0; p < dpc::Q_TILES; ++p) {
                simdgroup_float8x8 d_tile;
                simdgroup_load(d_tile, shared.stage.d + (8u * p) * dpc::PIECE_DIM + 8u * q, dpc::PIECE_DIM);
                DP_UNROLL for (uint h = 0; h < 2; ++h) {
                    simdgroup_multiply_accumulate(output[p][h], d_tile, update[q][h], output[p][h]);
                }
            }
        }

        // Publish raw token outputs to `mixed`, rounded to A, staged through
        // this simdgroup's dead slice of `shared.stage.v` via `simdgroup_store`
        // (avoiding direct `thread_elements()` scattered device stores).
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *out_stage = shared.stage.v + simdgroup * 16u;
        DP_UNROLL for (uint p = 0; p < dpc::Q_TILES; ++p) {
            DP_UNROLL for (uint h = 0; h < 2; ++h) {
                simdgroup_store(output[p][h], out_stage + (8u * p) * dpc::V_STRIDE + 8u * h, dpc::V_STRIDE);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint item = lane_index; item < dpc::TOKENS * 8u; item += 32u) {
            const uint piece_tok = item >> 3u;
            if (long(piece_tok) >= length)
                continue;
            const uint col = (item & 7u) * 2u;
            threadgroup const float *src = out_stage + piece_tok * dpc::V_STRIDE + col;
            device delta_product::Storage *destination = mixed
                + delta_product::raw_index(ulong(first + long(piece_tok)), head, row0 + col);
            *reinterpret_cast<device activation::Act::packed2 *>(destination) =
                activation::Act::packed2(activation::Act::store2(float2(src[0], src[1])));
        }

        // Scale U by tail decay and update S^T <- factor * S^T + K^T (diag(tail) U).
        DP_UNROLL for (uint p = 0; p < 2; ++p) {
            const float tl = shared.stage.gates[dpc::PIECE_DIM + 8u * p + row];
            DP_UNROLL for (uint h = 0; h < 2; ++h) {
                update[p][h].thread_elements()[0] *= tl;
                update[p][h].thread_elements()[1] *= tl;
            }
        }
        const float factor = shared.stage.gates[2u * dpc::PIECE_DIM];
        DP_UNROLL for (uint c = 0; c < dpc::DK_TILES; ++c) {
            DP_UNROLL for (uint h = 0; h < 2; ++h) {
                state[h][c].thread_elements()[0] *= factor;
                state[h][c].thread_elements()[1] *= factor;
            }
            DP_UNROLL for (uint p = 0; p < 2; ++p) {
                simdgroup_float8x8 k_t;
                simdgroup_load(k_t, shared.stage.k + (8u * p) * dpc::Q_STRIDE + 8u * c, dpc::Q_STRIDE, ulong2(0), true);
                DP_UNROLL for (uint h = 0; h < 2; ++h) {
                    simdgroup_multiply_accumulate(state[h][c], k_t, update[p][h], state[h][c]);
                }
            }
        }

        if (piece + 1 == n_pieces) {
            DP_UNROLL for (uint h = 0; h < 2; ++h) {
                DP_UNROLL for (uint c = 0; c < dpc::DK_TILES; ++c) {
                    published.put_tile(8 * h * state_stride + 8 * c, state[h][c], state_stride, true);
                }
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Post-stop rows advance row-sequentially from the published state (recording tape).
    if (geometry.stop < geometry.hi - geometry.lo) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        DPC_SEQUENTIAL(geometry.lo + geometry.stop);
    }
#undef DPC_SEQUENTIAL
}

kernel void delta_product_chunk_gate(
    device const delta_product::Storage *projection [[buffer(SEISMIC_BUFFER_PROJECTION)]],
    device const uchar *recurrent_norm [[buffer(SEISMIC_BUFFER_RECURRENT_NORM)]],
    device const int *segments [[buffer(SEISMIC_BUFFER_SEGMENTS)]],
    SEISMIC_RESULT_0_PARAM(gated),
    device const delta_product::Storage *mixed [[buffer(SEISMIC_BUFFER_SCRATCH_MIXED)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint item [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    delta_product::gate_row(mixed, versions::covered_end(segments, seismic_words), projection,
        recurrent_norm, element::Out<activation::Act>(gated), item / uint(DP_NV), item % uint(DP_NV),
        lane, seismic_words);
}
