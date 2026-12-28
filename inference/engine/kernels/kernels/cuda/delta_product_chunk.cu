// delta_product_chunk (prefill row classes): Gated DeltaProduct in the
// chunked WY form over pieces of `TOKENS = 16 / P` tokens (`<= 16` Householder
// substeps per piece), reusing tensor-core m16n8k16 split-f16 accumulation
// over rectangular `[DV, DK]` state tiles, then GateBeforeNorm output gating.

#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/recurrent/delta_product.cuh"

namespace dp_chunk {

using delta_product::Act;
using delta_product::C;
using delta_product::DK;
using delta_product::DV;
using delta_product::NK;
using delta_product::NV;
using delta_product::P;
using delta_product::u16;
using delta_product::u32;
using delta_product::u64;
using delta_product::u8;

constexpr int PIECE = 16;
constexpr int TOKENS = PIECE / P;
constexpr int GROUP = NV / NK;
constexpr int CPL_K = DK / 32;
constexpr int CPL_V = DV / 32;
constexpr int PREPARE_THREADS = 256;
constexpr int PREPARE_WARPS = PREPARE_THREADS / 32;
// Prepare vectors per token: q (1), k[0..P] (P), v[member, 0..P] (GROUP * P).
constexpr int PARTS = 1 + P + GROUP * P;

__host__ __device__ constexpr int prepare_row_run() {
    int best = TOKENS;
    for (int run = TOKENS; run >= 1; --run) {
        if (TOKENS % run != 0) continue;
        const int runs = PARTS * (TOKENS / run);
        const int rows = (runs + PREPARE_WARPS - 1) / PREPARE_WARPS * run;
        const int best_runs = PARTS * (TOKENS / best);
        if (rows < (best_runs + PREPARE_WARPS - 1) / PREPARE_WARPS * best) best = run;
    }
    return best;
}
constexpr int ROW_RUN = prepare_row_run();
constexpr int RUNS = TOKENS / ROW_RUN;

static_assert(NV % NK == 0 && DK % 32 == 0 && DV % 32 == 0, "chunk geometry");
static_assert(P >= 1 && P <= 4 && TOKENS >= 4, "P in 1..=4");
static_assert(PIECE * PIECE == PREPARE_THREADS, "one prepare thread per (t, s) pair");
static_assert(GROUP <= 8, "prepare static shared memory holds up to eight value heads per key head");

// Key-head operand rows: f16 [16][3 * DK] = q | k | k_low.
constexpr int OPERAND_WIDTH = 3 * DK;
constexpr int QUERIES = 0;
constexpr int KEYS = DK;
constexpr int KEYS_LOW = 2 * DK;
constexpr u64 OPERAND_BYTES = static_cast<u64>(NK) * PIECE * OPERAND_WIDTH * 2;

// Value-head piece record: f16 v [16][DV], f16 Tb [16][16], f16 D [16][16],
// f32 gates [gamma[16], tail[16], last, 3 pad].
constexpr u64 RECORD_V = 0;
constexpr u64 RECORD_TB = static_cast<u64>(PIECE) * DV * 2;
constexpr u64 RECORD_D = RECORD_TB + PIECE * PIECE * 2;
constexpr u64 RECORD_GATES = RECORD_D + PIECE * PIECE * 2;
constexpr int GATES = 2 * PIECE + 4;
constexpr u64 RECORD_BYTES = RECORD_GATES + GATES * 4;
constexpr u64 PIECE_BYTES = OPERAND_BYTES + static_cast<u64>(NV) * RECORD_BYTES;
static_assert(RECORD_BYTES % 16 == 0 && OPERAND_BYTES % 16 == 0, "16-byte scratch records");
static_assert(RECORD_BYTES <= static_cast<u64>(64) * DV + 2304, "fits declared pieces scratch");

constexpr int STAGES = 3;

struct Piece {
    int first;
    int count;
};

__device__ __forceinline__ int pieces_before(const delta_product::Slot &slot) {
    return (slot.stop + TOKENS - 1) / TOKENS;
}

__device__ __forceinline__ Piece piece_of(const delta_product::Slot &slot, int index) {
    const int first = index * TOKENS;
    return Piece{slot.lo + first, min(TOKENS, slot.stop - first)};
}

__device__ __forceinline__ int scratch_pieces(const delta_product::Slot &slot) {
    return slot.hi - slot.lo <= delta_product::SEQUENTIAL_ROWS ? 0 : pieces_before(slot);
}

__device__ __forceinline__ int first_piece(const delta_product::Inputs &in, u64 slot_index) {
    int total = 0;
    for (u64 slot = 0; slot < slot_index; ++slot) total += scratch_pieces(delta_product::slot_of(in, slot));
    return total;
}

__device__ __forceinline__ int member_head(const delta_product::Inputs &in, int key_head, int member) {
    return in.grouped ? key_head * GROUP + member : key_head + member * NK;
}

__device__ __forceinline__ u8 *record(u8 *pieces, int piece, int head) {
    return pieces + static_cast<u64>(piece) * PIECE_BYTES + OPERAND_BYTES +
           static_cast<u64>(head) * RECORD_BYTES;
}

__device__ __forceinline__ u8 *operands_of(u8 *pieces, int piece, int key_head) {
    return pieces + static_cast<u64>(piece) * PIECE_BYTES +
           static_cast<u64>(key_head) * PIECE * OPERAND_WIDTH * 2;
}

template <int N>
__device__ __forceinline__ void convolution_input(const delta_product::Inputs &in, const delta_product::Slot &slot,
                                                  int position, int channel, float (&out)[N]) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    if (position < 0) {
        const element::Stored<Act> w =
            delta_product::window_at(in, slot.source, slot.taped + C - 1 + position, channel);
        delta_product::load_span<Act, N, false, true>(w.bytes(0), 0, out);
    } else {
        delta_product::load_span<Act, N, false, true>(
            in.projection, static_cast<u64>(slot.lo + position) * SEISMIC_PROJECTION_STRIDE_0 + channel, out);
    }
}

template <int N>
__device__ __forceinline__ void load_conv_weights(const delta_product::Inputs &in, int channel,
                                                  float (&weights)[C][N]) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
#pragma unroll
    for (int c = 0; c < N; ++c) {
        const float *w_row = in.convolution + static_cast<u64>(channel + c) * SEISMIC_CONVOLUTION_STRIDE_0;
        if (SEISMIC_CONVOLUTION_STRIDE_1 == 1) {
            float taps[C];
            delta_product::load_f32_span_ptr<C>(w_row, taps);
#pragma unroll
            for (int tap = 0; tap < C; ++tap) weights[tap][c] = taps[tap];
        } else {
#pragma unroll
            for (int tap = 0; tap < C; ++tap)
                weights[tap][c] = w_row[static_cast<u64>(tap) * SEISMIC_CONVOLUTION_STRIDE_1];
        }
    }
}

__device__ __forceinline__ u32 pack(float lo, float hi) { return seismic_pack_f16x2(lo, hi); }

struct Split {
    u32 high;
    u32 low;
};

__device__ __forceinline__ Split split(float first, float second) {
    const u32 high = pack(first, second);
    const float2 rounded = seismic_unpack_f16x2(high);
    return Split{high, pack(first - rounded.x, second - rounded.y)};
}

__device__ __forceinline__ void split_tiles(const float (&left)[4], const float (&right)[4],
                                            u32 (&high)[4], u32 (&low)[4]) {
    const Split parts[4] = {split(left[0], left[1]), split(left[2], left[3]),
                            split(right[0], right[1]), split(right[2], right[3])};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        high[i] = parts[i].high;
        low[i] = parts[i].low;
    }
}

template <class E>
__device__ __forceinline__ void store_row8(u8 *base, u64 index, const float (&values)[8]) {
    if constexpr (E::bytes == 4) {
        float4 *out = reinterpret_cast<float4 *>(base + index * 4);
        out[0] = make_float4(values[0], values[1], values[2], values[3]);
        out[1] = make_float4(values[4], values[5], values[6], values[7]);
    } else {
        u32 words[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) words[k] = E::pack2(values[2 * k], values[2 * k + 1]);
        *reinterpret_cast<uint4 *>(base + index * 2) = make_uint4(words[0], words[1], words[2], words[3]);
    }
}

template <int N>
__device__ __forceinline__ void store_f16_span(u16 *dst, const float (&values)[N]) {
    if constexpr (N % 8 == 0) {
        if ((reinterpret_cast<u64>(dst) & 15u) == 0) {
            uint4 *out = reinterpret_cast<uint4 *>(dst);
#pragma unroll
            for (int k = 0; k < N / 8; ++k) {
                out[k] = make_uint4(pack(values[8 * k + 0], values[8 * k + 1]),
                                    pack(values[8 * k + 2], values[8 * k + 3]),
                                    pack(values[8 * k + 4], values[8 * k + 5]),
                                    pack(values[8 * k + 6], values[8 * k + 7]));
            }
            return;
        }
    }
    if constexpr (N % 4 == 0) {
        if ((reinterpret_cast<u64>(dst) & 7u) == 0) {
            uint2 *out = reinterpret_cast<uint2 *>(dst);
#pragma unroll
            for (int k = 0; k < N / 4; ++k) {
                out[k] = make_uint2(pack(values[4 * k + 0], values[4 * k + 1]),
                                    pack(values[4 * k + 2], values[4 * k + 3]));
            }
            return;
        }
    }
    if constexpr (N % 2 == 0) {
        if ((reinterpret_cast<u64>(dst) & 3u) == 0) {
            u32 *out = reinterpret_cast<u32 *>(dst);
#pragma unroll
            for (int k = 0; k < N / 2; ++k) out[k] = pack(values[2 * k], values[2 * k + 1]);
            return;
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) dst[i] = seismic_f32_to_f16(values[i]);
}

template <int N>
__device__ __forceinline__ void store_f16_split_span(u16 *dst_high, u16 *dst_low, const float (&values)[N]) {
    if constexpr (N % 8 == 0) {
        if (((reinterpret_cast<u64>(dst_high) | reinterpret_cast<u64>(dst_low)) & 15u) == 0) {
            uint4 *out_high = reinterpret_cast<uint4 *>(dst_high);
            uint4 *out_low = reinterpret_cast<uint4 *>(dst_low);
#pragma unroll
            for (int k = 0; k < N / 8; ++k) {
                const Split s0 = split(values[8 * k + 0], values[8 * k + 1]);
                const Split s1 = split(values[8 * k + 2], values[8 * k + 3]);
                const Split s2 = split(values[8 * k + 4], values[8 * k + 5]);
                const Split s3 = split(values[8 * k + 6], values[8 * k + 7]);
                out_high[k] = make_uint4(s0.high, s1.high, s2.high, s3.high);
                out_low[k] = make_uint4(s0.low, s1.low, s2.low, s3.low);
            }
            return;
        }
    }
    if constexpr (N % 4 == 0) {
        if (((reinterpret_cast<u64>(dst_high) | reinterpret_cast<u64>(dst_low)) & 7u) == 0) {
            uint2 *out_high = reinterpret_cast<uint2 *>(dst_high);
            uint2 *out_low = reinterpret_cast<uint2 *>(dst_low);
#pragma unroll
            for (int k = 0; k < N / 4; ++k) {
                const Split s0 = split(values[4 * k + 0], values[4 * k + 1]);
                const Split s1 = split(values[4 * k + 2], values[4 * k + 3]);
                out_high[k] = make_uint2(s0.high, s1.high);
                out_low[k] = make_uint2(s0.low, s1.low);
            }
            return;
        }
    }
    if constexpr (N % 2 == 0) {
        if (((reinterpret_cast<u64>(dst_high) | reinterpret_cast<u64>(dst_low)) & 3u) == 0) {
            u32 *out_high = reinterpret_cast<u32 *>(dst_high);
            u32 *out_low = reinterpret_cast<u32 *>(dst_low);
#pragma unroll
            for (int k = 0; k < N / 2; ++k) {
                const Split s = split(values[2 * k], values[2 * k + 1]);
                out_high[k] = s.high;
                out_low[k] = s.low;
            }
            return;
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const u16 high = seismic_f32_to_f16(values[i]);
        dst_high[i] = high;
        dst_low[i] = seismic_f32_to_f16(values[i] - seismic_f16_to_f32(high));
    }
}

// L1: one block per (piece, key head).
__device__ __forceinline__ void prepare(const delta_product::Inputs &in, u8 *pieces) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    const int key_head = blockIdx.y;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    int remaining = blockIdx.x;
    delta_product::Slot slot{};
    Piece piece{0, 0};
    bool owned = false;
    for (u64 index = 0; index < SEISMIC_DIM_B && !owned; ++index) {
        const delta_product::Slot candidate = delta_product::slot_of(in, index);
        const int count = scratch_pieces(candidate);
        if (remaining < count) {
            slot = candidate;
            piece = piece_of(candidate, remaining);
            owned = true;
        } else {
            remaining -= count;
        }
    }
    if (!owned) return;
    const int n = piece.count;
    const int m = n * P;

    __shared__ float queries[TOKENS][DK + 1];
    __shared__ float keys[PIECE][DK + 1];
    __shared__ float beta[GROUP][PIECE];
    __shared__ float cumulative[GROUP][PIECE];
    __shared__ float system[GROUP][PIECE][PIECE + 1];

    // Convolve q, k[0..P-1], and v[member, 0..P-1].
    u16 *operands = reinterpret_cast<u16 *>(operands_of(pieces, blockIdx.x, key_head));
    const float q_scale = rsqrtf(static_cast<float>(DK));
    for (int item = warp; item < PARTS * RUNS; item += PREPARE_WARPS) {
        const int part = item % PARTS;
        const int first = ROW_RUN * (item / PARTS);
        const int local = piece.first - slot.lo + first;
        if (part <= P) {
            const bool is_query = part == 0;
            const int p = part - 1;
            const int column = lane * CPL_K;
            const int channel = (is_query ? key_head * DK : NK * DK + (p * NK + key_head) * DK) + column;
            float weights[C][CPL_K];
            load_conv_weights<CPL_K>(in, channel, weights);
            float inputs[C][CPL_K];
#pragma unroll
            for (int tap = 0; tap < C - 1; ++tap) {
                if (first < n) {
                    convolution_input<CPL_K>(in, slot, local + tap - (C - 1), channel, inputs[tap]);
                } else {
#pragma unroll
                    for (int c = 0; c < CPL_K; ++c) inputs[tap][c] = 0.0f;
                }
            }
            const float scale = is_query ? q_scale : 1.0f;
#pragma unroll
            for (int i = 0; i < ROW_RUN; ++i) {
                const int t = first + i;
                if (t < n) {
                    convolution_input<CPL_K>(in, slot, local + i, channel, inputs[C - 1]);
                } else {
#pragma unroll
                    for (int c = 0; c < CPL_K; ++c) inputs[C - 1][c] = 0.0f;
                }
                float values[CPL_K];
                float squares = 0.0f;
#pragma unroll
                for (int c = 0; c < CPL_K; ++c) {
                    float sum = weights[C - 1][c] * inputs[C - 1][c];
#pragma unroll
                    for (int tap = 0; tap < C - 1; ++tap) sum = __fmaf_rn(weights[tap][c], inputs[tap][c], sum);
                    values[c] = t < n ? sum / (1.0f + expf(-sum)) : 0.0f;
                    squares = __fmaf_rn(values[c], values[c], squares);
                }
#pragma unroll
                for (int tap = 0; tap < C - 1; ++tap)
#pragma unroll
                    for (int c = 0; c < CPL_K; ++c) inputs[tap][c] = inputs[tap + 1][c];
                const float inverse =
                    t < n ? rsqrtf(seismic_warp_sum_f32(squares) + in.epsilon) * scale : 0.0f;
#pragma unroll
                for (int c = 0; c < CPL_K; ++c) values[c] *= inverse;
                if (is_query) {
#pragma unroll
                    for (int c = 0; c < CPL_K; ++c) queries[t][column + c] = values[c];
                    store_f16_span<CPL_K>(operands + t * OPERAND_WIDTH + QUERIES + column, values);
                } else {
                    const int sub = t * P + p;
#pragma unroll
                    for (int c = 0; c < CPL_K; ++c) keys[sub][column + c] = values[c];
                    store_f16_split_span<CPL_K>(operands + sub * OPERAND_WIDTH + KEYS + column,
                                                operands + sub * OPERAND_WIDTH + KEYS_LOW + column, values);
                }
            }
            if (first + ROW_RUN == TOKENS) {
                float zeros[CPL_K] = {};
                if (is_query) {
                    for (int t = TOKENS; t < PIECE; ++t) {
                        store_f16_span<CPL_K>(operands + t * OPERAND_WIDTH + QUERIES + column, zeros);
                    }
                } else if (p == 0) {
                    for (int sub = TOKENS * P; sub < PIECE; ++sub) {
#pragma unroll
                        for (int c = 0; c < CPL_K; ++c) keys[sub][column + c] = 0.0f;
                        store_f16_split_span<CPL_K>(operands + sub * OPERAND_WIDTH + KEYS + column,
                                                    operands + sub * OPERAND_WIDTH + KEYS_LOW + column, zeros);
                    }
                }
            }
        } else {
            const int v_idx = part - 1 - P;
            const int member = v_idx / P;
            const int p = v_idx % P;
            const int vh = member_head(in, key_head, member);
            const int column = lane * CPL_V;
            const int channel = (1 + P) * NK * DK + (p * NV + vh) * DV + column;
            float weights[C][CPL_V];
            load_conv_weights<CPL_V>(in, channel, weights);
            float inputs[C][CPL_V];
#pragma unroll
            for (int tap = 0; tap < C - 1; ++tap) {
                if (first < n) {
                    convolution_input<CPL_V>(in, slot, local + tap - (C - 1), channel, inputs[tap]);
                } else {
#pragma unroll
                    for (int c = 0; c < CPL_V; ++c) inputs[tap][c] = 0.0f;
                }
            }
            u16 *v_dst = reinterpret_cast<u16 *>(record(pieces, blockIdx.x, vh) + RECORD_V);
#pragma unroll
            for (int i = 0; i < ROW_RUN; ++i) {
                const int t = first + i;
                if (t < n) {
                    convolution_input<CPL_V>(in, slot, local + i, channel, inputs[C - 1]);
                } else {
#pragma unroll
                    for (int c = 0; c < CPL_V; ++c) inputs[C - 1][c] = 0.0f;
                }
                float values[CPL_V];
#pragma unroll
                for (int c = 0; c < CPL_V; ++c) {
                    float sum = weights[C - 1][c] * inputs[C - 1][c];
#pragma unroll
                    for (int tap = 0; tap < C - 1; ++tap) sum = __fmaf_rn(weights[tap][c], inputs[tap][c], sum);
                    values[c] = t < n ? sum / (1.0f + expf(-sum)) : 0.0f;
                }
#pragma unroll
                for (int tap = 0; tap < C - 1; ++tap)
#pragma unroll
                    for (int c = 0; c < CPL_V; ++c) inputs[tap][c] = inputs[tap + 1][c];
                const int sub = t * P + p;
                store_f16_span<CPL_V>(v_dst + sub * DV + column, values);
            }
            if (p == 0 && first + ROW_RUN == TOKENS) {
                float zeros[CPL_V] = {};
                for (int sub = TOKENS * P; sub < PIECE; ++sub) {
                    store_f16_span<CPL_V>(v_dst + sub * DV + column, zeros);
                }
            }
        }
    }

    // Per-substep log decays (token decay on p == 0, 0 on p > 0) and beta.
    if (threadIdx.x / 32 < (GROUP + 1) / 2) {
        const int member = threadIdx.x / PIECE;
        const int sub = threadIdx.x % PIECE;
        float g = 0.0f, b = 0.0f;
        if (member < GROUP && sub < m) {
            const int tok = sub / P;
            const int p = sub % P;
            const int vh = member_head(in, key_head, member);
            const int row = piece.first + tok;
            b = delta_product::beta(in, row, vh, p);
            if (p == 0) g = delta_product::log_decay(in, row, vh);
        }
#pragma unroll
        for (int offset = 1; offset < PIECE; offset <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, g, offset, PIECE);
            if (sub >= offset) g += up;
        }
        if (member < GROUP) {
            cumulative[member][sub] = g;
            beta[member][sub] = b;
        }
    }
    __syncthreads();

    // K K^T (substep t > substep s) and Q K^T (token t, substep s <= t * P + P - 1).
    {
        const int t = threadIdx.x / PIECE;
        const int s = threadIdx.x % PIECE;
        float kk[2] = {0.0f, 0.0f};
        if (s < t && t < m) {
#pragma unroll 8
            for (int c = 0; c < DK; c += 2) {
#pragma unroll
                for (int h = 0; h < 2; ++h) kk[h] = __fmaf_rn(keys[t][c + h], keys[s][c + h], kk[h]);
            }
        }
        const bool valid_d = (t < n) && (s < (t + 1) * P);
        float qk[2] = {0.0f, 0.0f};
        if (valid_d) {
#pragma unroll 8
            for (int c = 0; c < DK; c += 2) {
#pragma unroll
                for (int h = 0; h < 2; ++h) qk[h] = __fmaf_rn(queries[t][c + h], keys[s][c + h], qk[h]);
            }
        }
        const float key_dot = kk[0] + kk[1];
        const float query_dot = qk[0] + qk[1];
#pragma unroll
        for (int member = 0; member < GROUP; ++member) {
            const float *G = cumulative[member];
            const float decay_a = (s < t && t < m) ? expf(G[t] - G[s]) : 0.0f;
            system[member][t][s] = (s < t && t < m) ? beta[member][t] * decay_a * key_dot : 0.0f;
            u8 *out = record(pieces, blockIdx.x, member_head(in, key_head, member));
            const float decay_d = valid_d ? (s < t * P ? expf(G[t * P] - G[s]) : 1.0f) : 0.0f;
            reinterpret_cast<u16 *>(out + RECORD_D)[t * PIECE + s] =
                seismic_f32_to_f16(valid_d ? decay_d * query_dot : 0.0f);
            if (threadIdx.x < PIECE) {
                const float last = G[PIECE - 1];
                float *gates = reinterpret_cast<float *>(out + RECORD_GATES);
                gates[s] = expf(G[s]);
                gates[PIECE + s] = expf(last - G[s]);
                if (s == 0) gates[2 * PIECE] = expf(last);
            }
        }
    }
    __syncthreads();

    // Tb = (I + A)^-1 diag(beta) by forward substitution.
    const int member = threadIdx.x / PIECE;
    const int lane16 = threadIdx.x % PIECE;
    if (member < GROUP) {
        u16 *tb = reinterpret_cast<u16 *>(record(pieces, blockIdx.x, member_head(in, key_head, member)) + RECORD_TB);
        float x[PIECE];
#pragma unroll
        for (int i = 0; i < PIECE; ++i) {
            float value = i == lane16 ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < i; ++k) value = __fmaf_rn(-system[member][i][k], x[k], value);
            x[i] = value;
        }
        const float b = beta[member][lane16];
#pragma unroll
        for (int i = 0; i < PIECE; ++i) tb[i * PIECE + lane16] = seismic_f32_to_f16(x[i] * b);
    }
}

template <unsigned ROWS>
struct Stage {
    static constexpr int QK_PITCH = OPERAND_WIDTH + 8;
    static constexpr int V_PITCH = ROWS + 8;
    u16 qk[PIECE * QK_PITCH];
    u16 v[PIECE * V_PITCH];
    u16 td[2 * PIECE * PIECE];
    float gates[GATES];
};

template <unsigned ROWS>
__device__ __forceinline__ void stage_piece(Stage<ROWS> &stage, u8 *pieces, int piece, int key_head, int head,
                                            int row0) {
    constexpr int QK_PITCH = Stage<ROWS>::QK_PITCH;
    constexpr int V_PITCH = Stage<ROWS>::V_PITCH;
    constexpr int SCAN_THREADS = ROWS * 2;
    const u8 *qk = operands_of(pieces, piece, key_head);
    const u8 *rec_bytes = record(pieces, piece, head);
    constexpr int QK_CHUNKS = PIECE * OPERAND_WIDTH * 2 / 16;
    constexpr int V_CHUNKS = PIECE * ROWS * 2 / 16;
    constexpr int TD_CHUNKS = 2 * PIECE * PIECE * 2 / 16;
    constexpr int GATE_CHUNKS = GATES * 4 / 16;
    for (int index = threadIdx.x; index < QK_CHUNKS + V_CHUNKS + TD_CHUNKS + GATE_CHUNKS;
         index += SCAN_THREADS) {
        if (index < QK_CHUNKS) {
            const int t = index / (OPERAND_WIDTH / 8);
            const int c = 8 * (index % (OPERAND_WIDTH / 8));
            seismic_cp_async_16(stage.qk + t * QK_PITCH + c, qk + (t * OPERAND_WIDTH + c) * 2);
        } else if (index < QK_CHUNKS + V_CHUNKS) {
            const int local = index - QK_CHUNKS;
            const int t = local / (ROWS / 8);
            const int c = 8 * (local % (ROWS / 8));
            seismic_cp_async_16(stage.v + t * V_PITCH + c,
                                rec_bytes + RECORD_V + (static_cast<u64>(t) * DV + row0 + c) * 2);
        } else if (index < QK_CHUNKS + V_CHUNKS + TD_CHUNKS) {
            const int local = index - QK_CHUNKS - V_CHUNKS;
            seismic_cp_async_16(stage.td + 8 * local, rec_bytes + RECORD_TB + 16 * local);
        } else {
            const int local = index - QK_CHUNKS - V_CHUNKS - TD_CHUNKS;
            seismic_cp_async_16(stage.gates + 4 * local, rec_bytes + RECORD_GATES + 16 * local);
        }
    }
}

// L2: one block per (ROWS state rows, value head, slot).
template <unsigned ROWS>
__device__ __forceinline__ void scan(const delta_product::Inputs &in, u8 *pieces, u8 *mixed) {
    using Staged = Stage<ROWS>;
    constexpr int QK_PITCH = Staged::QK_PITCH;
    constexpr int V_PITCH = Staged::V_PITCH;
    static_assert(ROWS % 16 == 0 && DV % ROWS == 0, "chunk scan geometry");
    static_assert(sizeof(Staged) == 96 * DK + 32 * ROWS + 1680, "the declaration's shared_bytes");
    static_assert(sizeof(delta_product::SequentialShared<ROWS>) <= STAGES * sizeof(Staged),
                  "the sequential advance fits the stage ring");
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    const int head = blockIdx.y;
    const int row0 = blockIdx.x * ROWS;
    const u64 slot_index = blockIdx.z;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int g = lane / 4;
    const int t4 = lane % 4;
    const int warp_row = row0 + 16 * warp;
    auto mixed_at = [&](int row, int state_row) { return delta_product::raw_index(row, head, state_row); };
    const delta_product::Slot slot = delta_product::slot_of(in, slot_index);
    if (slot.lo == slot.hi) return;
    delta_product::publish_window(in, slot, head * gridDim.x + blockIdx.x, NV * gridDim.x);
    extern __shared__ __align__(16) unsigned char scan_shared[];
    auto &sequential = *reinterpret_cast<delta_product::SequentialShared<ROWS> *>(scan_shared);
    if (slot.hi - slot.lo <= delta_product::SEQUENTIAL_ROWS) {
        delta_product::WarpRows<16> rows;
        delta_product::load_version<16>(in, slot, head, warp_row, rows);
        delta_product::advance_rows<16, ROWS>(in, slot, slot.lo, head, row0, warp_row, rows, mixed, sequential);
        return;
    }
    const int key_head = delta_product::key_head(in, head);

    // The warp's 16 state rows as accumulators: tile j holds
    // S[warp_row + g, warp_row + g + 8][key columns 8j + 2t4, +1].
    float state[DK / 8][4];
    auto state_view_at = [&](int bank, int e) {
        return delta_product::state_row_view(in, bank, head, warp_row + g + 8 * (e / 2));
    };
    auto state_at = [&](int bank, int e) {
        return delta_product::state_row(in, bank, head, warp_row + g + 8 * (e / 2));
    };
    {
        const element::Stored<element::F32> upper = state_view_at(slot.source, 0);
        const element::Stored<element::F32> lower = state_view_at(slot.source, 2);
#pragma unroll
        for (int j = 0; j < DK / 8; ++j) {
            float top[2], bottom[2];
            upper.span(8 * j + 2 * t4, top);
            lower.span(8 * j + 2 * t4, bottom);
            state[j][0] = top[0];
            state[j][1] = top[1];
            state[j][2] = bottom[0];
            state[j][3] = bottom[1];
        }
        for (int entry = 0; entry < slot.taped; ++entry) {
            const element::Stored<element::F32> row = delta_product::tape_row_view(in, slot.source, entry);
            const float factor = row.at(delta_product::TAPE_D + head);
#pragma unroll
            for (int j = 0; j < DK / 8; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) state[j][e] *= factor;
#pragma unroll
            for (int p = 0; p < P; ++p) {
                const float u[2] = {row.at(delta_product::TAPE_U + (p * NV + head) * DV + warp_row + g),
                                    row.at(delta_product::TAPE_U + (p * NV + head) * DV + warp_row + g + 8)};
                const u64 k = delta_product::TAPE_K + (p * NK + key_head) * DK;
#pragma unroll
                for (int j = 0; j < DK / 8; ++j) {
                    float pair[2];
                    delta_product::load_f32_span<2>(row, k + 8 * j + 2 * t4, pair);
#pragma unroll
                    for (int e = 0; e < 4; ++e) state[j][e] = __fmaf_rn(u[e / 2], pair[e & 1], state[j][e]);
                }
            }
        }
    }
    auto publish = [&]() {
        const element::Out<element::F32> upper = state_at(slot.target, 0);
        const element::Out<element::F32> lower = state_at(slot.target, 2);
#pragma unroll
        for (int j = 0; j < DK / 8; ++j) {
            upper.put2(8 * j + 2 * t4, state[j][0], state[j][1]);
            lower.put2(8 * j + 2 * t4, state[j][2], state[j][3]);
        }
    };
    if (slot.stop == 0) publish();

    Staged *stages = reinterpret_cast<Staged *>(scan_shared);
    float (*transpose)[17] =
        reinterpret_cast<float (*)[17]>(scan_shared + STAGES * sizeof(Staged)) + 16 * warp;
    const int count = pieces_before(slot);
    const int first = first_piece(in, slot_index);
#pragma unroll
    for (int ahead = 0; ahead < STAGES - 1; ++ahead) {
        if (ahead < count) stage_piece<ROWS>(stages[ahead], pieces, first + ahead, key_head, head, row0);
        seismic_cp_async_commit();
    }
    for (int local = 0; local < count; ++local) {
        const Piece piece = piece_of(slot, local);
        const Staged &stage = stages[local % STAGES];
        const int ahead = local + STAGES - 1;
        if (ahead < count)
            stage_piece<ROWS>(stages[ahead % STAGES], pieces, first + ahead, key_head, head, row0);
        seismic_cp_async_commit();
        seismic_cp_async_wait<STAGES - 1>();
        __syncthreads();
        const u16 *queries = stage.qk + QUERIES;
        const u16 *keys = stage.qk + KEYS;
        const u16 *keys_low = stage.qk + KEYS_LOW;

        // X^T = S K^T and Y^T = S Q^T.
        float removed[2][4] = {}, removed_low[2][4] = {}, removed_key_low[2][4] = {};
        float output[2][4] = {};
#pragma unroll
        for (int step = 0; step < DK / 16; ++step) {
            u32 a[4], a_low[4];
            split_tiles(state[2 * step], state[2 * step + 1], a, a_low);
            const int t = (lane % 8) + 8 * (lane / 16);
            const int c = 16 * step + 8 * ((lane / 8) % 2);
            u32 kb[4], qb[4], lb[4];
            seismic_ldmatrix_x4(kb, keys + t * QK_PITCH + c);
            seismic_ldmatrix_x4(qb, queries + t * QK_PITCH + c);
            seismic_ldmatrix_x4(lb, keys_low + t * QK_PITCH + c);
            const u32 k0[2] = {kb[0], kb[1]}, k1[2] = {kb[2], kb[3]};
            const u32 l0[2] = {lb[0], lb[1]}, l1[2] = {lb[2], lb[3]};
            const u32 q0[2] = {qb[0], qb[1]}, q1[2] = {qb[2], qb[3]};
            seismic_mma_m16n8k16_f16(removed[0], a, k0);
            seismic_mma_m16n8k16_f16(removed[1], a, k1);
            seismic_mma_m16n8k16_f16(output[0], a, q0);
            seismic_mma_m16n8k16_f16(output[1], a, q1);
            seismic_mma_m16n8k16_f16(removed_low[0], a_low, k0);
            seismic_mma_m16n8k16_f16(removed_low[1], a_low, k1);
            seismic_mma_m16n8k16_f16(removed_key_low[0], a, l0);
            seismic_mma_m16n8k16_f16(removed_key_low[1], a, l1);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) removed[j][e] += removed_low[j][e] + removed_key_low[j][e];

        // Z^T = V^T - X^T diag(gamma_sub); U^T = Z^T Tb^T;
        // O^T = Y^T diag(gamma_tok) + U^T D^T.
        const int local_row = 16 * warp + g;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int idx = 8 * j + 2 * t4 + (e & 1);
                const int r = local_row + 8 * (e / 2);
                const float v = seismic_f16_to_f32(stage.v[idx * V_PITCH + r]);
                removed[j][e] = v - removed[j][e] * stage.gates[idx];
                const float gamma_q = idx < TOKENS ? stage.gates[idx * P] : 0.0f;
                output[j][e] *= gamma_q;
            }
        }
        u32 za[4], za_low[4];
        split_tiles(removed[0], removed[1], za, za_low);
        float update[2][4] = {};
        const u32 *td = reinterpret_cast<const u32 *>(stage.td);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const u32 tb[2] = {td[((8 * j + g) * PIECE + 2 * t4) / 2],
                               td[((8 * j + g) * PIECE + 2 * t4 + 8) / 2]};
            seismic_mma_m16n8k16_f16(update[j], za, tb);
            seismic_mma_m16n8k16_f16(update[j], za_low, tb);
        }
        const u32 ua[4] = {pack(update[0][0], update[0][1]), pack(update[0][2], update[0][3]),
                           pack(update[1][0], update[1][1]), pack(update[1][2], update[1][3])};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const u32 d[2] = {td[(PIECE * PIECE + (8 * j + g) * PIECE + 2 * t4) / 2],
                              td[(PIECE * PIECE + (8 * j + g) * PIECE + 2 * t4 + 8) / 2]};
            seismic_mma_m16n8k16_f16(output[j], ua, d);
#pragma unroll
            for (int e = 0; e < 4; ++e)
                transpose[8 * j + 2 * t4 + (e & 1)][g + 8 * (e / 2)] = output[j][e];
        }
        __syncwarp();
        {
            const int t = lane / 2;
            if (t < piece.count) {
                float values[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) values[k] = transpose[t][8 * (lane % 2) + k];
                store_row8<Act>(mixed, mixed_at(piece.first + t, warp_row + 8 * (lane % 2)), values);
            }
        }

        // S <- exp(G_last) * S + (U diag(tail))^T K.
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) update[j][e] *= stage.gates[PIECE + 8 * j + 2 * t4 + (e & 1)];
        u32 wa[4], wa_low[4];
        split_tiles(update[0], update[1], wa, wa_low);
        const float factor = stage.gates[2 * PIECE];
#pragma unroll
        for (int pair = 0; pair < DK / 16; ++pair) {
            const int t = (lane % 8) + 8 * ((lane / 8) % 2);
            const int c = 16 * pair + 8 * (lane / 16);
            u32 kb[4], lb[4];
            seismic_ldmatrix_x4_trans(kb, keys + t * QK_PITCH + c);
            seismic_ldmatrix_x4_trans(lb, keys_low + t * QK_PITCH + c);
            const u32 k0[2] = {kb[0], kb[1]}, k1[2] = {kb[2], kb[3]};
            const u32 l0[2] = {lb[0], lb[1]}, l1[2] = {lb[2], lb[3]};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                state[2 * pair][e] *= factor;
                state[2 * pair + 1][e] *= factor;
            }
            seismic_mma_m16n8k16_f16(state[2 * pair], wa, k0);
            seismic_mma_m16n8k16_f16(state[2 * pair + 1], wa, k1);
            seismic_mma_m16n8k16_f16(state[2 * pair], wa_low, k0);
            seismic_mma_m16n8k16_f16(state[2 * pair + 1], wa_low, k1);
            seismic_mma_m16n8k16_f16(state[2 * pair], wa, l0);
            seismic_mma_m16n8k16_f16(state[2 * pair + 1], wa, l1);
        }
        __syncthreads();
    }
    if (count > 0) publish();
    if (slot.stop < slot.hi - slot.lo) {
        seismic_cp_async_wait<0>();
        __syncthreads();
        delta_product::WarpRows<16> rows;
        delta_product::load_rows<16>(in, slot.target, head, warp_row, rows);
        delta_product::advance_rows<16, ROWS>(in, slot, slot.lo + slot.stop, head, row0, warp_row, rows, mixed,
                                              sequential);
    }
}

}  // namespace dp_chunk

#ifdef SEISMIC_FORMING_DELTA_PRODUCT_CHUNK_PREPARE
__global__ void delta_product_chunk_prepare(SEISMIC_KERNEL_PARAMS) {
    const delta_product::Inputs in = DELTA_PRODUCT_INPUTS();
    dp_chunk::prepare(in, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PIECES));
}
#endif

#ifdef SEISMIC_FORMING_DELTA_PRODUCT_CHUNK_SCAN
template <unsigned ROWS>
__global__ void delta_product_chunk_scan(SEISMIC_KERNEL_PARAMS) {
    const delta_product::Inputs in = DELTA_PRODUCT_INPUTS();
    dp_chunk::scan<ROWS>(in, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PIECES),
                         SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_MIXED));
}
#endif

#ifdef SEISMIC_FORMING_DELTA_PRODUCT_CHUNK_GATE
extern "C" __global__ void delta_product_chunk_gate(SEISMIC_KERNEL_PARAMS) {
    const delta_product::Inputs in = DELTA_PRODUCT_INPUTS();
    delta_product::gate_row<ELEMENT_OF(SEISMIC_RECURRENT_NORM)>(
        in, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_MIXED), SEISMIC_PTR(SEISMIC_BUFFER_RECURRENT_NORM),
        element::word_f32(SEISMIC_PARAM_EPSILON), SEISMIC_RESULT_0_OUT, blockIdx.x);
}
#endif
