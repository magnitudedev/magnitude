// indexer_score on CUDA (contract and portable body in indexer.seismic), as
// Metal's (`metal/indexer_score.metal`):
//
// A block of 256 threads per (256 scores, row). Each warp first scans the
// row's spans 32 at a time (`indexer::warp_span_row`) to get the listed row
// count and each lane's key-plane row for ordinal j = 256 x + t. A tile
// holding some of the row's listed rows then prepares the row's H query heads
// into shared memory (padded by 4 floats per head so cross-head lane reads are
// bank-conflict-free), a warp per head (8 heads at a time): widened to F32,
// RMS-normalized with the query norm when NQ = 1, rotated at the row's
// coordinates (`rotary::layout`, exchanging through the head's own shared
// row) and rounded with the indexer's trained rounding, as `indexer_keys`
// prepares a key. Head weights are loaded directly into per-lane registers.
// When all H prepared heads and the 8 warp key buffers fit in 48 KiB of shared
// memory, every head is prepared once and each warp scores its 32 ordinals one
// key at a time (each lane owning ceil(H / 32) heads). Wider shapes tile H in
// power-of-two chunks HEAD_TILE fitting 48 KiB, splitting each head across
// 32 / HEAD_TILE lanes (100% warp utilization) and accumulating across tiles
// before scaling. Every score past the list is -inf.
//
// Dynamic extents, strides and parameters read `seismic_words`.

#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"
#include "lib/core/head.cuh"
#include "lib/core/rotary.cuh"
#include "lib/core/rounding.cuh"
#include "lib/indexer/indexer.cuh"
#include <seismic/slab.cuh>

namespace score {

typedef unsigned int u32;
typedef unsigned long long u64;
typedef activation::Act Act;

constexpr int W = 2 * SEISMIC_DIM_P + SEISMIC_DIM_S;
constexpr int W4 = W / 4;
constexpr int E = W / 32;
constexpr int H = SEISMIC_DIM_H;
constexpr int Q_STRIDE = W + 4;
constexpr int SMEM_BUDGET_FLOATS = SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP / 4;
constexpr bool SINGLE_TILE = (H * Q_STRIDE + 8 * W) <= SMEM_BUDGET_FLOATS;
constexpr bool PAIRED_KEYS = SINGLE_TILE && (H * Q_STRIDE + 16 * W) <= SMEM_BUDGET_FLOATS;
constexpr int K_BUF_PER_WARP = PAIRED_KEYS ? 2 : 1;

__host__ __device__ constexpr int select_head_tile() {
    if (SINGLE_TILE) return H;
    const int max_heads = (SMEM_BUDGET_FLOATS - 8 * W) / Q_STRIDE;
    if (max_heads >= 32) return 32;
    if (max_heads >= 16) return 16;
    if (max_heads >= 8) return 8;
    if (max_heads >= 4) return 4;
    if (max_heads >= 2) return 2;
    return 1;
}

constexpr int HEAD_TILE = select_head_tile();
constexpr int HEADS_PER_LANE = (H + 31) / 32;
constexpr int LANES_PER_HEAD = SINGLE_TILE ? 1 : 32 / HEAD_TILE;

// Multi-row verify path (`indexer_score_rows`, M in 2..=VERIFY_ROWS): each CTA
// scores 32 key ordinals for one row `blockIdx.y`, staging up to 32 keys in
// shared memory (or 8 per-warp keys when 32 * W + Q_STRIDE exceeds budget).
constexpr int ROW_K_BUF = (32 * W + Q_STRIDE) <= SMEM_BUDGET_FLOATS ? 32 : 8;
constexpr bool ROW_SINGLE_TILE = (H * Q_STRIDE + ROW_K_BUF * W) <= SMEM_BUDGET_FLOATS;

__host__ __device__ constexpr int select_row_head_tile() {
    if (ROW_SINGLE_TILE) return H;
    const int max_heads = (SMEM_BUDGET_FLOATS - ROW_K_BUF * W) / Q_STRIDE;
    if (max_heads >= 32) return 32;
    if (max_heads >= 16) return 16;
    if (max_heads >= 8) return 8;
    if (max_heads >= 4) return 4;
    if (max_heads >= 2) return 2;
    return 1;
}

constexpr int ROW_HEAD_TILE = select_row_head_tile();
constexpr int ROW_LANES_PER_HEAD = ROW_SINGLE_TILE ? 1 : 32 / ROW_HEAD_TILE;
// Register-resident multi-query path (`ROW_REG_Q`): when H <= 32, W <= 128,
// ROW_K_BUF == 32, and `prepared` holds at least 256 floats (reused as
// warp_partial[8][32]), distribute the H heads across the 8 warps (4 heads per
// warp, 8 sub-lanes per head, D_PER_LANE = W / 8 <= 16 floats in registers).
// Eliminates all LDS.128 reloads of Q across the 32 keys (64 -> 4 LDS.128/key,
// 16x less shared-memory traffic, 0 stack spills).
constexpr bool ROW_REG_Q = ROW_SINGLE_TILE && ROW_K_BUF == 32 && H <= 32 && W <= 128 && (H * Q_STRIDE >= 256);

static_assert(W % 32 == 0, "indexer head width must be a multiple of 32");
static_assert(H >= 1 && H <= 64, "indexer head count must be in 1..=64");
static_assert(HEAD_TILE >= 1 && (HEAD_TILE * Q_STRIDE + K_BUF_PER_WARP * 8 * W) <= SMEM_BUDGET_FLOATS,
              "indexer_score tile must fit in device shared memory");
static_assert(SINGLE_TILE || (32 % HEAD_TILE == 0), "HEAD_TILE must divide warp size");
static_assert(ROW_HEAD_TILE >= 1 && (ROW_HEAD_TILE * Q_STRIDE + ROW_K_BUF * W) <= SMEM_BUDGET_FLOATS,
              "indexer_score_rows tile must fit in device shared memory");
static_assert(ROW_SINGLE_TILE || (32 % ROW_HEAD_TILE == 0), "ROW_HEAD_TILE must divide warp size");

typedef ROTARY_ENTRY_LAYOUT(W) query_layout;

struct QueryHeads {
    const element::u8 *query;
    u64 first, head_stride, column_stride;
    const float *norm;
    u64 norm_stride;
    float epsilon;
    rounding::Rounding trained;
    rotary::table table;

    __device__ __forceinline__ void prepare(int head, float *prepared_head, int lane) const {
        float x[E];
#pragma unroll
        for (int i = 0; i < E; ++i)
            x[i] = element::at<Act>(query, first + static_cast<u64>(head) * head_stride +
                                               static_cast<u64>(lane * E + i) * column_stride);
        if constexpr (SEISMIC_DIM_NQ != 0) {
            head::rms_norm(x, norm, norm_stride, epsilon, lane);
            rounding::hold_lanes<Act>(x, trained);
        }
        query_layout::rotate(x, table, prepared_head, lane);
        rounding::hold_lanes<Act>(x, trained);
        rounding::round_lanes<E>(x, trained);
#pragma unroll
        for (int i = 0; i < E; ++i) prepared_head[lane * E + i] = x[i];
    }
};

#define SCORE_QUERY_HEADS(row)                                                                                       \
    score::QueryHeads {                                                                                              \
        SEISMIC_PTR(SEISMIC_BUFFER_QUERY), (row) * SEISMIC_QUERY_STRIDE_0, SEISMIC_QUERY_STRIDE_1,                   \
            SEISMIC_QUERY_STRIDE_2, reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_QUERY_NORM)),         \
            SEISMIC_QUERY_NORM_STRIDE_1, element::word_f32(SEISMIC_PARAM_EPSILON),                                   \
            rounding::of(SEISMIC_PARAM_BLOCK, SEISMIC_PARAM_ELEMENT, SEISMIC_PARAM_ROUNDING_SCALE,                   \
                         SEISMIC_PARAM_AMAX_FLOOR),                                                                  \
            ROTARY_ENTRY_TABLE(reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_COORDINATES)) +              \
                                   (row) * SEISMIC_COORDINATES_STRIDE_0,                                             \
                               SEISMIC_COORDINATES_STRIDE_1)                                                         \
    }

constexpr int SPREAD_HEADS = H <= 4 ? 4 : 8;
constexpr int WARP_ROWS = 16 / SPREAD_HEADS;
constexpr int BLOCK_ROWS = 8 * WARP_ROWS;
constexpr int STAGE_KEYS = 32;
constexpr int KEY_STRIDE = W + 8;
constexpr int STAGE_VALUES = STAGE_KEYS * KEY_STRIDE;
constexpr int STAGE_LOADS = STAGE_KEYS * W4 / 256;
constexpr int FRAGMENTS = STAGE_KEYS / 8;
constexpr int DEPTHS = W / 16;

struct KeyStages {
    const u32 *keys;
    u64 slab_rows;
    indexer::AscendingRows rows;
    u64 listed;
    float4 ahead[STAGE_LOADS];

    __device__ __forceinline__ void load(u64 first, int thread) {
#pragma unroll
        for (int i = 0; i < STAGE_LOADS; ++i) {
            const int at = i * 256 + thread;
            const u64 ordinal = first + at / W4;
            ahead[i] = ordinal < listed
                           ? reinterpret_cast<const float4 *>(slab::row(keys, static_cast<u64>(rows.row(ordinal)),
                                                                        slab_rows, W * sizeof(float)))[at % W4]
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    __device__ __forceinline__ void store(unsigned short *stage, int thread) const {
#pragma unroll
        for (int i = 0; i < STAGE_LOADS; ++i) {
            const int at = i * 256 + thread;
            *reinterpret_cast<uint2 *>(stage + at / W4 * KEY_STRIDE + at % W4 * 4) =
                make_uint2(seismic_pack_bf16x2(ahead[i].x, ahead[i].y), seismic_pack_bf16x2(ahead[i].z, ahead[i].w));
        }
    }
};

__device__ __forceinline__ float spread_head_sum(const float (&acc)[FRAGMENTS][4], int column, float weight, int lane) {
    const bool odd = (lane & 4) != 0, high = (lane & 8) != 0;
    float pair[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float even_keys = fmaxf(acc[2 * i][column], 0.0f) * weight;
        const float odd_keys = fmaxf(acc[2 * i + 1][column], 0.0f) * weight;
        pair[i] = (odd ? odd_keys : even_keys) + __shfl_xor_sync(0xffffffffu, odd ? even_keys : odd_keys, 4);
    }
    float sum = (high ? pair[1] : pair[0]) + __shfl_xor_sync(0xffffffffu, high ? pair[0] : pair[1], 8);
    if constexpr (SPREAD_HEADS == 8) sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    return sum;
}

} // namespace score

extern "C" __global__ void indexer_score(SEISMIC_KERNEL_PARAMS) {
    using namespace score;
    // Shared memory layout (all dynamic, bounded by `SMEM_BUDGET_FLOATS`):
    //   prepared[HEAD_TILE][Q_STRIDE]  (Q_STRIDE = W + 4, 16-byte aligned, conflict-free across heads)
    //   k_buf[8][W]                    (per-warp coalesced key staging buffer, 16-byte aligned)
    //   k_buf_1[8][W]                  (second per-warp key buffer when `PAIRED_KEYS`)
    extern __shared__ float smem[];
    float *prepared = smem;
    float *k_buf = prepared + HEAD_TILE * Q_STRIDE;

    const u64 row = blockIdx.y;
    const u64 n = SEISMIC_DIM_N;
    const u64 r = SEISMIC_DIM_R;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int *row_spans = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_SPANS)) + row * SEISMIC_SPANS_STRIDE_0;
    const u64 span_stride = SEISMIC_SPANS_STRIDE_1;
    const u64 bound_stride = SEISMIC_SPANS_STRIDE_2;
    const u64 ordinal = static_cast<u64>(blockIdx.x) * 256 + threadIdx.x;
    // The row's listed rows (those of its spans, at most N scored) and each
    // lane's key-plane row.
    int at = -1;
    u64 listed = indexer::warp_span_row(row_spans, r, span_stride, bound_stride, ordinal, lane, at);
    listed = listed < n ? listed : n;
    const element::Out<element::F32> out = SEISMIC_RESULT_0_OUT.offset(row * SEISMIC_RESULT_0_STRIDE_0);
    const u64 out_stride = SEISMIC_RESULT_0_STRIDE_1;
    const float neg_inf = -__int_as_float(0x7f800000);
    if (static_cast<u64>(blockIdx.x) * 256 >= listed) {
        if (ordinal < n) out.put(ordinal * out_stride, neg_inf);
        return;
    }

    const QueryHeads queries = SCORE_QUERY_HEADS(row);

    const u64 warp_base = static_cast<u64>(blockIdx.x) * 256 + static_cast<u64>(warp) * 32;
    const int warp_keys = warp_base < listed ? static_cast<int>(listed - warp_base < 32 ? listed - warp_base : 32) : 0;
    const u32 *keys = reinterpret_cast<const u32 *>(SEISMIC_PTR(SEISMIC_BUFFER_KEYS));
    const float scale = element::word_f32(SEISMIC_PARAM_SCALE);
    float *k_warp = k_buf + warp * W;

    if constexpr (SINGLE_TILE) {
        for (int head = warp; head < H; head += 8) queries.prepare(head, prepared + head * Q_STRIDE, lane);
        __syncthreads();

        // Load each lane's head weight(s) directly into registers.
        float w[HEADS_PER_LANE];
#pragma unroll
        for (int p = 0; p < HEADS_PER_LANE; ++p) {
            const int head = p * 32 + lane;
            if constexpr (SEISMIC_DIM_HW != 0) {
                const element::u8 *head_weights = SEISMIC_PTR(SEISMIC_BUFFER_HEAD_WEIGHTS);
                w[p] = head < H
                           ? element::at<Act>(head_weights,
                                              row * SEISMIC_HEAD_WEIGHTS_STRIDE_0 +
                                                  static_cast<u64>(head) * SEISMIC_HEAD_WEIGHTS_STRIDE_1)
                           : 0.0f;
            } else {
                w[p] = 1.0f;
            }
        }

        float my_score = neg_inf;
        int j = 0;
        if constexpr (PAIRED_KEYS) {
            // Read each prepared query vector once for two keys, without
            // changing either dot's FMA order or warp reduction.
            float *second = k_buf + 8 * W + warp * W;
            for (; j + 1 < warp_keys; j += 2) {
                const int at0 = __shfl_sync(0xffffffffu, at, j);
                const int at1 = __shfl_sync(0xffffffffu, at, j + 1);
                const auto *k0 = reinterpret_cast<const float4 *>(
                    slab::row(keys, static_cast<u64>(at0), SEISMIC_PARAM_SLAB_ROWS, W * sizeof(float)));
                const auto *k1 = reinterpret_cast<const float4 *>(
                    slab::row(keys, static_cast<u64>(at1), SEISMIC_PARAM_SLAB_ROWS, W * sizeof(float)));
#pragma unroll
                for (int c = lane; c < W4; c += 32) {
                    reinterpret_cast<float4 *>(k_warp)[c] = k0[c];
                    reinterpret_cast<float4 *>(second)[c] = k1[c];
                }
                __syncwarp();

                float dot0[HEADS_PER_LANE], dot1[HEADS_PER_LANE];
#pragma unroll
                for (int p = 0; p < HEADS_PER_LANE; ++p) {
                    dot0[p] = 0.0f;
                    dot1[p] = 0.0f;
                }
                for (int column = 0; column < W; column += 4) {
                    const float4 a = *reinterpret_cast<const float4 *>(k_warp + column);
                    const float4 b = *reinterpret_cast<const float4 *>(second + column);
#pragma unroll
                    for (int p = 0; p < HEADS_PER_LANE; ++p) {
                        const int head = p * 32 + lane;
                        if (head < H) {
                            const float4 q = *reinterpret_cast<const float4 *>(prepared + head * Q_STRIDE + column);
                            dot0[p] = __fmaf_rn(q.x, a.x, dot0[p]);
                            dot0[p] = __fmaf_rn(q.y, a.y, dot0[p]);
                            dot0[p] = __fmaf_rn(q.z, a.z, dot0[p]);
                            dot0[p] = __fmaf_rn(q.w, a.w, dot0[p]);
                            dot1[p] = __fmaf_rn(q.x, b.x, dot1[p]);
                            dot1[p] = __fmaf_rn(q.y, b.y, dot1[p]);
                            dot1[p] = __fmaf_rn(q.z, b.z, dot1[p]);
                            dot1[p] = __fmaf_rn(q.w, b.w, dot1[p]);
                        }
                    }
                }
                float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
                for (int p = 0; p < HEADS_PER_LANE; ++p) {
                    const int head = p * 32 + lane;
                    if (head < H) {
                        v0 += fmaxf(dot0[p], 0.0f) * w[p];
                        v1 += fmaxf(dot1[p], 0.0f) * w[p];
                    }
                }
                const float total0 = seismic_warp_sum_f32(v0);
                const float total1 = seismic_warp_sum_f32(v1);
                if (lane == j) my_score = scale * total0;
                if (lane == j + 1) my_score = scale * total1;
                __syncwarp();
            }
        }
        for (; j < warp_keys; ++j) {
            const int key_row = __shfl_sync(0xffffffffu, at, j);
            const float *k = reinterpret_cast<const float *>(
                slab::row(keys, static_cast<u64>(key_row), SEISMIC_PARAM_SLAB_ROWS, W * sizeof(float)));
#pragma unroll
            for (int c = lane; c < W4; c += 32)
                reinterpret_cast<float4 *>(k_warp)[c] = reinterpret_cast<const float4 *>(k)[c];
            __syncwarp();

            float dot[HEADS_PER_LANE];
#pragma unroll
            for (int p = 0; p < HEADS_PER_LANE; ++p) dot[p] = 0.0f;
            for (int column = 0; column < W; column += 4) {
                const float4 kx = *reinterpret_cast<const float4 *>(k_warp + column);
#pragma unroll
                for (int p = 0; p < HEADS_PER_LANE; ++p) {
                    const int head = p * 32 + lane;
                    if (head < H) {
                        const float4 q = *reinterpret_cast<const float4 *>(prepared + head * Q_STRIDE + column);
                        float d = dot[p];
                        d = __fmaf_rn(q.x, kx.x, d);
                        d = __fmaf_rn(q.y, kx.y, d);
                        d = __fmaf_rn(q.z, kx.z, d);
                        d = __fmaf_rn(q.w, kx.w, d);
                        dot[p] = d;
                    }
                }
            }
            float val = 0.0f;
#pragma unroll
            for (int p = 0; p < HEADS_PER_LANE; ++p) {
                const int head = p * 32 + lane;
                if (head < H) val += fmaxf(dot[p], 0.0f) * w[p];
            }
            const float total = seismic_warp_sum_f32(val);
            if (lane == j) my_score = scale * total;
            __syncwarp();
        }
        if (ordinal < n) out.put(ordinal * out_stride, my_score);
    } else {
        // Head-tiled path: tile H query heads in chunks of HEAD_TILE so shared
        // memory stays <= 48 KiB. Within each tile, each warp splits every head
        // across LANES_PER_HEAD = 32 / HEAD_TILE lanes (100% warp utilization;
        // local_head = lane % HEAD_TILE, sub_lane = lane / HEAD_TILE gives
        // conflict-free prepared reads and broadcast k_warp reads).
        const int local_head = lane & (HEAD_TILE - 1);
        const int sub_lane = lane / HEAD_TILE;
        const float *prepared_local = prepared + local_head * Q_STRIDE;
        float my_score = lane < warp_keys ? 0.0f : neg_inf;

        for (int h0 = 0; h0 < H; h0 += HEAD_TILE) {
            const int tile_heads = (H - h0) < HEAD_TILE ? (H - h0) : HEAD_TILE;
            for (int lh = warp; lh < tile_heads; lh += 8) queries.prepare(h0 + lh, prepared + lh * Q_STRIDE, lane);
            __syncthreads();

            const int head = h0 + local_head;
            float w_local = 1.0f;
            if constexpr (SEISMIC_DIM_HW != 0) {
                if (sub_lane == 0 && head < H) {
                    const element::u8 *head_weights = SEISMIC_PTR(SEISMIC_BUFFER_HEAD_WEIGHTS);
                    w_local = element::at<Act>(
                        head_weights,
                        row * SEISMIC_HEAD_WEIGHTS_STRIDE_0 + static_cast<u64>(head) * SEISMIC_HEAD_WEIGHTS_STRIDE_1);
                }
            }

            for (int j = 0; j < warp_keys; ++j) {
                const int key_row = __shfl_sync(0xffffffffu, at, j);
                const float *k = reinterpret_cast<const float *>(
                    slab::row(keys, static_cast<u64>(key_row), SEISMIC_PARAM_SLAB_ROWS, W * sizeof(float)));
#pragma unroll
                for (int c = lane; c < W4; c += 32)
                    reinterpret_cast<float4 *>(k_warp)[c] = reinterpret_cast<const float4 *>(k)[c];
                __syncwarp();

                float dot = 0.0f;
                if (head < H) {
                    for (int c4 = sub_lane; c4 < W4; c4 += LANES_PER_HEAD) {
                        const int column = c4 * 4;
                        const float4 kx = *reinterpret_cast<const float4 *>(k_warp + column);
                        const float4 q = *reinterpret_cast<const float4 *>(prepared_local + column);
                        dot = __fmaf_rn(q.x, kx.x, dot);
                        dot = __fmaf_rn(q.y, kx.y, dot);
                        dot = __fmaf_rn(q.z, kx.z, dot);
                        dot = __fmaf_rn(q.w, kx.w, dot);
                    }
                }
#pragma unroll
                for (int offset = 16; offset >= HEAD_TILE; offset >>= 1)
                    dot += __shfl_xor_sync(0xffffffffu, dot, offset);

                const float val = (sub_lane == 0 && head < H) ? fmaxf(dot, 0.0f) * w_local : 0.0f;
                const float tile_sum = seismic_warp_sum_f32(val);
                if (lane == j) my_score += tile_sum;
                __syncwarp();
            }

            if (h0 + HEAD_TILE < H) __syncthreads();
        }

        if (lane < warp_keys) my_score *= scale;
        if (ordinal < n) out.put(ordinal * out_stride, my_score);
    }
}

extern "C" __global__ void indexer_score_rows(SEISMIC_KERNEL_PARAMS) {
    using namespace score;
    extern __shared__ float smem[];
    float *prepared = smem;
    float *k_buf = prepared + ROW_HEAD_TILE * Q_STRIDE;

    const u64 row = blockIdx.y;
    const u64 n = SEISMIC_DIM_N;
    const u64 r = SEISMIC_DIM_R;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const u64 base_ord = static_cast<u64>(blockIdx.x) * 32;
    const u64 ord32 = base_ord + lane;
    const u64 span_stride = SEISMIC_SPANS_STRIDE_1;
    const u64 bound_stride = SEISMIC_SPANS_STRIDE_2;
    const u64 out_stride = SEISMIC_RESULT_0_STRIDE_1;
    const float neg_inf = -__int_as_float(0x7f800000);
    const float scale = element::word_f32(SEISMIC_PARAM_SCALE);
    const u32 *keys = reinterpret_cast<const u32 *>(SEISMIC_PTR(SEISMIC_BUFFER_KEYS));

    const int *row_spans = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_SPANS)) + row * SEISMIC_SPANS_STRIDE_0;
    int at = -1;
    u64 listed = indexer::warp_span_row(row_spans, r, span_stride, bound_stride, ord32, lane, at);
    listed = listed < n ? listed : n;
    const element::Out<element::F32> out = SEISMIC_RESULT_0_OUT.offset(row * SEISMIC_RESULT_0_STRIDE_0);
    if (base_ord >= listed) {
        if (warp == 0 && ord32 < n) out.put(ord32 * out_stride, neg_inf);
        return;
    }
    const int row_keys = static_cast<int>(listed - base_ord < 32 ? listed - base_ord : 32);

    if constexpr (ROW_K_BUF == 32) {
        for (int k_idx = warp; k_idx < row_keys; k_idx += 8) {
            const int key_row = __shfl_sync(0xffffffffu, at, k_idx);
            const float *k = reinterpret_cast<const float *>(
                slab::row(keys, static_cast<u64>(key_row), SEISMIC_PARAM_SLAB_ROWS, W * sizeof(float)));
            float *dst = k_buf + k_idx * W;
#pragma unroll
            for (int c = lane; c < W4; c += 32)
                reinterpret_cast<float4 *>(dst)[c] = reinterpret_cast<const float4 *>(k)[c];
        }
    }

    const QueryHeads queries = SCORE_QUERY_HEADS(row);

    if constexpr (ROW_REG_Q) {
        for (int head = warp; head < H; head += 8) queries.prepare(head, prepared + head * Q_STRIDE, lane);
        __syncthreads();

        // Each warp owns 4 heads; 8 sub-lanes split each head's W columns
        // into D_PER_LANE = W / 8 floats held in float4 registers across
        // all `row_keys` (<= 32) keys with zero LDS.128 reloads of Q.
        constexpr int D_PER_LANE = W / 8;
        constexpr int D4 = D_PER_LANE / 4;
        const int sub_head = lane >> 3;
        const int sub_lane = lane & 7;
        const int head = warp * 4 + sub_head;
        const int col_base = sub_lane * D_PER_LANE;

        float4 q_reg[D4];
        if (head < H) {
            const float4 *q4 = reinterpret_cast<const float4 *>(prepared + head * Q_STRIDE + col_base);
#pragma unroll
            for (int c = 0; c < D4; ++c) q_reg[c] = q4[c];
        }
        float w_reg = 1.0f;
        if constexpr (SEISMIC_DIM_HW != 0) {
            if (sub_lane == 0 && head < H) {
                const element::u8 *head_weights = SEISMIC_PTR(SEISMIC_BUFFER_HEAD_WEIGHTS);
                w_reg = element::at<Act>(
                    head_weights,
                    row * SEISMIC_HEAD_WEIGHTS_STRIDE_0 + static_cast<u64>(head) * SEISMIC_HEAD_WEIGHTS_STRIDE_1);
            }
        }
        // Wait until every warp has copied its Q slice into registers
        // before reusing `prepared` as `warp_partial[8][32]`.
        __syncthreads();

        float *warp_partial = prepared;
        for (int k_idx = 0; k_idx < row_keys; ++k_idx) {
            const float4 *k4 = reinterpret_cast<const float4 *>(k_buf + k_idx * W + col_base);
            float dot = 0.0f;
            if (head < H) {
#pragma unroll
                for (int c = 0; c < D4; ++c) {
                    const float4 kx = k4[c];
                    dot = __fmaf_rn(q_reg[c].x, kx.x, dot);
                    dot = __fmaf_rn(q_reg[c].y, kx.y, dot);
                    dot = __fmaf_rn(q_reg[c].z, kx.z, dot);
                    dot = __fmaf_rn(q_reg[c].w, kx.w, dot);
                }
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            float val = (sub_lane == 0 && head < H) ? fmaxf(dot, 0.0f) * w_reg : 0.0f;
            val += __shfl_xor_sync(0xffffffffu, val, 8);
            val += __shfl_xor_sync(0xffffffffu, val, 16);
            if (lane == 0) warp_partial[warp * 32 + k_idx] = val;
        }
        __syncthreads();

        if (warp == 0 && ord32 < n) {
            if (lane < row_keys) {
                float total = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) total += warp_partial[w * 32 + lane];
                out.put(ord32 * out_stride, scale * total);
            } else {
                out.put(ord32 * out_stride, neg_inf);
            }
        }
    } else if constexpr (ROW_SINGLE_TILE) {
        for (int head = warp; head < H; head += 8) queries.prepare(head, prepared + head * Q_STRIDE, lane);
        __syncthreads();

        float w[HEADS_PER_LANE];
#pragma unroll
        for (int p = 0; p < HEADS_PER_LANE; ++p) {
            const int head = p * 32 + lane;
            if constexpr (SEISMIC_DIM_HW != 0) {
                const element::u8 *head_weights = SEISMIC_PTR(SEISMIC_BUFFER_HEAD_WEIGHTS);
                w[p] = head < H
                           ? element::at<Act>(head_weights,
                                              row * SEISMIC_HEAD_WEIGHTS_STRIDE_0 +
                                                  static_cast<u64>(head) * SEISMIC_HEAD_WEIGHTS_STRIDE_1)
                           : 0.0f;
            } else {
                w[p] = 1.0f;
            }
        }

        float *k_warp = k_buf + warp * W;
        for (int j = 0; j < 4; ++j) {
            const int k_idx = warp * 4 + j;
            if (k_idx >= row_keys) {
                if (lane == 0 && base_ord + k_idx < n) out.put((base_ord + k_idx) * out_stride, neg_inf);
                continue;
            }
            const float *k_src;
            if constexpr (ROW_K_BUF == 32) {
                k_src = k_buf + k_idx * W;
            } else {
                const int key_row = __shfl_sync(0xffffffffu, at, k_idx);
                const float *k = reinterpret_cast<const float *>(
                    slab::row(keys, static_cast<u64>(key_row), SEISMIC_PARAM_SLAB_ROWS, W * sizeof(float)));
#pragma unroll
                for (int c = lane; c < W4; c += 32)
                    reinterpret_cast<float4 *>(k_warp)[c] = reinterpret_cast<const float4 *>(k)[c];
                __syncwarp();
                k_src = k_warp;
            }

            float dot[HEADS_PER_LANE];
#pragma unroll
            for (int p = 0; p < HEADS_PER_LANE; ++p) dot[p] = 0.0f;
            for (int column = 0; column < W; column += 4) {
                const float4 kx = *reinterpret_cast<const float4 *>(k_src + column);
#pragma unroll
                for (int p = 0; p < HEADS_PER_LANE; ++p) {
                    const int head = p * 32 + lane;
                    if (head < H) {
                        const float4 q = *reinterpret_cast<const float4 *>(prepared + head * Q_STRIDE + column);
                        float d = dot[p];
                        d = __fmaf_rn(q.x, kx.x, d);
                        d = __fmaf_rn(q.y, kx.y, d);
                        d = __fmaf_rn(q.z, kx.z, d);
                        d = __fmaf_rn(q.w, kx.w, d);
                        dot[p] = d;
                    }
                }
            }
            float val = 0.0f;
#pragma unroll
            for (int p = 0; p < HEADS_PER_LANE; ++p) {
                const int head = p * 32 + lane;
                if (head < H) val += fmaxf(dot[p], 0.0f) * w[p];
            }
            const float total = seismic_warp_sum_f32(val);
            if (lane == 0) out.put((base_ord + k_idx) * out_stride, scale * total);
            __syncwarp();
        }
    } else {
        const int local_head = lane & (ROW_HEAD_TILE - 1);
        const int sub_lane = lane / ROW_HEAD_TILE;
        const float *prepared_local = prepared + local_head * Q_STRIDE;
        float score_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float *k_warp = k_buf + warp * W;

        for (int h0 = 0; h0 < H; h0 += ROW_HEAD_TILE) {
            const int tile_heads = (H - h0) < ROW_HEAD_TILE ? (H - h0) : ROW_HEAD_TILE;
            for (int lh = warp; lh < tile_heads; lh += 8) queries.prepare(h0 + lh, prepared + lh * Q_STRIDE, lane);
            __syncthreads();

            const int head = h0 + local_head;
            float w_local = 1.0f;
            if constexpr (SEISMIC_DIM_HW != 0) {
                if (sub_lane == 0 && head < H) {
                    const element::u8 *head_weights = SEISMIC_PTR(SEISMIC_BUFFER_HEAD_WEIGHTS);
                    w_local = element::at<Act>(
                        head_weights,
                        row * SEISMIC_HEAD_WEIGHTS_STRIDE_0 + static_cast<u64>(head) * SEISMIC_HEAD_WEIGHTS_STRIDE_1);
                }
            }

            for (int j = 0; j < 4; ++j) {
                const int k_idx = warp * 4 + j;
                if (k_idx >= row_keys) continue;
                const float *k_src;
                if constexpr (ROW_K_BUF == 32) {
                    k_src = k_buf + k_idx * W;
                } else {
                    const int key_row = __shfl_sync(0xffffffffu, at, k_idx);
                    const float *k = reinterpret_cast<const float *>(
                        slab::row(keys, static_cast<u64>(key_row), SEISMIC_PARAM_SLAB_ROWS, W * sizeof(float)));
#pragma unroll
                    for (int c = lane; c < W4; c += 32)
                        reinterpret_cast<float4 *>(k_warp)[c] = reinterpret_cast<const float4 *>(k)[c];
                    __syncwarp();
                    k_src = k_warp;
                }

                float dot = 0.0f;
                if (head < H) {
                    for (int c4 = sub_lane; c4 < W4; c4 += ROW_LANES_PER_HEAD) {
                        const int column = c4 * 4;
                        const float4 kx = *reinterpret_cast<const float4 *>(k_src + column);
                        const float4 q = *reinterpret_cast<const float4 *>(prepared_local + column);
                        dot = __fmaf_rn(q.x, kx.x, dot);
                        dot = __fmaf_rn(q.y, kx.y, dot);
                        dot = __fmaf_rn(q.z, kx.z, dot);
                        dot = __fmaf_rn(q.w, kx.w, dot);
                    }
                }
#pragma unroll
                for (int offset = 16; offset >= ROW_HEAD_TILE; offset >>= 1)
                    dot += __shfl_xor_sync(0xffffffffu, dot, offset);

                const float val = (sub_lane == 0 && head < H) ? fmaxf(dot, 0.0f) * w_local : 0.0f;
                const float tile_sum = seismic_warp_sum_f32(val);
                if (lane == 0) score_acc[j] += tile_sum;
                __syncwarp();
            }

            if (h0 + ROW_HEAD_TILE < H) __syncthreads();
        }

        if (lane == 0) {
            for (int j = 0; j < 4; ++j) {
                const int k_idx = warp * 4 + j;
                if (base_ord + k_idx < n) {
                    out.put((base_ord + k_idx) * out_stride, k_idx < row_keys ? scale * score_acc[j] : neg_inf);
                }
            }
        }
    }
}

extern "C" __global__ void indexer_score_narrow(SEISMIC_KERNEL_PARAMS) {
    using namespace score;
    if (H > 8 || W > 128) return;
    extern __shared__ __align__(16) unsigned short key_stages[];

    const u64 m = SEISMIC_DIM_M;
    const u64 n = SEISMIC_DIM_N;
    const u64 r = SEISMIC_DIM_R;
    const int thread = threadIdx.x;
    const int warp = thread / 32;
    const int lane = thread % 32;
    const int fragment = lane / 4;
    const int pair = lane % 4;
    const u64 first_row = static_cast<u64>(blockIdx.y) * BLOCK_ROWS;
    const int rows = m - first_row < BLOCK_ROWS ? static_cast<int>(m - first_row) : BLOCK_ROWS;
    const int warp_first = warp * WARP_ROWS;
    const u64 first_key = static_cast<u64>(blockIdx.x) * STAGE_KEYS;
    const u64 stage_step = static_cast<u64>(gridDim.x) * STAGE_KEYS;
    const float scale = element::word_f32(SEISMIC_PARAM_SCALE);
    const float neg_inf = -__int_as_float(0x7f800000);
    float *exchange = reinterpret_cast<float *>(key_stages + STAGE_VALUES) + warp * W;
    unsigned *listed_rows = reinterpret_cast<unsigned *>(key_stages + 2 * STAGE_VALUES);
    unsigned *warp_members = listed_rows + BLOCK_ROWS;

    auto row_spans = [&](int row) {
        return reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_SPANS)) + (first_row + row) * SEISMIC_SPANS_STRIDE_0;
    };
    auto held_row = [&](int half) { return warp_first + (fragment + 8 * half) / SPREAD_HEADS; };

    unsigned q[DEPTHS][4];
    float weight[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int depth = 0; depth < DEPTHS; ++depth) q[depth][half] = q[depth][half + 2] = 0;
        const int head = fragment % SPREAD_HEADS;
        weight[half] = head < H ? 1.0f : 0.0f;
        if constexpr (SEISMIC_DIM_HW != 0) {
            if (head < H && held_row(half) < rows)
                weight[half] = element::at<Act>(SEISMIC_PTR(SEISMIC_BUFFER_HEAD_WEIGHTS),
                                                (first_row + held_row(half)) * SEISMIC_HEAD_WEIGHTS_STRIDE_0 +
                                                    static_cast<u64>(head) * SEISMIC_HEAD_WEIGHTS_STRIDE_1);
        }
        for (int held = 0; held < 8; ++held) {
            const int row = warp_first + (held + 8 * half) / SPREAD_HEADS;
            if (held % SPREAD_HEADS >= H || row >= rows) continue;
            const QueryHeads queries = SCORE_QUERY_HEADS(first_row + row);
            queries.prepare(held % SPREAD_HEADS, exchange, lane);
            __syncwarp();
            if (held == fragment) {
#pragma unroll
                for (int depth = 0; depth < DEPTHS; ++depth) {
#pragma unroll
                    for (int eight = 0; eight < 2; ++eight) {
                        const float2 two = *reinterpret_cast<const float2 *>(exchange + depth * 16 + eight * 8 + pair * 2);
                        q[depth][half + 2 * eight] = seismic_pack_bf16x2(two.x, two.y);
                    }
                }
            }
            __syncwarp();
        }
    }
    for (int row = warp_first; row < warp_first + WARP_ROWS && row < rows; ++row) {
        const u64 listed = indexer::warp_listed(row_spans(row), r, SEISMIC_SPANS_STRIDE_1, SEISMIC_SPANS_STRIDE_2, lane);
        if (lane == 0) listed_rows[row] = static_cast<unsigned>(listed < n ? listed : n);
    }
    __syncthreads();

    unsigned remaining = 0xffffffffu >> (32 - rows);
    while (remaining != 0) {
        int leader = -1;
        for (int row = 0; row < rows; ++row)
            if ((remaining >> row & 1u) != 0 && (leader < 0 || listed_rows[row] > listed_rows[leader])) leader = row;
        unsigned members = 0;
        for (int row = warp_first; row < warp_first + WARP_ROWS && row < rows; ++row)
            if ((remaining >> row & 1u) != 0 &&
                indexer::warp_list_prefix(row_spans(row), row_spans(leader), r, SEISMIC_SPANS_STRIDE_1,
                                          SEISMIC_SPANS_STRIDE_2, lane))
                members |= 1u << row;
        if (lane == 0) warp_members[warp] = members;
        __syncthreads();
#pragma unroll
        for (int other = 0; other < 8; ++other) remaining &= ~warp_members[other];
        __syncthreads();

        KeyStages stages{reinterpret_cast<const u32 *>(SEISMIC_PTR(SEISMIC_BUFFER_KEYS)), SEISMIC_PARAM_SLAB_ROWS,
                         indexer::AscendingRows(row_spans(leader), SEISMIC_SPANS_STRIDE_1, SEISMIC_SPANS_STRIDE_2),
                         listed_rows[leader]};
        u64 row_listed[2] = {0, 0};
#pragma unroll
        for (int half = 0; half < 2; ++half)
            if (held_row(half) < rows) row_listed[half] = listed_rows[held_row(half)];
        int buffer = 0;
        if (first_key < stages.listed) {
            stages.load(first_key, thread);
            stages.store(key_stages, thread);
        }
        __syncthreads();
        for (u64 first = first_key; first < n; first += stage_step) {
            const bool scored = first < stages.listed;
            const bool more = first + stage_step < stages.listed;
            float acc[FRAGMENTS][4];
#pragma unroll
            for (int n8 = 0; n8 < FRAGMENTS; ++n8) acc[n8][0] = acc[n8][1] = acc[n8][2] = acc[n8][3] = 0.0f;
            if (more) stages.load(first + stage_step, thread);
            if (scored && members != 0) {
                const unsigned short *held = key_stages + buffer * STAGE_VALUES + fragment * KEY_STRIDE + pair * 2;
#pragma unroll
                for (int depth = 0; depth < DEPTHS; ++depth) {
#pragma unroll
                    for (int n8 = 0; n8 < FRAGMENTS; ++n8) {
                        const unsigned short *key = held + n8 * 8 * KEY_STRIDE + depth * 16;
                        const unsigned k[2] = {*reinterpret_cast<const unsigned *>(key),
                                               *reinterpret_cast<const unsigned *>(key + 8)};
                        seismic_mma_m16n8k16_bf16(acc[n8], q[depth], k);
                    }
                }
            }
            if (more) stages.store(key_stages + (1 - buffer) * STAGE_VALUES, thread);
            if (members != 0) {
#pragma unroll
                for (int column = 0; column < 4; ++column) {
                    const float total = scored ? spread_head_sum(acc, column, weight[column / 2], lane) : 0.0f;
                    const int row = held_row(column / 2);
                    const u64 ordinal = first + fragment % 4 * 8 + pair * 2 + column % 2;
                    if (fragment < 4 * (8 / SPREAD_HEADS) && (members >> row & 1u) != 0 && ordinal < n)
                        SEISMIC_RESULT_0_OUT.offset((first_row + row) * SEISMIC_RESULT_0_STRIDE_0)
                            .put(ordinal * SEISMIC_RESULT_0_STRIDE_1,
                                 ordinal < row_listed[column / 2] ? scale * total : neg_inf);
                }
            }
            if (scored) {
                __syncthreads();
                buffer = 1 - buffer;
            }
        }
    }
}
