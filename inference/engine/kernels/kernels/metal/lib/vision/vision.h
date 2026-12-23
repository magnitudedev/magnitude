// Shared pieces of the vision tower entries (`vision_*` in vision.seismic).
// The projections run on the projection library's GEMM (`projection::gemm`
// over dense weight rows) with the vision epilogues below; the row norm, the
// 2D rotary embedding and the full (non-causal) attention are the
// vision-specific launches.
//
// Numerics (`vision.seismic`): the residual stream is F32; the published
// intermediates (normalized rows, projections feeding a GEMM or the
// attention, rotated queries and keys, attention output, activations) are
// rounded to the activation element A (`element::Bf16`, `element::F16`);
// bias and norm vectors are any dense element.
//
// Every dense operand is bound canonically (row-major, unit innermost
// stride). This file is independent of any entry ABI.

#include "../core/activation.h"
#include "../projection/projection.h"
#include "../core/norm.h"
#include "../core/reduce.h"

namespace vision {

// GEMM tiles of every vision projection.
constant constexpr uint TILE_M = 64;
constant constexpr uint TILE_N = 64;

// Rows of dense weight `base` ([N, K] row-major in element E, `stride`
// elements per row).
template <typename E>
inline projection::Weights<packets::Dense<E>> weight(device const uchar *base, ulong stride, uint k) {
    return projection::Weights<packets::Dense<E>>{{base, PACKETS_ROWS16_DENSE(E, stride), k}, nullptr};
}

// ---------------------------------------------------------------------------
// Scalar functions.

inline float gelu_tanh(float value) {
    const float argument = 0.7978845608028654f * (value + 0.044715f * value * value * value);
    const float hyperbolic = 2.0f / (1.0f + metal::precise::exp(-2.0f * argument)) - 1.0f;
    return 0.5f * value * (1.0f + hyperbolic);
}

// erf (Numerical Recipes `erfcc`, |error| < 1.2e-7).
inline float erf(float x) {
    const float z = metal::abs(x);
    const float t = 1.0f / (1.0f + 0.5f * z);
    const float r = t * metal::precise::exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f
        + t * (0.09678418f + t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f
        + t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0.0f ? 1.0f - r : r - 1.0f;
}

inline float gelu_erf(float value) {
    return 0.5f * value * (1.0f + erf(value * 0.7071067811865476f));
}

inline float gelu_quick(float value) {
    return value / (1.0f + metal::precise::exp(-1.702f * value));
}

inline float relu_squared(float value) {
    const float positive = metal::max(value, 0.0f);
    return positive * positive;
}

inline float silu(float value) {
    return value / (1.0f + metal::precise::exp(-value));
}

// The activation of `vision_linear`: 1 tanh GELU, 2 erf GELU, 3 quick GELU,
// 4 squared ReLU, 5 SiLU.
inline float activate(int code, float value) {
    return code == 1 ? gelu_tanh(value)
         : code == 2 ? gelu_erf(value)
         : code == 3 ? gelu_quick(value)
         : code == 4 ? relu_squared(value)
                     : silu(value);
}

// Vectorized loads for dense operands (any element alignment via packed vectors).
template <typename E>
inline float2 load2(device const uchar *base, ulong index) {
    const auto raw = *reinterpret_cast<device const typename E::packed2 *>(
        reinterpret_cast<device const typename E::storage *>(base) + index);
    return float2(E::load(raw[0]), E::load(raw[1]));
}

template <typename E>
inline float4 load4(device const uchar *base, ulong index) {
    return E::load4(reinterpret_cast<device const typename E::storage *>(base) + index);
}

// ---------------------------------------------------------------------------
// The `vision_linear` epilogue. `store(m, n, acc)` receives the F32 product
// of output (m, n); the projection is acc, plus bias[n] when BIAS, clamped to
// [minimum, maximum] when CLAMP. With `activation` nonzero
// y = Y(act(projection)), rounded once, as published; with GATE
// y = Y(projection · gate[m, n]), rounded once; otherwise y = Y(projection), plus the F32 residual row when
// RESIDUAL.
template <typename A, typename B, typename Y, bool BIAS, bool RESIDUAL, bool GATE, bool CLAMP>
struct output_linear {
    element::Out<Y> y;
    ulong stride;
    device const uchar *bias;
    device const float *residual;
    ulong residual_stride;
    device const uchar *gate;
    ulong gate_stride;
    float minimum;
    float maximum;
    int activation;
    void store(uint m, uint n, float value) const {
        float projected = value;
        if constexpr (BIAS)
            projected = value + element::at<B>(bias, n);
        if constexpr (CLAMP)
            projected = metal::min(metal::max(projected, minimum), maximum);
        float published = projected;
        if (activation != 0)
            published = activate(activation, projected);
        else if constexpr (GATE)
            published = projected * element::at<A>(gate, ulong(m) * gate_stride + n);
        else if constexpr (RESIDUAL)
            published = residual[ulong(m) * residual_stride + n] + projected;
        y.put(ulong(m) * stride + n, published);
    }
    void store2(uint m, uint n, float first, float second) const {
        float2 projected(first, second);
        if constexpr (BIAS)
            projected = projected + load2<B>(bias, n);
        if constexpr (CLAMP)
            projected = metal::min(metal::max(projected, minimum), maximum);
        float2 published = projected;
        if (activation != 0) {
            published = float2(activate(activation, projected.x), activate(activation, projected.y));
        } else if constexpr (GATE) {
            published = projected * load2<A>(gate, ulong(m) * gate_stride + n);
        } else if constexpr (RESIDUAL) {
            const float2 res = float2(*reinterpret_cast<device const packed_float2 *>(
                residual + ulong(m) * residual_stride + n));
            published = res + projected;
        }
        y.put2(ulong(m) * stride + n, published.x, published.y);
    }
};

// ---------------------------------------------------------------------------
// Norm of one F32 row of `width` values (THREADS threads): `norm`'s
// two-pass statistics, centered (a layer norm) or not (the mean taken as 0, a
// root-mean-square norm), out = Y(act(centered * inverse [* weight] [+ bias])), `act` the
// activation of `vision_linear`'s codes when `activation` is nonzero.
// `partials` holds THREADS / 32 floats.
template <uint THREADS, typename Y, typename WN, typename BN, bool WEIGHT, bool BIAS>
inline void norm(device const float *row, element::Out<Y> out, ulong stride, device const uchar *weight,
    device const uchar *bias, uint width, bool centered, float epsilon, int activation,
    threadgroup float *partials, uint thread_index, uint sg, uint lane) {
    constexpr uint CACHE_VECS = 2;
    const uint vec_count = width / 4;
    const uint tail_start = vec_count * 4;
    float4 cached[CACHE_VECS];
    float mean = 0.0f;
    float4 sq4 = float4(0.0f);
    if (centered) {
        float4 sum4 = float4(0.0f);
        _Pragma("clang loop unroll(full)")
        for (uint slot = 0; slot < CACHE_VECS; ++slot) {
            const uint v = thread_index + slot * THREADS;
            if (v < vec_count) {
                const float4 x = float4(*reinterpret_cast<device const packed_float4 *>(row + v * 4));
                cached[slot] = x;
                sum4 += x;
            }
        }
        for (uint v = thread_index + CACHE_VECS * THREADS; v < vec_count; v += THREADS)
            sum4 += float4(*reinterpret_cast<device const packed_float4 *>(row + v * 4));
        float sum = row_norm::sum4(sum4);
        if (tail_start + thread_index < width)
            sum += row[tail_start + thread_index];
        mean = row_norm::mean(reduce::group_sum<THREADS / 32>(sum, partials, sg, lane), width);
        _Pragma("clang loop unroll(full)")
        for (uint slot = 0; slot < CACHE_VECS; ++slot) {
            const uint v = thread_index + slot * THREADS;
            if (v < vec_count)
                sq4 = row_norm::square4(cached[slot] - mean, sq4);
        }
    } else {
        _Pragma("clang loop unroll(full)")
        for (uint slot = 0; slot < CACHE_VECS; ++slot) {
            const uint v = thread_index + slot * THREADS;
            if (v < vec_count) {
                const float4 x = float4(*reinterpret_cast<device const packed_float4 *>(row + v * 4));
                cached[slot] = x;
                sq4 = row_norm::square4(x, sq4);
            }
        }
    }
    for (uint v = thread_index + CACHE_VECS * THREADS; v < vec_count; v += THREADS) {
        const float4 x = float4(*reinterpret_cast<device const packed_float4 *>(row + v * 4));
        sq4 = row_norm::square4(x - mean, sq4);
    }
    float squares = row_norm::sum4(sq4);
    if (tail_start + thread_index < width)
        squares = row_norm::square(row[tail_start + thread_index] - mean, squares);
    const float inverse = row_norm::inverse(reduce::group_sum<THREADS / 32>(squares, partials, sg, lane), width, epsilon);
    auto publish4 = [&](uint base, float4 x) {
        float4 w = float4(0.0f);
        if constexpr (WEIGHT)
            w = load4<WN>(weight, base);
        float4 b = float4(0.0f);
        if constexpr (BIAS)
            b = load4<BN>(bias, base);
        float4 out4 = row_norm::apply4<WEIGHT, BIAS>(x - mean, inverse, w, b);
        if (activation != 0)
            out4 = float4(activate(activation, out4.x), activate(activation, out4.y),
                activate(activation, out4.z), activate(activation, out4.w));
        if (stride == 1) {
            out.put4(base, out4);
        } else {
            out.put(ulong(base + 0) * stride, out4.x);
            out.put(ulong(base + 1) * stride, out4.y);
            out.put(ulong(base + 2) * stride, out4.z);
            out.put(ulong(base + 3) * stride, out4.w);
        }
    };
    _Pragma("clang loop unroll(full)")
    for (uint slot = 0; slot < CACHE_VECS; ++slot) {
        const uint v = thread_index + slot * THREADS;
        if (v < vec_count)
            publish4(v * 4, cached[slot]);
    }
    for (uint v = thread_index + CACHE_VECS * THREADS; v < vec_count; v += THREADS)
        publish4(v * 4, float4(*reinterpret_cast<device const packed_float4 *>(row + v * 4)));
    if (tail_start + thread_index < width) {
        const uint i = tail_start + thread_index;
        const float w = WEIGHT ? element::at<WN>(weight, i) : 0.0f;
        const float b = BIAS ? element::at<BN>(bias, i) : 0.0f;
        const float normalized = row_norm::apply<WEIGHT, BIAS>(row[i] - mean, inverse, w, b);
        out.put(ulong(i) * stride, activation != 0 ? activate(activation, normalized) : normalized);
    }
}

// ---------------------------------------------------------------------------
// One attention operand head row of width W = 4P, prepared by one simdgroup
// (lane l owns columns l, l + 32, ...): RMS-normalized with `norm` (`head_norm`:
// x · rsqrt(Σx² / W + epsilon) · norm[i]) when `normed` (`norm` null: unit
// weights), then, when `rotated`, the 2D rotary embedding: column i < 2P
// pairs with i + 2P; pair p = i % 2P turns by coordinates[p / P] ·
// base^(-(p % P) / P), `log_base` = ln(base). Written rounded to A at
// `target`, zero from column W to WP.
template <typename A, uint W, uint WP>
inline void prepare_head(device const typename A::storage *source, device typename A::storage *target,
    bool normed, device const float *norm, float epsilon, bool rotated, device const int *coordinates,
    float log_base, uint lane) {
    constexpr uint P = W / 4;
    float inverse = 1.0f;
    if (normed) {
        float squares = 0.0f;
        for (uint i = lane; i < W; i += 32) {
            const float x = A::load(source[i]);
            squares += x * x;
        }
        for (ushort offset = 16; offset > 0; offset /= 2)
            squares += simd_shuffle_xor(squares, offset);
        inverse = metal::rsqrt(squares / float(W) + epsilon);
    }
    auto value = [&](uint i) {
        const float x = A::load(source[i]);
        return normed ? (norm ? x * inverse * norm[i] : x * inverse) : x;
    };
    if (rotated) {
        const float abs_log_base = metal::fabs(log_base);
        const bool interleaved_axes = log_base < 0.0f;
        for (uint i = lane; i < 2 * P; i += 32) {
            const float x = value(i);
            const float y = value(i + 2 * P);
            const uint axis = i / P;
            const float shift = (interleaved_axes && axis == 1u) ? 0.5f : 0.0f;
            const float frequency = metal::precise::exp(-abs_log_base * (float(i % P) + shift) / float(P));
            const float angle = float(coordinates[axis]) * frequency;
            float c;
            const float s = metal::precise::sincos(angle, c);
            target[i] = A::store(x * c - y * s);
            target[i + 2 * P] = A::store(y * c + x * s);
        }
    } else {
        for (uint i = lane; i < W; i += 32)
            target[i] = A::store(value(i));
    }
    for (uint i = W + lane; i < WP; i += 32)
        target[i] = A::store(0.0f);
}

// ---------------------------------------------------------------------------
// Non-causal attention. A threadgroup owns ATTEND_ROWS query rows of one head
// (simdgroup s: rows 8s .. 8s + 7 of the tile) and walks the keys of its rows'
// spans in tiles of ATTEND_KEYS: K and V staged in threadgroup memory, scores =
// Q K^T on the matrix units (Q's fragments held in registers), scaled into the
// exp2 domain in F32, the online softmax, and the F32 output accumulated from
// probabilities rounded to half. `qkv` is the [rows, H + 2KV, WP] operand rows
// (the query, then key, then value heads; queries and keys prepared, zero past
// the head width W); rows past `rows` of
// the last query tile are read (the buffer holds whole tiles) but never
// stored. Without `spans` every row attends to every row; with them row r
// attends to rows [spans[2r], spans[2r + 1]), the tile walking the union of
// its rows' spans (`bounds`, two words of threadgroup memory).
constant constexpr uint ATTEND_ROWS = 64;
constant constexpr uint ATTEND_KEYS = 32;

template <uint W>
constexpr uint attend_pitch() { return W + 8; }

// Copies rows [first, first + ATTEND_KEYS) of the key or value part at
// column `column` of the projection into `staged`; rows at or past `rows`
// are zero.
template <typename S, uint W, uint THREADS>
inline void attend_stage(threadgroup S *staged, device const S *qkv, ulong row_stride, ulong column,
    uint first, uint rows, uint thread_index) {
    constexpr uint PIECES = W / 8;
    for (uint item = thread_index; item < ATTEND_KEYS * PIECES; item += THREADS) {
        const uint k = item / PIECES;
        const uint c = (item % PIECES) * 8;
        uint4 bits = uint4(0);
        if (first + k < rows)
            bits = *reinterpret_cast<device const uint4 *>(qkv + ulong(first + k) * row_stride + column + c);
        *reinterpret_cast<threadgroup uint4 *>(staged + k * attend_pitch<W>() + c) = bits;
    }
}

// Parallel simdgroup reduction of the union [low, high) of ATTEND_ROWS row spans.
inline void reduce_span_bounds(device const int *spans, uint tile_first, uint rows,
    threadgroup uint *bounds, uint simd, uint lane) {
    if (simd == 0) {
        uint low = rows, high = 0;
        for (uint offset = lane; offset < ATTEND_ROWS; offset += 32) {
            const uint r = tile_first + offset;
            if (r < rows) {
                const int2 s = int2(*reinterpret_cast<device const packed_int2 *>(spans + r * 2));
                low = metal::min(low, uint(s.x));
                high = metal::max(high, uint(s.y));
            }
        }
        low = simd_min(low);
        high = simd_max(high);
        if (lane == 0) {
            bounds[0] = low;
            bounds[1] = high;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename A, uint W, uint WP>
inline void attend(device const typename A::native *qkv, element::Out<A> out, uint rows, uint heads, uint group,
    float scale, device const int *spans, threadgroup typename A::native *keys,
    threadgroup typename A::native *values, threadgroup uint *bounds, uint tile, uint head, uint thread_index,
    uint simd, uint lane) {
    typedef typename A::native S;
    constexpr uint THREADS = ATTEND_ROWS * 4;
    constexpr uint PITCH = attend_pitch<WP>();
    constexpr uint DB = WP / 8;
    constexpr uint KB = ATTEND_KEYS / 8;
    // Operand rows hold the query heads, then the key heads, then the value
    // heads; query head h reads key and value head h / group.
    const ulong kv_heads = heads / group;
    const ulong row_stride = (ulong(heads) + 2 * kv_heads) * WP;
    const ulong key_column = (ulong(heads) + head / group) * WP;
    const ulong value_column = key_column + kv_heads * WP;
    const float scale2 = scale * 1.4426950408889634f;

    // This lane's fragment coordinates: row fm, columns fn and fn + 1.
    const uint quad = lane / 4;
    const uint fm = (quad & 4) + ((lane / 2) % 4);
    const uint fn = (quad & 2) * 2 + (lane % 2) * 2;
    const uint first_row = tile * ATTEND_ROWS + simd * 8;

    // This lane's row's keys, and the keys the tile walks.
    uint row_first = 0, row_end = rows, walk_first = 0, walk_end = rows;
    if (spans) {
        const uint span_row = metal::min(first_row + fm, rows - 1);
        row_first = uint(spans[span_row * 2]);
        row_end = uint(spans[span_row * 2 + 1]);
        reduce_span_bounds(spans, tile * ATTEND_ROWS, rows, bounds, simd, lane);
        walk_first = bounds[0];
        walk_end = bounds[1];
    }

    simdgroup_matrix<S, 8, 8> q[DB];
    for (uint d = 0; d < DB; ++d)
        simdgroup_load(q[d], qkv + ulong(first_row) * row_stride + ulong(head) * WP + d * 8, row_stride);
    simdgroup_matrix<float, 8, 8> output[DB];
    for (uint d = 0; d < DB; ++d)
        output[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float maximum = -INFINITY;
    float denominator = 0.0f;

    for (uint first = walk_first; first < walk_end; first += ATTEND_KEYS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        attend_stage<S, WP, THREADS>(keys, qkv, row_stride, key_column, first, rows, thread_index);
        attend_stage<S, WP, THREADS>(values, qkv, row_stride, value_column, first, rows, thread_index);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> scores[KB];
        for (uint j = 0; j < KB; ++j)
            scores[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0; d < DB; ++d) {
            for (uint j = 0; j < KB; ++j) {
                simdgroup_matrix<S, 8, 8> k;
                simdgroup_load(k, keys + j * 8 * PITCH + d * 8, PITCH, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(scores[j], q[d], k, scores[j]);
            }
        }
        const bool whole = first + ATTEND_KEYS <= rows;
        float tile_maximum = -INFINITY;
        for (uint j = 0; j < KB; ++j) {
            for (uint e = 0; e < 2; ++e) {
                const uint key = first + j * 8 + fn + e;
                float s = scores[j].thread_elements()[e] * scale2;
                if ((!whole && key >= rows) || key < row_first || key >= row_end)
                    s = -INFINITY;
                scores[j].thread_elements()[e] = s;
                tile_maximum = metal::max(tile_maximum, s);
            }
        }
        tile_maximum = metal::max(tile_maximum, simd_shuffle_xor(tile_maximum, ushort(1)));
        tile_maximum = metal::max(tile_maximum, simd_shuffle_xor(tile_maximum, ushort(8)));
        const float next = metal::max(maximum, tile_maximum);
        // A row that has seen no key of its span yet keeps its (empty) state.
        const bool seen = next > -INFINITY;
        const float carry = seen ? metal::fast::exp2(maximum - next) : 1.0f;
        simdgroup_matrix<half, 8, 8> probabilities[KB];
        float tile_sum = 0.0f;
        for (uint j = 0; j < KB; ++j) {
            for (uint e = 0; e < 2; ++e) {
                const float p = seen ? metal::fast::exp2(scores[j].thread_elements()[e] - next) : 0.0f;
                probabilities[j].thread_elements()[e] = half(p);
                tile_sum += p;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
        tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
        denominator = metal::fma(denominator, carry, tile_sum);
        maximum = next;
        for (uint d = 0; d < DB; ++d) {
            output[d].thread_elements()[0] *= carry;
            output[d].thread_elements()[1] *= carry;
        }
        for (uint d = 0; d < DB; ++d) {
            for (uint j = 0; j < KB; ++j) {
                simdgroup_matrix<S, 8, 8> v;
                simdgroup_load(v, values + j * 8 * PITCH + d * 8, PITCH);
                simdgroup_multiply_accumulate(output[d], probabilities[j], v, output[d]);
            }
        }
    }

    // Stage each simdgroup's output fragments through the free `keys` / `values`
    // tiles via `simdgroup_store` and publish coalesced rows to `out` (avoiding
    // direct `thread_elements()` scattered device stores on Metal 4).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint ARRAY_FLOATS = (ATTEND_KEYS * PITCH * uint(sizeof(S))) / uint(sizeof(float));
    constexpr uint PER_SIMD_FLOATS = ARRAY_FLOATS / 4u;
    constexpr uint CHUNK_DB = (PER_SIMD_FLOATS / 64u) < DB ? (PER_SIMD_FLOATS / 64u) : DB;
    static_assert(CHUNK_DB >= 1u, "each simdgroup stages at least one 8x8 output tile");
    threadgroup float *stage = reinterpret_cast<threadgroup float *>(simd < 4u ? keys : values)
        + (simd & 3u) * (CHUNK_DB * 64u);
    if (fn == 0u)
        stage[fm] = (first_row + fm < rows) ? (1.0f / denominator) : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float lane_inv = (lane < 8u) ? stage[lane] : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d0 = 0u; d0 < DB; d0 += CHUNK_DB) {
        const uint chunk = metal::min(CHUNK_DB, DB - d0);
        const uint chunk_cols = chunk * 8u;
        for (uint dc = 0u; dc < CHUNK_DB; ++dc) {
            if (d0 + dc < DB)
                simdgroup_store(output[d0 + dc], stage + dc * 8u, chunk_cols);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r_off = 0u; r_off < 8u; ++r_off) {
            const float inverse = simd_shuffle(lane_inv, ushort(r_off));
            const uint row = first_row + r_off;
            if (row >= rows)
                continue;
            const ulong base = ulong(row) * heads * W + ulong(head) * W;
            threadgroup const float *src = stage + r_off * chunk_cols;
            for (uint c = lane; c < chunk_cols; c += 32u) {
                const uint col = d0 * 8u + c;
                if (col < W)
                    out.put(base + col, src[c] * inverse);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#if SEISMIC_HAS_TENSOR_OPS
// The attend body on Metal 4 tensor operations: simdgroups 0..3 own 16 query
// rows each and multiply (S = Q K^T and the output's P V are `matmul2d`
// products in execution_simdgroup scope), while all eight stage. S goes to
// the simdgroup's `slot` (16 x ATTEND_KEYS floats), where lanes own rows (2
// lanes per row, 16 columns each) for the online softmax as `attend`'s lanes
// do; the half probabilities follow it in the slot as the P V left operand,
// and per-row carries and inverses reach the cooperative output's rows
// through the slot's last 16 floats. `slots` is ATTEND_TENSOR_SLOTS memory.
constant constexpr uint ATTEND_TENSOR_ROWS = 16;
constant constexpr uint ATTEND_TENSOR_SLOT = ATTEND_TENSOR_ROWS * ATTEND_KEYS * 3 / 2 + ATTEND_TENSOR_ROWS;
#define ATTEND_TENSOR_SLOTS(name) \
    threadgroup float name[vision::ATTEND_ROWS / vision::ATTEND_TENSOR_ROWS * vision::ATTEND_TENSOR_SLOT]

// Each lane's row value (published by the row's first of LANES lanes) into
// the output's row tensor `rows`.
template <uint LANES, typename Rows>
inline void attend_load_rows(threadgroup float *published, uint lane, float value, thread Rows &rows) {
    if (lane % LANES == 0)
        published[lane / LANES] = value;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < rows.get_capacity(); ++i)
        if (rows.is_valid_element(i))
            rows[i] = published[rows.get_multidimensional_index(i)[0]];
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename A, uint W, uint WP>
inline void attend_tensor(device const typename A::native *qkv, element::Out<A> out, uint rows, uint heads,
    uint group, float scale, device const int *spans, threadgroup typename A::native *keys,
    threadgroup typename A::native *values, threadgroup uint *bounds, threadgroup float *slots, uint tile,
    uint head, uint thread_index, uint simd, uint lane) {
    typedef typename A::native S;
    constexpr uint THREADS = ATTEND_ROWS * 4;
    constexpr uint ROWS = ATTEND_TENSOR_ROWS;
    constexpr uint KEYS = ATTEND_KEYS;
    constexpr int32_t PITCH = attend_pitch<WP>();
    constexpr uint LANES = 32 / ROWS;
    constexpr uint COLUMNS = KEYS / LANES;
    typedef metal::extents<int32_t, WP, ROWS> q_extents;
    typedef metal::extents<int32_t, WP, KEYS> kv_extents;
    typedef metal::extents<int32_t, KEYS, ROWS> s_extents;
    typedef metal::tensor<device S, q_extents, metal::tensor_inline> q_tensor;
    typedef metal::tensor<threadgroup S, kv_extents, metal::tensor_inline> kv_tensor;
    typedef metal::tensor<threadgroup float, s_extents, metal::tensor_inline> s_tensor;
    typedef metal::tensor<threadgroup half, s_extents, metal::tensor_inline> p_tensor;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(ROWS, KEYS, WP, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroup> score_op;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(ROWS, WP, KEYS, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> output_op;
    // Operand rows hold the query heads, then the key heads, then the value
    // heads; query head h reads key and value head h / group.
    const ulong kv_heads = heads / group;
    const ulong row_stride = (ulong(heads) + 2 * kv_heads) * WP;
    const ulong key_column = (ulong(heads) + head / group) * WP;
    const ulong value_column = key_column + kv_heads * WP;
    const float scale2 = scale * 1.4426950408889634f;
    const bool computes = simd < ATTEND_ROWS / ROWS;
    const uint owner = computes ? simd : 0;
    const uint first_row = tile * ATTEND_ROWS + owner * ROWS;
    threadgroup float *slot = slots + owner * ATTEND_TENSOR_SLOT;
    threadgroup half *probabilities = reinterpret_cast<threadgroup half *>(slot + ROWS * KEYS);
    threadgroup float *published = slot + ROWS * KEYS * 3 / 2;

    // This lane's row's keys, and the keys the tile walks.
    const uint row = lane / LANES;
    const uint column0 = (lane % LANES) * COLUMNS;
    uint row_first = 0, row_end = rows, walk_first = 0, walk_end = rows;
    if (spans) {
        const uint span_row = metal::min(first_row + row, rows - 1);
        row_first = uint(spans[span_row * 2]);
        row_end = uint(spans[span_row * 2 + 1]);
        reduce_span_bounds(spans, tile * ATTEND_ROWS, rows, bounds, simd, lane);
        walk_first = bounds[0];
        walk_end = bounds[1];
    }

    q_tensor q(const_cast<device S *>(qkv) + ulong(first_row) * row_stride + ulong(head) * WP, q_extents(),
        metal::array<int32_t, 2>{1, int32_t(row_stride)});
    kv_tensor k(keys, kv_extents(), metal::array<int32_t, 2>{1, PITCH});
    kv_tensor v(values, kv_extents(), metal::array<int32_t, 2>{1, PITCH});
    s_tensor st(slot, s_extents(), metal::array<int32_t, 2>{1, int32_t(KEYS)});
    p_tensor pt(probabilities, s_extents(), metal::array<int32_t, 2>{1, int32_t(KEYS)});
    score_op score;
    output_op product;
    auto scores = score.template get_destination_cooperative_tensor<q_tensor, kv_tensor, float>();
    auto output = product.template get_destination_cooperative_tensor<p_tensor, kv_tensor, float>();
    auto output_rows = product.template get_row_reduction_destination_cooperative_tensor<p_tensor, kv_tensor, float>();
    for (uint16_t i = 0; i < output.get_capacity(); ++i)
        if (output.is_valid_element(i))
            output[i] = 0.0f;
    float maximum = -INFINITY;
    float denominator = 0.0f;

    for (uint first = walk_first; first < walk_end; first += KEYS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        attend_stage<S, WP, THREADS>(keys, qkv, row_stride, key_column, first, rows, thread_index);
        attend_stage<S, WP, THREADS>(values, qkv, row_stride, value_column, first, rows, thread_index);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!computes)
            continue;
        score.run(q, k, scores);
        scores.store(st);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const bool whole = first + KEYS <= rows;
        float x[COLUMNS];
        float tile_maximum = -INFINITY;
        for (uint j = 0; j < COLUMNS; ++j) {
            const uint key = first + column0 + j;
            float value = slot[row * KEYS + column0 + j] * scale2;
            if ((!whole && key >= rows) || key < row_first || key >= row_end)
                value = -INFINITY;
            x[j] = value;
            tile_maximum = metal::max(tile_maximum, value);
        }
        for (ushort offset = 1; offset < LANES; offset <<= 1)
            tile_maximum = metal::max(tile_maximum, simd_shuffle_xor(tile_maximum, offset));
        const float next = metal::max(maximum, tile_maximum);
        // A row that has seen no key of its span yet keeps its (empty) state.
        const bool seen = next > -INFINITY;
        const float carry = seen ? metal::fast::exp2(maximum - next) : 1.0f;
        float tile_sum = 0.0f;
        for (uint j = 0; j < COLUMNS; ++j) {
            const float p = seen ? metal::fast::exp2(x[j] - next) : 0.0f;
            probabilities[row * KEYS + column0 + j] = half(p);
            tile_sum += p;
        }
        for (ushort offset = 1; offset < LANES; offset <<= 1)
            tile_sum += simd_shuffle_xor(tile_sum, offset);
        denominator = metal::fma(denominator, carry, tile_sum);
        maximum = next;
        if (!simd_all(carry == 1.0f)) {
            attend_load_rows<LANES>(published, lane, carry, output_rows);
            for (uint16_t i = 0; i < output.get_capacity(); ++i)
                if (output.is_valid_element(i))
                    output[i] *= *output_rows.map_iterator(output.get_iterator(i));
        } else {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        product.run(pt, v, output);
    }

    if (!computes)
        return;
    attend_load_rows<LANES>(published, lane, 1.0f / denominator, output_rows);
    for (uint16_t i = 0; i < output.get_capacity(); ++i) {
        if (!output.is_valid_element(i))
            continue;
        const auto index = output.get_multidimensional_index(i);
        const uint out_row = first_row + index[1];
        const uint column = index[0];
        if (out_row < rows && column < W)
            out.put(ulong(out_row) * heads * W + ulong(head) * W + column,
                output[i] * *output_rows.map_iterator(output.get_iterator(i)));
    }
}
#endif

} // namespace vision
