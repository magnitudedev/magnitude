// Shared pieces of the vision tower entries on CUDA (`vision_*` in
// vision.seismic): a dense-weight GEMM on the tensor cores with the vision
// epilogues, the row norm, the 2D rotary embedding and the full
// (non-causal) attention.
//
// The projection family (`projection.cuh`) runs on packed mma16 weights; the
// projector's matrices are dense f16 or bf16 rows, so the vision GEMM stages
// them as stored. Its MMA element is the activation's; a weight of the other
// 16-bit type is converted per fragment.
//
// Numerics (`vision.seismic`): the residual stream is F32; the published
// intermediates are rounded to the activation element A. Every dense operand
// is bound canonically (row-major, unit innermost stride).

#pragma once

#include "../core/activation.cuh"
#include "../core/norm.cuh"
#include "../core/reduce.cuh"

namespace vision {

using element::Same;
using element::u16;
using element::u32;
using element::u64;
using element::u8;

// ---------------------------------------------------------------------------
// Scalar functions.

__device__ __forceinline__ float gelu_tanh(float value) {
    const float argument = 0.7978845608028654f * (value + 0.044715f * value * value * value);
    const float hyperbolic = 2.0f / (1.0f + expf(-2.0f * argument)) - 1.0f;
    return 0.5f * value * (1.0f + hyperbolic);
}

__device__ __forceinline__ float gelu_erf(float value) {
    return 0.5f * value * (1.0f + erff(value * 0.7071067811865476f));
}

__device__ __forceinline__ float gelu_quick(float value) {
    return value / (1.0f + expf(-1.702f * value));
}

__device__ __forceinline__ float relu_squared(float value) {
    const float positive = fmaxf(value, 0.0f);
    return __fmul_rn(positive, positive);
}

__device__ __forceinline__ float silu(float value) {
    return value / (1.0f + expf(-value));
}

// The activation of `vision_linear`: 1 tanh GELU, 2 erf GELU, 3 quick GELU,
// 4 squared ReLU, 5 SiLU.
__device__ __forceinline__ float activate(int code, float value) {
    return code == 1 ? gelu_tanh(value)
         : code == 2 ? gelu_erf(value)
         : code == 3 ? gelu_quick(value)
         : code == 4 ? relu_squared(value)
                     : silu(value);
}

// ---------------------------------------------------------------------------
// MMA element of a 16-bit dense kind: the tensor-core operation and the
// conversion of a packed pair of the other 16-bit kind.

template <class W> struct Mma;
template <> struct Mma<element::F16> {
    __device__ static __forceinline__ void run(float (&acc)[4], const u32 (&a)[4], const u32 (&b)[2]) {
        seismic_mma_m16n8k16_f16(acc, a, b);
    }
    template <class From> __device__ static __forceinline__ u32 convert(u32 pair) {
        if constexpr (Same<From, element::F16>::value) {
            return pair;
        } else {
            const float2 value = From::unpack2(pair);
            return seismic_pack_f16x2(value.x, value.y);
        }
    }
};
template <> struct Mma<element::Bf16> {
    __device__ static __forceinline__ void run(float (&acc)[4], const u32 (&a)[4], const u32 (&b)[2]) {
        seismic_mma_m16n8k16_bf16(acc, a, b);
    }
    template <class From> __device__ static __forceinline__ u32 convert(u32 pair) {
        if constexpr (Same<From, element::Bf16>::value) {
            return pair;
        } else {
            const float2 value = From::unpack2(pair);
            return seismic_pack_bf16x2(value.x, value.y);
        }
    }
};

// ---------------------------------------------------------------------------
// GEMM: y[m, n] = epilogue(sum_k x[m, k] * w[n, k]) over x [M, K] (element X,
// row stride `x_stride`) and w [N, K] (element W, rows of K). x's rows hold
// whole 16-byte chunks past K, zero beyond it; w's rows may be any K. Block
// tile GEMM_M x GEMM_N x GEMM_K in two cp.async stages; eight warps as 2 x 4,
// each owning 64 x 32 outputs (4 x 4 m16n8 tiles).

constexpr u32 GEMM_M = 128;
constexpr u32 GEMM_N = 128;
constexpr u32 GEMM_K = 32;
constexpr u32 GEMM_THREADS = 256;
constexpr u32 GEMM_PITCH = GEMM_K + 8; // elements per staged row

struct GemmShared {
    u16 x[2][GEMM_M * GEMM_PITCH];
    u16 w[2][GEMM_N * GEMM_PITCH];
};

// Stages k-step `step` of `rows` rows from `first` (rows at or past `limit`
// are zero) into `tile`.
__device__ __forceinline__ void gemm_stage(u16 *tile, const u8 *base, u64 stride, u32 first, u32 limit,
                                           u32 step, u32 k) {
    constexpr u32 CHUNKS = GEMM_K * 2 / 16; // 16-byte chunks per row
    for (u32 item = threadIdx.x; item < GEMM_M * CHUNKS; item += GEMM_THREADS) {
        const u32 row = item / CHUNKS, chunk = item % CHUNKS;
        const u32 column = step * GEMM_K + chunk * 8;
        const bool inside = first + row < limit && column < k;
        const u8 *source = base + ((u64)(first + row < limit ? first + row : first) * stride + column) * 2;
        seismic_cp_async_16_zfill(tile + row * GEMM_PITCH + chunk * 8, source, inside ? 16u : 0u);
    }
}

// Stages k-step `step` of F32 weight rows as X (rounded to the MMA element,
// a relative 2^-9 for bf16, 2^-12 for f16): plain loads, converted, stored.
template <class X>
__device__ __forceinline__ void gemm_stage_f32(u16 *tile, const u8 *base, u64 stride, u32 first, u32 limit,
                                               u32 step, u32 k) {
    constexpr u32 CHUNKS = GEMM_K / 8; // eight weights per chunk
    for (u32 item = threadIdx.x; item < GEMM_M * CHUNKS; item += GEMM_THREADS) {
        const u32 row = item / CHUNKS, chunk = item % CHUNKS;
        const u32 column = step * GEMM_K + chunk * 8;
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (first + row < limit && column < k) {
            const float *source = reinterpret_cast<const float *>(base) + (u64)(first + row) * stride + column;
            if (column + 8 <= k && k % 4 == 0) {
                const float4 a = reinterpret_cast<const float4 *>(source)[0];
                const float4 b = reinterpret_cast<const float4 *>(source)[1];
                v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
            } else {
                for (u32 i = 0; i < 8 && column + i < k; ++i)
                    v[i] = source[i];
            }
        }
        *reinterpret_cast<uint4 *>(tile + row * GEMM_PITCH + chunk * 8) =
            make_uint4(X::pack2(v[0], v[1]), X::pack2(v[2], v[3]), X::pack2(v[4], v[5]), X::pack2(v[6], v[7]));
    }
}

// The element a weight tile is staged in: 16-bit weights as stored, F32 ones
// as the MMA element X.
template <class X, class W> struct Staged {
    typedef W type;
};
template <class X> struct Staged<X, element::F32> {
    typedef X type;
};

// Stages k-step `step` of 16-bit weight rows of a K that is no multiple of 8,
// whose rows past the first start off 16-byte alignment: plain loads, zero
// past K.
__device__ __forceinline__ void gemm_stage_unaligned(u16 *tile, const u8 *base, u64 stride, u32 first, u32 limit,
                                                     u32 step, u32 k) {
    constexpr u32 CHUNKS = GEMM_K / 8; // eight weights per chunk
    for (u32 item = threadIdx.x; item < GEMM_M * CHUNKS; item += GEMM_THREADS) {
        const u32 row = item / CHUNKS, chunk = item % CHUNKS;
        const u32 column = step * GEMM_K + chunk * 8;
        u32 v[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (first + row < limit) {
            const u16 *source = reinterpret_cast<const u16 *>(base) + (u64)(first + row) * stride + column;
            for (u32 i = 0; i < 8 && column + i < k; ++i)
                v[i] = source[i];
        }
        *reinterpret_cast<uint4 *>(tile + row * GEMM_PITCH + chunk * 8) =
            make_uint4(v[0] | v[1] << 16, v[2] | v[3] << 16, v[4] | v[5] << 16, v[6] | v[7] << 16);
    }
}

template <class X, class W>
__device__ __forceinline__ void gemm_stage_weights(u16 *tile, const u8 *w, u32 first, u32 limit, u32 step, u32 k) {
    if constexpr (W::bytes == 4)
        gemm_stage_f32<X>(tile, w, k, first, limit, step, k);
    else if (k % 8 == 0)
        gemm_stage(tile, w, k, first, limit, step, k);
    else
        gemm_stage_unaligned(tile, w, k, first, limit, step, k);
}

// Epilogues receive (m, n, value(n), value(n + 1)) for n even, n + 1 < N.
// Weights are f16, bf16 (staged as stored) or F32 (staged as X).
template <class X, class W, class Epilogue>
__device__ __forceinline__ void gemm(GemmShared &shared, const u8 *x, u64 x_stride, const u8 *w, u32 m_rows,
                                     u32 n_rows, u32 k, const Epilogue &epilogue) {
    static_assert(X::bytes == 2, "the vision GEMM stages 16-bit activations");
    typedef typename Staged<X, W>::type WS;
    const u32 m0 = blockIdx.y * GEMM_M, n0 = blockIdx.x * GEMM_N;
    const u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const u32 wm = (warp / 4) * 64, wn = (warp % 4) * 32;
    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                acc[i][j][e] = 0.0f;
    // A partial last step stages zeros past K.
    const u32 steps = (k + GEMM_K - 1) / GEMM_K;
    gemm_stage(shared.x[0], x, x_stride, m0, m_rows, 0, k);
    gemm_stage_weights<X, W>(shared.w[0], w, n0, n_rows, 0, k);
    seismic_cp_async_commit();
    for (u32 step = 0; step < steps; ++step) {
        const u32 stage = step % 2;
        if (step + 1 < steps) {
            gemm_stage(shared.x[1 - stage], x, x_stride, m0, m_rows, step + 1, k);
            gemm_stage_weights<X, W>(shared.w[1 - stage], w, n0, n_rows, step + 1, k);
        }
        seismic_cp_async_commit();
        seismic_cp_async_wait<1>();
        __syncthreads();
        const u16 *xs = shared.x[stage];
        const u16 *ws = shared.w[stage];
#pragma unroll
        for (u32 kk = 0; kk < GEMM_K; kk += 16) {
            u32 a[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                seismic_ldmatrix_x4(a[i], xs + (wm + i * 16 + lane % 16) * GEMM_PITCH + kk + (lane / 16) * 8);
#pragma unroll
            for (int jj = 0; jj < 4; jj += 2) {
                u32 b[4];
                seismic_ldmatrix_x4(b, ws + (wn + jj * 8 + lane % 8 + (lane / 16) * 8) * GEMM_PITCH + kk
                                           + ((lane / 8) % 2) * 8);
                const u32 b0[2] = {Mma<X>::template convert<WS>(b[0]), Mma<X>::template convert<WS>(b[1])};
                const u32 b1[2] = {Mma<X>::template convert<WS>(b[2]), Mma<X>::template convert<WS>(b[3])};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    Mma<X>::run(acc[i][jj], a[i], b0);
                    Mma<X>::run(acc[i][jj + 1], a[i], b1);
                }
            }
        }
        __syncthreads();
    }
    const u32 g = lane / 4, t = lane % 4;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32 n = n0 + wn + j * 8 + 2 * t;
            if (n >= n_rows)
                continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const u32 m = m0 + wm + i * 16 + g + 8 * h;
                if (m < m_rows)
                    epilogue(m, n, acc[i][j][2 * h], acc[i][j][2 * h + 1]);
            }
        }
}

// Vectorized loads for dense operands with scalar fallback when unaligned.
__device__ __forceinline__ float4 load_f32_4(const float *base, bool aligned16) {
    if (aligned16)
        return *reinterpret_cast<const float4 *>(base);
    return make_float4(base[0], base[1], base[2], base[3]);
}

template <class E>
__device__ __forceinline__ float2 load2(const u8 *base, u64 index) {
    const u8 *address = base + index * E::bytes;
    if ((reinterpret_cast<u64>(address) & (2 * E::bytes - 1)) == 0) {
        if constexpr (E::bytes == 4)
            return *reinterpret_cast<const float2 *>(address);
        else
            return E::unpack2(*reinterpret_cast<const u32 *>(address));
    }
    return make_float2(element::at<E>(base, index), element::at<E>(base, index + 1));
}

template <class E>
__device__ __forceinline__ float4 load4(const u8 *base, u64 index, bool aligned) {
    if (aligned) {
        float values[4];
        element::span<E, 4, true>(base, index, values);
        return make_float4(values[0], values[1], values[2], values[3]);
    }
    return make_float4(element::at<E>(base, index), element::at<E>(base, index + 1),
                       element::at<E>(base, index + 2), element::at<E>(base, index + 3));
}

// ---------------------------------------------------------------------------
// The `vision_linear` epilogue: the projection is acc, plus bias[n] when
// BIAS, clamped to [minimum, maximum] when CLAMP. With `activation` nonzero
// y = Y(act(projection)), rounded once, as published; with GATE
// y = Y(projection · gate[m, n]), rounded once; otherwise y = Y(projection), plus the F32 residual row when
// RESIDUAL.
template <class A, class B, class Y, bool BIAS, bool RESIDUAL, bool GATE, bool CLAMP> struct Linear {
    element::Out<Y> y;
    u64 stride;
    const u8 *bias;
    const float *residual;
    u64 residual_stride;
    const u8 *gate;
    u64 gate_stride;
    float minimum;
    float maximum;
    int activation;
    __device__ __forceinline__ float finish(float projected, float gate_value, float residual_value) const {
        if constexpr (CLAMP)
            projected = fminf(fmaxf(projected, minimum), maximum);
        if (activation != 0)
            return activate(activation, projected);
        if constexpr (GATE)
            return projected * gate_value;
        if constexpr (RESIDUAL)
            return residual_value + projected;
        return projected;
    }
    __device__ __forceinline__ void operator()(u32 m, u32 n, float first, float second) const {
        float2 projected = make_float2(first, second);
        if constexpr (BIAS) {
            const float2 b = load2<B>(bias, n);
            projected.x += b.x;
            projected.y += b.y;
        }
        float2 g = make_float2(0.0f, 0.0f);
        float2 r = make_float2(0.0f, 0.0f);
        if (activation == 0) {
            if constexpr (GATE)
                g = load2<A>(gate, (u64)m * gate_stride + n);
            else if constexpr (RESIDUAL)
                r = load2<element::F32>(reinterpret_cast<const u8 *>(residual), (u64)m * residual_stride + n);
        }
        y.put2((u64)m * stride + n, finish(projected.x, g.x, r.x), finish(projected.y, g.y, r.y));
    }
    __device__ __forceinline__ void put1(u32 m, u32 n, float value) const {
        float projected = value;
        if constexpr (BIAS)
            projected += element::at<B>(bias, n);
        float g = 0.0f;
        float r = 0.0f;
        if (activation == 0) {
            if constexpr (GATE)
                g = element::at<A>(gate, (u64)m * gate_stride + n);
            else if constexpr (RESIDUAL)
                r = residual[(u64)m * residual_stride + n];
        }
        y.put((u64)m * stride + n, finish(projected, g, r));
    }
};

// ---------------------------------------------------------------------------
// Norm of one F32 row of `width` values (the whole block): `norm`'s
// two-pass statistics, centered (a layer norm) or not (the mean taken as 0,
// a root-mean-square norm), out[i * stride] = Y(centered * inverse
// [* weight] [+ bias]), then `activation`'s code of `vision_linear` when nonzero.
// `partials` holds one float per warp.

template <class Y, class WN, class BN, bool WEIGHT, bool BIAS>
__device__ __forceinline__ void norm(const float *row, const element::Out<Y> &out, u64 stride, const u8 *weight, const u8 *bias,
                                     u32 width, bool centered, float epsilon, int activation, float *partials) {
    constexpr u32 CACHE_VECS = 2;
    const u32 vec_count = width / 4;
    const u32 tail_start = vec_count * 4;
    const bool row_aligned = (reinterpret_cast<u64>(row) & 15u) == 0;
    const bool out_vec = stride == 1 && (reinterpret_cast<u64>(out.stored(0)) & (4 * Y::bytes - 1)) == 0;
    float4 cached[CACHE_VECS];
    float mean = 0.0f;
    float4 sq4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (centered) {
        float4 sum4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (u32 slot = 0; slot < CACHE_VECS; ++slot) {
            const u32 v = threadIdx.x + slot * blockDim.x;
            if (v < vec_count) {
                const float4 x = load_f32_4(row + v * 4, row_aligned);
                cached[slot] = x;
                sum4.x += x.x;
                sum4.y += x.y;
                sum4.z += x.z;
                sum4.w += x.w;
            }
        }
        for (u32 v = threadIdx.x + CACHE_VECS * blockDim.x; v < vec_count; v += blockDim.x) {
            const float4 x = load_f32_4(row + v * 4, row_aligned);
            sum4.x += x.x;
            sum4.y += x.y;
            sum4.z += x.z;
            sum4.w += x.w;
        }
        float sum = row_norm::sum4(sum4);
        if (tail_start + threadIdx.x < width)
            sum += row[tail_start + threadIdx.x];
        mean = row_norm::mean(reduce::group_sum(sum, partials), width);
#pragma unroll
        for (u32 slot = 0; slot < CACHE_VECS; ++slot) {
            const u32 v = threadIdx.x + slot * blockDim.x;
            if (v < vec_count) {
                const float4 x = cached[slot];
                sq4 = row_norm::square4(make_float4(x.x - mean, x.y - mean, x.z - mean, x.w - mean), sq4);
            }
        }
    } else {
#pragma unroll
        for (u32 slot = 0; slot < CACHE_VECS; ++slot) {
            const u32 v = threadIdx.x + slot * blockDim.x;
            if (v < vec_count) {
                const float4 x = load_f32_4(row + v * 4, row_aligned);
                cached[slot] = x;
                sq4 = row_norm::square4(x, sq4);
            }
        }
    }
    for (u32 v = threadIdx.x + CACHE_VECS * blockDim.x; v < vec_count; v += blockDim.x) {
        const float4 x = load_f32_4(row + v * 4, row_aligned);
        sq4 = row_norm::square4(make_float4(x.x - mean, x.y - mean, x.z - mean, x.w - mean), sq4);
    }
    float squares = row_norm::sum4(sq4);
    if (tail_start + threadIdx.x < width)
        squares = row_norm::square(row[tail_start + threadIdx.x] - mean, squares);
    const float inverse = row_norm::inverse(reduce::group_sum(squares, partials), width, epsilon);
    const auto publish4 = [&](u32 base, float4 x) {
        float4 w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (WEIGHT)
            w = load4<WN>(weight, base, (reinterpret_cast<u64>(weight) & (4 * WN::bytes - 1)) == 0);
        float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (BIAS)
            b = load4<BN>(bias, base, (reinterpret_cast<u64>(bias) & (4 * BN::bytes - 1)) == 0);
        float4 out4 = row_norm::apply4<WEIGHT, BIAS>(
            make_float4(x.x - mean, x.y - mean, x.z - mean, x.w - mean), inverse, w, b);
        if (activation != 0)
            out4 = make_float4(activate(activation, out4.x), activate(activation, out4.y),
                               activate(activation, out4.z), activate(activation, out4.w));
        if (out_vec) {
            const float values[4] = {out4.x, out4.y, out4.z, out4.w};
            out.template put_span<4>(base, values);
        } else {
            out.put((u64)(base + 0) * stride, out4.x);
            out.put((u64)(base + 1) * stride, out4.y);
            out.put((u64)(base + 2) * stride, out4.z);
            out.put((u64)(base + 3) * stride, out4.w);
        }
    };
#pragma unroll
    for (u32 slot = 0; slot < CACHE_VECS; ++slot) {
        const u32 v = threadIdx.x + slot * blockDim.x;
        if (v < vec_count)
            publish4(v * 4, cached[slot]);
    }
    for (u32 v = threadIdx.x + CACHE_VECS * blockDim.x; v < vec_count; v += blockDim.x)
        publish4(v * 4, load_f32_4(row + v * 4, row_aligned));
    if (tail_start + threadIdx.x < width) {
        const u32 i = tail_start + threadIdx.x;
        const float w = WEIGHT ? element::at<WN>(weight, i) : 0.0f;
        const float b = BIAS ? element::at<BN>(bias, i) : 0.0f;
        const float normalized = row_norm::apply<WEIGHT, BIAS>(row[i] - mean, inverse, w, b);
        out.put((u64)i * stride, activation != 0 ? activate(activation, normalized) : normalized);
    }
}

// ---------------------------------------------------------------------------
// One attention operand head row of width W = 4P, prepared by one warp (lane
// l owns columns l, l + 32, ...): RMS-normalized with `norm` (`head_norm`:
// x · rsqrt(Σx² / W + epsilon) · norm[i]) when `normed` (`norm` null: unit
// weights), then, when `rotated`, the 2D rotary embedding: column i < 2P
// pairs with i + 2P; pair p = i % 2P turns by coordinates[p / P] ·
// base^(-(p % P) / P), `log_base` = ln(base). Written rounded to A at
// `target`, zero from column W to WP.
template <class A, u32 W, u32 WP>
__device__ __forceinline__ void prepare_head(const u8 *source, u8 *target, bool normed, const float *norm,
                                             float epsilon, bool rotated, const int *coordinates, float log_base,
                                             u32 lane) {
    constexpr u32 P = W / 4;
    float inverse = 1.0f;
    if (normed) {
        float squares = 0.0f;
        for (u32 i = lane; i < W; i += 32) {
            const float x = element::at<A>(source, i);
            squares += x * x;
        }
#pragma unroll
        for (u32 offset = 16; offset > 0; offset /= 2)
            squares += seismic_shfl_xor_f32(squares, offset);
        inverse = rsqrtf(squares / float(W) + epsilon);
    }
    const auto value = [&](u32 i) {
        const float x = element::at<A>(source, i);
        return normed ? (norm ? x * inverse * norm[i] : x * inverse) : x;
    };
    if (rotated) {
        const float abs_log_base = fabsf(log_base);
        const bool interleaved_axes = log_base < 0.0f;
        for (u32 i = lane; i < 2 * P; i += 32) {
            const float x = value(i);
            const float y = value(i + 2 * P);
            const u32 axis = i / P;
            const float shift = (interleaved_axes && axis == 1u) ? 0.5f : 0.0f;
            const float frequency = expf(-abs_log_base * (float(i % P) + shift) / float(P));
            const float angle = float(coordinates[axis]) * frequency;
            float s, c;
            sincosf(angle, &s, &c);
            element::put<A>(target, i, x * c - y * s);
            element::put<A>(target, i + 2 * P, y * c + x * s);
        }
    } else {
        for (u32 i = lane; i < W; i += 32)
            element::put<A>(target, i, value(i));
    }
    for (u32 i = W + lane; i < WP; i += 32)
        element::put<A>(target, i, 0.0f);
}

// ---------------------------------------------------------------------------
// Non-causal attention over the [rows, H + 2KV, WP] operand rows (the query,
// then key, then value heads; queries and keys prepared, zero past the head
// width W); query head h reads key and value head h / group. A block owns ATTEND_ROWS query
// rows of one head, 16 per warp, and walks the keys of its rows' spans in
// tiles of KEYS staged by cp.async in two stages: scores = Q K^T on the
// tensor cores (Q's fragments in registers), scaled into the exp2 domain in
// F32, the online softmax, and the F32 output accumulated from probabilities
// rounded to A. Without `spans` every row attends to every row; with them row
// r attends to rows [spans[2r], spans[2r + 1]), the block walking the union
// of its rows' spans. Wide heads stage 32-key tiles to fit 48 KiB.

constexpr u32 ATTEND_ROWS = 64;
constexpr u32 ATTEND_THREADS = ATTEND_ROWS * 2; // four warps

template <u32 WP> struct AttendShared {
    static constexpr u32 PITCH = WP + 8;
    static constexpr u32 KEYS = WP <= 64 ? 64 : WP <= 112 ? 32 : 16;
    u16 q[ATTEND_ROWS * PITCH];
    u16 k[2][KEYS * PITCH];
    u16 v[2][KEYS * PITCH];
    u32 bounds[2][ATTEND_THREADS / 32];
};

// Rows [first, first + count) of the operand part at element column
// `column` into `tile`; rows at or past `rows` are zero.
template <u32 WP>
__device__ __forceinline__ void attend_stage(u16 *tile, const u8 *qkv, u64 row_stride, u64 column, u32 first,
                                             u32 count, u32 rows) {
    constexpr u32 CHUNKS = WP * 2 / 16;
    for (u32 item = threadIdx.x; item < count * CHUNKS; item += ATTEND_THREADS) {
        const u32 row = item / CHUNKS, chunk = item % CHUNKS;
        const bool inside = first + row < rows;
        const u8 *source = qkv + ((u64)(inside ? first + row : 0) * row_stride + column + chunk * 8) * 2;
        seismic_cp_async_16_zfill(tile + row * AttendShared<WP>::PITCH + chunk * 8, source, inside ? 16u : 0u);
    }
}

template <class A, u32 W, u32 WP>
__device__ __forceinline__ void attend(AttendShared<WP> &shared, const u8 *qkv, const element::Out<A> &out, u32 rows, u32 heads,
                                       u32 group, float scale, const int *spans) {
    static_assert(A::bytes == 2, "vision attention requires a bf16 or f16 activation element");
    constexpr u32 PITCH = AttendShared<WP>::PITCH;
    constexpr u32 ATTEND_KEYS = AttendShared<WP>::KEYS;
    constexpr u32 DK = WP / 16;          // k16 steps over the head width
    constexpr u32 KN = ATTEND_KEYS / 8;  // n8 score tiles per key tile
    constexpr u32 DN = WP / 8;           // n8 output tiles
    const u32 head = blockIdx.y;
    const u64 kv_heads = heads / group;
    const u64 row_stride = ((u64)heads + 2 * kv_heads) * WP;
    const u64 key_column = ((u64)heads + head / group) * WP;
    const u64 value_column = key_column + kv_heads * WP;
    const u32 first_row = blockIdx.x * ATTEND_ROWS;
    const u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const u32 g = lane / 4, t = lane % 4;
    const float scale2 = scale * 1.4426950408889634f;

    // The keys of this lane's two rows (g and g + 8 of its warp's 16), and
    // the keys the block walks.
    u32 row_first[2] = {0, 0}, row_end[2] = {rows, rows};
    u32 walk_first = 0, walk_end = rows;
    if (spans) {
        u32 low = rows, high = 0;
#pragma unroll
        for (u32 h = 0; h < 2; ++h) {
            const u32 r = first_row + warp * 16 + g + 8 * h;
            const u32 row = min(r, rows - 1);
            row_first[h] = (u32)spans[row * 2];
            row_end[h] = (u32)spans[row * 2 + 1];
            if (r < rows) {
                low = min(low, row_first[h]);
                high = max(high, row_end[h]);
            }
        }
        low = seismic_redux_min_u32(low);
        high = seismic_redux_max_u32(high);
        if (lane == 0) {
            shared.bounds[0][warp] = low;
            shared.bounds[1][warp] = high;
        }
        __syncthreads();
        walk_first = min(min(shared.bounds[0][0], shared.bounds[0][1]),
                         min(shared.bounds[0][2], shared.bounds[0][3]));
        walk_end = max(max(shared.bounds[1][0], shared.bounds[1][1]),
                       max(shared.bounds[1][2], shared.bounds[1][3]));
    }

    attend_stage<WP>(shared.q, qkv, row_stride, (u64)head * WP, first_row, ATTEND_ROWS, rows);
    attend_stage<WP>(shared.k[0], qkv, row_stride, key_column, walk_first, ATTEND_KEYS, rows);
    attend_stage<WP>(shared.v[0], qkv, row_stride, value_column, walk_first, ATTEND_KEYS, rows);
    seismic_cp_async_commit();

    u32 q[DK][4];
    float output[DN][4];
#pragma unroll
    for (u32 d = 0; d < DN; ++d)
#pragma unroll
        for (u32 e = 0; e < 4; ++e)
            output[d][e] = 0.0f;
    const float negative_infinity = -__int_as_float(0x7f800000);
    float maximum[2] = {negative_infinity, negative_infinity};
    float denominator[2] = {0.0f, 0.0f};

    const u32 tiles = (walk_end - walk_first + ATTEND_KEYS - 1) / ATTEND_KEYS;
    for (u32 tile = 0; tile < tiles; ++tile) {
        const u32 stage = tile % 2;
        if (tile + 1 < tiles) {
            const u32 next = walk_first + (tile + 1) * ATTEND_KEYS;
            attend_stage<WP>(shared.k[1 - stage], qkv, row_stride, key_column, next, ATTEND_KEYS, rows);
            attend_stage<WP>(shared.v[1 - stage], qkv, row_stride, value_column, next, ATTEND_KEYS, rows);
        }
        seismic_cp_async_commit();
        seismic_cp_async_wait<1>();
        __syncthreads();
        if (tile == 0) {
#pragma unroll
            for (u32 d = 0; d < DK; ++d)
                seismic_ldmatrix_x4(q[d], shared.q + (warp * 16 + lane % 16) * PITCH + d * 16 + (lane / 16) * 8);
        }
        const u16 *ks = shared.k[stage];
        const u16 *vs = shared.v[stage];
        float scores[KN][4];
#pragma unroll
        for (u32 j = 0; j < KN; ++j)
#pragma unroll
            for (u32 e = 0; e < 4; ++e)
                scores[j][e] = 0.0f;
#pragma unroll
        for (u32 d = 0; d < DK; ++d) {
#pragma unroll
            for (u32 j = 0; j < KN; j += 2) {
                u32 b[4];
                seismic_ldmatrix_x4(b, ks + (j * 8 + lane % 8 + (lane / 16) * 8) * PITCH + d * 16 + ((lane / 8) % 2) * 8);
                const u32 b0[2] = {b[0], b[1]};
                const u32 b1[2] = {b[2], b[3]};
                Mma<A>::run(scores[j], q[d], b0);
                Mma<A>::run(scores[j + 1], q[d], b1);
            }
        }
        const u32 key0 = walk_first + tile * ATTEND_KEYS;
        float tile_maximum[2] = {negative_infinity, negative_infinity};
#pragma unroll
        for (u32 j = 0; j < KN; ++j)
#pragma unroll
            for (u32 e = 0; e < 4; ++e) {
                const u32 key = key0 + j * 8 + 2 * t + (e % 2);
                float s = scores[j][e] * scale2;
                if (key >= rows || key < row_first[e / 2] || key >= row_end[e / 2])
                    s = negative_infinity;
                scores[j][e] = s;
                tile_maximum[e / 2] = fmaxf(tile_maximum[e / 2], s);
            }
        // A row that has seen no key of its span yet keeps its (empty) state.
        float carry[2];
        bool seen[2];
#pragma unroll
        for (u32 h = 0; h < 2; ++h) {
            tile_maximum[h] = fmaxf(tile_maximum[h], seismic_shfl_xor_f32(tile_maximum[h], 1));
            tile_maximum[h] = fmaxf(tile_maximum[h], seismic_shfl_xor_f32(tile_maximum[h], 2));
            const float next = fmaxf(maximum[h], tile_maximum[h]);
            seen[h] = next > negative_infinity;
            carry[h] = seen[h] ? exp2f(maximum[h] - next) : 1.0f;
            maximum[h] = next;
        }
        // Probabilities as A fragments: score tiles 2c and 2c + 1 are the
        // k16 step c of the P V product.
        u32 p[KN / 2][4];
        float tile_sum[2] = {0.0f, 0.0f};
#pragma unroll
        for (u32 j = 0; j < KN; ++j) {
            float v[4];
#pragma unroll
            for (u32 e = 0; e < 4; ++e) {
                v[e] = seen[e / 2] ? exp2f(scores[j][e] - maximum[e / 2]) : 0.0f;
                tile_sum[e / 2] += v[e];
            }
            p[j / 2][(j % 2) * 2 + 0] = A::pack2(v[0], v[1]);
            p[j / 2][(j % 2) * 2 + 1] = A::pack2(v[2], v[3]);
        }
#pragma unroll
        for (u32 h = 0; h < 2; ++h) {
            tile_sum[h] += seismic_shfl_xor_f32(tile_sum[h], 1);
            tile_sum[h] += seismic_shfl_xor_f32(tile_sum[h], 2);
            denominator[h] = fmaf(denominator[h], carry[h], tile_sum[h]);
        }
#pragma unroll
        for (u32 d = 0; d < DN; ++d)
#pragma unroll
            for (u32 e = 0; e < 4; ++e)
                output[d][e] *= carry[e / 2];
#pragma unroll
        for (u32 c = 0; c < KN / 2; ++c) {
            // p[c] = (row g, keys 16c + 2t..), (row g + 8, ..), (row g, keys 16c + 8 + 2t..), (row g + 8, ..)
            const u32 a[4] = {p[c][0], p[c][1], p[c][2], p[c][3]};
#pragma unroll
            for (u32 d = 0; d < DN; d += 2) {
                u32 b[4];
                seismic_ldmatrix_x4_trans(b, vs + (c * 16 + lane % 8 + ((lane / 8) % 2) * 8) * PITCH + d * 8
                                                 + (lane / 16) * 8);
                const u32 b0[2] = {b[0], b[1]};
                const u32 b1[2] = {b[2], b[3]};
                Mma<A>::run(output[d], a, b0);
                Mma<A>::run(output[d + 1], a, b1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (u32 h = 0; h < 2; ++h) {
        const u32 row = first_row + warp * 16 + g + 8 * h;
        if (row >= rows)
            continue;
        const float inverse = 1.0f / denominator[h];
#pragma unroll
        for (u32 d = 0; d < DN; ++d)
            if (d * 8 + 2 * t < W)
                out.put2(((u64)row * heads + head) * W + d * 8 + 2 * t, output[d][2 * h] * inverse,
                         output[d][2 * h + 1] * inverse);
    }
}

} // namespace vision
