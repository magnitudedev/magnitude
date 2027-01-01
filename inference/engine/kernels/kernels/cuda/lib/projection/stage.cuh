// stage shared projection mechanisms; included at the original declaration point.
// ---------------------------------------------------------------------------
// Prologues. Each forms x[m, k] rounded to A from FACTORS per-row factors:
//   prepare_row(shared, m, tmp) whole block: factors of row m at shared[0..]
//   value(factors, m, k)        x[m, k]
// A GEMV reads its operands through `pair(factors, m, k)` (the operand bits
// of (x[m, k], x[m, k + 1])), which only the prologues read in place provide.
// `STAGED` is false when the input can be read in place.

template <class E, class Rows> struct Plain {
    const u8 *x;
    u64 stride;
    Rows rows;
    static constexpr bool STAGED = !Same<E, Act>::value || !Same<Rows, AllRows>::value;
    static constexpr int FACTORS = 0;
    static constexpr bool VEC4 = true;
    __device__ __forceinline__ void prepare_row(float *, u32, float *) const {}
    __device__ __forceinline__ float value(const float *, u32 m, u64 k) const {
        return Act::round(element::at<E>(x, rows(m) * stride + k));
    }
    __device__ __forceinline__ bool can_vec4(u32 m) const {
        const u8 *row = x + rows(m) * stride * E::bytes;
        return (reinterpret_cast<u64>(row) & (4 * E::bytes - 1)) == 0ull;
    }
    __device__ __forceinline__ void value4(const float *, u32 m, u64 k, float (&out)[4]) const {
        element::span<E, 4, false>(x, rows(m) * stride + k, out);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out[j] = Act::round(out[j]);
    }
    // A view's base and stride are only element-aligned: the wide loads are
    // taken where they hold, single 16-bit loads elsewhere.
    __device__ __forceinline__ u32 pair(const float *, u32 m, u64 k) const {
        static_assert(!STAGED, "a GEMV reads staged rows");
        const u8 *at = x + (rows(m) * stride + k) * 2;
        if (stride % 2 == 0 && ((u64)x & 3) == 0)
            return *reinterpret_cast<const u32 *>(at);
        const u16 *values = reinterpret_cast<const u16 *>(at);
        return (u32)values[0] | (u32)values[1] << 16;
    }
    // The operand bits of x[m, k .. k + 3], k a multiple of 4 (`gemv_entries_kblock`).
    __device__ __forceinline__ uint2 quad(const float *, u32 m, u64 k) const {
        static_assert(!STAGED, "a GEMV reads staged rows");
        const u8 *at = x + (rows(m) * stride + k) * 2;
        if (stride % 4 == 0 && ((u64)x & 7) == 0)
            return *reinterpret_cast<const uint2 *>(at);
        const u16 *values = reinterpret_cast<const u16 *>(at);
        return make_uint2((u32)values[0] | (u32)values[1] << 16, (u32)values[2] | (u32)values[3] << 16);
    }
    // The operand bits of x[m, k .. k + 7], k a multiple of 8 (`gemv_rows`).
    __device__ __forceinline__ uint4 octet(const float *, u32 m, u64 k) const {
        static_assert(!STAGED, "a GEMV reads staged rows");
        const u8 *at = x + (rows(m) * stride + k) * 2;
        if (stride % 8 == 0 && ((u64)x & 15) == 0)
            return *reinterpret_cast<const uint4 *>(at);
        const u16 *values = reinterpret_cast<const u16 *>(at);
        u32 w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            w[j] = (u32)values[2 * j] | (u32)values[2 * j + 1] << 16;
        return make_uint4(w[0], w[1], w[2], w[3]);
    }
    __device__ __forceinline__ const u8 *packed_row(u32 m) const { return x + (rows(m) * stride) * 2; }
    __device__ __forceinline__ void ordered_inverses(u32, float *, u32 = 0u, float * = nullptr, u32 = 512u) const {}
    __device__ __forceinline__ float ordered_at(u32 m, u64 c, float) const { return value(nullptr, m, c); }
    __device__ __forceinline__ void ordered_at4(u32 m, u64 c, float, float (&out)[4]) const {
        value4(nullptr, m, c, out);
    }
    __device__ __forceinline__ bool can_vec8(u32 m) const {
        const u8 *row = x + rows(m) * stride * E::bytes;
        constexpr u64 align = (8 * E::bytes < 16) ? (8 * E::bytes) : 16;
        return (reinterpret_cast<u64>(row) & (align - 1ull)) == 0ull;
    }
    __device__ __forceinline__ void ordered_at8(u32 m, u64 c, float, float (&out)[8]) const {
        element::span<E, 8, false>(x, rows(m) * stride + c, out);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            out[j] = Act::round(out[j]);
    }
};

// Multi-row activation slice (`x`, `stride` Act elements per row, 16-byte aligned
// with `stride % 8 == 0`) staged in shared memory for zero-conflict GEMV loads.
struct SharedRows {
    const u8 *x;
    u64 stride;
    static constexpr bool STAGED = false;
    static constexpr int FACTORS = 0;
    static constexpr bool VEC4 = true;
    __device__ __forceinline__ void prepare_row(float *, u32, float *) const {}
    __device__ __forceinline__ float value(const float *, u32 m, u64 k) const {
        return element::at<Act>(x, (u64)m * stride + k);
    }
    __device__ __forceinline__ bool can_vec4(u32) const { return true; }
    __device__ __forceinline__ void value4(const float *, u32 m, u64 k, float (&out)[4]) const {
        element::span<Act, 4, true>(x, (u64)m * stride + k, out);
    }
    __device__ __forceinline__ u32 pair(const float *, u32 m, u64 k) const {
        return *reinterpret_cast<const u32 *>(x + ((u64)m * stride + k) * 2);
    }
    __device__ __forceinline__ uint2 quad(const float *, u32 m, u64 k) const {
        return *reinterpret_cast<const uint2 *>(x + ((u64)m * stride + k) * 2);
    }
    __device__ __forceinline__ uint4 octet(const float *, u32 m, u64 k) const {
        return *reinterpret_cast<const uint4 *>(x + ((u64)m * stride + k) * 2);
    }
};

// Packed NVFP4 operand rows at 16-bit row pitch (`GemvSource`).
struct PackedPlain {
    const u8 *x;
    u64 stride;
    static constexpr bool STAGED = false;
    static constexpr int FACTORS = 0;
    __device__ __forceinline__ const u8 *packed_row(u32 m) const { return x + (u64)m * stride * 2; }
};

// A scalar source with independent row and column strides. It publishes
// semantic Act into owned staging; it is never a direct tensor operand view.
template <class E, class Rows> struct Strided {
    const u8 *x;
    u64 row_stride;
    u64 column_stride;
    Rows rows;
    static constexpr bool STAGED = true;
    static constexpr int FACTORS = 0;
    static constexpr bool VEC4 = true;
    __device__ __forceinline__ void prepare_row(float *, u32, float *) const {}
    __device__ __forceinline__ float value(const float *, u32 m, u64 k) const {
        return Act::round(element::at<E>(x, rows(m) * row_stride + k * column_stride));
    }
    __device__ __forceinline__ bool can_vec4(u32 m) const {
        if (column_stride != 1ull)
            return false;
        const u8 *row = x + rows(m) * row_stride * E::bytes;
        return (reinterpret_cast<u64>(row) & (4 * E::bytes - 1)) == 0ull;
    }
    __device__ __forceinline__ void value4(const float *, u32 m, u64 k, float (&out)[4]) const {
        element::span<E, 4, false>(x, rows(m) * row_stride + k, out);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out[j] = Act::round(out[j]);
    }
};

// Coalesced float4 square sum over `row[0 .. width)` with exact FMA
// accumulation, falling back to scalar when `row` is not 16-byte aligned.
__device__ __forceinline__ float row_squares(const float *row, u64 width, u32 first, u32 step) {
    float total = 0.0f;
    if ((reinterpret_cast<u64>(row) & 15ull) == 0ull) {
        const u64 vec_width = width & ~3ull;
        const u64 step4 = (u64)step * 4ull;
        for (u64 k = (u64)first * 4ull; k < vec_width; k += step4) {
            const float4 v = *reinterpret_cast<const float4 *>(row + k);
            total = seismic_fma_rn(v.x, v.x, total);
            total = seismic_fma_rn(v.y, v.y, total);
            total = seismic_fma_rn(v.z, v.z, total);
            total = seismic_fma_rn(v.w, v.w, total);
        }
        for (u64 k = vec_width + first; k < width; k += step)
            total = seismic_fma_rn(row[k], row[k], total);
    } else {
        for (u64 k = first; k < width; k += step)
            total = seismic_fma_rn(row[k], row[k], total);
    }
    return total;
}

constexpr u32 ROW_LANES = 256u;

template <class Partial>
__device__ __forceinline__ float row_total(const Partial &partial, float *scratch) {
    __syncthreads();
    for (u32 lane = threadIdx.x; lane < ROW_LANES; lane += blockDim.x) {
        const float value = seismic_warp_sum_f32(partial(lane));
        if (threadIdx.x % 32u == 0u)
            scratch[lane / 32u] = value;
    }
    __syncthreads();
    float total = 0.0f;
    for (u32 warp = 0u; warp < ROW_LANES / 32u; ++warp)
        total += scratch[warp];
    return total;
}

// RMS normalization of an F32 residual: x = round_A(t * rsqrt(sum t^2 / K + eps) * w).
template <class NORM, class Rows> struct Rms {
    const float *x;
    u64 stride;
    const u8 *norm;
    float eps;
    u64 width;
    Rows rows;
    static constexpr bool STAGED = true;
    static constexpr int FACTORS = 1;
    static constexpr bool VEC4 = true;
    static constexpr bool SINGLE_PASS_RMS = true;
    __device__ __forceinline__ float squares(u32 m, u32 first, u32 step) const {
        return row_squares(x + rows(m) * stride, width, first, step);
    }
    __device__ __forceinline__ float inverse(float total) const { return rsqrtf(total / (float)width + eps); }
    __device__ __forceinline__ void prepare_row(float *shared, u32 m, float *scratch) const {
        const float total = row_total([&](u32 lane) { return squares(m, lane, ROW_LANES); }, scratch);
        if (threadIdx.x == 0)
            shared[0] = inverse(total);
    }
    __device__ __forceinline__ float formed(float inv, u32 m, u64 k) const {
        return x[rows(m) * stride + k] * inv * element::at<NORM>(norm, k);
    }
    __device__ __forceinline__ float value(const float *factors, u32 m, u64 k) const {
        return Act::round(formed(factors[0], m, k));
    }
    __device__ __forceinline__ bool can_vec4(u32 m) const {
        const float *row = x + rows(m) * stride;
        return (reinterpret_cast<u64>(row) & 15ull) == 0ull &&
               (reinterpret_cast<u64>(norm) & (4 * NORM::bytes - 1)) == 0ull;
    }
    __device__ __forceinline__ void value4_from_cached(float inv, float4 v, u64 k, float (&out)[4]) const {
        float w[4];
        element::span<NORM, 4, true>(norm, k, w);
        out[0] = Act::round(v.x * inv * w[0]);
        out[1] = Act::round(v.y * inv * w[1]);
        out[2] = Act::round(v.z * inv * w[2]);
        out[3] = Act::round(v.w * inv * w[3]);
    }
    __device__ __forceinline__ void value4(const float *factors, u32 m, u64 k, float (&out)[4]) const {
        const float4 v = *reinterpret_cast<const float4 *>(x + rows(m) * stride + k);
        value4_from_cached(factors[0], v, k, out);
    }
};

// The sum in part order of the PARTS width-wide parts of an F32 row, a
// hyper-connection mix site's per-stream partials (`form_input` without a
// norm): x = round_A(sum_p t[p * width + k]). Its fields are `Rms`'s, so an
// entry selects either by its norm's extent (`Input`); `norm` and `eps` are
// not read.
template <class NORM, class Rows, u64 PARTS> struct Summed {
    const float *x;
    u64 stride;
    const u8 *norm;
    float eps;
    u64 width;
    Rows rows;
    static constexpr bool STAGED = true;
    static constexpr int FACTORS = 0;
    static constexpr bool VEC4 = true;
    __device__ __forceinline__ void prepare_row(float *, u32, float *) const {}
    __device__ __forceinline__ float value(const float *, u32 m, u64 k) const {
        const float *row = x + rows(m) * stride;
        float sum = 0.0f;
#pragma unroll
        for (u64 part = 0; part < PARTS; ++part)
            sum = seismic_add_rn(sum, row[part * width + k]);
        return Act::round(sum);
    }
    __device__ __forceinline__ bool can_vec4(u32 m) const {
        const float *row = x + rows(m) * stride;
        return (reinterpret_cast<u64>(row) & 15ull) == 0ull && (PARTS <= 1 || (width & 3ull) == 0ull);
    }
    __device__ __forceinline__ void value4(const float *, u32 m, u64 k, float (&out)[4]) const {
        const float *row = x + rows(m) * stride;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (u64 part = 0; part < PARTS; ++part) {
            const float4 v = *reinterpret_cast<const float4 *>(row + part * width + k);
            s0 = seismic_add_rn(s0, v.x);
            s1 = seismic_add_rn(s1, v.y);
            s2 = seismic_add_rn(s2, v.z);
            s3 = seismic_add_rn(s3, v.w);
        }
        out[0] = Act::round(s0);
        out[1] = Act::round(s1);
        out[2] = Act::round(s2);
        out[3] = Act::round(s3);
    }
};

// The per-stream RMS normalization of STREAMS hyper-connection streams of
// `width` columns each (`group_rms`, `stream_mix_down`), one factor (the
// stream's inverse) per stream:
// x = round_A(t[k] * inverse[k / width] * w[k]).
template <class NORM, class Rows, u32 STREAMS, u64 WIDTH = 0> struct GroupRms {
    const float *x;
    u64 stride;
    const u8 *norm;
    float eps;
    u64 width;
    Rows rows;
    static constexpr bool STAGED = true;
    static constexpr int FACTORS = STREAMS;
    static constexpr bool VEC4 = true;
    static constexpr bool SINGLE_PASS_RMS = (STREAMS == 1);
    __device__ __forceinline__ u64 stream_of(u64 k) const {
        if constexpr (STREAMS == 1)
            return 0ull;
        else if constexpr (WIDTH != 0)
            return k / WIDTH;
        else
            return k / width;
    }
    __device__ __forceinline__ float squares(u32 m, u32 stream, u32 first, u32 step) const {
        return row_squares(x + rows(m) * stride + stream * width, width, first, step);
    }
    __device__ __forceinline__ void prepare_row(float *shared, u32 m, float *scratch) const {
#pragma unroll 1
        for (u32 stream = 0; stream < STREAMS; ++stream) {
            const float total = row_total([&](u32 lane) { return squares(m, stream, lane, ROW_LANES); }, scratch);
            if (threadIdx.x == 0)
                shared[stream] = rsqrtf(total / (float)width + eps);
        }
    }
    __device__ __forceinline__ float formed(const float *factors, u32 m, u64 k) const {
        return x[rows(m) * stride + k] * factors[stream_of(k)] * element::at<NORM>(norm, k);
    }
    __device__ __forceinline__ float value(const float *factors, u32 m, u64 k) const {
        return Act::round(formed(factors, m, k));
    }
    __device__ __forceinline__ bool can_vec4(u32 m) const {
        const float *row = x + rows(m) * stride;
        return (width & 3ull) == 0ull && (reinterpret_cast<u64>(row) & 15ull) == 0ull &&
               (reinterpret_cast<u64>(norm) & (4 * NORM::bytes - 1)) == 0ull;
    }
    __device__ __forceinline__ void value4_from_cached(float inv, float4 v, u64 k, float (&out)[4]) const {
        float w[4];
        element::span<NORM, 4, true>(norm, k, w);
        out[0] = Act::round(v.x * inv * w[0]);
        out[1] = Act::round(v.y * inv * w[1]);
        out[2] = Act::round(v.z * inv * w[2]);
        out[3] = Act::round(v.w * inv * w[3]);
    }
    __device__ __forceinline__ void value4(const float *factors, u32 m, u64 k, float (&out)[4]) const {
        const float4 v = *reinterpret_cast<const float4 *>(x + rows(m) * stride + k);
        value4_from_cached(factors[stream_of(k)], v, k, out);
    }
};

// An entry's input prologue (`form_input`): RMS normalization with a norm
// of NORM_EXTENT values, or the sum of PARTS partials without one.
template <class NORM, class Rows, u64 NORM_EXTENT, u64 PARTS> struct InputOf {
    using type = Rms<NORM, Rows>;
};
template <class NORM, class Rows, u64 PARTS> struct InputOf<NORM, Rows, 0, PARTS> {
    using type = Summed<NORM, Rows, PARTS>;
};
template <class NORM, class Rows, u64 NORM_EXTENT, u64 PARTS>
using Input = typename InputOf<NORM, Rows, NORM_EXTENT, PARTS>::type;

template <class Pro, class = void> struct has_vec4 {
    static constexpr bool value = false;
};
template <class Pro> struct has_vec4<Pro, decltype(void(Pro::VEC4))> {
    static constexpr bool value = Pro::VEC4;
};

template <class Pro, class = void> struct has_single_pass_rms {
    static constexpr bool value = false;
};
template <class Pro> struct has_single_pass_rms<Pro, decltype(void(Pro::SINGLE_PASS_RMS))> {
    static constexpr bool value = Pro::SINGLE_PASS_RMS;
};

template <class Pro> __device__ __forceinline__ bool pro_can_vec4(const Pro &pro, u32 m) {
    if constexpr (has_vec4<Pro>::value)
        return pro.can_vec4(m);
    else
        return false;
}

template <class Pro>
__device__ __forceinline__ void pro_value4(const Pro &pro, const float *factors, u32 m, u64 k, float (&out)[4]) {
    if constexpr (has_vec4<Pro>::value) {
        pro.value4(factors, m, k, out);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out[j] = pro.value(factors, m, k + j);
    }
}

template <class Pro>
__device__ __forceinline__ void pro_load4(const Pro &pro, bool vec4, const float *factors, u32 m, u64 k,
                                          float (&out)[4]) {
    if (vec4) {
        pro_value4(pro, factors, m, k, out);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out[j] = pro.value(factors, m, k + j);
    }
}

// ---------------------------------------------------------------------------
// NVFP4 operand rows (<seismic/activation.cuh>, `packets::nvfp4`): the row's
// global scale over its peak, and each 16-value block's scale and codes.

namespace nvfp4_stage {

// Row m's global scale g, by the whole block.
template <bool FOUR_OVER_SIX_MAE = false, class Pro>
__device__ __forceinline__ float row_global(const Pro &pro, const float *factors, u32 m, u64 K, float *scratch) {
    float amax = 0.0f;
    if (pro_can_vec4(pro, m)) {
        const u64 k4 = K & ~3ull;
        const u64 step4 = (u64)blockDim.x * 4ull;
        for (u64 k = (u64)threadIdx.x * 4ull; k < k4; k += step4) {
            float v[4];
            pro_value4(pro, factors, m, k, v);
            amax = packets::peak_with(amax, v[0]);
            amax = packets::peak_with(amax, v[1]);
            amax = packets::peak_with(amax, v[2]);
            amax = packets::peak_with(amax, v[3]);
        }
        for (u64 k = k4 + threadIdx.x; k < K; k += blockDim.x)
            amax = packets::peak_with(amax, pro.value(factors, m, k));
    } else {
        for (u64 k = threadIdx.x; k < K; k += blockDim.x)
            amax = packets::peak_with(amax, pro.value(factors, m, k));
    }
    return packets::nvfp4::global_scale<FOUR_OVER_SIX_MAE>(reduce::group_peak(amax, scratch));
}

// Row m's global scale g, by one warp (32 lanes, Pro::FACTORS == 0, zero SMEM
// and zero block barriers), bit-for-bit identical to `row_global`.
template <bool FOUR_OVER_SIX_MAE = false, class Pro>
__device__ __forceinline__ float row_global_warp(const Pro &pro, u32 m, u64 K, u32 lane) {
    static_assert(Pro::FACTORS == 0, "row_global_warp requires a factor-free prologue");
    const float factors[1] = {0.0f};
    float amax = 0.0f;
    if (pro_can_vec4(pro, m)) {
        const u64 k4 = K & ~3ull;
        for (u64 k = (u64)lane * 4ull; k < k4; k += 128ull) {
            float v[4];
            pro_value4(pro, factors, m, k, v);
            amax = packets::peak_with(amax, v[0]);
            amax = packets::peak_with(amax, v[1]);
            amax = packets::peak_with(amax, v[2]);
            amax = packets::peak_with(amax, v[3]);
        }
        for (u64 k = k4 + lane; k < K; k += 32ull)
            amax = packets::peak_with(amax, pro.value(factors, m, k));
    } else {
        for (u64 k = lane; k < K; k += 32ull)
            amax = packets::peak_with(amax, pro.value(factors, m, k));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        amax = packets::peak_with(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    return packets::nvfp4::global_scale<FOUR_OVER_SIX_MAE>(amax);
}

// The 16-value block `block` of row m under global scale g: its UE4M3
// scale s and each value's E2M1 code value q, the operand q * g * s; s NaN
// and every q 0 under a NaN g (the block's own peak need not carry NaN).
// With FOUR_OVER_SIX_MAE, selects s_4 = ue4m3(amax/(4g)) iff MAE(4) < MAE(6)
// (ties keep s_6), matching `operand_rows.seismic` and `native-cpu` bit for bit.
template <bool FOUR_OVER_SIX_MAE = false, class Pro>
__device__ __forceinline__ void block_operands(const Pro &pro, const float *factors, u32 m, u64 block, float g,
                                               float &s, float (&q)[16]) {
    float maximum = 0.0f;
    const u64 base = block * 16;
    if (pro_can_vec4(pro, m)) {
#pragma unroll
        for (int j = 0; j < 16; j += 4) {
            float v[4];
            pro_value4(pro, factors, m, base + j, v);
            q[j + 0] = v[0];
            q[j + 1] = v[1];
            q[j + 2] = v[2];
            q[j + 3] = v[3];
            maximum = fmaxf(maximum, fabsf(v[0]));
            maximum = fmaxf(maximum, fabsf(v[1]));
            maximum = fmaxf(maximum, fabsf(v[2]));
            maximum = fmaxf(maximum, fabsf(v[3]));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            q[j] = pro.value(factors, m, base + j);
            maximum = fmaxf(maximum, fabsf(q[j]));
        }
    }
    const float s6 = packets::nvfp4::block_scale(maximum, g);
    if constexpr (FOUR_OVER_SIX_MAE) {
        const float s4 = packets::nvfp4::block_scale_4(maximum, g);
        const float d6 = __fmul_rn(g, s6);
        const float d4 = __fmul_rn(g, s4);
        const packets::nvfp4::Thresholds th6 = packets::nvfp4::Thresholds::of(d6);
        const packets::nvfp4::Thresholds th4 = packets::nvfp4::Thresholds::of(d4);
        float q6[16], q4[16];
        float mae6 = 0.0f, mae4 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float xv = q[j];
            q6[j] = th6.code_value(xv);
            q4[j] = th4.code_value(xv);
            const float r6 = __fmul_rn(q6[j], d6);
            const float r4 = __fmul_rn(q4[j], d4);
            mae6 = seismic_add_rn(mae6, fabsf(seismic_add_rn(r6, -xv)));
            mae4 = seismic_add_rn(mae4, fabsf(seismic_add_rn(r4, -xv)));
        }
        const bool use4 = mae4 < mae6;
        s = use4 ? s4 : s6;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            q[j] = use4 ? q4[j] : q6[j];
    } else {
        s = s6;
        const float d = __fmul_rn(g, s);
        const packets::nvfp4::Thresholds th = packets::nvfp4::Thresholds::of(d);
#pragma unroll
        for (int j = 0; j < 16; ++j)
            q[j] = th.code_value(q[j]);
    }
}

// Quantize 16 preloaded values `xv[0..15]` (with `maximum = max |xv|`) under
// global scale `g` into UE4M3 `scale_field` and packed E2M1 `codes` (uint2).
// Hoists `Thresholds::fast` out of the 16-element loop and computes the scale-6
// pass before scale-4 so `th6` and `th4` never overlap in registers, preserving
// bit-exact sequential j=0..15 IEEE-754 RN MAE and `mae4 < mae6` tie-break.
template <bool FOUR_OVER_SIX_MAE = false>
__device__ __forceinline__ void block_packed_codes_from_vals(const float (&xv)[16], float maximum, float g,
                                                             u8 &scale_field, uint2 &codes) {
    auto quant_pass = [&](const packets::nvfp4::Thresholds &th, uint2 &out_codes, float &mae) {
        out_codes = make_uint2(0u, 0u);
        mae = 0.0f;
        if (th.fast) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float x = xv[j];
                const float a = fabsf(x);
                u32 idx;
                float m;
                if (a < th.t3) {
                    if (a < th.t1) {
                        const bool z = a <= th.t0;
                        idx = z ? 0u : 1u;
                        m = z ? 0.0f : 0.5f;
                    } else {
                        const bool o = a <= th.t2;
                        idx = o ? 2u : 3u;
                        m = o ? 1.0f : 1.5f;
                    }
                } else {
                    if (a < th.t5) {
                        const bool w = a <= th.t4;
                        idx = w ? 4u : 5u;
                        m = w ? 2.0f : 3.0f;
                    } else {
                        const bool f = a <= th.t6;
                        idx = f ? 6u : 7u;
                        m = f ? 4.0f : (a > th.t6 ? 6.0f : a);
                    }
                }
                const u32 c = idx | ((x < 0.0f && idx != 0u) ? 8u : 0u);
                if (j < 8)
                    out_codes.x |= c << (4 * j);
                else
                    out_codes.y |= c << (4 * (j - 8));
                if constexpr (FOUR_OVER_SIX_MAE) {
                    const float r_abs = __fmul_rn(m, th.d);
                    mae = seismic_add_rn(mae, fabsf(seismic_add_rn(r_abs, -a)));
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float x = xv[j];
                float q;
                const u32 c = th.code_and_value(x, q);
                if (j < 8)
                    out_codes.x |= c << (4 * j);
                else
                    out_codes.y |= c << (4 * (j - 8));
                if constexpr (FOUR_OVER_SIX_MAE) {
                    const float r = __fmul_rn(q, th.d);
                    mae = seismic_add_rn(mae, fabsf(seismic_add_rn(r, -x)));
                }
            }
        }
    };
    const float s6 = packets::nvfp4::block_scale(maximum, g);
    const float d6 = __fmul_rn(g, s6);
    uint2 codes6;
    float mae6;
    quant_pass(packets::nvfp4::Thresholds::of(d6), codes6, mae6);
    if constexpr (FOUR_OVER_SIX_MAE) {
        const float s4 = packets::nvfp4::block_scale_4(maximum, g);
        const float d4 = __fmul_rn(g, s4);
        uint2 codes4;
        float mae4;
        quant_pass(packets::nvfp4::Thresholds::of(d4), codes4, mae4);
        const bool use4 = mae4 < mae6;
        scale_field = (u8)packets::nvfp4::ue4m3_field(use4 ? s4 : s6);
        codes = use4 ? codes4 : codes6;
    } else {
        scale_field = (u8)packets::nvfp4::ue4m3_field(s6);
        codes = codes6;
    }
}

// Direct packed form of `block_operands`: packs E2M1 nibbles on the fly into
// `codes` (uint2) without materializing 32 float candidate registers (`q6[16]`,
// `q4[16]`), preserving exact sequential j=0..15 IEEE-754 RN MAE and `mae4 < mae6`
// tie-break.
template <bool FOUR_OVER_SIX_MAE = false, class Pro>
__device__ __forceinline__ void block_packed_codes(const Pro &pro, const float *factors, u32 m, u64 block, float g,
                                                   u8 &scale_field, uint2 &codes) {
    float xv[16];
    float maximum = 0.0f;
    const u64 base = block * 16;
    if (pro_can_vec4(pro, m)) {
#pragma unroll
        for (int j = 0; j < 16; j += 4) {
            float v[4];
            pro_value4(pro, factors, m, base + j, v);
            xv[j + 0] = v[0];
            xv[j + 1] = v[1];
            xv[j + 2] = v[2];
            xv[j + 3] = v[3];
            maximum = fmaxf(maximum, fabsf(v[0]));
            maximum = fmaxf(maximum, fabsf(v[1]));
            maximum = fmaxf(maximum, fabsf(v[2]));
            maximum = fmaxf(maximum, fabsf(v[3]));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            xv[j] = pro.value(factors, m, base + j);
            maximum = fmaxf(maximum, fabsf(xv[j]));
        }
    }
    block_packed_codes_from_vals<FOUR_OVER_SIX_MAE>(xv, maximum, g, scale_field, codes);
}

// 4-lane-per-16-value-block quantization of a quad's 4 values `v[0..3]` into
// `out[0..3]` under global scale `g` (must be called converged across all 32
// lanes of the warp). Uses zero-division thresholds and a 2-shuffle tree MAE
// reduction with an exact sequential j=0..15 tie-guard whenever `|mae4 - mae6|`
// is within the 16-element rounding bound, preserving bit-exact parity.
template <bool FOUR_OVER_SIX_MAE>
__device__ __forceinline__ void quad_quantize_16(const float (&v)[4], float g, float (&out)[4]) {
    float maximum = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1));
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2));
    const float s6 = packets::nvfp4::block_scale(maximum, g);
    const float d6 = __fmul_rn(g, s6);
    const packets::nvfp4::Thresholds th6 = packets::nvfp4::Thresholds::of(d6);
    float r6[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        r6[j] = __fmul_rn(th6.code_value(v[j]), d6);
    if constexpr (!FOUR_OVER_SIX_MAE) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out[j] = r6[j];
    } else {
        const float s4 = packets::nvfp4::block_scale_4(maximum, g);
        const float d4 = __fmul_rn(g, s4);
        const packets::nvfp4::Thresholds th4 = packets::nvfp4::Thresholds::of(d4);
        float r4[4], e6[4], e4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r4[j] = __fmul_rn(th4.code_value(v[j]), d4);
            e6[j] = fabsf(seismic_add_rn(r6[j], -v[j]));
            e4[j] = fabsf(seismic_add_rn(r4[j], -v[j]));
        }
        float m6 = seismic_add_rn(seismic_add_rn(e6[0], e6[1]), seismic_add_rn(e6[2], e6[3]));
        float m4 = seismic_add_rn(seismic_add_rn(e4[0], e4[1]), seismic_add_rn(e4[2], e4[3]));
        m6 = seismic_add_rn(m6, __shfl_xor_sync(0xffffffffu, m6, 1));
        m6 = seismic_add_rn(m6, __shfl_xor_sync(0xffffffffu, m6, 2));
        m4 = seismic_add_rn(m4, __shfl_xor_sync(0xffffffffu, m4, 1));
        m4 = seismic_add_rn(m4, __shfl_xor_sync(0xffffffffu, m4, 2));
        bool use4 = m4 < m6;
        const bool near_tie = fabsf(m4 - m6) <= 4e-6f * fmaxf(m4, m6);
        if (__any_sync(0xffffffffu, near_tie)) {
            const u32 base_lane = (threadIdx.x & 31u) & ~3u;
            float seq6 = 0.0f, seq4 = 0.0f;
#pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x6 = __shfl_sync(0xffffffffu, e6[j], base_lane + q);
                    const float x4 = __shfl_sync(0xffffffffu, e4[j], base_lane + q);
                    seq6 = seismic_add_rn(seq6, x6);
                    seq4 = seismic_add_rn(seq4, x4);
                }
            }
            const bool exact_use4 = __shfl_sync(0xffffffffu, (int)(seq4 < seq6), base_lane) != 0;
            if (near_tie)
                use4 = exact_use4;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out[j] = use4 ? r4[j] : r6[j];
    }
}

// 4-lane-per-16-value-block packed quantization of a quad's 4 values `v[0..3]`
// under global scale `g` into its UE4M3 `scale_field` and 4 packed E2M1 nibbles
// `packed4` (must be called converged across all 32 lanes of the warp). Uses
// zero-division thresholds and a 2-shuffle tree MAE reduction with an exact
// sequential j=0..15 tie-guard, bit-for-bit identical to `block_packed_codes`.
template <bool FOUR_OVER_SIX_MAE>
__device__ __forceinline__ void quad_quantize_16_packed(const float (&v)[4], float g, u8 &scale_field, u16 &packed4) {
    float maximum = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1));
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2));
    const float s6 = packets::nvfp4::block_scale(maximum, g);
    const float d6 = __fmul_rn(g, s6);
    u32 c6 = 0u;
    float e6[4];
    {
        const packets::nvfp4::Thresholds th6 = packets::nvfp4::Thresholds::of(d6);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q6;
            c6 |= th6.code_and_value(v[j], q6) << (4 * j);
            if constexpr (FOUR_OVER_SIX_MAE)
                e6[j] = fabsf(seismic_add_rn(__fmul_rn(q6, d6), -v[j]));
        }
    }
    if constexpr (!FOUR_OVER_SIX_MAE) {
        scale_field = (u8)packets::nvfp4::ue4m3_field(s6);
        packed4 = (u16)c6;
    } else {
        const float s4 = packets::nvfp4::block_scale_4(maximum, g);
        const float d4 = __fmul_rn(g, s4);
        float e4[4];
        u32 c4 = 0u;
        {
            const packets::nvfp4::Thresholds th4 = packets::nvfp4::Thresholds::of(d4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float q4;
                c4 |= th4.code_and_value(v[j], q4) << (4 * j);
                e4[j] = fabsf(seismic_add_rn(__fmul_rn(q4, d4), -v[j]));
            }
        }
        float m6 = seismic_add_rn(seismic_add_rn(e6[0], e6[1]), seismic_add_rn(e6[2], e6[3]));
        float m4 = seismic_add_rn(seismic_add_rn(e4[0], e4[1]), seismic_add_rn(e4[2], e4[3]));
        m6 = seismic_add_rn(m6, __shfl_xor_sync(0xffffffffu, m6, 1));
        m6 = seismic_add_rn(m6, __shfl_xor_sync(0xffffffffu, m6, 2));
        m4 = seismic_add_rn(m4, __shfl_xor_sync(0xffffffffu, m4, 1));
        m4 = seismic_add_rn(m4, __shfl_xor_sync(0xffffffffu, m4, 2));
        bool use4 = m4 < m6;
        const bool near_tie = (m4 > 0.0f || m6 > 0.0f) && fabsf(m4 - m6) <= 4e-6f * fmaxf(m4, m6);
        if (__any_sync(0xffffffffu, near_tie)) {
            const u32 base_lane = (threadIdx.x & 31u) & ~3u;
            float seq6 = 0.0f, seq4 = 0.0f;
#pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x6 = __shfl_sync(0xffffffffu, e6[j], base_lane + q);
                    const float x4 = __shfl_sync(0xffffffffu, e4[j], base_lane + q);
                    seq6 = seismic_add_rn(seq6, x6);
                    seq4 = seismic_add_rn(seq4, x4);
                }
            }
            const bool exact_use4 = __shfl_sync(0xffffffffu, (int)(seq4 < seq6), base_lane) != 0;
            if (near_tie)
                use4 = exact_use4;
        }
        scale_field = (u8)packets::nvfp4::ue4m3_field(use4 ? s4 : s6);
        packed4 = (u16)(use4 ? c4 : c6);
    }
}

// Coalesced 16-value packed NVFP4 store across a 4-lane quad (`qlane == 0`
// emits one uint2 of E2M1 nibbles and one scale byte). Must be called
// converged across all 32 lanes with `(K & 15) == 0`.
template <class Packed>
__device__ __forceinline__ void store_packed16_quad(u8 *row, u64 k, u64 K, u32 qlane, u16 packed4, u8 sf) {
    const u32 lo16 = static_cast<u32>(packed4);
    const u32 hi16 = __shfl_down_sync(0xffffffffu, lo16, 1);
    const u32 pair = lo16 | (hi16 << 16);
    const u32 pair_hi = __shfl_down_sync(0xffffffffu, pair, 2);
    if (k < K && qlane == 0u) {
        *reinterpret_cast<uint2 *>(row + (k >> 1)) = make_uint2(pair, pair_hi);
        row[Packed::scales(K) + (k >> 4)] = sf;
    }
}

} // namespace nvfp4_stage

namespace mxfp8_stage {

// Pack one 32-value block of row `m` into its UE8M0 `scale_field` and 8 `u32`
// words (32 E4M3FN bytes) in `slot_s8` order (`{2t, 2t+1, 2t+8, 2t+9}` per
// 16-element half), matching `Packed::mxfp8_half_fragments` with zero shuffles.
template <class Pro>
__device__ __forceinline__ void block_packed_codes(const Pro &pro, const float *factors, u32 m, u64 block,
                                                   u8 &scale_field, uint4 (&codes)[2]) {
    float vals[32];
    float amax = 0.0f;
    const u64 base = block * 32;
    if (pro_can_vec4(pro, m)) {
#pragma unroll
        for (int j = 0; j < 32; j += 4) {
            float v[4];
            pro_value4(pro, factors, m, base + j, v);
            vals[j + 0] = v[0];
            vals[j + 1] = v[1];
            vals[j + 2] = v[2];
            vals[j + 3] = v[3];
            amax = packets::peak_with(amax, v[0]);
            amax = packets::peak_with(amax, v[1]);
            amax = packets::peak_with(amax, v[2]);
            amax = packets::peak_with(amax, v[3]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            vals[j] = pro.value(factors, m, base + j);
            amax = packets::peak_with(amax, vals[j]);
        }
    }
    const float s = packets::mxfp8::block_scale(amax);
    scale_field = (u8)packets::mxfp8::scale_field(s);
    if (s == 0.0f) {
        codes[0] = make_uint4(0u, 0u, 0u, 0u);
        codes[1] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const u32 s_exp = (__float_as_uint(s) >> 23) & 255u;
    const bool fast_div = (s_exp >= 1u && s_exp <= 253u);
    const float inv_s = fast_div ? __uint_as_float((254u - s_exp) << 23) : 0.0f;
    auto scale_val = [&](float x) -> float { return fast_div ? __fmul_rn(x, inv_s) : __fdiv_rn(x, s); };
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int off = h * 16;
        const u32 w0 = packets::mxfp8::e4m3_pair(scale_val(vals[off + 0]), scale_val(vals[off + 1])) |
                       (packets::mxfp8::e4m3_pair(scale_val(vals[off + 2]), scale_val(vals[off + 3])) << 16);
        const u32 w1 = packets::mxfp8::e4m3_pair(scale_val(vals[off + 4]), scale_val(vals[off + 5])) |
                       (packets::mxfp8::e4m3_pair(scale_val(vals[off + 6]), scale_val(vals[off + 7])) << 16);
        const u32 w2 = packets::mxfp8::e4m3_pair(scale_val(vals[off + 8]), scale_val(vals[off + 9])) |
                       (packets::mxfp8::e4m3_pair(scale_val(vals[off + 10]), scale_val(vals[off + 11])) << 16);
        const u32 w3 = packets::mxfp8::e4m3_pair(scale_val(vals[off + 12]), scale_val(vals[off + 13])) |
                       (packets::mxfp8::e4m3_pair(scale_val(vals[off + 14]), scale_val(vals[off + 15])) << 16);
        codes[h] = make_uint4(__byte_perm(w0, w2, 0x5410u), __byte_perm(w0, w2, 0x7632u),
                              __byte_perm(w1, w3, 0x5410u), __byte_perm(w1, w3, 0x7632u));
    }
}

} // namespace mxfp8_stage

// Advances `base` by `bytes` with an explicit 32-bit carry chain so NVRTC 12.9
// (`ptxas` `sm_120a`) cannot fold `(u64)ctaid.x << shift + base` into a uniform
// `ULEA` missing `ULEA.HI.X`.
__device__ __forceinline__ u8 *advance_row_bytes(u8 *base, u64 bytes) {
    const u64 addr = reinterpret_cast<u64>(base);
    u64 sum;
    asm("{\n\t"
        ".reg .u32 lo, hi;\n\t"
        "add.cc.u32 lo, %1, %3;\n\t"
        "addc.u32 hi, %2, %4;\n\t"
        "mov.b64 %0, {lo, hi};\n\t"
        "}"
        : "=l"(sum)
        : "r"((u32)addr), "r"((u32)(addr >> 32)),
          "r"((u32)bytes), "r"((u32)(bytes >> 32)));
    return reinterpret_cast<u8 *>(sum);
}

// FP4 tensor operations: block-scaled `mma.sync` with E2M1 operands and
// UE4M3 scales per 16 values, in the sm_12x family's architecture-specific
// feature set (Seismic NVRTC compiles sm_120+ with `-arch=sm_120a`/`sm_121a`,
// where `__CUDA_ARCH__` is guaranteed across all supported CUDA toolkits
// including CUDA 12.8). Where a device has them, the rows a GEMM takes as
// NVFP4 operands are staged packed (`PackedRows`) and multiplied by them
// (`Fp4GemmOperands`).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ / 100 == 12
#define PROJECTION_FP4_MMA 1
#else
#define PROJECTION_FP4_MMA 0
#endif
constexpr bool FP4_MMA = PROJECTION_FP4_MMA;

// NVFP4 operand rows packed for FP4 tensor operations: a row of K values
// holds K / 2 bytes of E2M1 codes (value k in nibble k % 2 of byte k / 2,
// `packets::nvfp4::e2m1_code`), then its K / 16 UE4M3 block scale fields, then its
// global scale g (F32): value k is code * scale * g, `form_row`'s value.
// K / 2 + K / 16 + 4 bytes fit the 2 K of a staged 16-bit row, at whose
// pitch packed rows are staged.
struct PackedRows {
    __host__ __device__ static constexpr u64 scales(u64 K) { return K / 2; }
    __host__ __device__ static constexpr u64 global(u64 K) { return K / 2 + K / 16; }
    __device__ static __forceinline__ float global(const u8 *row, u64 K) {
        return *reinterpret_cast<const float *>(row + global(K));
    }
};

// MXFP8 operand rows packed for SM120 `mxf8f6f4` FP8 tensor operations: a row
// of K values holds K bytes of E4M3FN codes in `slot_s8` order per 16-value
// half, then its K / 32 UE8M0 block scale bytes (`mxfp8_stage::block_packed_codes`).
// K + K / 32 bytes fit the 2 K of a staged 16-bit row, at whose pitch packed
// rows are staged.
struct PackedMxfp8Rows {
    __device__ static __forceinline__ u64 scales(u64 K) { return K; }
};

// A prologue whose rows a product over NVFP4 weights takes: always staged,
// as NVFP4 operands (`form_row` / `form_packed_row`).
template <class Pro, bool FOUR_OVER_SIX_MAE_ = false> struct Nvfp4Rows : Pro {
    static constexpr bool STAGED = true;
    static constexpr int OPERAND_RECIPE = FOUR_OVER_SIX_MAE_ ? 2 : 1;
    static constexpr bool NVFP4 = true;
    static constexpr bool FOUR_OVER_SIX_MAE = FOUR_OVER_SIX_MAE_;
};

// A prologue whose rows a product over MXFP8 weights takes: always staged,
// as OCP MXFP8 operands (`form_row`, per-32 UE8M0 + E4M3FN).
template <class Pro> struct Mxfp8Rows : Pro {
    static constexpr bool STAGED = true;
    static constexpr int OPERAND_RECIPE = 3;
    static constexpr bool NVFP4 = false;
    static constexpr bool FOUR_OVER_SIX_MAE = false;
};

template <class Pro, class = void> struct operand_recipe_of {
    static constexpr int value = 0;
};
template <class Pro> struct operand_recipe_of<Pro, decltype(void(Pro::OPERAND_RECIPE))> {
    static constexpr int value = Pro::OPERAND_RECIPE;
};

template <class Pro> struct nvfp4_rows {
    static constexpr bool value = (operand_recipe_of<Pro>::value == 1 || operand_recipe_of<Pro>::value == 2);
};

// The operand recipe of a product over the weights whose `operands(W)` are
// `RECIPES`, which the rows they share all take:
//   0 = rounded A, 1 = NVFP4 amax/6, 2 = NVFP4 four-over-six MAE, 3 = MXFP8.
template <int FIRST, int... REST> struct OperandRecipe {
    static constexpr int RECIPE = FIRST;
    static_assert(((REST == FIRST) && ...), "weights that share rows share their operand recipe");
    static_assert(RECIPE >= 0 && RECIPE <= 3, "unknown operand recipe");
    static constexpr bool NVFP4 = (RECIPE == 1 || RECIPE == 2);
    static constexpr bool FOUR_OVER_SIX_MAE = (RECIPE == 2);
    static constexpr bool MXFP8 = (RECIPE == 3);
    static constexpr bool STAGED = (RECIPE != 0);
};

// The prologue of rows a product of operand recipe `RECIPE` takes.
template <int RECIPE, class Pro> struct OperandsOf;
template <class Pro> struct OperandsOf<0, Pro> {
    using type = Pro;
};
template <class Pro> struct OperandsOf<1, Pro> {
    using type = Nvfp4Rows<Pro, false>;
};
template <class Pro> struct OperandsOf<2, Pro> {
    using type = Nvfp4Rows<Pro, true>;
};
template <class Pro> struct OperandsOf<3, Pro> {
    using type = Mxfp8Rows<Pro>;
};
template <int RECIPE, class Pro> using Operands = typename OperandsOf<RECIPE, Pro>::type;

// Online static 256-lane basis rotation wrapper (`0`: identity, `1`: universal
// fixed RHT256_NEG_MASK, `2`: pure WHT256) applied inside `form_row` right
// after the wrapped prologue forms rounded-A activations.
template <int RHT_, class Pro> struct RhtRows : Pro {
    static constexpr int RHT_MODE = RHT_;
    static constexpr bool STAGED = (RHT_ != 0) || Pro::STAGED;
    static constexpr bool SINGLE_PASS_RMS = (RHT_ == 0) && has_single_pass_rms<Pro>::value;
};
template <int RHT_, class Pro> struct RhtWrap {
    using type = RhtRows<RHT_, Pro>;
};
template <class Pro> struct RhtWrap<0, Pro> {
    using type = Pro;
};
template <int RHT_, class Pro> using WithRht = typename RhtWrap<RHT_, Pro>::type;

template <class Pro, class = void> struct rht_mode_of {
    static constexpr int value = 0;
};
template <class Pro> struct rht_mode_of<Pro, decltype(void(Pro::RHT_MODE))> {
    static constexpr int value = Pro::RHT_MODE;
};
template <class Pro, bool FOUR_OVER_SIX> struct rht_mode_of<Nvfp4Rows<Pro, FOUR_OVER_SIX>, void> {
    static constexpr int value = rht_mode_of<Pro>::value;
};
template <class Pro> struct rht_mode_of<Mxfp8Rows<Pro>, void> {
    static constexpr int value = rht_mode_of<Pro>::value;
};

template <int RHT_, class Pro> __device__ __forceinline__ WithRht<RHT_, Pro> with_rht(const Pro &pro) {
    if constexpr (RHT_ == 0)
        return pro;
    else
        return RhtRows<RHT_, Pro>{pro};
}

// The prologue's row m as A into out[m * K .. m * K + K), formed by the whole
// block: the staging launch (one block per row, global scratch) and a GEMV
// block at M = 1 (its shared memory, `shared_row`) both form rows with it. A
// row of NVFP4 operands is formed per 16-value block (K a multiple of 16); a
// row of MXFP8 operands is formed per 32-value block (K a multiple of 32).
// With `published` given, the row's FACTORS factors (a group prologue's
// per-stream inverses) are also published to published[f * step].
template <class Storage = Act, class Pro>
__device__ __forceinline__ void form_row(const Pro &pro, u32 m, u64 K, u8 *out,
                                         const element::Out<element::F32> *published = nullptr, u64 step = 1,
                                         u64 store_lo = 0ull, u64 store_hi = ~0ull, u64 stage_stride = 0ull) {
    static_assert(Storage::bytes == 2, "projection physical operands are 16-bit");
    constexpr int RECIPE = operand_recipe_of<Pro>::value;
    __shared__ float factors[Pro::FACTORS > 0 ? Pro::FACTORS : 1];
    __shared__ float scratch[32];
    const u64 clipped_hi = store_hi < K ? store_hi : K;
    const bool sliced = (store_lo != 0ull || clipped_hi < K);
    const u64 default_stride = sliced ? (clipped_hi > store_lo ? clipped_hi - store_lo : 0ull) : K;
    const u64 out_stride = stage_stride != 0ull ? stage_stride : default_stride;
    const element::Out<Storage> dst =
        element::out_over_scratch<Storage>(advance_row_bytes(out, (u64)m * out_stride * (u64)Storage::bytes));
    if constexpr (has_single_pass_rms<Pro>::value && RECIPE == 0) {
        constexpr unsigned REG_VECS = 4u;
        const u64 step4 = (u64)blockDim.x * 4ull;
        if ((K & 3ull) == 0ull && K == pro.width && K <= (u64)REG_VECS * step4 && pro.can_vec4(m) &&
            (!sliced || ((store_lo & 3ull) == 0ull && (clipped_hi & 3ull) == 0ull))) {
            float4 cached[REG_VECS];
            const float *row_ptr = pro.x + pro.rows(m) * pro.stride;
#pragma unroll
            for (unsigned i = 0; i < REG_VECS; ++i) {
                const u64 k = (u64)threadIdx.x * 4ull + (u64)i * step4;
                if (k < K)
                    cached[i] = *reinterpret_cast<const float4 *>(row_ptr + k);
            }
            const float sum = row_total(
                [&](u32 lane) {
                    float total = 0.0f;
#pragma unroll
                    for (unsigned i = 0; i < REG_VECS; ++i) {
                        const u64 k = (u64)threadIdx.x * 4ull + (u64)i * step4;
                        if (k < K && (k / 4ull) % ROW_LANES == lane) {
                            const float4 v = cached[i];
                            total = seismic_fma_rn(v.x, v.x, total);
                            total = seismic_fma_rn(v.y, v.y, total);
                            total = seismic_fma_rn(v.z, v.z, total);
                            total = seismic_fma_rn(v.w, v.w, total);
                        }
                    }
                    return total;
                },
                scratch);
            if (threadIdx.x == 0)
                factors[0] = rsqrtf(sum / (float)pro.width + pro.eps);
            __syncthreads();
            const float inv = factors[0];
            if (published != nullptr && threadIdx.x == 0)
                published->put(0, inv);
#pragma unroll
            for (unsigned i = 0; i < REG_VECS; ++i) {
                const u64 k = (u64)threadIdx.x * 4ull + (u64)i * step4;
                if (k >= store_lo && k < clipped_hi) {
                    float vals[4];
                    pro.value4_from_cached(inv, cached[i], k, vals);
                    dst.template put_span<4>(k - store_lo, vals);
                }
            }
            return;
        }
    }
    if constexpr (Pro::FACTORS > 0) {
        pro.prepare_row(factors, m, scratch);
        __syncthreads();
        if (published != nullptr && threadIdx.x < (unsigned)Pro::FACTORS)
            published->put(threadIdx.x * step, factors[threadIdx.x]);
    }
    constexpr int RHT_MODE = rht_mode_of<Pro>::value;
    if constexpr (RHT_MODE != 0 && RECIPE == 0) {
        const u64 lo = store_lo;
        const u64 hi = clipped_hi;
        if (lo < hi) {
            const u32 warp = threadIdx.x >> 5u;
            const u32 lane = threadIdx.x & 31u;
            const u32 warps = blockDim.x >> 5u;
            const bool vec4 = pro_can_vec4(pro, m);
            const bool dst_vec4 = (!sliced && stage_stride == 0ull) ||
                                  ((store_lo & 3ull) == 0ull && ((u64)m * out_stride & 3ull) == 0ull);
            for (u64 blk = lo + (u64)warp * 256ull; blk < hi; blk += (u64)warps * 256ull) {
                const u64 col = blk + (u64)lane * 8ull;
                float lo4[4], hi4[4];
                pro_load4(pro, vec4, factors, m, col, lo4);
                pro_load4(pro, vec4, factors, m, col + 4ull, hi4);
                float v[8] = {lo4[0], lo4[1], lo4[2], lo4[3], hi4[0], hi4[1], hi4[2], hi4[3]};
                rht::fwht_256_warp_mode<RHT_MODE>(v, lane);
                if (dst_vec4) {
                    float out_lo[4] = {v[0], v[1], v[2], v[3]};
                    float out_hi[4] = {v[4], v[5], v[6], v[7]};
                    dst.template put_span<4>(col - lo, out_lo);
                    dst.template put_span<4>(col + 4ull - lo, out_hi);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        dst.put(col + (u64)j - lo, v[j]);
                }
            }
        }
        return;
    }
    if constexpr (RECIPE == 1 || RECIPE == 2) {
        const float g = nvfp4_stage::row_global<RECIPE == 2>(pro, factors, m, K, scratch);
        if ((K & 15ull) == 0ull && (blockDim.x & 31u) == 0u && pro_can_vec4(pro, m)) {
            const u64 step4 = (u64)blockDim.x * 4ull;
            for (u64 base = 0; base < K; base += step4) {
                const u64 k = base + (u64)threadIdx.x * 4ull;
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (k < K)
                    pro_value4(pro, factors, m, k, v);
                float out4[4];
                nvfp4_stage::quad_quantize_16<RECIPE == 2>(v, g, out4);
                if (k < K)
                    dst.template put_span<4>(k, out4);
            }
            return;
        }
        for (u64 block = threadIdx.x; block < K / 16; block += blockDim.x) {
            const u64 base = block * 16;
            float maximum = 0.0f;
            for (int j = 0; j < 16; ++j)
                maximum = fmaxf(maximum, fabsf(pro.value(factors, m, base + j)));
            const float s6 = packets::nvfp4::block_scale(maximum, g);
            float d = __fmul_rn(g, s6);
            if constexpr (RECIPE == 2) {
                const float s4 = packets::nvfp4::block_scale_4(maximum, g);
                const float d4 = __fmul_rn(g, s4);
                const packets::nvfp4::Thresholds th6 = packets::nvfp4::Thresholds::of(d);
                const packets::nvfp4::Thresholds th4 = packets::nvfp4::Thresholds::of(d4);
                float mae6 = 0.0f, mae4 = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const float xv = pro.value(factors, m, base + j);
                    mae6 = seismic_add_rn(mae6, fabsf(seismic_add_rn(__fmul_rn(th6.code_value(xv), d), -xv)));
                    mae4 = seismic_add_rn(mae4, fabsf(seismic_add_rn(__fmul_rn(th4.code_value(xv), d4), -xv)));
                }
                if (mae4 < mae6)
                    d = d4;
            }
            const packets::nvfp4::Thresholds th = packets::nvfp4::Thresholds::of(d);
            for (int j = 0; j < 16; ++j)
                dst.put(base + j, __fmul_rn(th.code_value(pro.value(factors, m, base + j)), d));
        }
    } else if constexpr (RECIPE == 3) {
        const bool vec4 = pro_can_vec4(pro, m);
        if ((K & 31ull) == 0ull && (blockDim.x & 31u) == 0u && vec4) {
            const u64 step4 = (u64)blockDim.x * 4ull;
            for (u64 base = 0; base < K; base += step4) {
                const u64 k = base + (u64)threadIdx.x * 4ull;
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float amax = 0.0f;
                if (k < K) {
                    pro_value4(pro, factors, m, k, v);
                    amax = packets::peak_with(amax, v[0]);
                    amax = packets::peak_with(amax, v[1]);
                    amax = packets::peak_with(amax, v[2]);
                    amax = packets::peak_with(amax, v[3]);
                }
                amax = packets::peak_with(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = packets::peak_with(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = packets::peak_with(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                if (k < K) {
                    const float s = packets::mxfp8::block_scale(amax);
                    float out4[4];
                    out4[0] = packets::mxfp8::quantize(v[0], s);
                    out4[1] = packets::mxfp8::quantize(v[1], s);
                    out4[2] = packets::mxfp8::quantize(v[2], s);
                    out4[3] = packets::mxfp8::quantize(v[3], s);
                    dst.template put_span<4>(k, out4);
                }
            }
            return;
        }
        for (u64 block = threadIdx.x; block < K / 32; block += blockDim.x) {
            const u64 base = block * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j)
                amax = packets::peak_with(amax, pro.value(factors, m, base + j));
            const float s = packets::mxfp8::block_scale(amax);
            for (int j = 0; j < 32; ++j)
                dst.put(base + j, packets::mxfp8::quantize(pro.value(factors, m, base + j), s));
        }
    } else if (pro_can_vec4(pro, m) &&
               ((!sliced && stage_stride == 0ull) ||
                ((store_lo & 3ull) == 0ull && ((u64)m * out_stride & 3ull) == 0ull))) {
        const u64 lo = store_lo;
        const u64 hi = clipped_hi;
        if (lo < hi) {
            const u64 k4 = hi & ~3ull;
            const u64 step4 = (u64)blockDim.x * 4ull;
            for (u64 k = lo + (u64)threadIdx.x * 4ull; k < k4; k += step4) {
                float vals[4];
                pro_value4(pro, factors, m, k, vals);
                dst.template put_span<4>(k - lo, vals);
            }
            for (u64 k = k4 + threadIdx.x; k < hi; k += blockDim.x)
                dst.put(k - lo, pro.value(factors, m, k));
        }
    } else {
        for (u64 k = store_lo + threadIdx.x; k < clipped_hi; k += blockDim.x)
            dst.put(k - store_lo, pro.value(factors, m, k));
    }
}

// Single-pass dual formation of row `m` for mixed-RHT segmented projections:
// prepares the prologue once, writes the unrotated 16-bit row to `unrot_out`,
// and writes the static-RHT rotated 16-bit row to `rot_out`.
template <int RHT_MODE, class Storage = Act, class Pro>
__device__ __forceinline__ void form_row_dual(const Pro &pro, u32 m, u64 K, u8 *rot_out, u8 *unrot_out) {
    static_assert(Storage::bytes == 2, "projection physical operands are 16-bit");
    static_assert(RHT_MODE == 1 || RHT_MODE == 2, "form_row_dual requires active static RHT mode");
    __shared__ float factors[Pro::FACTORS > 0 ? Pro::FACTORS : 1];
    __shared__ float scratch[32];
    if constexpr (Pro::FACTORS > 0) {
        pro.prepare_row(factors, m, scratch);
        __syncthreads();
    }
    const element::Out<Storage> rot_dst =
        element::out_over_scratch<Storage>(advance_row_bytes(rot_out, (u64)m * K * (u64)Storage::bytes));
    const element::Out<Storage> unrot_dst =
        element::out_over_scratch<Storage>(advance_row_bytes(unrot_out, (u64)m * K * (u64)Storage::bytes));
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 warps = blockDim.x >> 5u;
    const bool vec4 = pro_can_vec4(pro, m);
    for (u64 blk = (u64)warp * 256ull; blk < K; blk += (u64)warps * 256ull) {
        const u64 col = blk + (u64)lane * 8ull;
        float lo4[4], hi4[4];
        pro_load4(pro, vec4, factors, m, col, lo4);
        pro_load4(pro, vec4, factors, m, col + 4ull, hi4);
        unrot_dst.template put_span<4>(col, lo4);
        unrot_dst.template put_span<4>(col + 4ull, hi4);
        float v[8] = {lo4[0], lo4[1], lo4[2], lo4[3], hi4[0], hi4[1], hi4[2], hi4[3]};
        rht::fwht_256_warp_mode<RHT_MODE>(v, lane);
        float out_lo[4] = {v[0], v[1], v[2], v[3]};
        float out_hi[4] = {v[4], v[5], v[6], v[7]};
        rot_dst.template put_span<4>(col, out_lo);
        rot_dst.template put_span<4>(col + 4ull, out_hi);
    }
}

// Warp-parallel equivalent of `form_packed_row` for a factor-free prologue
// writing to a disjoint output `row` (`(K & 15) == 0`): zero SMEM and zero
// block barriers. Single-pass registers for `K <= 512`; L1-cached two-pass
// `row_global_warp` for larger K to keep register pressure low.
template <class Pro>
__device__ __forceinline__ void form_packed_row_warp_unbuffered(const Pro &pro, u32 m, u64 K, u8 *row) {
    static_assert(Pro::FACTORS == 0, "form_packed_row_warp_unbuffered requires a factor-free prologue");
    constexpr int RECIPE = operand_recipe_of<Pro>::value;
    static_assert(RECIPE == 1 || RECIPE == 2, "packed rows are NVFP4 operands");
    const u32 lane = threadIdx.x & 31u;
    const u32 qlane = lane & 3u;
    const float factors[1] = {0.0f};
    const bool vec4 = pro_can_vec4(pro, m);
    if (K <= 512ull) {
        float v[4][4];
        float amax = 0.0f;
        const u32 passes = static_cast<u32>((K + 127ull) >> 7);
#pragma unroll
        for (u32 p = 0u; p < 4u; ++p) {
            v[p][0] = v[p][1] = v[p][2] = v[p][3] = 0.0f;
            if (p < passes) {
                const u64 k = (u64)p * 128ull + (u64)lane * 4ull;
                if (k < K) {
                    pro_load4(pro, vec4, factors, m, k, v[p]);
                    amax = packets::peak_with(amax, v[p][0]);
                    amax = packets::peak_with(amax, v[p][1]);
                    amax = packets::peak_with(amax, v[p][2]);
                    amax = packets::peak_with(amax, v[p][3]);
                }
            }
        }
        const float g = packets::nvfp4::global_scale<RECIPE == 2>(
            __uint_as_float(seismic_redux_max_u32(__float_as_uint(amax))));
#pragma unroll
        for (u32 p = 0u; p < 4u; ++p) {
            if (p < passes) {
                const u64 k = (u64)p * 128ull + (u64)lane * 4ull;
                u8 sf;
                u16 packed4;
                nvfp4_stage::quad_quantize_16_packed<RECIPE == 2>(v[p], g, sf, packed4);
                nvfp4_stage::store_packed16_quad<PackedRows>(row, k, K, qlane, packed4, sf);
            }
        }
        if (lane == 0u)
            *reinterpret_cast<float *>(row + PackedRows::global(K)) = g;
        return;
    }
    const float g = nvfp4_stage::row_global_warp<RECIPE == 2>(pro, m, K, lane);
    for (u64 base = 0ull; base < K; base += 128ull) {
        const u64 k = base + (u64)lane * 4ull;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (k < K)
            pro_load4(pro, vec4, factors, m, k, v);
        u8 sf;
        u16 packed4;
        nvfp4_stage::quad_quantize_16_packed<RECIPE == 2>(v, g, sf, packed4);
        nvfp4_stage::store_packed16_quad<PackedRows>(row, k, K, qlane, packed4, sf);
    }
    if (lane == 0u)
        *reinterpret_cast<float *>(row + PackedRows::global(K)) = g;
}

// The prologue's row m as packed NVFP4 operands (`PackedRows`) at `row`,
// formed by the whole block as `form_row` forms its values. With BLOCKS
// > 0 the row may be the prologue's own input (a product formed in place):
// each thread first forms its at most BLOCKS 16-value blocks, and the block
// writes once every thread has read.
template <int BLOCKS = 0, class Pro>
__device__ __forceinline__ void form_packed_row(const Pro &pro, u32 m, u64 K, u8 *row,
                                                const element::Out<element::F32> *published = nullptr, u64 step = 1) {
    constexpr int RECIPE = operand_recipe_of<Pro>::value;
    static_assert(RECIPE == 1 || RECIPE == 2, "packed rows are NVFP4 operands");
    __shared__ float factors[Pro::FACTORS > 0 ? Pro::FACTORS : 1];
    __shared__ float scratch[32];
    if constexpr (Pro::FACTORS > 0) {
        pro.prepare_row(factors, m, scratch);
        __syncthreads();
        if (published != nullptr && threadIdx.x < (unsigned)Pro::FACTORS)
            published->put(threadIdx.x * step, factors[threadIdx.x]);
    }
    if ((K & 15ull) == 0ull && (blockDim.x & 31u) == 0u) {
        const bool vec4 = pro_can_vec4(pro, m);
        const u64 step4 = (u64)blockDim.x * 4ull;
        const u32 qlane = threadIdx.x & 3u;
        constexpr u32 REG_PASSES = 4u;
        if (K <= (u64)REG_PASSES * step4) {
            // Single-pass coalesced HBM read into registers (<= REG_PASSES passes of 4 values/thread),
            // zero 9 KB SMEM buffer, then 4-lane quad quantization with 2-shuffle coalesced
            // uint2 + u8 stores.
            float v[REG_PASSES][4];
            float amax = 0.0f;
            const u32 passes = static_cast<u32>((K + step4 - 1ull) / step4);
#pragma unroll
            for (u32 p = 0u; p < REG_PASSES; ++p) {
                v[p][0] = v[p][1] = v[p][2] = v[p][3] = 0.0f;
                if (p < passes) {
                    const u64 k = (u64)p * step4 + (u64)threadIdx.x * 4ull;
                    if (k < K) {
                        pro_load4(pro, vec4, factors, m, k, v[p]);
                        amax = packets::peak_with(amax, v[p][0]);
                        amax = packets::peak_with(amax, v[p][1]);
                        amax = packets::peak_with(amax, v[p][2]);
                        amax = packets::peak_with(amax, v[p][3]);
                    }
                }
            }
            const float g = packets::nvfp4::global_scale<RECIPE == 2>(reduce::group_peak(amax, scratch));
            const u32 warp_base_thread = threadIdx.x & ~31u;
#pragma unroll
            for (u32 p = 0u; p < REG_PASSES; ++p) {
                if (p < passes) {
                    const u64 base = (u64)p * step4;
                    if (base + (u64)warp_base_thread * 4ull < K) {
                        const u64 k = base + (u64)threadIdx.x * 4ull;
                        u8 sf;
                        u16 packed4;
                        nvfp4_stage::quad_quantize_16_packed<RECIPE == 2>(v[p], g, sf, packed4);
                        nvfp4_stage::store_packed16_quad<PackedRows>(row, k, K, qlane, packed4, sf);
                    }
                }
            }
            if (threadIdx.x == 0)
                *reinterpret_cast<float *>(row + PackedRows::global(K)) = g;
            return;
        }
        if constexpr (BLOCKS == 0) {
            const u64 warp_off = (u64)(threadIdx.x & ~31u) * 4ull;
            const float g = nvfp4_stage::row_global<RECIPE == 2>(pro, factors, m, K, scratch);
            for (u64 base = 0; base < K; base += step4) {
                if (base + warp_off < K) {
                    const u64 k = base + (u64)threadIdx.x * 4ull;
                    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (k < K)
                        pro_load4(pro, vec4, factors, m, k, v);
                    u8 sf;
                    u16 packed4;
                    nvfp4_stage::quad_quantize_16_packed<RECIPE == 2>(v, g, sf, packed4);
                    nvfp4_stage::store_packed16_quad<PackedRows>(row, k, K, qlane, packed4, sf);
                }
            }
            if (threadIdx.x == 0)
                *reinterpret_cast<float *>(row + PackedRows::global(K)) = g;
            return;
        }
    }
    if constexpr (BLOCKS > 0) {
        const float g = nvfp4_stage::row_global<RECIPE == 2>(pro, factors, m, K, scratch);
        uint2 codes[BLOCKS];
        u8 scale_fields[BLOCKS];
#pragma unroll
        for (int i = 0; i < BLOCKS; ++i) {
            const u64 block = threadIdx.x + (u64)i * blockDim.x;
            if (block < K / 16)
                nvfp4_stage::block_packed_codes<RECIPE == 2>(pro, factors, m, block, g, scale_fields[i], codes[i]);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < BLOCKS; ++i) {
            const u64 block = threadIdx.x + (u64)i * blockDim.x;
            if (block < K / 16) {
                *reinterpret_cast<uint2 *>(row + block * 8) = codes[i];
                row[PackedRows::scales(K) + block] = scale_fields[i];
            }
        }
        if (threadIdx.x == 0)
            *reinterpret_cast<float *>(row + PackedRows::global(K)) = g;
    } else {
        const float g = nvfp4_stage::row_global<RECIPE == 2>(pro, factors, m, K, scratch);
        for (u64 block = threadIdx.x; block < K / 16; block += blockDim.x) {
            u8 sf;
            uint2 codes;
            nvfp4_stage::block_packed_codes<RECIPE == 2>(pro, factors, m, block, g, sf, codes);
            *reinterpret_cast<uint2 *>(row + block * 8) = codes;
            row[PackedRows::scales(K) + block] = sf;
        }
        if (threadIdx.x == 0)
            *reinterpret_cast<float *>(row + PackedRows::global(K)) = g;
    }
}

// Single-warp quantization of one factor-free row (`Pro::FACTORS == 0`) into
// packed NVFP4 operands in place (`NBLOCKS = K / 16`, `__syncwarp()` read-before-
// overwrite barrier), letting a 256-thread CTA (8 warps) process 8 rows in
// parallel. For `NBLOCKS <= 128` (`K <= 2048`), performs a single coalesced HBM
// read pass into bank-conflict-free per-warp SMEM (`9 u32s/block`), then 1 lane
// per 16-value block with coalesced `uint2` + `u8` stores.
template <int NBLOCKS, class Pro>
__device__ __forceinline__ void form_packed_row_warp(const Pro &pro, u32 m, u64 K, u8 *row) {
    constexpr int RECIPE = operand_recipe_of<Pro>::value;
    static_assert(RECIPE == 1 || RECIPE == 2, "packed rows are NVFP4 operands");
    static_assert(Pro::FACTORS == 0, "form_packed_row_warp requires a factor-free prologue");
    const u32 lane = threadIdx.x & 31u;
    const float factors[1] = {0.0f};
    const bool vec4 = pro_can_vec4(pro, m);
    auto load4 = [&](u64 k, float (&out)[4]) {
        if (vec4) {
            pro_value4(pro, factors, m, k, out);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                out[j] = pro.value(factors, m, k + j);
        }
    };
    if constexpr (NBLOCKS <= 128) {
        __shared__ u32 smem[8 * NBLOCKS * 9];
        u32 *smem_warp = smem + (threadIdx.x >> 5) * (NBLOCKS * 9);
        const u32 quad = lane >> 2;
        const u32 qlane = lane & 3u;
        constexpr int PASSES = (NBLOCKS + 7) / 8;
        float amax = 0.0f;
#pragma unroll 1
        for (int p = 0; p < PASSES; ++p) {
            const u64 k = (u64)p * 128ull + (u64)lane * 4ull;
            if (k < K) {
                float tmp[4];
                load4(k, tmp);
                amax = packets::peak_with(amax, tmp[0]);
                amax = packets::peak_with(amax, tmp[1]);
                amax = packets::peak_with(amax, tmp[2]);
                amax = packets::peak_with(amax, tmp[3]);
                const u32 blk = (u32)p * 8u + quad;
                smem_warp[blk * 9u + qlane * 2u] = Act::pack2(tmp[0], tmp[1]);
                smem_warp[blk * 9u + qlane * 2u + 1u] = Act::pack2(tmp[2], tmp[3]);
            }
        }
        const float g = packets::nvfp4::global_scale<RECIPE == 2>(
            __uint_as_float(seismic_redux_max_u32(__float_as_uint(amax))));
        __syncwarp();
#pragma unroll 1
        for (u32 blk = lane; blk < (u32)NBLOCKS; blk += 32u) {
            float xv[16];
            float maximum = 0.0f;
            const u32 base_s = blk * 9u;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 pair = Act::unpack2(smem_warp[base_s + j]);
                xv[2 * j] = pair.x;
                xv[2 * j + 1] = pair.y;
                maximum = fmaxf(maximum, fabsf(pair.x));
                maximum = fmaxf(maximum, fabsf(pair.y));
            }
            u8 sf;
            uint2 codes;
            nvfp4_stage::block_packed_codes_from_vals<RECIPE == 2>(xv, maximum, g, sf, codes);
            *reinterpret_cast<uint2 *>(row + (u64)blk * 8ull) = codes;
            row[PackedRows::scales(K) + blk] = sf;
        }
        if (lane == 0u)
            *reinterpret_cast<float *>(row + PackedRows::global(K)) = g;
    } else {
        constexpr int PASSES = (NBLOCKS + 7) / 8;
        const float g = nvfp4_stage::row_global_warp<RECIPE == 2>(pro, m, K, lane);
        u16 packed[PASSES];
        u8 scale_fields[PASSES];
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const u64 k = (u64)p * 128ull + (u64)lane * 4ull;
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (k < K)
                load4(k, v);
            nvfp4_stage::quad_quantize_16_packed<RECIPE == 2>(v, g, scale_fields[p], packed[p]);
        }
        __syncwarp();
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const u64 k = (u64)p * 128ull + (u64)lane * 4ull;
            if (k < K) {
                reinterpret_cast<u16 *>(row)[k / 4] = packed[p];
                if ((lane & 3u) == 0u)
                    row[PackedRows::scales(K) + k / 16] = scale_fields[p];
            }
        }
        if (lane == 0u)
            *reinterpret_cast<float *>(row + PackedRows::global(K)) = g;
    }
}

// The prologue's row m as packed MXFP8 operands (`PackedMxfp8Rows`) at `row`,
// formed by the whole block. With BLOCKS > 0 the row may be the prologue's own
// input (in place): each thread forms its at most BLOCKS 32-value blocks, and
// the block writes once every thread has read.
template <int BLOCKS = 0, class Pro>
__device__ __forceinline__ void form_packed_mxfp8_row(const Pro &pro, u32 m, u64 K, u8 *row) {
    constexpr int RECIPE = operand_recipe_of<Pro>::value;
    static_assert(RECIPE == 3, "packed MXFP8 rows require MXFP8 operand recipe");
    __shared__ float factors[Pro::FACTORS > 0 ? Pro::FACTORS : 1];
    __shared__ float scratch[32];
    if constexpr (Pro::FACTORS > 0) {
        pro.prepare_row(factors, m, scratch);
        __syncthreads();
    }
    auto put = [&](u64 block, const uint4 (&codes)[2], u8 scale_field) {
        uint4 *dst = reinterpret_cast<uint4 *>(row + block * 32);
        dst[0] = codes[0];
        dst[1] = codes[1];
        row[PackedMxfp8Rows::scales(K) + block] = scale_field;
    };
    if constexpr (BLOCKS == 0) {
        for (u64 block = threadIdx.x; block < K / 32; block += blockDim.x) {
            u8 sf;
            uint4 codes[2];
            mxfp8_stage::block_packed_codes(pro, factors, m, block, sf, codes);
            put(block, codes, sf);
        }
    } else {
        uint4 codes[BLOCKS][2];
        u8 scale_fields[BLOCKS];
#pragma unroll
        for (int i = 0; i < BLOCKS; ++i) {
            const u64 block = threadIdx.x + (u64)i * blockDim.x;
            if (block < K / 32)
                mxfp8_stage::block_packed_codes(pro, factors, m, block, scale_fields[i], codes[i]);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < BLOCKS; ++i) {
            const u64 block = threadIdx.x + (u64)i * blockDim.x;
            if (block < K / 32)
                put(block, codes[i], scale_fields[i]);
        }
    }
}

// The prologue's row m in the representation a CUDA GEMV consumes: packed NVFP4
// operands (`PackedRows` at 16-bit row pitch) when `FP4_MMA` and NVFP4 operands,
// otherwise 16-bit `Act` operands (`form_row`).
template <class Storage = Act, class Pro>
__device__ __forceinline__ void form_gemv_row(const Pro &pro, u32 m, u64 K, u8 *out,
                                              const element::Out<element::F32> *published = nullptr, u64 step = 1) {
    constexpr int RECIPE = operand_recipe_of<Pro>::value;
    if constexpr (FP4_MMA && (RECIPE == 1 || RECIPE == 2))
        form_packed_row(pro, m, K, advance_row_bytes(out, (u64)m * K * 2ull), published, step);
    else
        form_row<Storage>(pro, m, K, out, published, step);
}

// Single-warp quantization of one factor-free row (`Pro::FACTORS == 0`) into
// packed MXFP8 operands in place (`BLOCKS > 0`, `__syncwarp()` read-before-
// overwrite barrier), letting a 256-thread CTA process 8 rows in parallel.
template <int BLOCKS, class Pro>
__device__ __forceinline__ void form_packed_mxfp8_row_warp(const Pro &pro, u32 m, u64 K, u8 *row) {
    constexpr int RECIPE = operand_recipe_of<Pro>::value;
    static_assert(RECIPE == 3, "packed MXFP8 rows require MXFP8 operand recipe");
    static_assert(Pro::FACTORS == 0, "form_packed_mxfp8_row_warp requires a factor-free prologue");
    const u32 lane = threadIdx.x & 31u;
    const float factors[1] = {0.0f};
    uint4 codes[BLOCKS][2];
    u8 scale_fields[BLOCKS];
#pragma unroll
    for (int i = 0; i < BLOCKS; ++i) {
        const u64 block = (u64)lane + (u64)i * 32ull;
        if (block < K / 32)
            mxfp8_stage::block_packed_codes(pro, factors, m, block, scale_fields[i], codes[i]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < BLOCKS; ++i) {
        const u64 block = (u64)lane + (u64)i * 32ull;
        if (block < K / 32) {
            uint4 *dst = reinterpret_cast<uint4 *>(row + block * 32);
            dst[0] = codes[i][0];
            dst[1] = codes[i][1];
            row[PackedMxfp8Rows::scales(K) + block] = scale_fields[i];
        }
    }
}

// Single-warp 16-bit operand formation of one factor-free row (`Pro::FACTORS == 0`)
// for non-FP4-MMA targets (NVFP4 recipes 1/2 and MXFP8 recipe 3), bit-for-bit
// identical to `form_row`.
template <class Storage = Act, class Pro>
__device__ __forceinline__ void form_row_warp(const Pro &pro, u32 m, u64 K, u8 *out) {
    static_assert(Storage::bytes == 2, "projection physical operands are 16-bit");
    static_assert(Pro::FACTORS == 0, "form_row_warp requires a factor-free prologue");
    constexpr int RECIPE = operand_recipe_of<Pro>::value;
    const u32 lane = threadIdx.x & 31u;
    const float factors[1] = {0.0f};
    const element::Out<Storage> dst =
        element::out_over_scratch<Storage>(advance_row_bytes(out, (u64)m * K * (u64)Storage::bytes));
    if constexpr (RECIPE == 1 || RECIPE == 2) {
        const float g = nvfp4_stage::row_global_warp<RECIPE == 2>(pro, m, K, lane);
        for (u64 block = lane; block < K / 16; block += 32ull) {
            float s, q[16];
            nvfp4_stage::block_operands<RECIPE == 2>(pro, factors, m, block, g, s, q);
            const float d = __fmul_rn(g, s);
#pragma unroll
            for (int j = 0; j < 16; ++j)
                q[j] = __fmul_rn(q[j], d);
            dst.template put_span<16>(block * 16, q);
        }
    } else if constexpr (RECIPE == 3) {
        const bool vec4 = pro_can_vec4(pro, m);
        for (u64 block = lane; block < K / 32; block += 32ull) {
            float vals[32];
            float amax = 0.0f;
            const u64 base = block * 32;
            if (vec4) {
#pragma unroll
                for (int j = 0; j < 32; j += 4) {
                    float v[4];
                    pro_value4(pro, factors, m, base + j, v);
                    vals[j + 0] = v[0];
                    vals[j + 1] = v[1];
                    vals[j + 2] = v[2];
                    vals[j + 3] = v[3];
                    amax = packets::peak_with(amax, v[0]);
                    amax = packets::peak_with(amax, v[1]);
                    amax = packets::peak_with(amax, v[2]);
                    amax = packets::peak_with(amax, v[3]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    vals[j] = pro.value(factors, m, base + j);
                    amax = packets::peak_with(amax, vals[j]);
                }
            }
            const float s = packets::mxfp8::block_scale(amax);
            float lo[16], hi[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                lo[j] = packets::mxfp8::quantize(vals[j], s);
                hi[j] = packets::mxfp8::quantize(vals[16 + j], s);
            }
            dst.template put_span<16>(base, lo);
            dst.template put_span<16>(base + 16, hi);
        }
    } else {
        if (pro_can_vec4(pro, m) && (((reinterpret_cast<u64>(out) + (u64)m * K * (u64)Storage::bytes) & 7ull) == 0ull)) {
            const u64 k4 = K & ~3ull;
            for (u64 k = (u64)lane * 4ull; k < k4; k += 128ull) {
                float vals[4];
                pro_value4(pro, factors, m, k, vals);
                dst.template put_span<4>(k, vals);
            }
            for (u64 k = k4 + lane; k < K; k += 32ull)
                dst.put(k, pro.value(factors, m, k));
        } else {
            for (u64 k = lane; k < K; k += 32ull)
                dst.put(k, pro.value(factors, m, k));
        }
    }
}

// int8 activations (the GEMM's INT8 candidate): rows quantized per 32-code
// group, x ~= d * q by the rule every backend's INT8 activations follow
// (`packets::int8_scale_of`, `packets::int8_code_of`, <seismic/activation.cuh>), staged
// by `stage_row_s8` as `q` ([M, width] bytes in the s8 fragments' virtual k
// order, packets.cuh, in entry order where ENTRIES: `s8_real_offset`) and
// `groups` (each group's (d, d * sum q)). Any s8 row source gives `row(m)`
// (the row's codes) and `groups_of(m)` (its groups) for m < M, and
// `entries()`, their order: the rows the int8 GEMM reads.
template <bool ENTRIES, bool GROUP64 = false> struct QuantizedRows {
    __host__ __device__ static constexpr bool entries() { return ENTRIES; }
    __host__ __device__ static constexpr bool group64() { return GROUP64; }
    const u8 *q;
    u64 width;
    const float2 *groups;
    __device__ __forceinline__ const u8 *row(u64 m) const { return q + m * width; }
    __device__ __forceinline__ const float2 *groups_of(u64 m) const { return groups + m * (width / 32); }
};

// Real offset within a 32-code group of virtual s8 position v (lane t of
// the m16n8k32 fragment holds virtual 4t .. 4t + 3 and 16 + 4t ..), in the
// weights' order (`W::s8_half`). Slot order: the k16 steps'
// slots, real {2t, 2t + 1, 2t + 8, 2t + 9} of each step. Entry order
// (ENTRIES, grid codes): lane t's eight are real 8t .. 8t + 7, one entry.
template <bool ENTRIES> __device__ __forceinline__ u32 s8_real_offset(u32 v) {
    const u32 half = v / 16, t = (v % 16) / 4, j = v % 4;
    if constexpr (ENTRIES)
        return 8 * t + 4 * half + j;
    else
        return half * 16 + 2 * t + (j % 2) + 8 * (j / 2);
}

// Quantize one 256-column block already rotated into per-warp shared memory
// `warp_vals[0..256)` (lanes 0..7 quantize one 32-value group each).
template <bool ENTRIES, bool GROUP64>
__device__ __forceinline__ void stage_s8_block_from_smem(const float *warp_vals, u32 lane, u32 m, u64 K, u64 blk,
                                                         u8 *q_row, float2 *groups) {
    if (lane < 8u) {
        const u64 group = (blk >> 5u) + lane;
        const float *src = warp_vals + lane * 32u;
        float values[32];
        float maximum = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            values[j] = src[j];
            maximum = packets::peak_with(maximum, values[j]);
        }
        if constexpr (GROUP64)
            maximum = packets::peak_with(maximum, __shfl_xor_sync(0xffu, maximum, 1));
        const float d = packets::int8_scale_of(maximum);
        int total = 0;
        u32 words[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            u32 word = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int code = packets::int8_code_of(values[s8_real_offset<ENTRIES>(4 * w + b)], d);
                total += code;
                word |= ((u32)code & 0xFFu) << (8 * b);
            }
            words[w] = word;
        }
        uint4 *out = reinterpret_cast<uint4 *>(q_row + group * 32ull);
        out[0] = make_uint4(words[0], words[1], words[2], words[3]);
        out[1] = make_uint4(words[4], words[5], words[6], words[7]);
        groups[(u64)m * (K / 32ull) + group] = make_float2(d, d * (float)total);
    }
}

// Staging launch of the INT8 candidate, one block per row m: the prologue's
// row x[m, :] (rounded to A) quantized per 32 codes into `q` ([M, K] bytes,
// virtual order, ENTRIES: `s8_real_offset`) and `groups` ([M, K / 32]
// (d, d * sum q)).
template <bool ENTRIES, bool GROUP64 = false, class Pro>
__device__ __forceinline__ void stage_row_s8(const Pro &pro, u32 m, u64 K, u8 *q, float2 *groups) {
    __shared__ float factors[Pro::FACTORS > 0 ? Pro::FACTORS : 1];
    __shared__ float scratch[32];
    pro.prepare_row(factors, m, scratch);
    __syncthreads();
    constexpr int RHT_MODE = rht_mode_of<Pro>::value;
    if constexpr (RHT_MODE != 0) {
        __shared__ float rht_smem[8][256];
        const u32 warp = threadIdx.x >> 5u;
        const u32 lane = threadIdx.x & 31u;
        const u32 warps = blockDim.x >> 5u;
        const bool vec4 = pro_can_vec4(pro, m);
        u8 *const q_row = advance_row_bytes(q, (u64)m * K);
        for (u64 blk = (u64)warp * 256ull; blk < K; blk += (u64)warps * 256ull) {
            const u64 col = blk + (u64)lane * 8ull;
            float lo4[4], hi4[4];
            pro_load4(pro, vec4, factors, m, col, lo4);
            pro_load4(pro, vec4, factors, m, col + 4ull, hi4);
            float v[8] = {lo4[0], lo4[1], lo4[2], lo4[3], hi4[0], hi4[1], hi4[2], hi4[3]};
            rht::fwht_256_warp_mode<RHT_MODE>(v, lane);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                rht_smem[warp][lane * 8u + j] = Act::round(v[j]);
            __syncwarp();
            stage_s8_block_from_smem<ENTRIES, GROUP64>(rht_smem[warp], lane, m, K, blk, q_row, groups);
            __syncwarp();
        }
        return;
    }
    const bool vec4 = pro_can_vec4(pro, m);
    for (u64 group = threadIdx.x; group < K / 32; group += blockDim.x) {
        float values[32];
        float maximum = 0.0f;
        const u64 base = group * 32;
        if (vec4) {
#pragma unroll
            for (int j = 0; j < 32; j += 4) {
                float v[4];
                pro_value4(pro, factors, m, base + j, v);
                values[j + 0] = v[0];
                values[j + 1] = v[1];
                values[j + 2] = v[2];
                values[j + 3] = v[3];
                maximum = packets::peak_with(maximum, v[0]);
                maximum = packets::peak_with(maximum, v[1]);
                maximum = packets::peak_with(maximum, v[2]);
                maximum = packets::peak_with(maximum, v[3]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                values[j] = pro.value(factors, m, base + j);
                maximum = packets::peak_with(maximum, values[j]);
            }
        }
        if constexpr (GROUP64)
            maximum = packets::peak_with(maximum, __shfl_xor_sync(__activemask(), maximum, 1));
        const float d = packets::int8_scale_of(maximum);
        int total = 0;
        u32 words[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            u32 word = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int code = packets::int8_code_of(values[s8_real_offset<ENTRIES>(4 * w + b)], d);
                total += code;
                word |= ((u32)code & 0xFFu) << (8 * b);
            }
            words[w] = word;
        }
        uint4 *out = reinterpret_cast<uint4 *>(q + (u64)m * K + group * 32);
        out[0] = make_uint4(words[0], words[1], words[2], words[3]);
        out[1] = make_uint4(words[4], words[5], words[6], words[7]);
        groups[(u64)m * (K / 32) + group] = make_float2(d, d * (float)total);
    }
}

// Single-warp quantization of one plain activation row (`Pro::FACTORS == 0`,
// no block-wide barrier) into its s8 codes and (d, d * sum q) groups, bit-for-bit
// identical to `stage_row_s8`. Lets a 256-thread CTA process 8 rows in parallel.
template <bool ENTRIES, bool GROUP64 = false, class Pro>
__device__ __forceinline__ void stage_row_s8_warp(const Pro &pro, u32 m, u64 K, u8 *q, float2 *groups) {
    static_assert(Pro::FACTORS == 0, "stage_row_s8_warp requires a factor-free prologue");
    const float factors[1] = {0.0f};
    const bool vec4 = pro_can_vec4(pro, m);
    for (u64 group = threadIdx.x & 31u; group < K / 32; group += 32) {
        float values[32];
        float maximum = 0.0f;
        const u64 base = group * 32;
        if (vec4) {
#pragma unroll
            for (int j = 0; j < 32; j += 4) {
                float v[4];
                pro_value4(pro, factors, m, base + j, v);
                values[j + 0] = v[0];
                values[j + 1] = v[1];
                values[j + 2] = v[2];
                values[j + 3] = v[3];
                maximum = packets::peak_with(maximum, v[0]);
                maximum = packets::peak_with(maximum, v[1]);
                maximum = packets::peak_with(maximum, v[2]);
                maximum = packets::peak_with(maximum, v[3]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                values[j] = pro.value(factors, m, base + j);
                maximum = packets::peak_with(maximum, values[j]);
            }
        }
        if constexpr (GROUP64)
            maximum = packets::peak_with(maximum, __shfl_xor_sync(__activemask(), maximum, 1));
        const float d = packets::int8_scale_of(maximum);
        int total = 0;
        u32 words[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            u32 word = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int code = packets::int8_code_of(values[s8_real_offset<ENTRIES>(4 * w + b)], d);
                total += code;
                word |= ((u32)code & 0xFFu) << (8 * b);
            }
            words[w] = word;
        }
        uint4 *out = reinterpret_cast<uint4 *>(q + (u64)m * K + group * 32);
        out[0] = make_uint4(words[0], words[1], words[2], words[3]);
        out[1] = make_uint4(words[4], words[5], words[6], words[7]);
        groups[(u64)m * (K / 32) + group] = make_float2(d, d * (float)total);
    }
}

// Single-pass staging of row `m` for mixed segmented projections (some segments
// INT8-admitted, others 16-bit): writes the 16-bit `Storage` row into `act_out`
// and the s8 codes + groups into `q` / `groups` from the same normalized values.
template <bool ENTRIES, class Storage = Act, bool GROUP64 = false, class Pro>
__device__ __forceinline__ void stage_row_s8_and_act(const Pro &pro, u32 m, u64 K, u8 *act_out, u8 *q,
                                                     float2 *groups) {
    static_assert(Storage::bytes == 2, "projection physical operands are 16-bit");
    __shared__ float factors[Pro::FACTORS > 0 ? Pro::FACTORS : 1];
    __shared__ float scratch[32];
    pro.prepare_row(factors, m, scratch);
    __syncthreads();
    const element::Out<Storage> act_dst =
        element::out_over_scratch<Storage>(advance_row_bytes(act_out, (u64)m * K * (u64)Storage::bytes));
    u8 *const q_row = advance_row_bytes(q, (u64)m * K);
    const bool vec4 = pro_can_vec4(pro, m);
    constexpr int RHT_MODE = rht_mode_of<Pro>::value;
    if constexpr (RHT_MODE != 0) {
        __shared__ float rht_smem[8][256];
        const u32 warp = threadIdx.x >> 5u;
        const u32 lane = threadIdx.x & 31u;
        const u32 warps = blockDim.x >> 5u;
        for (u64 blk = (u64)warp * 256ull; blk < K; blk += (u64)warps * 256ull) {
            const u64 col = blk + (u64)lane * 8ull;
            float lo4[4], hi4[4];
            pro_load4(pro, vec4, factors, m, col, lo4);
            pro_load4(pro, vec4, factors, m, col + 4ull, hi4);
            float v[8] = {lo4[0], lo4[1], lo4[2], lo4[3], hi4[0], hi4[1], hi4[2], hi4[3]};
            rht::fwht_256_warp_mode<RHT_MODE>(v, lane);
            float out_lo[4] = {v[0], v[1], v[2], v[3]};
            float out_hi[4] = {v[4], v[5], v[6], v[7]};
            act_dst.template put_span<4>(col, out_lo);
            act_dst.template put_span<4>(col + 4ull, out_hi);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                rht_smem[warp][lane * 8u + j] = Act::round(v[j]);
            __syncwarp();
            stage_s8_block_from_smem<ENTRIES, GROUP64>(rht_smem[warp], lane, m, K, blk, q_row, groups);
            __syncwarp();
        }
        return;
    }
    for (u64 group = threadIdx.x; group < K / 32; group += blockDim.x) {
        float values[32];
        float maximum = 0.0f;
        const u64 base = group * 32;
        if (vec4) {
#pragma unroll
            for (int j = 0; j < 32; j += 4) {
                float v[4];
                pro_value4(pro, factors, m, base + j, v);
                values[j + 0] = v[0];
                values[j + 1] = v[1];
                values[j + 2] = v[2];
                values[j + 3] = v[3];
                maximum = packets::peak_with(maximum, v[0]);
                maximum = packets::peak_with(maximum, v[1]);
                maximum = packets::peak_with(maximum, v[2]);
                maximum = packets::peak_with(maximum, v[3]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                values[j] = pro.value(factors, m, base + j);
                maximum = packets::peak_with(maximum, values[j]);
            }
        }
        act_dst.template put_span<32>(base, values);
        if constexpr (GROUP64)
            maximum = packets::peak_with(maximum, __shfl_xor_sync(__activemask(), maximum, 1));
        const float d = packets::int8_scale_of(maximum);
        int total = 0;
        u32 words[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            u32 word = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int code = packets::int8_code_of(values[s8_real_offset<ENTRIES>(4 * w + b)], d);
                total += code;
                word |= ((u32)code & 0xFFu) << (8 * b);
            }
            words[w] = word;
        }
        uint4 *out = reinterpret_cast<uint4 *>(q_row + base);
        out[0] = make_uint4(words[0], words[1], words[2], words[3]);
        out[1] = make_uint4(words[4], words[5], words[6], words[7]);
        groups[(u64)m * (K / 32) + group] = make_float2(d, d * (float)total);
    }
}

// Single-pass dual staging of row `m` for mixed-RHT segmented projections with
// INT8-admitted rotated segments: writes unrotated 16-bit rows to `unrot_out`,
// optional rotated 16-bit rows to `rot_act_out` (when non-null), and rotated s8
// codes + groups to `q` / `groups`.
template <int RHT_MODE, bool ENTRIES, class Storage = Act, bool GROUP64 = false, class Pro>
__device__ __forceinline__ void stage_row_s8_and_dual_act(const Pro &pro, u32 m, u64 K, u8 *rot_act_out,
                                                          u8 *unrot_out, u8 *q, float2 *groups) {
    static_assert(Storage::bytes == 2, "projection physical operands are 16-bit");
    static_assert(RHT_MODE == 1 || RHT_MODE == 2, "stage_row_s8_and_dual_act requires active static RHT mode");
    __shared__ float factors[Pro::FACTORS > 0 ? Pro::FACTORS : 1];
    __shared__ float scratch[32];
    __shared__ float rht_smem[8][256];
    pro.prepare_row(factors, m, scratch);
    __syncthreads();
    const element::Out<Storage> unrot_dst =
        element::out_over_scratch<Storage>(advance_row_bytes(unrot_out, (u64)m * K * (u64)Storage::bytes));
    const bool write_rot_act = (rot_act_out != nullptr);
    const element::Out<Storage> rot_dst = write_rot_act
        ? element::out_over_scratch<Storage>(advance_row_bytes(rot_act_out, (u64)m * K * (u64)Storage::bytes))
        : unrot_dst;
    u8 *const q_row = advance_row_bytes(q, (u64)m * K);
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 warps = blockDim.x >> 5u;
    const bool vec4 = pro_can_vec4(pro, m);
    for (u64 blk = (u64)warp * 256ull; blk < K; blk += (u64)warps * 256ull) {
        const u64 col = blk + (u64)lane * 8ull;
        float lo4[4], hi4[4];
        pro_load4(pro, vec4, factors, m, col, lo4);
        pro_load4(pro, vec4, factors, m, col + 4ull, hi4);
        unrot_dst.template put_span<4>(col, lo4);
        unrot_dst.template put_span<4>(col + 4ull, hi4);
        float v[8] = {lo4[0], lo4[1], lo4[2], lo4[3], hi4[0], hi4[1], hi4[2], hi4[3]};
        rht::fwht_256_warp_mode<RHT_MODE>(v, lane);
        if (write_rot_act) {
            float out_lo[4] = {v[0], v[1], v[2], v[3]};
            float out_hi[4] = {v[4], v[5], v[6], v[7]};
            rot_dst.template put_span<4>(col, out_lo);
            rot_dst.template put_span<4>(col + 4ull, out_hi);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
            rht_smem[warp][lane * 8u + j] = Act::round(v[j]);
        __syncwarp();
        stage_s8_block_from_smem<ENTRIES, GROUP64>(rht_smem[warp], lane, m, K, blk, q_row, groups);
        __syncwarp();
    }
}

// ---------------------------------------------------------------------------
// Reference-order prologues (`OrderedRms`, `OrderedSummed`, `OrderedInput`):
// 8-lane reduction (`((l0+l4)+(l2+l6))+((l1+l5)+(l3+l7))`) and `1 / sqrtf(...)`.

__device__ __forceinline__ float ordered_combine8(float v) {
    const unsigned mask = 0xffu << (threadIdx.x & 24u);
    v = seismic_add_rn(v, __shfl_xor_sync(mask, v, 4));
    v = seismic_add_rn(v, __shfl_xor_sync(mask, v, 2));
    v = seismic_add_rn(v, __shfl_xor_sync(mask, v, 1));
    return v;
}

// Accumulate `sp[u], sp[u + 8], ... < count` in exact 8-lane reference order.
__device__ __forceinline__ float ordered_accumulate_sram8(const float *sp, u32 count, u32 u, float sum) {
    u32 c = u;
    for (; c + 56u < count; c += 64u) {
        const float v0 = sp[c];
        const float v1 = sp[c + 8u];
        const float v2 = sp[c + 16u];
        const float v3 = sp[c + 24u];
        const float v4 = sp[c + 32u];
        const float v5 = sp[c + 40u];
        const float v6 = sp[c + 48u];
        const float v7 = sp[c + 56u];
        sum = seismic_fma_rn(v0, v0, sum);
        sum = seismic_fma_rn(v1, v1, sum);
        sum = seismic_fma_rn(v2, v2, sum);
        sum = seismic_fma_rn(v3, v3, sum);
        sum = seismic_fma_rn(v4, v4, sum);
        sum = seismic_fma_rn(v5, v5, sum);
        sum = seismic_fma_rn(v6, v6, sum);
        sum = seismic_fma_rn(v7, v7, sum);
    }
    for (; c < count; c += 8u) {
        const float val = sp[c];
        sum = seismic_fma_rn(val, val, sum);
    }
    return sum;
}

template <class NORM, class Rows> struct OrderedRms {
    const float *x;
    u64 stride;
    const u8 *norm;
    float eps;
    u64 width;
    Rows rows;
    u64 col_stride = 1;
    u64 norm_stride = 1;
    static constexpr bool STAGED = true;
    static constexpr int FACTORS = 1;
    static constexpr bool VEC4 = true;
    __device__ __forceinline__ void preload_row_regs(u32 m, u64 c, float4 &r0, float4 &r1) const {
        const float *row_ptr = x + rows(m) * stride;
        r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (c + 8ull <= width) {
            if ((reinterpret_cast<u64>(row_ptr) & 15ull) == 0ull) {
                const float4 *src4 = reinterpret_cast<const float4 *>(row_ptr + c);
                r0 = src4[0];
                r1 = src4[1];
            } else {
                r0 = make_float4(row_ptr[c], row_ptr[c + 1ull], row_ptr[c + 2ull], row_ptr[c + 3ull]);
                r1 = make_float4(row_ptr[c + 4ull], row_ptr[c + 5ull], row_ptr[c + 6ull], row_ptr[c + 7ull]);
            }
        } else if (c < width) {
            r0 = make_float4((c + 0ull < width) ? row_ptr[c + 0ull] : 0.0f,
                             (c + 1ull < width) ? row_ptr[c + 1ull] : 0.0f,
                             (c + 2ull < width) ? row_ptr[c + 2ull] : 0.0f,
                             (c + 3ull < width) ? row_ptr[c + 3ull] : 0.0f);
            r1 = make_float4((c + 4ull < width) ? row_ptr[c + 4ull] : 0.0f,
                             (c + 5ull < width) ? row_ptr[c + 5ull] : 0.0f,
                             (c + 6ull < width) ? row_ptr[c + 6ull] : 0.0f,
                             (c + 7ull < width) ? row_ptr[c + 7ull] : 0.0f);
        }
    }
    template <u32 ROW_CHUNK>
    __device__ __forceinline__ void ordered_inverses_chunked(u32 m_rows, float *inverses, u32 first_row,
                                                             float *scratch) const {
        constexpr u32 PITCH = ROW_CHUNK + 8u;
        const u32 tid = threadIdx.x, threads = blockDim.x;
        const u32 group_id = tid / 8u, u = tid & 7u;
        const bool aligned4 = Same<Rows, AllRows>::value &&
                              (reinterpret_cast<u64>(x) & 15ull) == 0ull && (stride & 3ull) == 0ull;
        float sum = 0.0f;
        float4 *dst4 = reinterpret_cast<float4 *>(scratch);
        for (u64 k0 = 0; k0 < width; k0 += ROW_CHUNK) {
            const u32 chunk = (u32)min((u64)ROW_CHUNK, width - k0);
            if (aligned4 && (chunk & 3u) == 0u) {
                const u32 chunk4 = chunk >> 2u;
                const u32 total4 = m_rows * chunk4;
                for (u32 idx = tid; idx < total4; idx += threads) {
                    const u32 r = idx / chunk4;
                    const u32 c4 = idx % chunk4;
                    dst4[r * (PITCH >> 2u) + c4] =
                        *reinterpret_cast<const float4 *>(x + (rows(first_row + r) * stride + k0) + (c4 << 2u));
                }
            } else {
                const u32 total = m_rows * chunk;
                for (u32 idx = tid; idx < total; idx += threads) {
                    const u32 r = idx / chunk;
                    const u32 c = idx % chunk;
                    scratch[r * PITCH + c] = x[rows(first_row + r) * stride + k0 + c];
                }
            }
            __syncthreads();
            if (group_id < m_rows)
                sum = ordered_accumulate_sram8(scratch + group_id * PITCH, chunk, u, sum);
            __syncthreads();
        }
        if (group_id < m_rows) {
            const float total_sq = ordered_combine8(sum);
            if (u == 0u)
                inverses[group_id] = __fdiv_rn(1.0f, sqrtf(__fdiv_rn(total_sq, (float)width) + eps));
        }
        __syncthreads();
    }
    __device__ __forceinline__ void ordered_inverses(u32 m_rows, float *inverses, u32 first_row = 0u,
                                                     float *scratch = nullptr, u32 scratch_floats = 512u) const {
        const u32 tid = threadIdx.x, threads = blockDim.x;
        const u32 group_id = tid / 8u, u = tid & 7u, groups = threads / 8u;
        if (scratch != nullptr && col_stride == 1ull && m_rows == 1u) {
            const float *row_ptr = x + rows(first_row) * stride;
            const bool aligned4 =
                (reinterpret_cast<u64>(row_ptr) & 15ull) == 0ull && (reinterpret_cast<u64>(scratch) & 15ull) == 0ull;
            float sum = 0.0f;
            for (u64 k0 = 0; k0 < width; k0 += 512ull) {
                const u32 chunk = (u32)min(512ull, width - k0);
                if (aligned4) {
                    const u32 chunk4 = chunk >> 2u;
                    const float4 *src4 = reinterpret_cast<const float4 *>(row_ptr + k0);
                    float4 *dst4 = reinterpret_cast<float4 *>(scratch);
                    for (u32 c4 = tid; c4 < chunk4; c4 += threads)
                        dst4[c4] = src4[c4];
                    const u32 tail = chunk4 << 2u;
                    for (u32 c = tail + tid; c < chunk; c += threads)
                        scratch[c] = row_ptr[k0 + c];
                } else {
                    for (u32 c = tid; c < chunk; c += threads)
                        scratch[c] = row_ptr[k0 + c];
                }
                __syncthreads();
                if (group_id == 0u)
                    sum = ordered_accumulate_sram8(scratch, chunk, u, sum);
                __syncthreads();
            }
            if (group_id == 0u) {
                const float total_sq = ordered_combine8(sum);
                if (tid == 0u)
                    inverses[0] = __fdiv_rn(1.0f, sqrtf(__fdiv_rn(total_sq, (float)width) + eps));
            }
            __syncthreads();
            return;
        }
        if (scratch != nullptr && col_stride == 1ull && m_rows > 1u && m_rows <= groups &&
            (reinterpret_cast<u64>(scratch) & 15ull) == 0ull) {
            if (scratch_floats >= m_rows * 1032u) {
                ordered_inverses_chunked<1024u>(m_rows, inverses, first_row, scratch);
                return;
            }
            if (scratch_floats >= m_rows * 520u) {
                ordered_inverses_chunked<512u>(m_rows, inverses, first_row, scratch);
                return;
            }
            if (scratch_floats >= m_rows * 264u) {
                ordered_inverses_chunked<256u>(m_rows, inverses, first_row, scratch);
                return;
            }
        }
        for (u32 base = 0u; base < m_rows; base += groups) {
            const u32 r = base + group_id;
            float sum = 0.0f;
            if (r < m_rows) {
                const float *row_ptr = x + rows(first_row + r) * stride;
                if (col_stride == 1ull) {
                    u64 k0 = 0;
                    for (; k0 + 64ull <= width; k0 += 64ull) {
                        const u64 c = k0 + u;
                        const float v0 = row_ptr[c];
                        const float v1 = row_ptr[c + 8ull];
                        const float v2 = row_ptr[c + 16ull];
                        const float v3 = row_ptr[c + 24ull];
                        const float v4 = row_ptr[c + 32ull];
                        const float v5 = row_ptr[c + 40ull];
                        const float v6 = row_ptr[c + 48ull];
                        const float v7 = row_ptr[c + 56ull];
                        sum = seismic_fma_rn(v0, v0, sum);
                        sum = seismic_fma_rn(v1, v1, sum);
                        sum = seismic_fma_rn(v2, v2, sum);
                        sum = seismic_fma_rn(v3, v3, sum);
                        sum = seismic_fma_rn(v4, v4, sum);
                        sum = seismic_fma_rn(v5, v5, sum);
                        sum = seismic_fma_rn(v6, v6, sum);
                        sum = seismic_fma_rn(v7, v7, sum);
                    }
                    for (u64 c = k0 + u; c < width; c += 8ull) {
                        const float v = row_ptr[c];
                        sum = seismic_fma_rn(v, v, sum);
                    }
                } else {
                    for (u64 c = u; c < width; c += 8ull) {
                        const float v = row_ptr[c * col_stride];
                        sum = seismic_fma_rn(v, v, sum);
                    }
                }
            }
            const float total_sq = ordered_combine8(sum);
            if (r < m_rows && u == 0u)
                inverses[r] = __fdiv_rn(1.0f, sqrtf(__fdiv_rn(total_sq, (float)width) + eps));
        }
        __syncthreads();
    }
    __device__ __forceinline__ float ordered_at(u32 m, u64 c, float inv) const {
        return Act::round(x[rows(m) * stride + c * col_stride] * inv * element::at<NORM>(norm, c * norm_stride));
    }
    __device__ __forceinline__ bool can_vec4(u32 m) const {
        const float *row = x + rows(m) * stride;
        return col_stride == 1ull && norm_stride == 1ull &&
               (reinterpret_cast<u64>(row) & 15ull) == 0ull &&
               (reinterpret_cast<u64>(norm) & (4 * NORM::bytes - 1)) == 0ull;
    }
    __device__ __forceinline__ void ordered_at4(u32 m, u64 c, float inv, float (&out)[4]) const {
        const float4 v = *reinterpret_cast<const float4 *>(x + rows(m) * stride + c);
        float w[4];
        element::span<NORM, 4, true>(norm, c, w);
        out[0] = Act::round(v.x * inv * w[0]);
        out[1] = Act::round(v.y * inv * w[1]);
        out[2] = Act::round(v.z * inv * w[2]);
        out[3] = Act::round(v.w * inv * w[3]);
    }
    __device__ __forceinline__ bool can_vec8(u32 m) const {
        const float *row = x + rows(m) * stride;
        return col_stride == 1ull && norm_stride == 1ull &&
               (reinterpret_cast<u64>(row) & 15ull) == 0ull &&
               (reinterpret_cast<u64>(norm) & 15ull) == 0ull;
    }
    __device__ __forceinline__ void ordered_at8(u32 m, u64 c, float inv, float (&out)[8]) const {
        const float *row = x + rows(m) * stride + c;
        const float4 x0 = *reinterpret_cast<const float4 *>(row);
        const float4 x1 = *reinterpret_cast<const float4 *>(row + 4ull);
        float w[8];
        element::span<NORM, 8, true>(norm, c, w);
        out[0] = Act::round(x0.x * inv * w[0]);
        out[1] = Act::round(x0.y * inv * w[1]);
        out[2] = Act::round(x0.z * inv * w[2]);
        out[3] = Act::round(x0.w * inv * w[3]);
        out[4] = Act::round(x1.x * inv * w[4]);
        out[5] = Act::round(x1.y * inv * w[5]);
        out[6] = Act::round(x1.z * inv * w[6]);
        out[7] = Act::round(x1.w * inv * w[7]);
    }
    __device__ __forceinline__ void prepare_row(float *shared, u32 m, float *) const {
        __shared__ float4 ordered_sram4[128];
        ordered_inverses(1u, shared, m, reinterpret_cast<float *>(ordered_sram4));
    }
    __device__ __forceinline__ float value(const float *factors, u32 m, u64 k) const {
        return ordered_at(m, k, factors[0]);
    }
    __device__ __forceinline__ void value4(const float *factors, u32 m, u64 k, float (&out)[4]) const {
        ordered_at4(m, k, factors[0], out);
    }
};

// OrderedRms paired with precomputed reference-order row inverses (`invs[m]`),
// avoiding per-row `ordered_inverses(1u, ...)` calls and static SRAM buffers
// when staging M rows into in-block SMEM.
template <class NORM, class Rows> struct PrescaledOrderedRms {
    const float *x;
    u64 stride;
    const u8 *norm;
    const float *invs;
    u64 width;
    Rows rows;
    u64 col_stride = 1;
    u64 norm_stride = 1;
    static constexpr bool STAGED = true;
    static constexpr int FACTORS = 0;
    static constexpr bool VEC4 = true;
    __device__ __forceinline__ void prepare_row(float *, u32, float *) const {}
    __device__ __forceinline__ float value(const float *, u32 m, u64 k) const {
        return Act::round(x[rows(m) * stride + k * col_stride] * invs[m] *
                          element::at<NORM>(norm, k * norm_stride));
    }
    __device__ __forceinline__ bool can_vec4(u32 m) const {
        const float *row = x + rows(m) * stride;
        return col_stride == 1ull && norm_stride == 1ull &&
               (reinterpret_cast<u64>(row) & 15ull) == 0ull &&
               (reinterpret_cast<u64>(norm) & (4 * NORM::bytes - 1)) == 0ull;
    }
    __device__ __forceinline__ void value4(const float *, u32 m, u64 k, float (&out)[4]) const {
        const float4 v = *reinterpret_cast<const float4 *>(x + rows(m) * stride + k);
        float w[4];
        element::span<NORM, 4, true>(norm, k, w);
        const float inv = invs[m];
        out[0] = Act::round(v.x * inv * w[0]);
        out[1] = Act::round(v.y * inv * w[1]);
        out[2] = Act::round(v.z * inv * w[2]);
        out[3] = Act::round(v.w * inv * w[3]);
    }
};

template <class Pro>
__device__ __forceinline__ auto prescale_ordered_pro(const Pro &pro, const float *) {
    return pro;
}
template <class NORM, class Rows>
__device__ __forceinline__ auto prescale_ordered_pro(const OrderedRms<NORM, Rows> &pro, const float *invs) {
    return PrescaledOrderedRms<NORM, Rows>{pro.x, pro.stride, pro.norm, invs, pro.width, pro.rows, pro.col_stride,
                                           pro.norm_stride};
}
template <class NORM, class Rows, bool FOUR_OVER_SIX>
__device__ __forceinline__ auto prescale_ordered_pro(const Nvfp4Rows<OrderedRms<NORM, Rows>, FOUR_OVER_SIX> &pro,
                                                     const float *invs) {
    return Nvfp4Rows<PrescaledOrderedRms<NORM, Rows>, FOUR_OVER_SIX>{
        prescale_ordered_pro(static_cast<const OrderedRms<NORM, Rows> &>(pro), invs)};
}
template <int RHT_, class Base>
__device__ __forceinline__ auto prescale_ordered_pro(const RhtRows<RHT_, Base> &pro, const float *invs) {
    return with_rht<RHT_>(prescale_ordered_pro(static_cast<const Base &>(pro), invs));
}
template <int RHT_, class Base, bool FOUR_OVER_SIX>
__device__ __forceinline__ auto prescale_ordered_pro(const Nvfp4Rows<RhtRows<RHT_, Base>, FOUR_OVER_SIX> &pro,
                                                     const float *invs) {
    return Nvfp4Rows<decltype(prescale_ordered_pro(static_cast<const RhtRows<RHT_, Base> &>(pro), invs)),
                     FOUR_OVER_SIX>{
        prescale_ordered_pro(static_cast<const RhtRows<RHT_, Base> &>(pro), invs)};
}
template <class Pro>
__device__ __forceinline__ void prescale_ordered_inverses(const Pro &, u32, float *, float *, u32) {}
template <class NORM, class Rows>
__device__ __forceinline__ void prescale_ordered_inverses(const OrderedRms<NORM, Rows> &pro, u32 m_rows, float *invs,
                                                          float *scratch, u32 scratch_floats) {
    pro.ordered_inverses(m_rows, invs, 0u, scratch, scratch_floats);
}
template <class NORM, class Rows, bool FOUR_OVER_SIX>
__device__ __forceinline__ void prescale_ordered_inverses(const Nvfp4Rows<OrderedRms<NORM, Rows>, FOUR_OVER_SIX> &pro,
                                                          u32 m_rows, float *invs, float *scratch, u32 scratch_floats) {
    static_cast<const OrderedRms<NORM, Rows> &>(pro).ordered_inverses(m_rows, invs, 0u, scratch, scratch_floats);
}
template <int RHT_, class Base>
__device__ __forceinline__ void prescale_ordered_inverses(const RhtRows<RHT_, Base> &pro, u32 m_rows, float *invs,
                                                          float *scratch, u32 scratch_floats) {
    prescale_ordered_inverses(static_cast<const Base &>(pro), m_rows, invs, scratch, scratch_floats);
}
template <int RHT_, class Base, bool FOUR_OVER_SIX>
__device__ __forceinline__ void prescale_ordered_inverses(const Nvfp4Rows<RhtRows<RHT_, Base>, FOUR_OVER_SIX> &pro,
                                                          u32 m_rows, float *invs, float *scratch, u32 scratch_floats) {
    prescale_ordered_inverses(static_cast<const RhtRows<RHT_, Base> &>(pro), m_rows, invs, scratch, scratch_floats);
}

template <class NORM, class Rows, u64 PARTS> struct OrderedSummed {
    const float *x;
    u64 stride;
    const u8 *norm;
    float eps;
    u64 width;
    Rows rows;
    u64 col_stride = 1;
    u64 norm_stride = 1;
    static constexpr bool STAGED = true;
    static constexpr int FACTORS = 0;
    static constexpr bool VEC4 = true;
    __device__ __forceinline__ void ordered_inverses(u32 m_rows, float *inverses, u32 = 0u, float * = nullptr,
                                                     u32 = 512u) const {
        for (u32 r = threadIdx.x; r < m_rows; r += blockDim.x)
            inverses[r] = 1.0f;
        __syncthreads();
    }
    __device__ __forceinline__ float ordered_at(u32 m, u64 c, float) const {
        const float *row = x + rows(m) * stride;
        float sum = 0.0f;
#pragma unroll
        for (u64 part = 0; part < PARTS; ++part)
            sum = seismic_add_rn(sum, row[(part * width + c) * col_stride]);
        return Act::round(sum);
    }
    __device__ __forceinline__ bool can_vec4(u32 m) const {
        const float *row = x + rows(m) * stride;
        return col_stride == 1ull && (reinterpret_cast<u64>(row) & 15ull) == 0ull &&
               (PARTS <= 1 || (width & 3ull) == 0ull);
    }
    __device__ __forceinline__ void ordered_at4(u32 m, u64 c, float, float (&out)[4]) const {
        const float *row = x + rows(m) * stride;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (u64 part = 0; part < PARTS; ++part) {
            const float4 v = *reinterpret_cast<const float4 *>(row + part * width + c);
            s0 = seismic_add_rn(s0, v.x);
            s1 = seismic_add_rn(s1, v.y);
            s2 = seismic_add_rn(s2, v.z);
            s3 = seismic_add_rn(s3, v.w);
        }
        out[0] = Act::round(s0);
        out[1] = Act::round(s1);
        out[2] = Act::round(s2);
        out[3] = Act::round(s3);
    }
    __device__ __forceinline__ bool can_vec8(u32 m) const { return can_vec4(m); }
    __device__ __forceinline__ void ordered_at8(u32 m, u64 c, float inv, float (&out)[8]) const {
        float lo[4], hi[4];
        ordered_at4(m, c, inv, lo);
        ordered_at4(m, c + 4ull, inv, hi);
        out[0] = lo[0];
        out[1] = lo[1];
        out[2] = lo[2];
        out[3] = lo[3];
        out[4] = hi[0];
        out[5] = hi[1];
        out[6] = hi[2];
        out[7] = hi[3];
    }
    __device__ __forceinline__ void prepare_row(float *, u32, float *) const {}
    __device__ __forceinline__ float value(const float *, u32 m, u64 k) const {
        return ordered_at(m, k, 1.0f);
    }
    __device__ __forceinline__ void value4(const float *, u32 m, u64 k, float (&out)[4]) const {
        ordered_at4(m, k, 1.0f, out);
    }
};

template <class NORM, class Rows, u64 NORM_EXTENT, u64 PARTS> struct OrderedInputOf {
    using type = OrderedRms<NORM, Rows>;
};
template <class NORM, class Rows, u64 PARTS> struct OrderedInputOf<NORM, Rows, 0, PARTS> {
    using type = OrderedSummed<NORM, Rows, PARTS>;
};
template <class NORM, class Rows, u64 NORM_EXTENT, u64 PARTS>
using OrderedInput = typename OrderedInputOf<NORM, Rows, NORM_EXTENT, PARTS>::type;

// Reference-order RMS inverse over preloaded register chunks (`CHUNKS * 2048` max width):
// streams `r0[ch], r1[ch]` through `sram` (`sram_floats` floats, >= 256, 16-byte aligned)
// so warp 0 lanes 0..7 accumulate `x[u], x[u + 8], ...` in bit-exact reference order.
template <u32 CHUNKS, class NORM, class Rows>
__device__ __forceinline__ float ordered_preload_inverse(const OrderedRms<NORM, Rows> &pro, u64 K,
                                                         const float4 (&r0)[CHUNKS], const float4 (&r1)[CHUNKS],
                                                         float *sram, u32 sram_floats, float *inv_shared) {
    const u32 tid = threadIdx.x;
    const u32 cap_threads = sram_floats >> 3u;
    const u32 cap_floats = cap_threads << 3u;
    float4 *sram4 = reinterpret_cast<float4 *>(sram);
    float sum = 0.0f;
    for (u32 base_slot = 0u; (u64)base_slot * 8ull < K; base_slot += cap_threads) {
        if (base_slot > 0u)
            __syncthreads();
        if (tid < 256u) {
#pragma unroll
            for (u32 ch = 0u; ch < CHUNKS; ++ch) {
                const u32 slot = ch * 256u + tid;
                if (slot >= base_slot && slot < base_slot + cap_threads) {
                    const u32 local_slot = slot - base_slot;
                    sram4[2u * local_slot] = r0[ch];
                    sram4[2u * local_slot + 1u] = r1[ch];
                }
            }
        }
        __syncthreads();
        if (tid < 8u) {
            const u32 lim = (u32)min(K - (u64)base_slot * 8ull, (u64)cap_floats);
            sum = ordered_accumulate_sram8(sram, lim, tid, sum);
        }
    }
    if (tid < 8u) {
        const float total_sq = ordered_combine8(sum);
        if (tid == 0u)
            inv_shared[0] = __fdiv_rn(1.0f, sqrtf(__fdiv_rn(total_sq, (float)K) + pro.eps));
    }
    __syncthreads();
    return inv_shared[0];
}

template <class Pro, class Out>
__device__ __forceinline__ void ordered_stage_store_row(const Pro &pro, u32 m, u64 K, float inv, Out out, u64 stride0,
                                                        u64 stride1) {
    const u64 row_base = (u64)m * stride0;
    if (stride1 == 1ull && pro.can_vec8(m) && (reinterpret_cast<u64>(out.stored(row_base)) & 15ull) == 0ull) {
        const u64 k8 = K & ~7ull;
        const u64 step8 = (u64)blockDim.x * 8ull;
        for (u64 c = (u64)threadIdx.x * 8ull; c < k8; c += step8) {
            float vals[8];
            pro.ordered_at8(m, c, inv, vals);
            out.template put_span<8>(row_base + c, vals);
        }
        for (u64 c = k8 + threadIdx.x; c < K; c += blockDim.x)
            out.put(row_base + c, pro.ordered_at(m, c, inv));
    } else {
        for (u64 c = threadIdx.x; c < K; c += blockDim.x)
            out.put(row_base + c * stride1, pro.ordered_at(m, c, inv));
    }
}

template <class NORM, class Rows, class Out>
__device__ __forceinline__ void ordered_stage_store_preloaded(const OrderedRms<NORM, Rows> &p_pro, Out p_out,
                                                              u64 p_base, u64 p_s1, u64 K, float inv,
                                                              const float4 (&r0)[4], const float4 (&r1)[4]) {
    const u32 tid = threadIdx.x;
    const bool fast_put = p_s1 == 1ull && p_pro.norm_stride == 1ull &&
                          (reinterpret_cast<u64>(p_pro.norm) & 15ull) == 0ull &&
                          (reinterpret_cast<u64>(p_out.stored(p_base)) & 15ull) == 0ull;
#pragma unroll
    for (u32 ch = 0u; ch < 4u; ++ch) {
        const u64 c = (u64)(ch * 256u + tid) * 8ull;
        if (c < K) {
            if (fast_put && c + 8ull <= K) {
                float w[8];
                element::span<NORM, 8, true>(p_pro.norm, c, w);
                float vals[8];
                vals[0] = Act::round(r0[ch].x * inv * w[0]);
                vals[1] = Act::round(r0[ch].y * inv * w[1]);
                vals[2] = Act::round(r0[ch].z * inv * w[2]);
                vals[3] = Act::round(r0[ch].w * inv * w[3]);
                vals[4] = Act::round(r1[ch].x * inv * w[4]);
                vals[5] = Act::round(r1[ch].y * inv * w[5]);
                vals[6] = Act::round(r1[ch].z * inv * w[6]);
                vals[7] = Act::round(r1[ch].w * inv * w[7]);
                p_out.template put_span<8>(p_base + c, vals);
            } else {
                const float raw_v[8] = {
                    r0[ch].x, r0[ch].y, r0[ch].z, r0[ch].w, r1[ch].x, r1[ch].y, r1[ch].z, r1[ch].w};
                for (u32 j = 0u; j < 8u && c + j < K; ++j) {
                    const float nw = element::at<NORM>(p_pro.norm, (c + j) * p_pro.norm_stride);
                    p_out.put(p_base + (c + j) * p_s1, Act::round(raw_v[j] * inv * nw));
                }
            }
        }
    }
}

template <class NORM, class Rows, class Out, class Norm2, class Out2>
__device__ __forceinline__ float ordered_stage_row_dual(const OrderedRms<NORM, Rows> &pro, u32 m, u64 K, Out out,
                                                        u64 stride0, u64 stride1, bool write_first,
                                                        const OrderedRms<Norm2, Rows> &pro2, Out2 out2,
                                                        u64 stride2_0, u64 stride2_1) {
    __shared__ float inv_shared[1];
    __shared__ float4 stage_scratch4[512];
    float *stage_scratch = reinterpret_cast<float *>(stage_scratch4);
    const u64 row_base = (u64)m * stride0;
    const u64 row_base2 = (u64)m * stride2_0;
    if (blockDim.x == 256u && K == pro.width && K > 0ull && K <= 8192ull && pro.col_stride == 1ull) {
        const u32 tid = threadIdx.x;
        float4 r0[4], r1[4];
#pragma unroll
        for (u32 ch = 0u; ch < 4u; ++ch) {
            r0[ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            r1[ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const u64 c = (u64)(ch * 256u + tid) * 8ull;
            if (c < K)
                pro.preload_row_regs(m, c, r0[ch], r1[ch]);
        }
        const float inv = ordered_preload_inverse<4u>(pro, K, r0, r1, stage_scratch, 2048u, inv_shared);
        if (write_first)
            ordered_stage_store_preloaded(pro, out, row_base, stride1, K, inv, r0, r1);
        ordered_stage_store_preloaded(pro2, out2, row_base2, stride2_1, K, inv, r0, r1);
        return inv;
    }
    pro.ordered_inverses(1u, inv_shared, m, stage_scratch);
    const float inv = inv_shared[0];
    if (write_first)
        ordered_stage_store_row(pro, m, K, inv, out, stride0, stride1);
    ordered_stage_store_row(pro2, m, K, inv, out2, stride2_0, stride2_1);
    return inv;
}

template <class NORM, class Rows, class Out>
__device__ __forceinline__ float ordered_stage_row(const OrderedRms<NORM, Rows> &pro, u32 m, u64 K, Out out,
                                                   u64 stride0, u64 stride1) {
    __shared__ float inv_shared[1];
    __shared__ float4 stage_scratch4[512];
    float *stage_scratch = reinterpret_cast<float *>(stage_scratch4);
    const u64 row_base = (u64)m * stride0;
    if (blockDim.x == 256u && K == pro.width && K > 0ull && K <= 8192ull && pro.col_stride == 1ull) {
        const u32 tid = threadIdx.x;
        float4 r0[4], r1[4];
#pragma unroll
        for (u32 ch = 0u; ch < 4u; ++ch) {
            r0[ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            r1[ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const u64 c = (u64)(ch * 256u + tid) * 8ull;
            if (c < K)
                pro.preload_row_regs(m, c, r0[ch], r1[ch]);
        }
        const float inv = ordered_preload_inverse<4u>(pro, K, r0, r1, stage_scratch, 2048u, inv_shared);
        const bool fast_put = stride1 == 1ull && pro.norm_stride == 1ull &&
                              (reinterpret_cast<u64>(pro.norm) & 15ull) == 0ull &&
                              (reinterpret_cast<u64>(out.stored(row_base)) & 15ull) == 0ull;
#pragma unroll
        for (u32 ch = 0u; ch < 4u; ++ch) {
            const u64 c = (u64)(ch * 256u + tid) * 8ull;
            if (c < K) {
                if (fast_put && c + 8ull <= K) {
                    float w[8];
                    element::span<NORM, 8, true>(pro.norm, c, w);
                    float vals[8];
                    vals[0] = Act::round(r0[ch].x * inv * w[0]);
                    vals[1] = Act::round(r0[ch].y * inv * w[1]);
                    vals[2] = Act::round(r0[ch].z * inv * w[2]);
                    vals[3] = Act::round(r0[ch].w * inv * w[3]);
                    vals[4] = Act::round(r1[ch].x * inv * w[4]);
                    vals[5] = Act::round(r1[ch].y * inv * w[5]);
                    vals[6] = Act::round(r1[ch].z * inv * w[6]);
                    vals[7] = Act::round(r1[ch].w * inv * w[7]);
                    out.template put_span<8>(row_base + c, vals);
                } else {
                    const float raw_v[8] = {
                        r0[ch].x, r0[ch].y, r0[ch].z, r0[ch].w, r1[ch].x, r1[ch].y, r1[ch].z, r1[ch].w};
                    for (u32 j = 0u; j < 8u && c + j < K; ++j) {
                        const float val = Act::round(
                            raw_v[j] * inv * element::at<NORM>(pro.norm, (c + j) * pro.norm_stride));
                        out.put(row_base + (c + j) * stride1, val);
                    }
                }
            }
        }
        return inv;
    }
    pro.ordered_inverses(1u, inv_shared, m, stage_scratch);
    const float inv = inv_shared[0];
    ordered_stage_store_row(pro, m, K, inv, out, stride0, stride1);
    return inv;
}

template <class Pro, class Out>
__device__ __forceinline__ float ordered_stage_row(const Pro &pro, u32 m, u64 K, Out out, u64 stride0, u64 stride1) {
    __shared__ float inv_shared[1];
    __shared__ float4 stage_scratch4[128];
    pro.ordered_inverses(1u, inv_shared, m, reinterpret_cast<float *>(stage_scratch4));
    const float inv = inv_shared[0];
    ordered_stage_store_row(pro, m, K, inv, out, stride0, stride1);
    return inv;
}
