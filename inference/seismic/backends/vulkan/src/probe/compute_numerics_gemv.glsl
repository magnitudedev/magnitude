// `compute_numerics` stage 2 (RMSNorm + Q4_0 GEMV): verifies the mandatory
// Vulkan compute floor end-to-end on the planar Q4_0 matrix produced by stage 1
// (RMSNorm with bf16 weights, aliased `shared_f32` -> `barrier()` ->
// `shared_uvec4` staging, helper-function Q4_0 nibble unpack with `fma` and
// `unpackHalf2x16`, both butterfly `subgroupShuffleXor` and logical
// `seismic_subgroup_add` reductions, and f32/bf16/i8 BDA stores) on 32-lane
// and 64-lane hardware without requiring `float16`, `OpFmaKHR`, or
// `maximal_reconvergence` (#749).
//
// Dispatched as 1 workgroup of 128 invocations (4 logical 32-lane subgroups).
// N = 16 output rows, K = 256 cols (8 Q4_0 blocks per row).
// Buffer 0 (in,  256 f32):       input activation x[0..256]
// Buffer 1 (in,  256 uint16_t):  RMSNorm bf16 weight w[0..256]
// Buffer 2 (in,  128 uvec4):     planar Q4_0 nibbles from stage 1
// Buffer 3 (in,  128 uint16_t):  planar Q4_0 f16 scales from stage 1
// Buffer 4 (out, 32 f32):        [0..16) butterfly GEMV y, [16..32) clustered GEMV y
// Buffer 5 (out, 16 uint16_t):   bf16-encoded y[0..16]
// Buffer 6 (out, 16 int8_t):     quantized i8 checksum of y[0..16]

#if SEISMIC_SUBGROUP_LANES == 32
#define SEISMIC_LANE gl_SubgroupInvocationID
#define SEISMIC_SUBGROUP gl_SubgroupID
#define seismic_subgroup_add(value) subgroupAdd(value)
#elif SEISMIC_SUBGROUP_LANES == 64
#define SEISMIC_LANE (gl_SubgroupInvocationID & 31u)
#define SEISMIC_SUBGROUP (2u * gl_SubgroupID + (gl_SubgroupInvocationID >> 5))
#define seismic_subgroup_add(value) subgroupClusteredAdd(value, 32u)
#else
#error "SEISMIC_SUBGROUP_LANES must be 32 or 64"
#endif

#define SEISMIC_THREAD (SEISMIC_SUBGROUP * 32u + SEISMIC_LANE)

layout(constant_id = 3) const uint PROBE_SHARED_F32 = 1024u;
layout(constant_id = 4) const uint PROBE_SHARED_U32 = 1024u;
layout(constant_id = 5) const uint PROBE_SHARED_U16 = 2048u;
layout(constant_id = 6) const uint PROBE_SHARED_UVEC4 = 256u;

shared probe_shared_f32_t { float shared_f32[PROBE_SHARED_F32]; };
shared probe_shared_u32_t { uint shared_u32[PROBE_SHARED_U32]; };
shared probe_shared_u16_t { uint16_t shared_u16[PROBE_SHARED_U16]; };
shared probe_shared_uvec4_t { uvec4 shared_uvec4[PROBE_SHARED_UVEC4]; };

layout(buffer_reference, scalar, buffer_reference_align = 1) buffer probe_i8 { int8_t v; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer probe_u16 { uint16_t v; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer probe_uvec4 { uvec4 v; };

float probe_bf16_to_f32(uint16_t value) {
    return uintBitsToFloat(uint(value) << 16u);
}

uint16_t probe_f32_to_bf16(float value) {
    const uint bits = floatBitsToUint(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return uint16_t(0x7fffu);
    return uint16_t((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

float probe_bfly_sum(float value) {
    [[unroll]] for (uint mask = 16u; mask > 0u; mask >>= 1)
        value = value + subgroupShuffleXor(value, mask);
    return value;
}

float probe_q4_0_chunk_dot(uvec4 packed_qs, uint16_t scale_bits, uint block_idx, uint chunk) {
    const uint word = (chunk == 0u) ? packed_qs.x
        : ((chunk == 1u) ? packed_qs.y
        : ((chunk == 2u) ? packed_qs.z : packed_qs.w));
    const float d = unpackHalf2x16(uint(scale_bits)).x;
    const uint lo_vec_idx = block_idx * 8u + chunk;
    const uint hi_vec_idx = block_idx * 8u + 4u + chunk;
    const uvec4 x_lo_bits = shared_uvec4[lo_vec_idx];
    const uvec4 x_hi_bits = shared_uvec4[hi_vec_idx];
    float acc = 0.0;
    acc = fma(float(int(bitfieldExtract(word,  0, 4)) - 8), uintBitsToFloat(x_lo_bits.x), acc);
    acc = fma(float(int(bitfieldExtract(word,  8, 4)) - 8), uintBitsToFloat(x_lo_bits.y), acc);
    acc = fma(float(int(bitfieldExtract(word, 16, 4)) - 8), uintBitsToFloat(x_lo_bits.z), acc);
    acc = fma(float(int(bitfieldExtract(word, 24, 4)) - 8), uintBitsToFloat(x_lo_bits.w), acc);
    acc = fma(float(int(bitfieldExtract(word,  4, 4)) - 8), uintBitsToFloat(x_hi_bits.x), acc);
    acc = fma(float(int(bitfieldExtract(word, 12, 4)) - 8), uintBitsToFloat(x_hi_bits.y), acc);
    acc = fma(float(int(bitfieldExtract(word, 20, 4)) - 8), uintBitsToFloat(x_hi_bits.z), acc);
    acc = fma(float(int(bitfieldExtract(word, 28, 4)) - 8), uintBitsToFloat(x_hi_bits.w), acc);
    return acc * d;
}

void main() {
    probe_f32 x_in = probe_f32(PROBE_ARGUMENT(0));
    probe_u16 norm_w = probe_u16(PROBE_ARGUMENT(1));
    probe_uvec4 planar_qs = probe_uvec4(PROBE_ARGUMENT(2));
    probe_u16 planar_scales = probe_u16(PROBE_ARGUMENT(3));
    probe_f32 y_f32 = probe_f32(PROBE_ARGUMENT(4));
    probe_u16 y_bf16 = probe_u16(PROBE_ARGUMENT(5));
    probe_i8 y_i8 = probe_i8(PROBE_ARGUMENT(6));

    const uint sg = SEISMIC_SUBGROUP;
    const uint lane = SEISMIC_LANE;
    const uint tid = SEISMIC_THREAD;

    // 1. RMSNorm: accumulate sum of squares across 256 elements (2 per thread),
    //    reduce across each logical subgroup and then the workgroup.
    const uint k0 = tid;
    const uint k1 = tid + 128u;
    const float x0 = x_in.v[k0];
    const float x1 = x_in.v[k1];
    const float sg_sq = probe_bfly_sum(fma(x0, x0, x1 * x1));
    if (lane == 0u)
        shared_f32[256u + sg] = sg_sq;
    barrier();

    const float total_sq = shared_f32[256u] + shared_f32[257u] + shared_f32[258u] + shared_f32[259u];
    const float inv_rms = inversesqrt(fma(total_sq, 0.00390625, 1e-6));
    shared_f32[k0] = x0 * inv_rms * probe_bf16_to_f32(norm_w[k0].v);
    shared_f32[k1] = x1 * inv_rms * probe_bf16_to_f32(norm_w[k1].v);
    barrier();

    // 2. Q4_0 GEMV: 4 logical subgroups x 4 rows each = 16 rows.
    //    Each 32-lane logical subgroup splits the 8 blocks x 4 chunks = 32 lanes.
    const uint block_idx = lane >> 2u;
    const uint chunk = lane & 3u;
    for (uint r_step = 0u; r_step < 4u; ++r_step) {
        const uint row = sg * 4u + r_step;
        const uint global_block = row * 8u + block_idx;
        const uvec4 packed_qs = planar_qs[global_block].v;
        const uint16_t scale_bits = planar_scales[global_block].v;
        const float partial = probe_q4_0_chunk_dot(packed_qs, scale_bits, block_idx, chunk);
        const float dot_bfly = probe_bfly_sum(partial);
        const float dot_clst = seismic_subgroup_add(partial);
        if (lane == 0u) {
            y_f32.v[row] = dot_bfly;
            y_f32.v[16u + row] = dot_clst;
            y_bf16[row].v = probe_f32_to_bf16(dot_bfly);
            const int q = clamp(int(dot_bfly * 4.0), -127, 127);
            y_i8[row].v = int8_t(q);
        }
    }
}
