// `compute_numerics` stage 2 (RMSNorm + Q4_0 GEMV): verifies the mandatory
// Vulkan compute floor end-to-end on the planar Q4_0 matrix produced by stage 1
// (RMSNorm with bf16 weights, plain spec-constant-sized `shared uint` staging
// across `barrier()`, shift-and-mask Q4_0 nibble unpack with `fma` and
// `unpackHalf2x16`, both butterfly `subgroupShuffleXor` and logical
// `seismic_subgroup_add` reductions, and explicit byte-address f32/bf16/u8 BDA
// stores) on 32-lane and 64-lane hardware without requiring `float16`,
// `DenormPreserve 32`, `OpFmaKHR`, or `maximal_reconvergence` (#688, #717,
// #749, #757).
//
// Strictly matches Seismic's hardened Vulkan kernel contract (#688, #716, #717, #757):
// - single plain `shared uint shared_u32[PROBE_SHARED_U32]` Workgroup array
//   (zero `GL_EXT_shared_memory_block` / `WorkgroupMemoryExplicitLayoutKHR`
//   interface blocks, which Qualcomm Adreno X2-90 QGLC rejects with
//   `VK_ERROR_UNKNOWN`, and zero multi-block LDS aliasing on Polaris/Renoir),
// - explicit 64-bit byte-address BDA (`element.glsl` style; zero
//   `OpPtrAccessChain` and zero `int8_t` BDA stores),
// - shift-and-mask nibble unpack (zero `bitfieldExtract`),
// - branchless `f32_to_bf16` (zero early-return helpers requiring `MergeReturn`),
// - all subgroup operations and shared-memory reads directly in `main()`.
//
// Dispatched as 1 workgroup of 128 invocations (4 logical 32-lane subgroups).
// N = 16 output rows, K = 256 cols (8 Q4_0 blocks per row).
// Buffer 0 (in,  256 f32):       input activation x[0..256]
// Buffer 1 (in,  256 uint16_t):  RMSNorm bf16 weight w[0..256]
// Buffer 2 (in,  128 uvec4):     planar Q4_0 nibbles from stage 1
// Buffer 3 (in,  128 uint16_t):  planar Q4_0 f16 scales from stage 1
// Buffer 4 (out, 32 f32):        [0..16) butterfly GEMV y, [16..32) clustered GEMV y
// Buffer 5 (out, 16 uint16_t):   bf16-encoded y[0..16]
// Buffer 6 (out, 16 uint8_t):    quantized i8 checksum bytes of y[0..16]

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

layout(constant_id = 3) const uint PROBE_SHARED_U32 = 1024u;

shared uint shared_u32[PROBE_SHARED_U32];

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer probe_ro_f32 { float v; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer probe_ro_u16 { uint16_t v; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer probe_ro_uvec4 { uvec4 v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer probe_wo_f32 { float v; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer probe_wo_u16 { uint16_t v; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer probe_wo_u8 { uint8_t v; };

float probe_bf16_to_f32(uint16_t value) {
    return uintBitsToFloat(uint(value) << 16u);
}

uint16_t probe_f32_to_bf16(float value) {
    const uint bits = floatBitsToUint(value);
    const uint rounded = (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;
    return uint16_t((bits & 0x7fffffffu) > 0x7f800000u ? 0x7fffu : rounded);
}

void main() {
    const uint64_t x_in_base = PROBE_ARGUMENT(0);
    const uint64_t norm_w_base = PROBE_ARGUMENT(1);
    const uint64_t planar_qs_base = PROBE_ARGUMENT(2);
    const uint64_t planar_scales_base = PROBE_ARGUMENT(3);
    const uint64_t y_f32_base = PROBE_ARGUMENT(4);
    const uint64_t y_bf16_base = PROBE_ARGUMENT(5);
    const uint64_t y_i8_base = PROBE_ARGUMENT(6);

    const uint sg = SEISMIC_SUBGROUP;
    const uint lane = SEISMIC_LANE;
    const uint tid = SEISMIC_THREAD;

    // 1. RMSNorm: accumulate sum of squares across 256 elements (2 per thread),
    //    reduce across each logical subgroup and then the workgroup using the
    //    single `shared_u32` Workgroup block.
    const uint k0 = tid;
    const uint k1 = tid + 128u;
    const float x0 = probe_ro_f32(x_in_base + uint64_t(k0) * 4ul).v;
    const float x1 = probe_ro_f32(x_in_base + uint64_t(k1) * 4ul).v;
    float sg_sq = fma(x0, x0, x1 * x1);
    [[unroll]] for (uint mask = 16u; mask > 0u; mask >>= 1u)
        sg_sq = sg_sq + subgroupShuffleXor(sg_sq, mask);
    if (lane == 0u)
        shared_u32[256u + sg] = floatBitsToUint(sg_sq);
    barrier();

    const float total_sq = uintBitsToFloat(shared_u32[256u])
        + uintBitsToFloat(shared_u32[257u])
        + uintBitsToFloat(shared_u32[258u])
        + uintBitsToFloat(shared_u32[259u]);
    const float inv_rms = inversesqrt(fma(total_sq, 0.00390625, 1e-6));
    const uint16_t w0 = probe_ro_u16(norm_w_base + uint64_t(k0) * 2ul).v;
    const uint16_t w1 = probe_ro_u16(norm_w_base + uint64_t(k1) * 2ul).v;
    shared_u32[k0] = floatBitsToUint(x0 * inv_rms * probe_bf16_to_f32(w0));
    shared_u32[k1] = floatBitsToUint(x1 * inv_rms * probe_bf16_to_f32(w1));
    barrier();

    // 2. Q4_0 GEMV: 4 logical subgroups x 4 rows each = 16 rows.
    //    Each 32-lane logical subgroup splits the 8 blocks x 4 chunks = 32 lanes.
    const uint block_idx = lane >> 2u;
    const uint chunk = lane & 3u;
    const uint lo_base = block_idx * 32u + chunk * 4u;
    const uint hi_base = lo_base + 16u;
    const float x_lo0 = uintBitsToFloat(shared_u32[lo_base + 0u]);
    const float x_lo1 = uintBitsToFloat(shared_u32[lo_base + 1u]);
    const float x_lo2 = uintBitsToFloat(shared_u32[lo_base + 2u]);
    const float x_lo3 = uintBitsToFloat(shared_u32[lo_base + 3u]);
    const float x_hi0 = uintBitsToFloat(shared_u32[hi_base + 0u]);
    const float x_hi1 = uintBitsToFloat(shared_u32[hi_base + 1u]);
    const float x_hi2 = uintBitsToFloat(shared_u32[hi_base + 2u]);
    const float x_hi3 = uintBitsToFloat(shared_u32[hi_base + 3u]);

    for (uint r_step = 0u; r_step < 4u; ++r_step) {
        const uint row = sg * 4u + r_step;
        const uint global_block = row * 8u + block_idx;
        const uvec4 packed_qs = probe_ro_uvec4(planar_qs_base + uint64_t(global_block) * 16ul).v;
        const uint16_t scale_bits = probe_ro_u16(planar_scales_base + uint64_t(global_block) * 2ul).v;
        const uint word = (chunk == 0u) ? packed_qs.x
            : ((chunk == 1u) ? packed_qs.y
            : ((chunk == 2u) ? packed_qs.z : packed_qs.w));
        const float d = unpackHalf2x16(uint(scale_bits)).x;

        float acc = 0.0;
        acc = fma(float(int((word >>  0u) & 0xfu) - 8), x_lo0, acc);
        acc = fma(float(int((word >>  8u) & 0xfu) - 8), x_lo1, acc);
        acc = fma(float(int((word >> 16u) & 0xfu) - 8), x_lo2, acc);
        acc = fma(float(int((word >> 24u) & 0xfu) - 8), x_lo3, acc);
        acc = fma(float(int((word >>  4u) & 0xfu) - 8), x_hi0, acc);
        acc = fma(float(int((word >> 12u) & 0xfu) - 8), x_hi1, acc);
        acc = fma(float(int((word >> 20u) & 0xfu) - 8), x_hi2, acc);
        acc = fma(float(int((word >> 28u) & 0xfu) - 8), x_hi3, acc);
        const float partial = acc * d;

        float dot_bfly = partial;
        [[unroll]] for (uint mask = 16u; mask > 0u; mask >>= 1u)
            dot_bfly = dot_bfly + subgroupShuffleXor(dot_bfly, mask);
        const float dot_clst = seismic_subgroup_add(partial);
        if (lane == 0u) {
            probe_wo_f32(y_f32_base + uint64_t(row) * 4ul).v = dot_bfly;
            probe_wo_f32(y_f32_base + uint64_t(16u + row) * 4ul).v = dot_clst;
            probe_wo_u16(y_bf16_base + uint64_t(row) * 2ul).v = probe_f32_to_bf16(dot_bfly);
            const int q = clamp(int(dot_bfly * 4.0), -127, 127);
            probe_wo_u8(y_i8_base + uint64_t(row)).v = uint8_t(uint(q) & 0xffu);
        }
    }
}
