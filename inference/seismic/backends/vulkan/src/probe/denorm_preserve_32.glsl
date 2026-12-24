// `denorm_preserve_32`: verifies that `OpExecutionMode DenormPreserve 32`
// (`shaderDenormPreserveFloat32`) compiles, preserves fp32 subnormals across
// arithmetic and transcendental/reciprocal ops, and computes accurate uniform
// (SGPR) and lane-varying (VGPR) `inversesqrt`, `log2`, `sqrt`, and `1.0 / x`
// on both normal and subnormal operands (#717, #749, #757).
//
// Mesa RADV/ACO < 26.2.5 on AMD GFX6-9 (Polaris, Vega, Renoir, Barcelo,
// Cezanne) advertises `shaderDenormPreserveFloat32 = true` yet miscompiles
// `emit_scaled_op` under `DenormPreserve 32` by emitting an illegal VOP3
// `v_cndmask_b32` with two SGPR operands, silently corrupting `inversesqrt`
// (RMSNorm), `log2`, `sqrt`, and `1.0 / x` even on normal inputs.
//
// Strictly matches Seismic's hardened Vulkan kernel contract (#688, #757):
// - plain `shared uint shared_u32[64]` Workgroup array (zero
//   `GL_EXT_shared_memory_block` / `WorkgroupMemoryExplicitLayoutKHR`),
// - explicit 64-bit byte-address BDA (zero `OpPtrAccessChain`, zero `int8_t`),
// - `gl_LocalInvocationID.x` indexing (zero subgroup ops, works on any wave
//   size), single `main()` with zero helper calls.
//
// Dispatched as 1 workgroup of 64 invocations.
// Buffer 0 (in,  64 f32):       per-thread positive inputs x[0..64]
// Buffer 1 (in,   4 f32):       workgroup-uniform positive inputs u[0..4]
// Buffer 2 (in,  64 * 3 f32):   per-thread subnormal triples (a, b, c)
// Buffer 3 (out, 64 * 7 u32):   per-thread [rsq(x), log2(x), sqrt(x), 1/x, fma(a,b,c), a+c, a*b]
// Buffer 4 (out, 64 * 16 u32):  per-thread [rsq(u_k), log2(u_k), sqrt(u_k), 1/u_k] for k=0..3

shared uint shared_u32[64];

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer probe_ro_f32 { float v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer probe_wo_u32 { uint v; };

void main() {
    const uint64_t in_lane_base = PROBE_ARGUMENT(0);
    const uint64_t in_uniform_base = PROBE_ARGUMENT(1);
    const uint64_t in_denorm_base = PROBE_ARGUMENT(2);
    const uint64_t out_lane_base = PROBE_ARGUMENT(3);
    const uint64_t out_uniform_base = PROBE_ARGUMENT(4);

    const uint tid = gl_LocalInvocationID.x;

    // Stage workgroup-uniform inputs through shared memory across `barrier()`
    // so drivers/compilers treat them as runtime workgroup-uniform values
    // (SGPRs on AMD GCN/RDNA, matching RMSNorm's `total_sq` reduction) without
    // constant-folding them away.
    if (tid < 4u) {
        shared_u32[tid] = floatBitsToUint(probe_ro_f32(in_uniform_base + uint64_t(tid) * 4ul).v);
    }
    barrier();

    const float u0 = uintBitsToFloat(shared_u32[0u]);
    const float u1 = uintBitsToFloat(shared_u32[1u]);
    const float u2 = uintBitsToFloat(shared_u32[2u]);
    const float u3 = uintBitsToFloat(shared_u32[3u]);

    // 1. Uniform scaled ops (all 64 lanes active, constant shared offsets).
    const uint u_out_base = tid * 16u;
    probe_wo_u32(out_uniform_base + uint64_t(u_out_base +  0u) * 4ul).v = floatBitsToUint(inversesqrt(u0));
    probe_wo_u32(out_uniform_base + uint64_t(u_out_base +  1u) * 4ul).v = floatBitsToUint(log2(u0));
    probe_wo_u32(out_uniform_base + uint64_t(u_out_base +  2u) * 4ul).v = floatBitsToUint(sqrt(u0));
    probe_wo_u32(out_uniform_base + uint64_t(u_out_base +  3u) * 4ul).v = floatBitsToUint(1.0 / u0);

    probe_wo_u32(out_uniform_base + uint64_t(u_out_base +  4u) * 4ul).v = floatBitsToUint(inversesqrt(u1));
    probe_wo_u32(out_uniform_base + uint64_t(u_out_base +  5u) * 4ul).v = floatBitsToUint(log2(u1));
    probe_wo_u32(out_uniform_base + uint64_t(u_out_base +  6u) * 4ul).v = floatBitsToUint(sqrt(u1));
    probe_wo_u32(out_uniform_base + uint64_t(u_out_base +  7u) * 4ul).v = floatBitsToUint(1.0 / u1);

    probe_wo_u32(out_uniform_base + uint64_t(u_out_base +  8u) * 4ul).v = floatBitsToUint(inversesqrt(u2));
    probe_wo_u32(out_uniform_base + uint64_t(u_out_base +  9u) * 4ul).v = floatBitsToUint(log2(u2));
    probe_wo_u32(out_uniform_base + uint64_t(u_out_base + 10u) * 4ul).v = floatBitsToUint(sqrt(u2));
    probe_wo_u32(out_uniform_base + uint64_t(u_out_base + 11u) * 4ul).v = floatBitsToUint(1.0 / u2);

    probe_wo_u32(out_uniform_base + uint64_t(u_out_base + 12u) * 4ul).v = floatBitsToUint(inversesqrt(u3));
    probe_wo_u32(out_uniform_base + uint64_t(u_out_base + 13u) * 4ul).v = floatBitsToUint(log2(u3));
    probe_wo_u32(out_uniform_base + uint64_t(u_out_base + 14u) * 4ul).v = floatBitsToUint(sqrt(u3));
    probe_wo_u32(out_uniform_base + uint64_t(u_out_base + 15u) * 4ul).v = floatBitsToUint(1.0 / u3);

    // 2. Lane-varying scaled ops + exact subnormal arithmetic preservation.
    const float x = probe_ro_f32(in_lane_base + uint64_t(tid) * 4ul).v;
    const float a = probe_ro_f32(in_denorm_base + uint64_t(tid * 3u + 0u) * 4ul).v;
    const float b = probe_ro_f32(in_denorm_base + uint64_t(tid * 3u + 1u) * 4ul).v;
    const float c = probe_ro_f32(in_denorm_base + uint64_t(tid * 3u + 2u) * 4ul).v;

    const uint l_out_base = tid * 7u;
    probe_wo_u32(out_lane_base + uint64_t(l_out_base + 0u) * 4ul).v = floatBitsToUint(inversesqrt(x));
    probe_wo_u32(out_lane_base + uint64_t(l_out_base + 1u) * 4ul).v = floatBitsToUint(log2(x));
    probe_wo_u32(out_lane_base + uint64_t(l_out_base + 2u) * 4ul).v = floatBitsToUint(sqrt(x));
    probe_wo_u32(out_lane_base + uint64_t(l_out_base + 3u) * 4ul).v = floatBitsToUint(1.0 / x);
    probe_wo_u32(out_lane_base + uint64_t(l_out_base + 4u) * 4ul).v = floatBitsToUint(fma(a, b, c));
    probe_wo_u32(out_lane_base + uint64_t(l_out_base + 5u) * 4ul).v = floatBitsToUint(a + c);
    probe_wo_u32(out_lane_base + uint64_t(l_out_base + 6u) * 4ul).v = floatBitsToUint(a * b);
}
