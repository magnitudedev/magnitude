// `compute_numerics` stage 1 (repack): verifies the mandatory Vulkan compute
// floor (#pragma use_vulkan_memory_model, 8-bit/16-bit/128-bit explicit
// byte-address BDA loads and stores, plain spec-constant-sized `shared uint`
// workgroup array, `unpackHalf2x16`, branchless software `f32_to_f16`, 32-bit
// sign-extension of unsigned 8-bit loads, and unaligned 18-byte GGUF `Q4_0`
// block unpacking) on a 16x256 Q4_0 matrix (128 blocks = 1 workgroup of 128
// threads) (#688, #749, #757).
//
// Strictly matches Seismic's hardened Vulkan kernel contract (#688, #716, #717, #757):
// - single plain `shared uint shared_u32[PROBE_SHARED_U32]` Workgroup array
//   (zero `GL_EXT_shared_memory_block` / `WorkgroupMemoryExplicitLayoutKHR`
//   interface blocks, which Qualcomm Adreno X2-90 QGLC rejects with
//   `VK_ERROR_UNKNOWN`, and zero multi-block LDS aliasing on Polaris/Renoir),
// - explicit 64-bit byte-address BDA (`element.glsl` style; zero
//   `OpPtrAccessChain` and zero signed `int8_t` BDA loads or stores),
// - `gl_LocalInvocationID.x` indexing (matching `repack_weight.comp`: zero
//   unused subgroup built-ins or `REQUIRE_FULL_SUBGROUPS`),
// - branchless `vulkan_prelude.glsl` `f32_to_f16` (zero early-return helpers
//   requiring `MergeReturn`).
//
// Buffer 0 (in,  128 * 18 bytes): raw GGUF Q4_0 blocks (2B f16 scale + 16B qs).
// Buffer 1 (out, 128 * 16 bytes): planar Q4_0 nibbles (`uvec4` per block).
// Buffer 2 (out, 128 * 2 bytes):  planar Q4_0 f16 scales (`uint16_t` per block).
// Buffer 3 (in,  128 bytes):      signed byte test vector (-128..127, loaded as `uint8_t`).
// Buffer 4 (out, 256 bytes):      [0..128) round-tripped signed bytes, [128..256) `uint8_t` low bits.

layout(constant_id = 3) const uint PROBE_SHARED_U32 = 1024u;

shared uint shared_u32[PROBE_SHARED_U32];

layout(buffer_reference, scalar, buffer_reference_align = 1) readonly buffer probe_ro_u8 { uint8_t v; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer probe_wo_u8 { uint8_t v; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer probe_wo_u16 { uint16_t v; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer probe_wo_uvec4 { uvec4 v; };

// Branchless IEEE-754 f32 -> f16 RTE conversion (identical to
// `vulkan_prelude.glsl::seismic_f32_to_f16` on `!SEISMIC_HAS_FLOAT16`).
uint16_t probe_f32_to_f16(float value) {
    const uint bits = floatBitsToUint(value);
    const uint sign = (bits >> 16) & 0x8000u;
    const uint mag = bits & 0x7fffffffu;
    const uint sub = floatBitsToUint(uintBitsToFloat(mag) + 0.5) - 0x3f000000u;
    const uint norm = ((mag - 0x38000000u) + 0xfffu + ((mag >> 13) & 1u)) >> 13;
    const uint nan = 0x7e00u | ((mag & 0x7fffffu) >> 13);
    uint body = mag < 0x38800000u ? sub : norm;
    body = mag >= 0x477ff000u ? 0x7c00u : body;
    body = mag > 0x7f800000u ? nan : body;
    return uint16_t(sign | body);
}

uint probe_load_u32_bytes(uint64_t base, uint offset) {
    const uint64_t addr = base + uint64_t(offset);
    const uint b0 = uint(probe_ro_u8(addr + 0ul).v);
    const uint b1 = uint(probe_ro_u8(addr + 1ul).v);
    const uint b2 = uint(probe_ro_u8(addr + 2ul).v);
    const uint b3 = uint(probe_ro_u8(addr + 3ul).v);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

void main() {
    const uint64_t raw_q4_base = PROBE_ARGUMENT(0);
    const uint64_t planar_qs_base = PROBE_ARGUMENT(1);
    const uint64_t planar_scales_base = PROBE_ARGUMENT(2);
    const uint64_t signed_in_base = PROBE_ARGUMENT(3);
    const uint64_t byte_out_base = PROBE_ARGUMENT(4);

    const uint tid = gl_LocalInvocationID.x;
    const uint block_byte = tid * 18u;

    // Unaligned 8-bit BDA reads of the 2-byte f16 scale, decoded through
    // `unpackHalf2x16` and re-encoded via branchless software RTE `probe_f32_to_f16`.
    const uint d_lo = uint(probe_ro_u8(raw_q4_base + uint64_t(block_byte + 0u)).v);
    const uint d_hi = uint(probe_ro_u8(raw_q4_base + uint64_t(block_byte + 1u)).v);
    const uint d_raw = d_lo | (d_hi << 8u);
    const float d_f32 = unpackHalf2x16(d_raw).x;
    const uint16_t d_rt = probe_f32_to_f16(d_f32);

    // Stage nibbles ([0..512)) and scales ([512..640)) through the single
    // `shared_u32` Workgroup block, synchronize via `barrier()`, and store out.
    shared_u32[tid * 4u + 0u] = probe_load_u32_bytes(raw_q4_base, block_byte + 2u);
    shared_u32[tid * 4u + 1u] = probe_load_u32_bytes(raw_q4_base, block_byte + 6u);
    shared_u32[tid * 4u + 2u] = probe_load_u32_bytes(raw_q4_base, block_byte + 10u);
    shared_u32[tid * 4u + 3u] = probe_load_u32_bytes(raw_q4_base, block_byte + 14u);
    shared_u32[512u + tid] = uint(d_rt);
    barrier();

    probe_wo_uvec4(planar_qs_base + uint64_t(tid) * 16ul).v = uvec4(
        shared_u32[tid * 4u + 0u],
        shared_u32[tid * 4u + 1u],
        shared_u32[tid * 4u + 2u],
        shared_u32[tid * 4u + 3u]
    );
    probe_wo_u16(planar_scales_base + uint64_t(tid) * 2ul).v = uint16_t(shared_u32[512u + tid]);

    // Unsigned 8-bit BDA load -> 32-bit sign-extension (matching Seismic's
    // Vulkan conversion contract) -> float -> unsigned 8-bit stores.
    // `(s_rt + 128) >> 1` distinguishes sign-extended [-128..127] from zero-extended [0..255].
    const uint raw_s = uint(probe_ro_u8(signed_in_base + uint64_t(tid)).v);
    const int s = int(raw_s << 24u) >> 24;
    const float sf = float(s);
    const int s_rt = int(sf);
    probe_wo_u8(byte_out_base + uint64_t(tid)).v = uint8_t(uint(s_rt) & 0xffu);
    probe_wo_u8(byte_out_base + 128ul + uint64_t(tid)).v = uint8_t(uint((s_rt + 128) >> 1));
}
