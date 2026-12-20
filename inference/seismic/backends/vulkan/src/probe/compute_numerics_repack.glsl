// `compute_numerics` stage 1 (repack): verifies the mandatory Vulkan compute
// floor (#pragma use_vulkan_memory_model, 8-bit/16-bit/128-bit BDA loads and
// stores, aliased `GL_EXT_shared_memory_block` views sized by specialization
// constants, `unpackHalf2x16`, software `f32_to_f16`, signed `int8_t` loads,
// and unaligned 18-byte GGUF `Q4_0` block unpacking) on a 16x256 Q4_0 matrix
// (128 blocks = 1 workgroup of 128 threads) (#749).
//
// Buffer 0 (in,  128 * 18 bytes): raw GGUF Q4_0 blocks (2B f16 scale + 16B qs).
// Buffer 1 (out, 128 * 16 bytes): planar Q4_0 nibbles (`uvec4` per block).
// Buffer 2 (out, 128 * 2 bytes):  planar Q4_0 f16 scales (`uint16_t` per block).
// Buffer 3 (in,  128 bytes):      signed `int8_t` test vector (-128..127).
// Buffer 4 (out, 256 bytes):      [0..128) round-tripped `int8_t`, [128..256) `uint8_t` low bits.

#if SEISMIC_SUBGROUP_LANES == 32
#define SEISMIC_LANE gl_SubgroupInvocationID
#define SEISMIC_SUBGROUP gl_SubgroupID
#elif SEISMIC_SUBGROUP_LANES == 64
#define SEISMIC_LANE (gl_SubgroupInvocationID & 31u)
#define SEISMIC_SUBGROUP (2u * gl_SubgroupID + (gl_SubgroupInvocationID >> 5))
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

layout(buffer_reference, scalar, buffer_reference_align = 1) buffer probe_u8 { uint8_t v; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer probe_i8 { int8_t v; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer probe_u16 { uint16_t v; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer probe_uvec4 { uvec4 v; };

uint16_t probe_f32_to_f16(float value) {
    const uint bits = floatBitsToUint(value);
    const uint sign = (bits >> 16) & 0x8000u;
    const int exponent = int((bits >> 23) & 0xffu);
    const uint mantissa = bits & 0x7fffffu;
    if (exponent == 0xff) {
        const uint payload = mantissa == 0u ? 0u : (0x0200u | (mantissa >> 13));
        return uint16_t(sign | 0x7c00u | payload);
    }
    const int unbiased = exponent - 127;
    if (unbiased > 15)
        return uint16_t(sign | 0x7c00u);
    if (unbiased >= -14) {
        const uint half_bits = (uint(unbiased + 15) << 10) | (mantissa >> 13);
        const uint dropped = mantissa & 0x1fffu;
        const bool round_up = dropped > 0x1000u || (dropped == 0x1000u && (half_bits & 1u) != 0u);
        return uint16_t(sign | (half_bits + uint(round_up)));
    }
    if (unbiased < -25)
        return uint16_t(sign);
    const uint full = mantissa | 0x800000u;
    const uint shift = uint(-unbiased - 14 + 13);
    const uint half_bits = full >> shift;
    const uint dropped = full & ((1u << shift) - 1u);
    const uint midpoint = 1u << (shift - 1u);
    const bool round_up = dropped > midpoint || (dropped == midpoint && (half_bits & 1u) != 0u);
    return uint16_t(sign | (half_bits + uint(round_up)));
}

uint probe_load_u32_bytes(probe_u8 bytes, uint offset) {
    const uint b0 = uint(bytes[offset + 0u].v);
    const uint b1 = uint(bytes[offset + 1u].v);
    const uint b2 = uint(bytes[offset + 2u].v);
    const uint b3 = uint(bytes[offset + 3u].v);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

void main() {
    probe_u8 raw_q4 = probe_u8(PROBE_ARGUMENT(0));
    probe_uvec4 planar_qs = probe_uvec4(PROBE_ARGUMENT(1));
    probe_u16 planar_scales = probe_u16(PROBE_ARGUMENT(2));
    probe_i8 signed_in = probe_i8(PROBE_ARGUMENT(3));
    probe_i8 signed_out = probe_i8(PROBE_ARGUMENT(4));
    probe_u8 unsigned_out = probe_u8(PROBE_ARGUMENT(4) + 128ul);

    const uint tid = SEISMIC_THREAD;
    const uint block_byte = tid * 18u;

    // Unaligned 8-bit BDA reads of the 2-byte f16 scale, decoded through
    // `unpackHalf2x16` and re-encoded via software RTE `probe_f32_to_f16`.
    const uint d_lo = uint(raw_q4[block_byte + 0u].v);
    const uint d_hi = uint(raw_q4[block_byte + 1u].v);
    const uint d_raw = d_lo | (d_hi << 8u);
    const float d_f32 = unpackHalf2x16(d_raw).x;
    const uint16_t d_rt = probe_f32_to_f16(d_f32);

    // Stage nibbles via `shared_u32` (lower 2048 bytes of aliased block) and
    // scales via `shared_u16` (upper 2048 bytes), then read nibbles back
    // through aliased `shared_uvec4` across `barrier()`.
    shared_u32[tid * 4u + 0u] = probe_load_u32_bytes(raw_q4, block_byte + 2u);
    shared_u32[tid * 4u + 1u] = probe_load_u32_bytes(raw_q4, block_byte + 6u);
    shared_u32[tid * 4u + 2u] = probe_load_u32_bytes(raw_q4, block_byte + 10u);
    shared_u32[tid * 4u + 3u] = probe_load_u32_bytes(raw_q4, block_byte + 14u);
    shared_u16[1024u + tid] = d_rt;
    barrier();

    planar_qs[tid].v = shared_uvec4[tid];
    planar_scales[tid].v = shared_u16[1024u + tid];

    // Signed 8-bit BDA load (sign-extension check) -> float -> signed/unsigned 8-bit stores.
    // `(s_rt + 128) >> 1` distinguishes sign-extended [-128..127] from zero-extended [0..255].
    const int s = int(signed_in[tid].v);
    const float sf = float(s);
    const int s_rt = int(sf);
    signed_out[tid].v = int8_t(s_rt);
    unsigned_out[tid].v = uint8_t(uint((s_rt + 128) >> 1));
}
