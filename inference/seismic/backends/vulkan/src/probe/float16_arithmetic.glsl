// `float16_arithmetic`: verifies native fp16 conversions (`seismic_f32_to_f16`,
// `seismic_f16_to_f32`), 8-wide pack/split (`element_pack8`/`element_split8`),
// and mixed-width/native fp16 FMA/mul-add (`v_mad_mix_f32`, `v_mad_mixlo_f16`)
// under `RoundingModeRTE 16` + `SignedZeroInfNanPreserve 16` (#615).
//
// Buffers:
//   0: [count_enc f32 inputs][count_enc u32 outputs (f16 bits)]
//   1: [count_dec u32 outputs (f32 bits for h = 0..count_dec)]
//   2: [count_pack8 * 12 u32 inputs (4 even f32, 4 odd f32, 4 split_in uvec4)]
//      [count_pack8 * 12 u32 outputs (4 packed uvec4, 4 split_even f32, 4 split_odd f32)]
//   3: [count_mix * 4 u32 inputs (ha|hb<<16, hc|native_flag<<16, c32, 0)]
//      [count_mix * 4 u32 outputs (mix_f32, mix_f16, muladd_f32, native_f16)]
// Words (after 4 buffers):
//   0: count_enc, 1: count_dec, 2: count_pack8, 3: count_mix

#if PROBE_FLOAT16
float probe_f16_to_f32(uint16_t value) {
    return float(uint16BitsToFloat16(value));
}
uint16_t probe_f32_to_f16(float value) {
    return float16BitsToUint16(float16_t(value));
}
#else
float probe_f16_to_f32(uint16_t value) {
    return unpackHalf2x16(uint(value)).x;
}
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
#endif

uint probe_pack_f16x2(float lo, float hi) {
    return uint(probe_f32_to_f16(lo)) | (uint(probe_f32_to_f16(hi)) << 16);
}

uvec4 probe_element_pack8(vec4 even, vec4 odd) {
    return uvec4(
        probe_pack_f16x2(even.x, odd.x),
        probe_pack_f16x2(even.y, odd.y),
        probe_pack_f16x2(even.z, odd.z),
        probe_pack_f16x2(even.w, odd.w)
    );
}

void probe_element_split8(uvec4 words, out vec4 even, out vec4 odd) {
    const vec2 a = unpackHalf2x16(words.x);
    const vec2 b = unpackHalf2x16(words.y);
    const vec2 c = unpackHalf2x16(words.z);
    const vec2 d = unpackHalf2x16(words.w);
    even = vec4(a.x, b.x, c.x, d.x);
    odd = vec4(a.y, b.y, c.y, d.y);
}

void main() {
    const uint i = gl_GlobalInvocationID.x;
    const uint count_enc = uint(PROBE_WORD(4, 0));
    const uint count_dec = uint(PROBE_WORD(4, 1));
    const uint count_pack8 = uint(PROBE_WORD(4, 2));
    const uint count_mix = uint(PROBE_WORD(4, 3));

    if (i < count_enc) {
        probe_u32 enc = probe_u32(PROBE_ARGUMENT(0));
        const float x = uintBitsToFloat(enc.v[i]);
        enc.v[count_enc + i] = uint(probe_f32_to_f16(x));
    }

    if (i < count_dec) {
        probe_u32 dec = probe_u32(PROBE_ARGUMENT(1));
        dec.v[i] = floatBitsToUint(probe_f16_to_f32(uint16_t(i)));
    }

    if (i < count_pack8) {
        probe_u32 pack_buf = probe_u32(PROBE_ARGUMENT(2));
        const uint in_base = i * 12u;
        const vec4 even = vec4(
            uintBitsToFloat(pack_buf.v[in_base + 0u]),
            uintBitsToFloat(pack_buf.v[in_base + 1u]),
            uintBitsToFloat(pack_buf.v[in_base + 2u]),
            uintBitsToFloat(pack_buf.v[in_base + 3u])
        );
        const vec4 odd = vec4(
            uintBitsToFloat(pack_buf.v[in_base + 4u]),
            uintBitsToFloat(pack_buf.v[in_base + 5u]),
            uintBitsToFloat(pack_buf.v[in_base + 6u]),
            uintBitsToFloat(pack_buf.v[in_base + 7u])
        );
        const uvec4 split_in = uvec4(
            pack_buf.v[in_base + 8u],
            pack_buf.v[in_base + 9u],
            pack_buf.v[in_base + 10u],
            pack_buf.v[in_base + 11u]
        );
        const uvec4 packed = probe_element_pack8(even, odd);
        vec4 out_even;
        vec4 out_odd;
        probe_element_split8(split_in, out_even, out_odd);
        const uint out_base = count_pack8 * 12u + i * 12u;
        pack_buf.v[out_base + 0u] = packed.x;
        pack_buf.v[out_base + 1u] = packed.y;
        pack_buf.v[out_base + 2u] = packed.z;
        pack_buf.v[out_base + 3u] = packed.w;
        pack_buf.v[out_base + 4u] = floatBitsToUint(out_even.x);
        pack_buf.v[out_base + 5u] = floatBitsToUint(out_even.y);
        pack_buf.v[out_base + 6u] = floatBitsToUint(out_even.z);
        pack_buf.v[out_base + 7u] = floatBitsToUint(out_even.w);
        pack_buf.v[out_base + 8u] = floatBitsToUint(out_odd.x);
        pack_buf.v[out_base + 9u] = floatBitsToUint(out_odd.y);
        pack_buf.v[out_base + 10u] = floatBitsToUint(out_odd.z);
        pack_buf.v[out_base + 11u] = floatBitsToUint(out_odd.w);
    }

    if (i < count_mix) {
        probe_u32 mix_buf = probe_u32(PROBE_ARGUMENT(3));
        const uint in_base = i * 4u;
        const uint ab = mix_buf.v[in_base + 0u];
        const uint cf = mix_buf.v[in_base + 1u];
        const uint16_t ha = uint16_t(ab & 0xffffu);
        const uint16_t hb = uint16_t(ab >> 16);
        const uint16_t hc = uint16_t(cf & 0xffffu);
        const uint native_flag = cf >> 16;
        const float c32 = uintBitsToFloat(mix_buf.v[in_base + 2u]);
        const uint out_base = count_mix * 4u + i * 4u;
#if PROBE_FLOAT16
        const float16_t a16 = uint16BitsToFloat16(ha);
        const float16_t b16 = uint16BitsToFloat16(hb);
        const float16_t c16 = uint16BitsToFloat16(hc);
        const float mix_f32 = fma(float(a16), float(b16), c32);
        const uint mix_f16 = uint(float16BitsToUint16(float16_t(fma(float(a16), float(b16), float(c16)))));
        const float muladd_f32 = float(a16) * float(b16) + c32;
        const uint native_f16 = native_flag != 0u ? uint(float16BitsToUint16(a16 * b16 + c16)) : 0u;
#else
        const float af = probe_f16_to_f32(ha);
        const float bf = probe_f16_to_f32(hb);
        const float cf32 = probe_f16_to_f32(hc);
        const float mix_f32 = fma(af, bf, c32);
        const uint mix_f16 = uint(probe_f32_to_f16(fma(af, bf, cf32)));
        const float muladd_f32 = af * bf + c32;
        const uint native_f16 = native_flag != 0u ? uint(probe_f32_to_f16(probe_f16_to_f32(probe_f32_to_f16(af * bf)) + cf32)) : 0u;
#endif
        mix_buf.v[out_base + 0u] = floatBitsToUint(mix_f32);
        mix_buf.v[out_base + 1u] = mix_f16;
        mix_buf.v[out_base + 2u] = floatBitsToUint(muladd_f32);
        mix_buf.v[out_base + 3u] = native_f16;
    }
}
