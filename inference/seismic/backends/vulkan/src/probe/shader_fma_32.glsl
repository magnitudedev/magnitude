// `shader_fma_32`: verifies `VK_KHR_shader_fma` (`SPV_KHR_fma` / `OpFmaKHR`
// bound by `seal::fma_khr`) computes exact single-rounded IEEE-754 fused
// multiply-add results alongside `NoContraction` `a * b + c` on the same
// operands (#749).
//
// Buffer 0 (in, count * 3 u32): [a_bits, b_bits, c_bits] per triple.
// Buffer 1 (out, count * 2 u32): [fma_bits, unfused_bits] per triple.
// Word 0: count.
void main() {
    const uint i = gl_GlobalInvocationID.x;
    const uint count = uint(PROBE_WORD(2, 0));
    if (i >= count)
        return;
    probe_u32 src = probe_u32(PROBE_ARGUMENT(0));
    probe_u32 dst = probe_u32(PROBE_ARGUMENT(1));
    const float a = uintBitsToFloat(src.v[3u * i + 0u]);
    const float b = uintBitsToFloat(src.v[3u * i + 1u]);
    const float c = uintBitsToFloat(src.v[3u * i + 2u]);
    const float fused = fma(a, b, c);
    const float unfused = a * b + c;
    dst.v[2u * i + 0u] = floatBitsToUint(fused);
    dst.v[2u * i + 1u] = floatBitsToUint(unfused);
}
