#[test]
fn encode_f32_bytes_to_activation_f16_carry_and_bf16_nan() {
    // 1.9996f32 exceeds the F16 midpoint (1.99951171875) between 0x3fff and 0x4000,
    // so it must round via exponent carry to 2.0f16 (0x4000).
    // 7.999f32 has biased F16 exponent 0x4400 (bit 10 set), where the old broken
    // `sign | e | ((frac >> 13) + round)` OR'd the carry bit into bit 10 and produced
    // 4.0f16 (0x4400) instead of 8.0f16 (0x4800)!
    let f16_2 = seismic_collectives::f32_to_f16_bits_rn(1.9996);
    let f16_8 = seismic_collectives::f32_to_f16_bits_rn(7.999);
    assert_eq!(
        f16_2, 0x4000,
        "1.9996f32 must round to 2.0f16 (0x4000), got 0x{f16_2:04x}"
    );
    assert_eq!(
        f16_8, 0x4800,
        "7.999f32 must round via exponent carry to 8.0f16 (0x4800), NOT 4.0f16 (0x4400); got 0x{f16_8:04x}"
    );

    // 0x7fff_ffff is a quiet NaN; BF16 encoding must keep it NaN (exp == 0xff, mant != 0),
    // NOT wrap around to -0.0 (0x8000)!
    let bf16_bits = seismic_collectives::f32_to_bf16_bits_rn(f32::from_bits(0x7fff_ffff));
    let bf16_as_f32 = seismic_collectives::bf16_bits_to_f32(bf16_bits);
    assert!(
        bf16_as_f32.is_nan(),
        "0x7fff_ffff NaN must remain NaN in BF16, got 0x{bf16_bits:04x} ({bf16_as_f32})"
    );
    assert_ne!(bf16_bits, 0x8000, "BF16 NaN must not wrap to -0.0");
}
