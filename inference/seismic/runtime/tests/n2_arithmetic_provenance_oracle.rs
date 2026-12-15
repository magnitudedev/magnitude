//! Claim N2: Full Arithmetic Provenance & Host/CPU Bit-Pattern/DAZ/FTZ/Reduction-Order Oracle.
//!
//! Verifies:
//! 1. Adversarial IEEE 754 binary32 / binary16 / bfloat16 bit patterns:
//!    - Subnormal preservation vs DAZ (input flush) vs FTZ (output flush)
//!    - Signed zero (`+0.0` vs `-0.0`) preservation and seed contamination
//!    - Quiet and signaling NaN raw payload transport vs arithmetic canonicalization
//!    - Tie-to-even boundaries, directed rounding modes, and F -> H -> B double rounding
//!    - Explicit FMA contraction (`fma(x, y, c)`) vs separate mul+add
//!    - Exact serial vs associative tree reduction order on cancellation vectors
//! 2. Exhaustive provenance-bound digest injectivity:
//!    - All 1,728 combinations of `ArithmeticProvenance` x `disable_fmad` x `require_safe_math`
//!      produce pairwise-distinct `LoweredKernelSource::compute_source_digest_with_provenance`
//!      digests on identical shader bytes.
//!    - Mutating any single provenance field invalidates the digest and prevents false replay reuse.
//! 3. End-to-end `ReplaySession` formation & execution on the CPU backend confirming distinct
//!    provenance-bound `source_digest` values and bit-exact adversarial kernel execution.

use std::collections::HashSet;

use seismic_runtime::compile_bridge::{CpuKernelCSource, LoweredKernelSource, ProgramPayload};
use seismic_runtime::execution::replay::{
    ArithmeticProvenance, BufferRole, NanMode, ReductionOrder, ReplayBackend, ReplayBufferV1,
    ReplayBundleV1, ReplayLaunchV1, ReplayPass, ReplaySession, RoundingMode, SignedZeroMode,
    SubgroupStageMode, SubnormalMode, REPLAY_BUNDLE_SCHEMA_VERSION_V1,
};

// ---------------------------------------------------------------------------
// Independent exact integer/bit-level arithmetic oracle (no host FP rounding
// assumptions for reference values).
// ---------------------------------------------------------------------------

const F32_POS_ZERO: u32 = 0x0000_0000;
const F32_NEG_ZERO: u32 = 0x8000_0000;
const F32_CANONICAL_QNAN: u32 = 0x7fc0_0000;

fn flush_subnormal_f32(bits: u32, mode: SubnormalMode) -> u32 {
    let exp = (bits >> 23) & 0xff;
    let frac = bits & 0x007f_ffff;
    if exp == 0 && frac != 0 {
        match mode {
            SubnormalMode::Preserve => bits,
            SubnormalMode::FlushToZeroPreserveSign => bits & 0x8000_0000,
            SubnormalMode::FlushToPositiveZero => F32_POS_ZERO,
        }
    } else {
        bits
    }
}

/// Exact integer rounding of a binary fraction `num / 2^shift` (with `num > 0`, `shift > 0`)
/// into the significand integer `q` under all four IEEE 754 rounding modes.
fn round_positive_fraction_u64(sign_neg: bool, num: u128, shift: u32, mode: RoundingMode) -> u64 {
    let q = (num >> shift) as u64;
    let mask = (1u128 << shift) - 1;
    let rem = num & mask;
    let half = 1u128 << (shift - 1);
    let inc = match mode {
        RoundingMode::NearestTiesToEven => rem > half || (rem == half && (q & 1) == 1),
        RoundingMode::TowardZero => false,
        RoundingMode::TowardPositiveInfinity => !sign_neg && rem != 0,
        RoundingMode::TowardNegativeInfinity => sign_neg && rem != 0,
    };
    q + u64::from(inc)
}

/// Round a binary32 value (finite, normal >= 1.0) to bfloat16 (7 mantissa bits)
/// using exact integer ties-to-even.
fn f32_to_bf16_rn(bits: u32) -> u16 {
    let sign = (bits >> 16) & 0x8000;
    let exp = (bits >> 23) & 0xff;
    let frac = bits & 0x007f_ffff;
    assert!(exp > 0 && exp < 0xff, "normal finite f32 expected");
    let full_sig = (1u128 << 23) | u128::from(frac);
    let rounded = round_positive_fraction_u64(false, full_sig, 16, RoundingMode::NearestTiesToEven);
    if rounded == (1 << 8) {
        (sign | ((exp + 1) << 7)) as u16
    } else {
        (sign | (exp << 7) | ((rounded as u32) & 0x7f)) as u16
    }
}

/// Round a binary32 value (finite, normal in binary16 range) to binary16 (10 mantissa bits)
/// using exact integer ties-to-even.
fn f32_to_f16_rn(bits: u32) -> u16 {
    let sign = (bits >> 16) & 0x8000;
    let exp_f32 = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    assert!(exp_f32 >= -14 && exp_f32 <= 15, "normal finite f16 expected");
    let full_sig = (1u128 << 23) | u128::from(frac);
    let rounded = round_positive_fraction_u64(false, full_sig, 13, RoundingMode::NearestTiesToEven);
    let exp_f16 = (exp_f32 + 15) as u32;
    if rounded == (1 << 11) {
        (sign | ((exp_f16 + 1) << 10)) as u16
    } else {
        (sign | (exp_f16 << 10) | ((rounded as u32) & 0x3ff)) as u16
    }
}

/// Widen a normal binary16 value back to exact binary32 bits.
fn f16_to_f32_exact(h: u16) -> u32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = i32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x03ff);
    assert!(exp > 0 && exp < 31, "normal finite f16 expected");
    let exp_f32 = (exp - 15 + 127) as u32;
    sign | (exp_f32 << 23) | (frac << 13)
}

/// Software-simulated binary32 multiply under explicit DAZ (input) and FTZ (output) modes.
fn mul_f32_with_subnormal_modes(
    a_bits: u32,
    b_bits: u32,
    daz: SubnormalMode,
    ftz: SubnormalMode,
) -> u32 {
    let a = f32::from_bits(flush_subnormal_f32(a_bits, daz));
    let b = f32::from_bits(flush_subnormal_f32(b_bits, daz));
    let out = (a * b).to_bits();
    flush_subnormal_f32(out, ftz)
}

/// Software-simulated NaN handling under `NanMode`.
fn apply_nan_mode(bits: u32, mode: NanMode) -> u32 {
    let is_nan = ((bits >> 23) & 0xff) == 0xff && (bits & 0x007f_ffff) != 0;
    if !is_nan {
        return bits;
    }
    match mode {
        NanMode::CanonicalQuiet => F32_CANONICAL_QNAN,
        NanMode::PreservePayload => bits,
        NanMode::UnsafeUnchecked => F32_POS_ZERO,
    }
}

fn make_launch(entry_name: &str, shader_file: &str, provenance: ArithmeticProvenance) -> ReplayLaunchV1 {
    ReplayLaunchV1 {
        step_node_id: Some(0),
        step_node_name: Some("n2_oracle".to_string()),
        entry_name: entry_name.to_string(),
        shader_file: shader_file.to_string(),
        shader_sha256: None,
        grid: [1, 1, 1],
        block: [1, 1, 1],
        smem_bytes: 0,
        subgroup_mode: SubgroupStageMode::DeviceDefault,
        disable_fmad: false,
        require_safe_math: false,
        arithmetic_provenance: provenance,
        check_status_ordinal: None,
        indirect_command: None,
        buffers: vec![
            ReplayBufferV1 {
                index: 0,
                name: Some("in".to_string()),
                size_bytes: 64,
                offset_bytes: 0,
                alias_group: None,
                role: BufferRole::Input,
                dtype: "u32".to_string(),
                shape: vec![16],
                strides: vec![],
                init_seed: None,
                weight_ref: None,
                weight_meta: None,
            },
            ReplayBufferV1 {
                index: 1,
                name: Some("out".to_string()),
                size_bytes: 64,
                offset_bytes: 0,
                alias_group: None,
                role: BufferRole::Output,
                dtype: "u32".to_string(),
                shape: vec![16],
                strides: vec![],
                init_seed: None,
                weight_ref: None,
                weight_meta: None,
            },
        ],
        scalar_words: vec![],
        dependencies: vec![],
        expected_outputs: vec![],
    }
}

#[test]
fn n2_adversarial_bit_patterns_daz_ftz_nan_rounding_fma_and_reduction_order() {
    // 1. Subnormals & independent DAZ vs FTZ discrimination (N2-design.md).
    let subnormal_min_pos: u32 = 0x0000_0001; // 2^-149
    let subnormal_min_neg: u32 = 0x8000_0001; // -2^-149
    let one: u32 = 1.0f32.to_bits();
    let min_normal_pos: u32 = 0x0080_0000; // 2^-126
    let min_normal_neg: u32 = 0x8080_0000; // -2^-126
    let half: u32 = 0.5f32.to_bits();
    let half_min_normal_pos: u32 = 0x0040_0000; // 2^-127 (subnormal result from normal inputs)
    let half_min_normal_neg: u32 = 0x8040_0000; // -2^-127

    // DAZ witness: subnormal input * 1.0
    assert_eq!(
        mul_f32_with_subnormal_modes(subnormal_min_pos, one, SubnormalMode::Preserve, SubnormalMode::Preserve),
        subnormal_min_pos
    );
    assert_eq!(
        mul_f32_with_subnormal_modes(subnormal_min_pos, one, SubnormalMode::FlushToZeroPreserveSign, SubnormalMode::Preserve),
        F32_POS_ZERO
    );
    assert_eq!(
        mul_f32_with_subnormal_modes(subnormal_min_neg, one, SubnormalMode::FlushToZeroPreserveSign, SubnormalMode::Preserve),
        F32_NEG_ZERO
    );
    assert_eq!(
        mul_f32_with_subnormal_modes(subnormal_min_neg, one, SubnormalMode::FlushToPositiveZero, SubnormalMode::Preserve),
        F32_POS_ZERO
    );

    // FTZ witness: normal inputs (2^-126 * 0.5 = 2^-127) producing a subnormal output.
    // DAZ=FlushToZeroPreserveSign with FTZ=Preserve MUST preserve 2^-127 because both inputs are normal!
    assert_eq!(
        mul_f32_with_subnormal_modes(min_normal_pos, half, SubnormalMode::FlushToZeroPreserveSign, SubnormalMode::Preserve),
        half_min_normal_pos
    );
    assert_eq!(
        mul_f32_with_subnormal_modes(min_normal_neg, half, SubnormalMode::FlushToZeroPreserveSign, SubnormalMode::Preserve),
        half_min_normal_neg
    );
    // DAZ=Preserve with FTZ=FlushToZeroPreserveSign flushes the subnormal output while preserving sign.
    assert_eq!(
        mul_f32_with_subnormal_modes(min_normal_pos, half, SubnormalMode::Preserve, SubnormalMode::FlushToZeroPreserveSign),
        F32_POS_ZERO
    );
    assert_eq!(
        mul_f32_with_subnormal_modes(min_normal_neg, half, SubnormalMode::Preserve, SubnormalMode::FlushToZeroPreserveSign),
        F32_NEG_ZERO
    );
    // FTZ=FlushToPositiveZero loses the negative sign on flushed subnormal output.
    assert_eq!(
        mul_f32_with_subnormal_modes(min_normal_neg, half, SubnormalMode::Preserve, SubnormalMode::FlushToPositiveZero),
        F32_POS_ZERO
    );

    // 2. Signed zero preservation and inactive-lane/seed contamination.
    let neg_zero_prod = (-1.0f32) * 0.0f32;
    assert_eq!(neg_zero_prod.to_bits(), F32_NEG_ZERO);
    let four_neg_zeros = ((neg_zero_prod + neg_zero_prod) + neg_zero_prod) + neg_zero_prod;
    assert_eq!(four_neg_zeros.to_bits(), F32_NEG_ZERO);
    // Adding a padded +0.0 seed flips -0.0 to +0.0!
    let contaminated = four_neg_zeros + 0.0f32;
    assert_eq!(contaminated.to_bits(), F32_POS_ZERO);

    // 3. Quiet and signaling NaN payload preservation vs arithmetic canonicalization.
    // Exact NaN encoding counts per format (N2-design.md): 2 * ((1 << mantissa_bits) - 1).
    let f16_nan_count: u64 = 2 * ((1u64 << 10) - 1);
    let bf16_nan_count: u64 = 2 * ((1u64 << 7) - 1);
    let f32_nan_count: u64 = 2 * ((1u64 << 23) - 1);
    assert_eq!(f16_nan_count, 2_046);
    assert_eq!(bf16_nan_count, 254);
    assert_eq!(f32_nan_count, 16_777_214);

    let adversarial_nans: [u32; 7] = [
        0x7fc0_0000, // positive canonical qNaN
        0xffc0_0000, // negative canonical qNaN
        0x7fc0_0001, // positive qNaN with payload 1
        0x7fff_ffff, // positive qNaN max payload
        0xffde_ad01, // negative qNaN custom payload
        0x7f80_0001, // positive signaling NaN
        0xff80_0001, // negative signaling NaN
    ];
    for &nan_bits in &adversarial_nans {
        assert!(f32::from_bits(nan_bits).is_nan());
        // Transport preserves exact raw payload bits.
        assert_eq!(apply_nan_mode(nan_bits, NanMode::PreservePayload), nan_bits);
        // Arithmetic canonicalization collapses every NaN encoding to positive canonical qNaN.
        assert_eq!(apply_nan_mode(nan_bits, NanMode::CanonicalQuiet), F32_CANONICAL_QNAN);
        if nan_bits != F32_CANONICAL_QNAN {
            assert_ne!(
                apply_nan_mode(nan_bits, NanMode::PreservePayload),
                apply_nan_mode(nan_bits, NanMode::CanonicalQuiet),
                "non-canonical NaN {nan_bits:#010x} must distinguish PreservePayload from CanonicalQuiet"
            );
        }
    }
    // Invalid operation 0.0 * inf produces a quiet NaN (never finite).
    assert!((0.0f32 * f32::INFINITY).is_nan());

    // 4. Tie-to-even boundaries & directed rounding separation + F -> H -> B double rounding.
    // Exact integer tie-to-even witnesses at scale 2^24 (1.0 = 2^24, half-ULP = 1):
    //   a = 1.0 + 2^-24 (even left neighbor 2^23, odd right neighbor 2^23 + 1)
    //   b = (1.0 + 2^-23) + 2^-24 (odd left neighbor 2^23 + 1, even right neighbor 2^23 + 2)
    let even_tie_num: u128 = (1u128 << 24) + 1;
    let odd_tie_num: u128 = (1u128 << 24) + 3;
    let base_sig: u64 = 1 << 23;

    // Positive tie-to-even vs directed modes:
    assert_eq!(round_positive_fraction_u64(false, even_tie_num, 1, RoundingMode::NearestTiesToEven), base_sig);
    assert_eq!(round_positive_fraction_u64(false, even_tie_num, 1, RoundingMode::TowardZero), base_sig);
    assert_eq!(round_positive_fraction_u64(false, even_tie_num, 1, RoundingMode::TowardPositiveInfinity), base_sig + 1);
    assert_eq!(round_positive_fraction_u64(false, even_tie_num, 1, RoundingMode::TowardNegativeInfinity), base_sig);

    assert_eq!(round_positive_fraction_u64(false, odd_tie_num, 1, RoundingMode::NearestTiesToEven), base_sig + 2);
    assert_eq!(round_positive_fraction_u64(false, odd_tie_num, 1, RoundingMode::TowardZero), base_sig + 1);
    assert_eq!(round_positive_fraction_u64(false, odd_tie_num, 1, RoundingMode::TowardPositiveInfinity), base_sig + 2);
    assert_eq!(round_positive_fraction_u64(false, odd_tie_num, 1, RoundingMode::TowardNegativeInfinity), base_sig + 1);

    // Negative tie-to-even vs directed modes (separates TowardZero from TowardNegativeInfinity):
    assert_eq!(round_positive_fraction_u64(true, even_tie_num, 1, RoundingMode::NearestTiesToEven), base_sig);
    assert_eq!(round_positive_fraction_u64(true, even_tie_num, 1, RoundingMode::TowardZero), base_sig);
    assert_eq!(round_positive_fraction_u64(true, even_tie_num, 1, RoundingMode::TowardPositiveInfinity), base_sig);
    assert_eq!(round_positive_fraction_u64(true, even_tie_num, 1, RoundingMode::TowardNegativeInfinity), base_sig + 1);

    // Double-rounding witness from N2-design.md / precision-closure.md:
    // x = 1 + 2^-8 + 2^-12 (0x3f80_8800).
    // Direct F -> B gives 1 + 2^-7 (0x3f81).
    // Via F -> H -> B: F -> H rounds to 1 + 2^-8 (exact BF16 midpoint), then H -> B ties-to-even to 1.0 (0x3f80).
    let x_double_round: u32 = (1.0f32 + 2.0f32.powi(-8) + 2.0f32.powi(-12)).to_bits();
    assert_eq!(x_double_round, 0x3f80_8800);
    let direct_bf16 = f32_to_bf16_rn(x_double_round);
    let via_f16_bf16 = f32_to_bf16_rn(f16_to_f32_exact(f32_to_f16_rn(x_double_round)));
    assert_eq!(direct_bf16, 0x3f81);
    assert_eq!(via_f16_bf16, 0x3f80);
    assert_ne!(direct_bf16, via_f16_bf16);

    // 5. FMA vs separate mul+add (N2 contraction witness).
    let fma_x = 1.0f32 + 2.0f32.powi(-13);
    let fma_y = 1.0f32 - 2.0f32.powi(-13);
    let fma_c = -1.0f32;
    let fused = fma_x.mul_add(fma_y, fma_c);
    let split = (fma_x * fma_y) + fma_c;
    assert_eq!(fused.to_bits(), 0xb280_0000, "fused fma must equal -2^-26");
    assert_eq!(split.to_bits(), F32_POS_ZERO, "separate mul+add must round x*y to 1.0 then cancel to +0.0");

    // 6. Exact serial vs associative tree reduction order (N2 cancellation witness).
    let eps = 2.0f32.powi(-24);
    let v = [1.0f32, eps, -1.0f32, eps];
    let exact_serial = ((v[0] + v[1]) + v[2]) + v[3];
    let assoc_tree = (v[0] + v[2]) + (v[1] + v[3]);
    let absorbing_order = ((v[0] + v[1]) + v[3]) + v[2];
    assert_eq!(exact_serial.to_bits(), 0x3380_0000, "exact serial must equal 2^-24");
    assert_eq!(assoc_tree.to_bits(), 0x3400_0000, "associative tree gives 2^-23 (100% error)");
    assert_eq!(absorbing_order.to_bits(), F32_POS_ZERO, "reordered absorption gives 0.0 (100% error)");
}

#[test]
fn n2_mutating_any_provenance_field_changes_source_digest_exhaustively() {
    let payload = ProgramPayload::Text("void k(void) {}".to_string());
    let cpu_src = CpuKernelCSource {
        c_entry_name: "k".to_string(),
        c_source: "void k(void) {}".to_string(),
    };
    let spirv_words = [0x0723_0203u32, 0x0001_0500, 0, 1, 0];
    let spirv_payload = ProgramPayload::SpirvWords(spirv_words.to_vec());

    let reduction_orders = [ReductionOrder::ExactSerial, ReductionOrder::AssociativeTree];
    let subnormal_modes = [
        SubnormalMode::Preserve,
        SubnormalMode::FlushToZeroPreserveSign,
        SubnormalMode::FlushToPositiveZero,
    ];
    let rounding_modes = [
        RoundingMode::NearestTiesToEven,
        RoundingMode::TowardZero,
        RoundingMode::TowardPositiveInfinity,
        RoundingMode::TowardNegativeInfinity,
    ];
    let signed_zero_modes = [SignedZeroMode::Preserve, SignedZeroMode::Ignore];
    let nan_modes = [
        NanMode::CanonicalQuiet,
        NanMode::PreservePayload,
        NanMode::UnsafeUnchecked,
    ];

    // Full Cartesian product: 2 * 3 * 3 * 4 * 2 * 3 * 2 * 2 = 1,728 distinct configurations.
    let mut text_digests: HashSet<[u8; 32]> = HashSet::new();
    let mut spirv_digests: HashSet<[u8; 32]> = HashSet::new();
    let mut total = 0usize;

    for &reduction_order in &reduction_orders {
        for &denormals_are_zero in &subnormal_modes {
            for &flush_to_zero in &subnormal_modes {
                for &rounding_mode in &rounding_modes {
                    for &signed_zero in &signed_zero_modes {
                        for &nan_mode in &nan_modes {
                            let prov = ArithmeticProvenance {
                                reduction_order,
                                denormals_are_zero,
                                flush_to_zero,
                                rounding_mode,
                                signed_zero,
                                nan_mode,
                            };
                            for &disable_fmad in &[false, true] {
                                for &require_safe_math in &[false, true] {
                                    let mut launch = make_launch("k", "kernel_0.c", prov);
                                    launch.disable_fmad = disable_fmad;
                                    launch.require_safe_math = require_safe_math;

                                    let d_text = launch.compute_source_digest(
                                        &payload,
                                        None,
                                        Some(&cpu_src),
                                    );
                                    let d_direct = LoweredKernelSource::compute_source_digest_with_provenance(
                                        &payload,
                                        None,
                                        Some(&cpu_src),
                                        launch.smem_bytes,
                                        launch.disable_fmad,
                                        launch.require_safe_math,
                                        launch.subgroup_mode,
                                        launch.arithmetic_provenance,
                                    );
                                    assert_eq!(d_text, d_direct);
                                    assert!(
                                        text_digests.insert(d_text),
                                        "digest collision for provenance={prov:?} fmad={disable_fmad} safe={require_safe_math}"
                                    );

                                    let d_spirv = launch.compute_source_digest(
                                        &spirv_payload,
                                        Some(&spirv_words),
                                        None,
                                    );
                                    assert!(
                                        spirv_digests.insert(d_spirv),
                                        "SPIR-V digest collision for provenance={prov:?} fmad={disable_fmad} safe={require_safe_math}"
                                    );
                                    total += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(total, 1_728);
    assert_eq!(text_digests.len(), 1_728);
    assert_eq!(spirv_digests.len(), 1_728);

    // Verify JSON roundtrip for non-default provenance and fail-closed default for legacy V1 JSON.
    let custom = ArithmeticProvenance {
        reduction_order: ReductionOrder::AssociativeTree,
        denormals_are_zero: SubnormalMode::FlushToZeroPreserveSign,
        flush_to_zero: SubnormalMode::FlushToPositiveZero,
        rounding_mode: RoundingMode::TowardNegativeInfinity,
        signed_zero: SignedZeroMode::Ignore,
        nan_mode: NanMode::PreservePayload,
    };
    let launch = make_launch("k", "kernel_0.c", custom);
    let json = serde_json::to_string(&launch).expect("serialize ReplayLaunchV1");
    let roundtrip: ReplayLaunchV1 = serde_json::from_str(&json).expect("deserialize ReplayLaunchV1");
    assert_eq!(roundtrip.arithmetic_provenance, custom);

    // Negative control: stripping `arithmetic_provenance` or any individual provenance
    // field MUST fail deserialization with `Err` (never silently default).
    let mut missing_provenance: serde_json::Value =
        serde_json::from_str(&json).expect("parse json value");
    missing_provenance
        .as_object_mut()
        .unwrap()
        .remove("arithmetic_provenance");
    assert!(
        serde_json::from_value::<ReplayLaunchV1>(missing_provenance).is_err(),
        "deserializing ReplayLaunchV1 missing arithmetic_provenance must return Err"
    );

    for field in [
        "reduction_order",
        "denormals_are_zero",
        "flush_to_zero",
        "rounding_mode",
        "signed_zero",
        "nan_mode",
    ] {
        let mut partial: serde_json::Value =
            serde_json::from_str(&json).expect("parse json value");
        partial
            .get_mut("arithmetic_provenance")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove(field);
        assert!(
            serde_json::from_value::<ReplayLaunchV1>(partial).is_err(),
            "deserializing ReplayLaunchV1 missing arithmetic_provenance.{field} must return Err"
        );
    }
}

#[test]
fn n2_replay_session_cpu_oracle_and_no_false_reuse_across_provenance_mutations() {
    // Live C11 kernel executed through `ReplaySession` on the CPU backend.
    // Input u32[16]:
    //   [0..3]: cancellation vector [1.0, 2^-24, -1.0, 2^-24]
    //   [4..6]: FMA triple [1 + 2^-13, 1 - 2^-13, -1.0]
    //   [7..8]: subnormal inputs [2^-149, 2^-126]
    //   [9..11]: raw NaN payloads [0x7fc0_0001, 0xffde_ad01, 0x7f80_0001]
    // Output u32[16]:
    //   [0]: exact serial sum (((v0 + v1) + v2) + v3)
    //   [1]: associative tree sum (v0 + v2) + (v1 + v3)
    //   [2]: absorbing reordered sum ((v0 + v1) + v3) + v2
    //   [3]: fused fmaf(x, y, c)
    //   [4]: separate (x * y) + c (FP_CONTRACT OFF)
    //   [5]: 4x (-1.0f * +0.0f) signed zero preservation
    //   [6]: 4x (-1.0f * +0.0f) + (+0.0f) seed contamination
    //   [7]: subnormal 2^-149 * 1.0f
    //   [8]: normal 2^-126 * 0.5f -> subnormal 2^-127
    //   [9..11]: bitwise NaN payload transport
    let kernel_src = r#"
#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <string.h>

static float bits_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint32_t f32_to_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

void n2_cpu_oracle(const uint64_t *bufs, const uint64_t *words,
                   uint32_t cta_x, uint32_t cta_y, uint32_t cta_z, uint32_t block_x) {
    (void)words; (void)cta_y; (void)cta_z; (void)block_x;
    if (cta_x != 0) {
        return;
    }
    const uint32_t *inp = (const uint32_t *)(uintptr_t)bufs[0];
    uint32_t *out = (uint32_t *)(uintptr_t)bufs[1];

    float v0 = bits_to_f32(inp[0]);
    float v1 = bits_to_f32(inp[1]);
    float v2 = bits_to_f32(inp[2]);
    float v3 = bits_to_f32(inp[3]);
    out[0] = f32_to_bits(((v0 + v1) + v2) + v3);
    out[1] = f32_to_bits((v0 + v2) + (v1 + v3));
    out[2] = f32_to_bits(((v0 + v1) + v3) + v2);

    float fx = bits_to_f32(inp[4]);
    float fy = bits_to_f32(inp[5]);
    float fc = bits_to_f32(inp[6]);
    out[3] = f32_to_bits(fmaf(fx, fy, fc));
    volatile float prod = fx * fy;
    out[4] = f32_to_bits(prod + fc);

    volatile float neg_one = -1.0f;
    volatile float pos_zero = 0.0f;
    float nz = neg_one * pos_zero;
    float nz4 = ((nz + nz) + nz) + nz;
    out[5] = f32_to_bits(nz4);
    out[6] = f32_to_bits(nz4 + pos_zero);

    volatile float s_min = bits_to_f32(inp[7]);
    volatile float n_min = bits_to_f32(inp[8]);
    out[7] = f32_to_bits(s_min * 1.0f);
    out[8] = f32_to_bits(n_min * 0.5f);

    out[9] = inp[9];
    out[10] = inp[10];
    out[11] = inp[11];
}
"#;

    let base = ArithmeticProvenance::exact_ieee754();
    let variants = [
        base,
        ArithmeticProvenance {
            reduction_order: ReductionOrder::AssociativeTree,
            ..base
        },
        ArithmeticProvenance {
            denormals_are_zero: SubnormalMode::FlushToZeroPreserveSign,
            ..base
        },
        ArithmeticProvenance {
            flush_to_zero: SubnormalMode::FlushToZeroPreserveSign,
            ..base
        },
        ArithmeticProvenance {
            rounding_mode: RoundingMode::TowardZero,
            ..base
        },
        ArithmeticProvenance {
            signed_zero: SignedZeroMode::Ignore,
            ..base
        },
        ArithmeticProvenance {
            nan_mode: NanMode::PreservePayload,
            ..base
        },
    ];

    let launches: Vec<ReplayLaunchV1> = variants
        .iter()
        .enumerate()
        .map(|(i, &prov)| make_launch("n2_cpu_oracle", &format!("kernel_{i}.c"), prov))
        .collect();

    let bundle = ReplayBundleV1 {
        schema_version: REPLAY_BUNDLE_SCHEMA_VERSION_V1,
        backend: ReplayBackend::Cpu,
        case_id: "n2_cpu_provenance_oracle".to_string(),
        model: "n2-oracle".to_string(),
        consumer: None,
        origin: None,
        target_device_spec: None,
        launches,
        cpu_reference: None,
        warm_rebind_offsets: vec![],
    };

    let session = ReplaySession::open(&bundle, ReplayBackend::Cpu, false)
        .expect("open CPU ReplaySession");

    let mut formed_digests = HashSet::new();
    let mut formed_kernels = Vec::new();
    for (idx, &expected_prov) in variants.iter().enumerate() {
        // SAFETY: `kernel_src` matches the 2-buffer 64-byte ABI declared in `make_launch`.
        let recorded = unsafe { session.form(idx, kernel_src.as_bytes().to_vec()) }
            .expect("form CPU replay kernel");
        assert_eq!(recorded.arithmetic_provenance(), expected_prov);
        assert!(
            formed_digests.insert(recorded.source_digest()),
            "mutating provenance field at variant {idx} ({expected_prov:?}) must invalidate source_digest"
        );
        formed_kernels.push(recorded);
    }
    assert_eq!(formed_digests.len(), variants.len());

    // Execute the exact-IEEE-754 launch on the live CPU backend and verify all adversarial bit patterns.
    let mut input_words = [0u32; 16];
    input_words[0] = 1.0f32.to_bits();
    input_words[1] = 2.0f32.powi(-24).to_bits();
    input_words[2] = (-1.0f32).to_bits();
    input_words[3] = 2.0f32.powi(-24).to_bits();
    input_words[4] = (1.0f32 + 2.0f32.powi(-13)).to_bits();
    input_words[5] = (1.0f32 - 2.0f32.powi(-13)).to_bits();
    input_words[6] = (-1.0f32).to_bits();
    input_words[7] = 0x0000_0001; // 2^-149
    input_words[8] = 0x0080_0000; // 2^-126
    input_words[9] = 0x7fc0_0001; // qNaN payload 1
    input_words[10] = 0xffde_ad01; // negative qNaN custom payload
    input_words[11] = 0x7f80_0001; // sNaN payload 1

    let input_bytes: Vec<u8> = input_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let k0 = &formed_kernels[0];
    k0.write(ReplayPass::Cold, 0, &input_bytes)
        .expect("write adversarial inputs");
    k0.run(ReplayPass::Cold).expect("run n2_cpu_oracle on CPU");
    let out_bytes = k0.read(ReplayPass::Cold, 1).expect("read oracle outputs");
    let out_words: Vec<u32> = out_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    assert_eq!(out_words[0], 0x3380_0000, "CPU exact serial sum must be 2^-24");
    assert_eq!(out_words[1], 0x3400_0000, "CPU associative tree sum must be 2^-23");
    assert_eq!(out_words[2], F32_POS_ZERO, "CPU absorbing reordered sum must be +0.0");
    assert_eq!(out_words[3], 0xb280_0000, "CPU fmaf must be -2^-26");
    assert_eq!(out_words[4], F32_POS_ZERO, "CPU separate mul+add must be +0.0");
    assert_eq!(out_words[5], F32_NEG_ZERO, "CPU 4x (-1 * +0) must preserve -0.0");
    assert_eq!(out_words[6], F32_POS_ZERO, "CPU +0.0 seed must flip -0.0 to +0.0");
    assert_eq!(out_words[7], 0x0000_0001, "CPU worker must preserve 2^-149 subnormal (no DAZ/FTZ)");
    assert_eq!(out_words[8], 0x0040_0000, "CPU worker must preserve 2^-127 subnormal output (no FTZ)");
    assert_eq!(out_words[9], 0x7fc0_0001, "CPU transport must preserve qNaN payload");
    assert_eq!(out_words[10], 0xffde_ad01, "CPU transport must preserve negative qNaN payload");
    assert_eq!(out_words[11], 0x7f80_0001, "CPU transport must preserve sNaN payload");
}
