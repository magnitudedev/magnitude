//! Stage 1 Lane C verification:
//! 1. Unified single-owner `synthesize_plane_access_recipes` across all three families:
//!    - Dense & quantized contraction weights (`f16`, `bf16`, `f32`, `q8g32s`, `q4k`/`q5k`/`q6k`,
//!      `nvfp4g16`, `mxfp4g32`)
//!    - KV-cache planes (dense `f16`/`bf16` and multi-plane `AffineK8`/`AffineV4` proving
//!      lane-independent `DirectLaneRegister` vs `SmemTile` staging)
//!    - Progressive readout planes (`top` `P=3` 16B `uint4`, `P=1` 8B `uint2`, `bit3` 4B,
//!      `scales` 2B, `features` 16B `uint4`, offset origin fallback, padded `[5*G, 5, 1]` pitch fallback)
//! 2. `ExecutableOperandRecipe::with_synthesized_planes` & `BindRequirement` emission
//!    (`AlignedStride`, `AlignedPageBytes`).
//! 3. Three-way independent narrowing admission (`evaluate_narrowing_admission` & `NarrowingRangeProof`).

use seismic_lang::precision::PrecisionContract;
use seismic_lang::types::DType;
use seismic_operand::address::{legal_vector_widths_bytes, LiveByteBound};
use seismic_operand::recipe::{
    derive_bind_requirements_for_selected_plans, derive_recipes, synthesize_plane_access_recipes,
    BackendTarget, BindRequirement, OperandFamilySpec, PlaneAlignProof, PlaneCodecKind,
    PlaneDestLayout, PlaneSynthesisContext, ReadoutPlaneKind, ReadoutPlaneSpec, RoundingPoint,
    StagingMode, TargetCapabilities,
};
use seismic_operand::views::{
    evaluate_narrowing_admission, narrowing_requires_range_proof, NarrowingRangeProof,
    NarrowingTarget,
};
use seismic_operand::OperandFormat;

fn metal_apple8() -> BackendTarget {
    BackendTarget::Metal {
        gpu_family: 8,
        has_simdgroup_matrix: true,
        has_nax_int8: false,
        has_bf16: false,
    }
}

fn cuda_sm86() -> BackendTarget {
    BackendTarget::Cuda {
        sm_arch: 86,
        has_nvfp4_mma: false,
        has_dp4a: true,
        has_bf16: true,
    }
}

#[test]
fn contraction_dense_and_quantized_weights_synthesize_through_one_authority() {
    let ctx = PlaneSynthesisContext::aligned_16b(cuda_sm86());

    // 1. Dense F16 & BF16 [N=64, K=128]: 16B aligned -> 16B (8 elems) DirectLaneRegister cheapest.
    for name in ["f16", "bf16"] {
        let fmt = OperandFormat::from_registry_name(name).expect("dense format");
        let planes = synthesize_plane_access_recipes(
            &OperandFamilySpec::Contraction {
                format: fmt,
                static_n: Some(64),
                static_k: Some(128),
            },
            &ctx,
        );
        assert_eq!(planes.len(), 1, "{name} has 1 plane");
        let p = &planes[0];
        assert_eq!(p.plane_index, 0);
        assert_eq!(p.live_byte_window, (0, 64 * 128 * 2));
        assert_eq!(p.align_proofs.origin_align_bytes, 16);
        assert!(p.align_proofs.row_stride_align_bytes >= 16);
        assert!(p.align_proofs.lane_contiguous);
        let best = p.vector_candidates.first().expect("non-empty candidates");
        assert_eq!(best.width_bytes, 16, "{name} should prefer 16B load");
        assert_eq!(best.width_elems, 8, "{name} 16B load carries 8 elements");
        assert!(best.legal_tail);
        assert_eq!(best.staging, StagingMode::DirectLaneRegister);
    }

    // 2. q8g32s packet (36B) vs q8g32s@rows16 split-plane (ROW_ALIGNMENT=16B).
    let q8_pkt = OperandFormat::from_registry_name("q8g32s").expect("q8g32s");
    let q8_pkt_planes = synthesize_plane_access_recipes(
        &OperandFamilySpec::Contraction {
            format: q8_pkt,
            static_n: Some(32),
            static_k: Some(128),
        },
        &ctx,
    );
    assert_eq!(q8_pkt_planes.len(), 1);
    // 36B packet stride has pow2 alignment = 4B -> cannot emit 16B or 8B loads!
    assert_eq!(q8_pkt_planes[0].align_proofs.group_align_bytes, 4);
    assert!(
        q8_pkt_planes[0]
            .vector_candidates
            .iter()
            .all(|c| c.width_bytes <= 4),
        "36B q8g32s packet must cap vector loads at 4B"
    );

    let q8_rows16 = OperandFormat::from_registry_name("q8g32s@rows16").expect("q8g32s@rows16");
    let q8_rows_planes = synthesize_plane_access_recipes(
        &OperandFamilySpec::Contraction {
            format: q8_rows16,
            static_n: Some(32),
            static_k: Some(128),
        },
        &ctx,
    );
    assert!(q8_rows_planes.len() >= 2, "q8g32s@rows16 has code + scale planes");
    assert_eq!(
        q8_rows_planes[0].vector_candidates[0].width_bytes, 16,
        "q8g32s@rows16 code plane is 16B aligned"
    );
    assert!(
        q8_rows_planes[1]
            .vector_candidates
            .iter()
            .any(|c| c.staging == StagingMode::SubgroupBroadcast),
        "scale plane enumerates SubgroupBroadcast"
    );

    // 3. nvfp4g16 (gguf_nvfp4 36B packet vs nvfp4g16a4@mma16 16B split-plane) & mxfp4g32.
    let nvfp4_mma = OperandFormat::from_registry_name("nvfp4g16a4@mma16").expect("nvfp4g16a4@mma16");
    let nvfp4_planes = synthesize_plane_access_recipes(
        &OperandFamilySpec::Contraction {
            format: nvfp4_mma,
            static_n: Some(64),
            static_k: Some(256),
        },
        &ctx,
    );
    assert!(nvfp4_planes.len() >= 2);
    assert_eq!(
        nvfp4_planes[0].vector_candidates[0].width_bytes, 16,
        "nvfp4g16a4@mma16 code plane proves 16B v4.u32 load"
    );
    assert_eq!(
        nvfp4_planes[0].vector_candidates[0].width_elems, 32,
        "16B of 4-bit codes = 32 elements"
    );

    let mxfp4 = OperandFormat::from_registry_name("mxfp4g32@rows16").expect("mxfp4g32@rows16");
    let mxfp4_planes = synthesize_plane_access_recipes(
        &OperandFamilySpec::Contraction {
            format: mxfp4,
            static_n: Some(32),
            static_k: Some(256),
        },
        &ctx,
    );
    assert!(mxfp4_planes.len() >= 2);
    assert_eq!(mxfp4_planes[0].vector_candidates[0].width_bytes, 16);
    assert!(
        mxfp4_planes[0]
            .rounding
            .contains(&RoundingPoint::ScaleE8m0ToF32),
        "mxfp4g32 must record typed ScaleE8m0ToF32 rounding point"
    );

    // 4. K-quants (`q4k@rows16`, `q5k@rows16`, `q6k@rows16`) synthesize cleanly.
    for kq in ["q4k@rows16", "q5k@rows16", "q6k@rows16"] {
        let fmt = OperandFormat::from_registry_name(kq).expect(kq);
        let planes = synthesize_plane_access_recipes(
            &OperandFamilySpec::Contraction {
                format: fmt,
                static_n: Some(32),
                static_k: Some(256),
            },
            &ctx,
        );
        assert!(planes.len() >= 2, "{kq} must synthesize multi-plane recipes");
        assert!(
            !planes[0].vector_candidates.is_empty(),
            "{kq} code plane must have legal vector candidates"
        );
    }
}

#[test]
fn kv_cache_affine_k8_v4_proves_direct_lane_register_vs_smem_staging() {
    let ctx = PlaneSynthesisContext::aligned_16b(metal_apple8());

    for kv_name in ["AffineK8", "AffineV4"] {
        let fmt = OperandFormat::from_registry_name(kv_name).expect(kv_name);

        // Case 1: Channel-independent, head_dim=128 (% 32 == 0), sg=32 ->
        // DirectLaneRegister is legal and cheapest (ZERO SMEM staging!).
        let direct_planes = synthesize_plane_access_recipes(
            &OperandFamilySpec::KvCache {
                format: fmt.clone(),
                head_dim: Some(128),
                seq_len: Some(2048),
                subgroup_size: 32,
                channel_independent: true,
            },
            &ctx,
        );
        assert_eq!(
            direct_planes.len(),
            2,
            "{kv_name} must synthesize 2 SoA planes (codes + coeffs)"
        );
        let code_best = &direct_planes[0].vector_candidates[0];
        assert_eq!(
            code_best.staging,
            StagingMode::DirectLaneRegister,
            "{kv_name} channel-independent decode must choose DirectLaneRegister (0 SMEM)"
        );
        assert_eq!(code_best.width_bytes, 16);
        assert_eq!(direct_planes[0].dest_layout, PlaneDestLayout::DirectKvLaneRegs);
        assert_eq!(direct_planes[0].dest_layout_desc, "direct_kv_lane_regs");
        assert!(matches!(
            direct_planes[0].codec,
            PlaneCodecKind::KvAffineCodes { .. }
        ));
        let coeff_best = &direct_planes[1].vector_candidates[0];
        assert_eq!(coeff_best.staging, StagingMode::DirectLaneRegister);
        assert_eq!(coeff_best.width_bytes, 4);
        assert!(matches!(
            direct_planes[1].codec,
            PlaneCodecKind::KvAffineCoeffs { .. }
        ));

        // Case 2: Non-channel-independent OR non-multiple-of-32 head_dim ->
        // DirectLaneRegister MUST NOT be emitted on code plane; falls back to SubgroupExchange / SmemTile!
        let staged_planes = synthesize_plane_access_recipes(
            &OperandFamilySpec::KvCache {
                format: fmt.clone(),
                head_dim: Some(128),
                seq_len: Some(2048),
                subgroup_size: 32,
                channel_independent: false,
            },
            &ctx,
        );
        assert_eq!(staged_planes.len(), 2);
        assert!(
            staged_planes[0]
                .vector_candidates
                .iter()
                .all(|c| c.staging != StagingMode::DirectLaneRegister),
            "{kv_name} without channel independence must NOT emit DirectLaneRegister"
        );
        assert!(
            staged_planes[0]
                .vector_candidates
                .iter()
                .any(|c| matches!(c.staging, StagingMode::SmemTile { align_bytes: 16 })),
            "{kv_name} fallback must enumerate SmemTile staging"
        );
        assert_eq!(staged_planes[0].dest_layout_desc, "subgroup_smem_kv_tile");

        // Unaligned head_dim (48 % 32 != 0) also forbids DirectLaneRegister.
        let odd_head_planes = synthesize_plane_access_recipes(
            &OperandFamilySpec::KvCache {
                format: fmt,
                head_dim: Some(48),
                seq_len: Some(128),
                subgroup_size: 32,
                channel_independent: true,
            },
            &ctx,
        );
        assert!(
            odd_head_planes[0]
                .vector_candidates
                .iter()
                .all(|c| c.staging != StagingMode::DirectLaneRegister),
            "{kv_name} with head_dim=48 (% 32 != 0) must NOT emit DirectLaneRegister"
        );
    }

    for format in ["AffineK8", "AffineV4", "f16"] {
        let planes = synthesize_plane_access_recipes(
            &OperandFamilySpec::KvCache {
                format: OperandFormat::from_registry_name(format).unwrap(),
                head_dim: None,
                seq_len: Some(2048),
                subgroup_size: 32,
                channel_independent: true,
            },
            &ctx,
        );
        for plane in planes {
            assert_eq!(plane.per_access_live_bound, LiveByteBound::Dynamic);
            assert!(plane.select_plan(Some(StagingMode::DirectLaneRegister)).is_none());
            assert!(!plane.vector_candidates.is_empty());
        }
    }

    // Dense F16 KV cache also synthesizes cleanly through the exact same path.
    let f16_kv = OperandFormat::from_registry_name("f16").expect("f16");
    let dense_kv = synthesize_plane_access_recipes(
        &OperandFamilySpec::KvCache {
            format: f16_kv,
            head_dim: Some(128),
            seq_len: Some(1024),
            subgroup_size: 32,
            channel_independent: true,
        },
        &ctx,
    );
    assert_eq!(dense_kv.len(), 1);
    assert_eq!(dense_kv[0].vector_candidates[0].width_bytes, 16);
    assert_eq!(
        dense_kv[0].vector_candidates[0].staging,
        StagingMode::DirectLaneRegister
    );
}

#[test]
fn progressive_readout_planes_prove_widths_and_fall_back_on_offset_and_padded_pitch() {
    let ctx_aligned = PlaneSynthesisContext::aligned_16b(metal_apple8());
    let g = 16u64; // D = 512 -> G = 16 groups

    // 1. top P=3 canonical -> 16B uint4 (4 u32 words).
    let top_p3 = synthesize_plane_access_recipes(
        &OperandFamilySpec::ProgressiveReadout(ReadoutPlaneSpec {
            kind: ReadoutPlaneKind::Top { p_planes: 3 },
            rows: Some(1024),
            inner_groups_or_dim: g,
            element_strides: None,
        }),
        &ctx_aligned,
    );
    assert_eq!(top_p3.len(), 1);
    assert_eq!(top_p3[0].vector_candidates[0].width_bytes, 16);
    assert_eq!(top_p3[0].vector_candidates[0].width_elems, 4);
    assert_eq!(
        top_p3[0].vector_candidates[0].staging,
        StagingMode::DirectLaneRegister
    );

    // Verify BindRequirements emitted strictly from the SelectedPlanePlan for Metal P=3 top.
    let selected_p3 = top_p3[0]
        .select_plan(Some(StagingMode::DirectLaneRegister))
        .expect("DirectLaneRegister plan must be selectable");
    assert_eq!(
        selected_p3.codec,
        PlaneCodecKind::ReadoutTop { p_planes: 3 }
    );
    assert_eq!(
        selected_p3.dest_layout,
        PlaneDestLayout::ReadoutGroupRegister
    );
    let reqs_p3 = derive_bind_requirements_for_selected_plans(&[selected_p3]);
    assert!(
        !reqs_p3
            .iter()
            .any(|r| matches!(r, BindRequirement::AlignedPageBytes(_))),
        "per-operand plane plan must not emit UMA backing-slab AlignedPageBytes"
    );
    assert!(reqs_p3.contains(&BindRequirement::AlignedStride {
        plane_index: 0,
        align_bytes: 16,
    }));

    // 2. top P=1 canonical -> 8B uint2 (2 u32 words), NO 16B!
    let top_p1 = synthesize_plane_access_recipes(
        &OperandFamilySpec::ProgressiveReadout(ReadoutPlaneSpec {
            kind: ReadoutPlaneKind::Top { p_planes: 1 },
            rows: Some(1024),
            inner_groups_or_dim: g,
            element_strides: None,
        }),
        &ctx_aligned,
    );
    assert_eq!(top_p1[0].vector_candidates[0].width_bytes, 8);
    assert_eq!(top_p1[0].vector_candidates[0].width_elems, 2);
    assert!(
        top_p1[0].vector_candidates.iter().all(|c| c.width_bytes <= 8),
        "P=1 top must never emit 16B uint4"
    );

    // 3. top P=3 with offset origin (byte_offset = 4) -> falls back to 4B u32 (NO 16B or 8B)!
    let mut ctx_offset = ctx_aligned.clone();
    ctx_offset.origin_byte_offset = 4;
    let top_offset = synthesize_plane_access_recipes(
        &OperandFamilySpec::ProgressiveReadout(ReadoutPlaneSpec {
            kind: ReadoutPlaneKind::Top { p_planes: 3 },
            rows: Some(1024),
            inner_groups_or_dim: g,
            element_strides: None,
        }),
        &ctx_offset,
    );
    assert_eq!(top_offset[0].align_proofs.origin_align_bytes, 4);
    assert_eq!(top_offset[0].vector_candidates[0].width_bytes, 4);
    assert!(
        top_offset[0]
            .vector_candidates
            .iter()
            .all(|c| c.width_bytes <= 4),
        "offset-origin top must NOT emit 16B uint4 or 8B uint2"
    );

    // 4. top P=3 with padded pitch `[5*G, 5, 1]` -> 20B group pitch -> gcd=4B -> ONLY 4B!
    let top_padded = synthesize_plane_access_recipes(
        &OperandFamilySpec::ProgressiveReadout(ReadoutPlaneSpec {
            kind: ReadoutPlaneKind::Top { p_planes: 3 },
            rows: Some(1024),
            inner_groups_or_dim: g,
            element_strides: Some(vec![5 * g, 5, 1]),
        }),
        &ctx_aligned,
    );
    assert_eq!(top_padded[0].align_proofs.group_align_bytes, 4);
    assert_eq!(top_padded[0].align_proofs.pitch_align_bytes, 4);
    assert_eq!(top_padded[0].vector_candidates[0].width_bytes, 4);
    assert!(
        top_padded[0]
            .vector_candidates
            .iter()
            .all(|c| c.width_bytes <= 4),
        "padded-pitch [5*G, 5, 1] top must NOT emit uint4 or uint2 loads"
    );

    // 5. bit3 (4B), scales (2B), features (16B uint4 / 8 f16s).
    let bit3 = synthesize_plane_access_recipes(
        &OperandFamilySpec::ProgressiveReadout(ReadoutPlaneSpec {
            kind: ReadoutPlaneKind::Bit3,
            rows: Some(1024),
            inner_groups_or_dim: g,
            element_strides: None,
        }),
        &ctx_aligned,
    );
    assert_eq!(bit3[0].vector_candidates[0].width_bytes, 4);

    let scales = synthesize_plane_access_recipes(
        &OperandFamilySpec::ProgressiveReadout(ReadoutPlaneSpec {
            kind: ReadoutPlaneKind::Scales,
            rows: Some(1024),
            inner_groups_or_dim: g,
            element_strides: None,
        }),
        &ctx_aligned,
    );
    assert_eq!(scales[0].vector_candidates[0].width_bytes, 2);

    let features = synthesize_plane_access_recipes(
        &OperandFamilySpec::ProgressiveReadout(ReadoutPlaneSpec {
            kind: ReadoutPlaneKind::Features,
            rows: Some(1),
            inner_groups_or_dim: 512,
            element_strides: None,
        }),
        &ctx_aligned,
    );
    assert_eq!(features[0].vector_candidates[0].width_bytes, 16);
    assert_eq!(features[0].vector_candidates[0].width_elems, 8);
}

#[test]
fn executable_operand_recipe_attaches_plane_recipes_and_bind_requirements() {
    let fmt = OperandFormat::from_registry_name("f16").expect("f16");
    let caps = TargetCapabilities::from_backend(metal_apple8(), 1);
    let ctx = PlaneSynthesisContext::aligned_16b(metal_apple8());

    let recipe = derive_recipes(&fmt, caps)
        .into_iter()
        .next()
        .expect("at least one recipe")
        .with_synthesized_planes(
            &OperandFamilySpec::Contraction {
                format: fmt,
                static_n: Some(128),
                static_k: Some(256),
            },
            &ctx,
        );

    assert_eq!(recipe.plane_recipes().len(), 1);
    assert!(
        recipe
            .bind_requirements()
            .contains(&BindRequirement::AlignedStride {
                plane_index: 0,
                align_bytes: 16,
            })
    );
    assert!(
        !recipe
            .bind_requirements()
            .iter()
            .any(|r| matches!(r, BindRequirement::AlignedPageBytes(_))),
        "per-operand view recipe must not emit UMA backing-slab AlignedPageBytes"
    );
}

#[test]
fn three_way_narrowing_admission_separates_hardware_numerics_range_and_speed() {
    let fidelity = PrecisionContract::default_fidelity_margin();
    let exact = PrecisionContract::Exact;

    // 1. A=F16 + weight fits F16 -> admitted, no activation range proof required.
    let f16_proof = NarrowingRangeProof {
        weight_fits_f16: true,
        activation_range_proven: false,
    };
    assert!(f16_proof.is_proven_for(DType::F16, NarrowingTarget::F16));
    assert!(!narrowing_requires_range_proof(
        DType::F16,
        NarrowingTarget::F16
    ));
    let rep_f16 = evaluate_narrowing_admission(
        DType::F16,
        NarrowingTarget::F16,
        &fidelity,
        true,
        f16_proof.is_proven_for(DType::F16, NarrowingTarget::F16),
        Some(1.0),
    );
    assert!(rep_f16.hardware_capable);
    assert!(rep_f16.numerically_admissible);
    assert!(!rep_f16.range_proof_required);
    assert_eq!(rep_f16.relative_speed_ratio, Some(1.0));

    // 2. A=BF16 + weight fits F16 + NO activation range proof (Apple8 8x8x8 F16 MMA):
    //    hardware_capable = true, numerically_admissible = false, range_proof_required = true!
    //    Weight fits F16 alone MUST NEVER prove BF16 activation range safety!
    let weight_only_proof = NarrowingRangeProof {
        weight_fits_f16: true,
        activation_range_proven: false,
    };
    assert!(
        !weight_only_proof.is_proven_for(DType::BF16, NarrowingTarget::F16),
        "DecodedWeightFitsF16 alone must NEVER discharge BF16 activation range safety"
    );
    let rep_bf16_unproven = evaluate_narrowing_admission(
        DType::BF16,
        NarrowingTarget::F16,
        &fidelity,
        true, // Apple8 supports F16 MMA
        weight_only_proof.is_proven_for(DType::BF16, NarrowingTarget::F16),
        Some(1.85), // faster on hardware, yet strictly separate from numerical legality
    );
    assert!(rep_bf16_unproven.hardware_capable);
    assert!(!rep_bf16_unproven.numerically_admissible);
    assert!(rep_bf16_unproven.range_proof_required);
    assert_eq!(rep_bf16_unproven.relative_speed_ratio, Some(1.85));

    // 3. A=BF16 + weight fits F16 + activation range PROVEN under FidelityMargin -> admitted!
    let full_proof = NarrowingRangeProof {
        weight_fits_f16: true,
        activation_range_proven: true,
    };
    assert!(full_proof.is_proven_for(DType::BF16, NarrowingTarget::F16));
    let rep_bf16_proven = evaluate_narrowing_admission(
        DType::BF16,
        NarrowingTarget::F16,
        &fidelity,
        true,
        full_proof.is_proven_for(DType::BF16, NarrowingTarget::F16),
        Some(1.85),
    );
    assert!(rep_bf16_proven.hardware_capable);
    assert!(rep_bf16_proven.numerically_admissible);
    assert!(rep_bf16_proven.range_proof_required);

    // 4. PrecisionContract::Exact blocks BF16 -> F16 even when range IS proven & hardware IS capable.
    let rep_bf16_exact = evaluate_narrowing_admission(
        DType::BF16,
        NarrowingTarget::F16,
        &exact,
        true,
        true,
        Some(1.85),
    );
    assert!(rep_bf16_exact.hardware_capable);
    assert!(!rep_bf16_exact.numerically_admissible);
    assert!(rep_bf16_exact.range_proof_required);

    // 5. Hardware incapable does NOT corrupt numerical admissibility (strict three-way separation).
    let rep_no_hw = evaluate_narrowing_admission(
        DType::BF16,
        NarrowingTarget::F16,
        &fidelity,
        false,
        true,
        None,
    );
    assert!(!rep_no_hw.hardware_capable);
    assert!(rep_no_hw.numerically_admissible);
    assert!(rep_no_hw.range_proof_required);
    assert_eq!(rep_no_hw.relative_speed_ratio, None);
}

#[test]
fn negative_bounds_and_alignment_proofs_fail_closed() {
    // 1. atom=4, align=4, live=1 -> MUST NOT emit 4B, 2B, or any unmasked load!
    let proof_4b = PlaneAlignProof {
        origin_align_bytes: 4,
        row_stride_align_bytes: 4,
        pitch_align_bytes: 4,
        group_align_bytes: 4,
        slab_align_bytes: 4,
        lane_contiguous: true,
    };
    let widths_sub_atom = legal_vector_widths_bytes(&proof_4b, 4, 16, false, LiveByteBound::Known(1));
    assert!(
        widths_sub_atom.is_empty(),
        "atom=4, align=4, live=1 must emit ZERO unmasked loads, got {widths_sub_atom:?}"
    );

    // 2. Known-zero span (`LiveByteBound::Known(0)`) -> MUST emit ZERO loads (never Dynamic!).
    let proof_16b = PlaneAlignProof {
        origin_align_bytes: 16,
        row_stride_align_bytes: 16,
        pitch_align_bytes: 16,
        group_align_bytes: 16,
        slab_align_bytes: 16,
        lane_contiguous: true,
    };
    assert!(
        legal_vector_widths_bytes(&proof_16b, 2, 16, false, LiveByteBound::Known(0)).is_empty(),
        "Known(0) must emit ZERO loads"
    );

    let ctx = PlaneSynthesisContext::aligned_16b(cuda_sm86());
    let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");
    let zero_n_planes = synthesize_plane_access_recipes(
        &OperandFamilySpec::Contraction {
            format: f16_fmt.clone(),
            static_n: Some(0),
            static_k: Some(128),
        },
        &ctx,
    );
    assert_eq!(zero_n_planes[0].per_access_live_bound, LiveByteBound::Known(0));
    assert!(
        zero_n_planes[0].vector_candidates.is_empty(),
        "static_n=Some(0) must emit zero load candidates"
    );
    assert!(zero_n_planes[0].select_plan(None).is_none());

    let zero_readout = synthesize_plane_access_recipes(
        &OperandFamilySpec::ProgressiveReadout(ReadoutPlaneSpec {
            kind: ReadoutPlaneKind::Features,
            rows: Some(0),
            inner_groups_or_dim: 128,
            element_strides: None,
        }),
        &ctx,
    );
    assert_eq!(zero_readout[0].per_access_live_bound, LiveByteBound::Known(0));
    assert!(
        zero_readout[0].vector_candidates.is_empty(),
        "readout rows=Some(0) must emit zero load candidates"
    );

    // 3. `slab_align_bytes` MUST constrain effective vector load width.
    let proof_narrow_slab = PlaneAlignProof {
        origin_align_bytes: 16,
        row_stride_align_bytes: 16,
        pitch_align_bytes: 16,
        group_align_bytes: 16,
        slab_align_bytes: 4,
        lane_contiguous: true,
    };
    let slab_widths =
        legal_vector_widths_bytes(&proof_narrow_slab, 2, 16, false, LiveByteBound::Known(64));
    assert!(
        slab_widths.iter().all(|&(w, _)| w <= 4),
        "slab_align_bytes=4 must cap loads at 4B, got {slab_widths:?}"
    );
    assert_eq!(slab_widths[0].0, 4);

    // 4. Padded two-row 8B windows MUST NOT merge into one 16B access!
    // 4a. Dense f16 [N=2, K=4] (two 8B rows): per_access_live_bound = Known(8) -> max 8B!
    let two_8b_rows = synthesize_plane_access_recipes(
        &OperandFamilySpec::Contraction {
            format: f16_fmt,
            static_n: Some(2),
            static_k: Some(4),
        },
        &ctx,
    );
    assert_eq!(two_8b_rows[0].per_access_live_bound, LiveByteBound::Known(8));
    assert!(
        two_8b_rows[0]
            .vector_candidates
            .iter()
            .all(|c| c.width_bytes <= 8),
        "two 8B rows must NOT emit 16B loads"
    );

    // 4b. Readout Features: 2 rows of 4 f16s (8B live payload/row) with 16B padded row stride [8, 1]:
    //     Row stride is 16B-aligned, total span is 32B, yet each row has only 8B live payload ->
    //     MUST NOT emit 16B loads!
    let padded_two_row_features = synthesize_plane_access_recipes(
        &OperandFamilySpec::ProgressiveReadout(ReadoutPlaneSpec {
            kind: ReadoutPlaneKind::Features,
            rows: Some(2),
            inner_groups_or_dim: 4,
            element_strides: Some(vec![8, 1]),
        }),
        &ctx,
    );
    assert_eq!(
        padded_two_row_features[0].per_access_live_bound,
        LiveByteBound::Known(8)
    );
    assert_eq!(
        padded_two_row_features[0].align_proofs.row_stride_align_bytes,
        16
    );
    assert!(
        padded_two_row_features[0]
            .vector_candidates
            .iter()
            .all(|c| c.width_bytes <= 8),
        "two padded 8B rows (stride 16B) must NOT emit 16B loads!"
    );

    // 5. A 16B-aligned SMEM destination still reads only 8B per source row.
    let f16_narrow = synthesize_plane_access_recipes(
        &OperandFamilySpec::ProgressiveReadout(ReadoutPlaneSpec {
            kind: ReadoutPlaneKind::Features,
            rows: Some(2),
            inner_groups_or_dim: 4,
            element_strides: Some(vec![8, 1]),
        }),
        &ctx,
    );
    let direct_plan = f16_narrow[0]
        .select_plan(Some(StagingMode::DirectLaneRegister))
        .expect("DirectLaneRegister selectable");
    let smem_plan = f16_narrow[0]
        .select_plan(Some(StagingMode::SmemTile { align_bytes: 16 }))
        .expect("SmemTile(16) selectable");
    let direct_reqs = derive_bind_requirements_for_selected_plans(&[direct_plan]);
    let smem_reqs = derive_bind_requirements_for_selected_plans(&[smem_plan]);
    assert!(direct_reqs.contains(&BindRequirement::AlignedStride {
        plane_index: 0,
        align_bytes: 8,
    }));
    assert_eq!(smem_reqs, direct_reqs);
}
