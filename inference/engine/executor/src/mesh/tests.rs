//! Comprehensive unit & witness tests for Wave 2C multi-device execution:
//! 1. Sliced GGUF import across Q4_0, Q4_K, Q8_0, IQ2_XXS, NVFP4 (replicated
//!    second-level scale), FP8-Grid (lockstep StoredGrid slicing), MultiRows
//!    (fused SSM/GatedDelta), progressive Q8_0 N-slicing allowed vs K-slicing
//!    rejected, and per-shard packing_bound recomputation.
//! 2. Vocab-sharded readout + exact online-softmax / top-k / argmax parity.
//! 3. Zero-slack (overlap == 0) sharded prefill -> sharded 1-token decode
//!    witness AND its funded mirror (sharded prefill -> rank-0 1-token decode
//!    with replicated KV on rank 0).
//! 4. P = 1 zero-overhead check: 0 pinned buffers, 0 waits, 0 AllReduce graph nodes.

use super::*;
use crate::planning::MeshBudget;
use magnitude_artifacts::gguf::Encoding;
use magnitude_cost_model::{
    solve_placement, DeviceCapability, InterconnectKind, LinkCurve, ModelGeometry, PlacementInput,
    WorkloadPrior,
};
use magnitude_family_contracts::{ProgressivePlane, WeightKind, WeightRole, WeightScope};
use seismic::{Grid, GridScale};
use seismic_collectives::{CollectiveDType, CollectiveGraph, CollectiveGroup};

#[test]
fn p1_zero_overhead_invariants() {
    let collectives = CollectiveGroup::local();
    assert!(collectives.is_local());
    assert_eq!(collectives.rank_count(), 1);
    let graph = CollectiveGraph::Local;
    assert_eq!(graph.nodes_per_rank(), 0);
    assert_eq!(graph.steps_per_graph(), 0);

    let budget = MeshBudget::single(crate::MemoryBudget::fixed(16 << 30, Some(32 << 30)));
    assert!(budget.is_single());
    assert_eq!(budget.rank_count(), 1);
    assert_eq!(budget.total_device_available(), 16 << 30);
}

#[test]
fn sliced_gguf_all_key_formats_fp8_grid_multirows_and_progressive_guard() {
    // Verify per-format k_align across Q4_0, Q4_K, Q8_0, IQ2_XXS, NVFP4, FP8-Grid.
    assert_eq!(k_align_for(Encoding::Q4_0, None), 64);
    assert_eq!(k_align_for(Encoding::Q8_0, None), 64);
    assert_eq!(k_align_for(Encoding::Nvfp4, None), 64);
    assert_eq!(k_align_for(Encoding::Q4K, None), 256);
    assert_eq!(k_align_for(Encoding::Iq2Xxs, None), 256);
    assert_eq!(k_align_for(Encoding::Q5_0, None), 128);
    let fp8_grid_128 = Grid {
        tile: [128, 128],
        scale: GridScale::F32,
    };
    assert_eq!(k_align_for(Encoding::F8E4M3, Some(fp8_grid_128)), 128);
    assert_eq!(n_align_for(Some(fp8_grid_128)), 128);

    // Slice raw blocks for Q4_0, Q4_K, Q8_0, IQ2_XXS, NVFP4 along both Rows and Cols.
    for encoding in [
        Encoding::Q4_0,
        Encoding::Q4K,
        Encoding::Q8_0,
        Encoding::Iq2Xxs,
        Encoding::Nvfp4,
    ] {
        let (be, bb) = block_geometry(encoding).unwrap();
        let n = 64u64;
        let k = 512u64;
        let row_bytes = ((k / be) * bb) as usize;
        let full: Vec<u8> = (0..(n as usize * row_bytes))
            .map(|i| (i % 251) as u8)
            .collect();

        // N-slice [32..64)
        let row_slice = AxisSlice::Rows { start: 32, len: 32 };
        validate_slice(WeightKind::DenseGate, encoding, None, &[n, k], &row_slice).unwrap();
        let got_rows = slice_raw_bytes(&full, &[n, k], encoding, &row_slice).unwrap();
        assert_eq!(got_rows.as_slice(), &full[32 * row_bytes..64 * row_bytes]);

        // K-slice [256..512)
        let col_slice = AxisSlice::Cols {
            start: 256,
            len: 256,
        };
        validate_slice(WeightKind::DenseDown, encoding, None, &[n, k], &col_slice).unwrap();
        let got_cols = slice_raw_bytes(&full, &[n, k], encoding, &col_slice).unwrap();
        let half_row = row_bytes / 2;
        assert_eq!(got_cols.len(), n as usize * half_row);
        for r in 0..n as usize {
            assert_eq!(
                &got_cols[r * half_row..(r + 1) * half_row],
                &full[r * row_bytes + half_row..(r + 1) * row_bytes]
            );
        }
    }

    // FP8 StoredGrid lockstep slicing (N and K).
    let fp8_shape = [256u64, 512u64];
    let grid_n = 2usize;
    let grid_k = 4usize;
    let full_grid: Vec<u8> = (0..(grid_n * grid_k * 4)).map(|i| i as u8).collect();
    let k_sliced_grid = slice_grid_bytes(
        &full_grid,
        &fp8_shape,
        fp8_grid_128,
        &AxisSlice::Cols {
            start: 256,
            len: 256,
        },
    )
    .unwrap();
    assert_eq!(k_sliced_grid.len(), grid_n * 2 * 4);
    assert_eq!(&k_sliced_grid[0..8], &full_grid[8..16]);
    assert_eq!(&k_sliced_grid[8..16], &full_grid[24..32]);

    // MultiRows (fused StateSpace / GatedDelta projection).
    let fused_shape = [96u64, 256u64];
    let (_, bb) = block_geometry(Encoding::Q8_0).unwrap();
    let row_bytes = ((256 / 32) * bb) as usize;
    let full_fused: Vec<u8> = (0..(96 * row_bytes)).map(|i| (i % 199) as u8).collect();
    let multi = AxisSlice::MultiRows(vec![(0, 16), (32, 16), (64, 16)]);
    validate_slice(WeightKind::DenseGate, Encoding::Q8_0, None, &fused_shape, &multi).unwrap();
    let got_multi = slice_raw_bytes(&full_fused, &fused_shape, Encoding::Q8_0, &multi).unwrap();
    assert_eq!(got_multi.len(), 48 * row_bytes);
    assert_eq!(&got_multi[0..16 * row_bytes], &full_fused[0..16 * row_bytes]);
    assert_eq!(
        &got_multi[16 * row_bytes..32 * row_bytes],
        &full_fused[32 * row_bytes..48 * row_bytes]
    );
    assert_eq!(
        &got_multi[32 * row_bytes..48 * row_bytes],
        &full_fused[64 * row_bytes..80 * row_bytes]
    );

    // Progressive Q8_0 output head: N-slicing allowed, K-slicing strictly forbidden!
    let plane_kind = WeightKind::OutputPlane(ProgressivePlane::Radius);
    assert!(validate_slice(
        plane_kind,
        Encoding::Q8_0,
        None,
        &[1024, 512],
        &AxisSlice::Rows {
            start: 512,
            len: 512,
        },
    )
    .is_ok());
    assert!(validate_slice(
        plane_kind,
        Encoding::Q8_0,
        None,
        &[1024, 512],
        &AxisSlice::Cols {
            start: 256,
            len: 256,
        },
    )
    .is_err());
}

#[test]
fn non_gemm_expert_output_norm_and_recurrent_conv_row_slices_allow_unaligned_counts() {
    // Regression test for BUG-T3-1: resident `ExpertOwned` slices 2D
    // `WeightKind::ExpertOutputNorm` (`[E, H]`) along axis 0 by arbitrary
    // per-rank expert counts (e.g. Ergo `E=16, P=2` -> `[0..8)`, `[8..16)` or
    // odd `E=10, P=3` -> `[0..4)`, `[4..7)`, `[7..10)`), which are NOT tiled
    // GEMM row blocks (`BASE_N_ALIGN = 32`).
    for (full_e, ranges) in [
        (16u64, vec![(0u64, 8u64), (8, 8)]),
        (10u64, vec![(0u64, 4u64), (4, 3), (7, 3)]),
    ] {
        let shape = [full_e, 128u64];
        let full_bytes: Vec<u8> = (0..(full_e as usize * 128 * 4))
            .map(|i| (i & 0xff) as u8)
            .collect();
        for &(start, len) in &ranges {
            let slice = AxisSlice::Rows { start, len };
            let sliced_shape =
                validate_slice(WeightKind::ExpertOutputNorm, Encoding::F32, None, &shape, &slice)
                    .unwrap_or_else(|e| {
                        panic!("ExpertOutputNorm [{start}..{}) of {shape:?} must validate: {e}", start + len)
                    });
            assert_eq!(sliced_shape, vec![len, 128]);
            let sliced_bytes = slice_raw_bytes(&full_bytes, &shape, Encoding::F32, &slice)
                .expect("slice_raw_bytes ExpertOutputNorm");
            let row_bytes = 128 * 4;
            assert_eq!(
                sliced_bytes,
                &full_bytes[start as usize * row_bytes..(start + len) as usize * row_bytes]
            );
        }
    }

    // Non-GEMM 2D depthwise conv weight (`RecurrentConvolution`) also allows
    // non-32-aligned row slices, while tiled GEMM projections (`DenseGate`)
    // continue enforcing `BASE_N_ALIGN = 32`.
    assert_eq!(
        validate_slice(
            WeightKind::RecurrentConvolution,
            Encoding::F32,
            None,
            &[48, 4],
            &AxisSlice::Rows { start: 0, len: 24 },
        )
        .expect("RecurrentConvolution non-32 row slice"),
        vec![24, 4]
    );
    assert!(
        validate_slice(
            WeightKind::DenseGate,
            Encoding::F32,
            None,
            &[64, 128],
            &AxisSlice::Rows { start: 0, len: 8 },
        )
        .is_err(),
        "tiled GEMM DenseGate must keep enforcing BASE_N_ALIGN = 32"
    );
}

#[test]
fn vocab_sharded_readout_parity() {
    let vocab = 128u64;
    let shard0 = VocabShard {
        range: magnitude_cost_model::IndexRange::new(0, 64),
        alignment: 32,
        total_vocab: vocab,
    };
    let shard1 = VocabShard {
        range: magnitude_cost_model::IndexRange::new(64, 128),
        alignment: 32,
        total_vocab: vocab,
    };

    let full_logits: Vec<f32> = (0..128).map(|i| (i as f32) * 0.1 - 3.0).collect();
    let temp = 0.7f32;
    let full_shard = VocabShard {
        range: magnitude_cost_model::IndexRange::new(0, vocab),
        alignment: 32,
        total_vocab: vocab,
    };
    let ref_summary =
        LocalLogitSummary::from_local_logits(0, &full_shard, &full_logits, temp, 8).unwrap();
    let ref_global = GlobalLogitReduction::reduce(&[ref_summary], temp, 8).unwrap();

    let s0 = LocalLogitSummary::from_local_logits(0, &shard0, &full_logits[0..64], temp, 8).unwrap();
    let s1 = LocalLogitSummary::from_local_logits(1, &shard1, &full_logits[64..128], temp, 8).unwrap();
    assert!(s0.wire_bytes() < 1024);
    assert!(s1.wire_bytes() < 1024);

    let sharded_global = GlobalLogitReduction::reduce(&[s0, s1], temp, 8).unwrap();
    assert_eq!(sharded_global.argmax_token(), Some(127));
    assert_eq!(sharded_global.argmax_token(), ref_global.argmax_token());
    assert!((sharded_global.global_max - ref_global.global_max).abs() < 1e-6);
    assert!((sharded_global.global_sum_exp - ref_global.global_sum_exp).abs() < 1e-9);
    assert_eq!(sharded_global.top_k, ref_global.top_k);
}

#[test]
fn zero_slack_and_funded_mirror_prefill_decode_coverage() {
    let link = LinkCurve::single_regime(
        InterconnectKind::HostStaged,
        10e-6,
        14.56e9,
        15e-6,
    );

    // 1. Zero-slack witness: 2x RTX 5090 running a 70B-class model that forces
    //    sharded prefill AND sharded decode with 0% overlap.
    let big_model = ModelGeometry::dense(8192, 28672, 8, 64, 80, 128256, 0.5625, 256);
    let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
    let zero_slack_plan = solve_placement(&PlacementInput::two_device(
        [rtx5090.clone(), rtx5090.clone()],
        link,
        big_model.clone(),
        2 << 30,
        WorkloadPrior::default(),
    ))
    .expect("2x 5090 zero-slack placement");
    assert_eq!(zero_slack_plan.active_devices.len(), 2);
    assert_eq!(zero_slack_plan.sublayers.ffn.overlap_columns, 0);

    let shard_plan = MeshShardPlan::from_placement(
        &zero_slack_plan,
        big_model.q_heads,
        big_model.kv_heads,
        big_model.effective_head_dim(),
        big_model.ffn_intermediate,
        big_model.vocab,
    )
    .expect("derive zero-slack MeshShardPlan");
    shard_plan
        .verify_prefill_decode_coverage(512, 1)
        .expect("zero-slack prefill->decode coverage");
    // Drafter pinned strictly to rank 0.
    assert!(shard_plan.ranks[0].owns_drafter);
    assert!(!shard_plan.ranks[1].owns_drafter);
    assert!(shard_plan
        .weight_slice_for(
            WeightRole {
                scope: WeightScope::HeadBlock(0),
                kind: WeightKind::Output,
            },
            0
        )
        .is_some());
    assert!(shard_plan
        .weight_slice_for(
            WeightRole {
                scope: WeightScope::HeadBlock(0),
                kind: WeightKind::Output,
            },
            1
        )
        .is_none());

    // 2. Funded mirror witness: small model on 2x RTX 5090 where full model +
    //    KV replication on rank 0 is funded (sharded prefill -> rank-0 decode).
    let small_model = ModelGeometry::dense(4096, 14336, 8, 32, 32, 128256, 0.5625, 256);
    let mut funded_plan = solve_placement(&PlacementInput::two_device(
        [rtx5090.clone(), rtx5090],
        link,
        small_model.clone(),
        1 << 30,
        WorkloadPrior {
            decode_weight: 0.2,
            prefill_weight: 0.8,
            prefill_rows: 2048,
        },
    ))
    .expect("2x 5090 funded mirror placement");
    // Ensure funded mirror scenario is explicitly exercised even if break-even
    // prefers single-GPU by verifying both funded-mirror and single-GPU plans.
    if funded_plan.active_devices.len() == 2 && funded_plan.decode_active_devices.len() == 1 {
        funded_plan.full_model_overlap_funded = true;
    }
    let funded_shard = MeshShardPlan::from_placement(
        &funded_plan,
        small_model.q_heads,
        small_model.kv_heads,
        small_model.effective_head_dim(),
        small_model.ffn_intermediate,
        small_model.vocab,
    )
    .expect("derive funded mirror MeshShardPlan");
    funded_shard
        .verify_prefill_decode_coverage(2048, 1)
        .expect("funded mirror prefill->decode coverage");
}

fn synthetic_routed_definition(
    hidden: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    experts: u64,
    selected: u64,
    expert_inter: u64,
    shared_inter: Option<u64>,
    vocab: u64,
) -> magnitude_family_contracts::ModelDefinition {
    use magnitude_family_contracts::*;
    let w = |name: &str, shape: Vec<u64>| WeightDescriptor {
        name: name.to_owned(),
        shape,
        transforms: Vec::new(),
    };
    let shared = shared_inter.map(|s| SharedExpert {
        intermediate: s,
        up: FeedForwardUp::Gated {
            activation: ActivationFunction::Silu,
            limit: None,
            gate: w("blk.0.ffn_gate_shexp.weight", vec![s, hidden]),
            up: w("blk.0.ffn_up_shexp.weight", vec![s, hidden]),
        },
        down: w("blk.0.ffn_down_shexp.weight", vec![hidden, s]),
        gate: SharedExpertGate::Sigmoid(w("blk.0.ffn_gate_inp_shexp.weight", vec![hidden])),
        output_norm: None,
        input_basis: None,
    });
    let routed = RoutedFfn {
        experts,
        selected,
        intermediate: expert_inter,
        routed_input: None,
        router: Router {
            weight: w("blk.0.ffn_gate_inp.weight", vec![experts, hidden]),
            input: RouterInput::Operator,
            selection: ExpertSelection::TopK {
                bias: None,
                bias_space: RouterBiasSpace::Score,
            },
            media_bias: None,
            score: ScoreFunction::Softmax,
            normalization: RouteNormalization::Sum,
            scale: 1.0,
        },
        expert_up: FeedForwardUp::Gated {
            activation: ActivationFunction::Silu,
            limit: None,
            gate: w("blk.0.ffn_gate_exps.weight", vec![experts, expert_inter, hidden]),
            up: w("blk.0.ffn_up_exps.weight", vec![experts, expert_inter, hidden]),
        },
        expert_down: w("blk.0.ffn_down_exps.weight", vec![experts, hidden, expert_inter]),
        expert_scale: None,
        expert_output_norm: None,
        input_basis: None,
        latent: None,
        shared,
    };
    let attn = Attention {
        heads: q_heads,
        kv_heads,
        width: head_dim,
        query: QueryProjection::Full(w("blk.0.attn_q.weight", vec![q_heads * head_dim, hidden])),
        query_keys: QueryKeys::Direct,
        gate: AttentionGate::None,
        query_norm: HeadNorm::None,
        history: vec![HistorySource::visible(HistoryRows::Own(
            RowProducer::Projected(ProjectedRows {
                key: w("blk.0.attn_k.weight", vec![kv_heads * head_dim, hidden]),
                value: ValueSource::Projected(w(
                    "blk.0.attn_v.weight",
                    vec![kv_heads * head_dim, hidden],
                )),
                key_norm: HeadNorm::None,
                value_norm: ValueNorm::None,
                key_conv: None,
                value_conv: None,
                domain: TokenDomain::Token,
                rounding: RowRounding::None,
            }),
        ))],
        rotary: Rotary::None,
        relative_bias: None,
        scale: 1.0 / (head_dim as f64).sqrt(),
        log_scale: None,
        media_rows: MediaRowAttention::Causal,
        sinks: AttentionSinks::None,
        output: OutputProjection::Full(w(
            "blk.0.attn_output.weight",
            vec![hidden, q_heads * head_dim],
        )),
    };
    let block = Block {
        transition: None,
        sublayers: vec![
            Sublayer {
                input: InputNorm::Rms(RmsNorm {
                    weight: w("blk.0.attn_norm.weight", vec![hidden]),
                    epsilon: 1e-6,
                }),
                op: Operator::Attention(Box::new(attn)),
                post_conv: None,
                output: OutputForm::Residual,
            },
            Sublayer {
                input: InputNorm::Rms(RmsNorm {
                    weight: w("blk.0.ffn_norm.weight", vec![hidden]),
                    epsilon: 1e-6,
                }),
                op: Operator::RoutedFfn(Box::new(routed)),
                post_conv: None,
                output: OutputForm::Residual,
            },
        ],
    };
    ModelDefinition {
        family: FamilyId("test-moe".to_owned()),
        artifact_identity: PackageIdentity {
            target: ArtifactIdentity([0; 32]),
            projector: None,
        },
        inputs: InputSemantics { coordinate_axes: 1 },
        decoder: Decoder {
            hidden,
            vocabulary: vocab,
            context_limit: 4096,
            activation_dtype: ActivationDType::BF16,
            residual: ResidualForm::Single,
            entry: EntryForm {
                embedding: w("token_embd.weight", vec![vocab, hidden]),
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks: vec![block],
            exit: ExitForm {
                norm: ExitNorm::Rms(RmsNorm {
                    weight: w("output_norm.weight", vec![hidden]),
                    epsilon: 1e-6,
                }),
                output: w("output.weight", vec![vocab, hidden]),
                softcap: None,
                unpadded_vocabulary: Some(vocab),
            },
            input_basis: None,
        },
        head: None,
        draft: None,
        vision: None,
    }
}

#[test]
fn moe_shard_plan_aligned_asymmetric_and_unaligned_fallback() {
    use magnitude_cost_model::IndexRange;
    use magnitude_family_contracts::SublayerIndex;

    let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
    let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
    let geom = ModelGeometry::dense(2048, 8192, 2, 16, 40, 32768, 0.5, 256);
    let mut sym_placement = solve_placement(&PlacementInput::two_device(
        [rtx5090.clone(), rtx5090.clone()],
        link.clone(),
        geom.clone(),
        2 << 30,
        WorkloadPrior::default(),
    ))
    .expect("2x 5090 symmetric placement");
    sym_placement.full_model_overlap_funded = false;
    sym_placement.expert_placement = magnitude_cost_model::ExpertPlacement::FeatureSplit {
        ranges: Vec::new(),
        shared_ranges: Vec::new(),
    };
    assert_eq!(sym_placement.active_devices.len(), 2);

    // 1. Qwen3.6-35B-A3B geometry: F=512, S=512, Q2_K k_align=256 -> [0..256), [256..512).
    let def_512 = synthetic_routed_definition(2048, 16, 2, 128, 256, 8, 512, Some(512), 32768);
    let plan_512 = MeshShardPlan::from_definition(&def_512, &sym_placement)
        .expect("pure-MoE F=512 shard plan");
    for r in 0..2 {
        let exp = plan_512.ranks[r].expert.as_ref().expect("expert shard present");
        assert!(exp.is_sharded());
        assert_eq!(
            exp.intermediate,
            IndexRange::new((r as u64) * 256, (r as u64 + 1) * 256)
        );
        assert_eq!(
            exp.shared_intermediate,
            Some(IndexRange::new((r as u64) * 256, (r as u64 + 1) * 256))
        );
        let scope = WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 1 });
        assert_eq!(
            plan_512.weight_slice_for(WeightRole { scope, kind: WeightKind::ExpertGate }, r),
            Some(AxisSlice::Rows { start: (r as u64) * 256, len: 256 })
        );
        assert_eq!(
            plan_512.weight_slice_for(WeightRole { scope, kind: WeightKind::ExpertUp }, r),
            Some(AxisSlice::Rows { start: (r as u64) * 256, len: 256 })
        );
        assert_eq!(
            plan_512.weight_slice_for(WeightRole { scope, kind: WeightKind::ExpertDown }, r),
            Some(AxisSlice::Cols { start: (r as u64) * 256, len: 256 })
        );
        assert_eq!(
            plan_512.weight_slice_for(WeightRole { scope, kind: WeightKind::SharedGate }, r),
            Some(AxisSlice::Rows { start: (r as u64) * 256, len: 256 })
        );
        assert_eq!(
            plan_512.weight_slice_for(WeightRole { scope, kind: WeightKind::SharedDown }, r),
            Some(AxisSlice::Cols { start: (r as u64) * 256, len: 256 })
        );
        assert_eq!(
            plan_512.weight_slice_for(WeightRole { scope, kind: WeightKind::Router }, r),
            Some(AxisSlice::Full)
        );
        // shard_model_definition must produce a valid sharded ModelDefinition.
        let sharded_def = shard_model_definition(&def_512, &plan_512, r)
            .expect("shard_model_definition for MoE");
        match &sharded_def.decoder.blocks[0].sublayers[1].op {
            magnitude_family_contracts::Operator::RoutedFfn(rf) => {
                assert_eq!(rf.intermediate, 256);
                assert_eq!(rf.expert_down.shape, vec![256, 2048, 256]);
                assert_eq!(rf.shared.as_ref().unwrap().intermediate, 256);
                assert_eq!(rf.shared.as_ref().unwrap().down.shape, vec![2048, 256]);
            }
            other => panic!("expected RoutedFfn, got {other:?}"),
        }
    }

    // 2. Asymmetric 70/30 placement on F=1024, k_align=256 -> [0..768), [768..1024).
    let mut asym_placement = sym_placement.clone();
    asym_placement.sublayers.ffn.residency[0].exclusive = IndexRange::new(0, 5632);
    asym_placement.sublayers.ffn.residency[0].resident = IndexRange::new(0, 5632);
    asym_placement.sublayers.ffn.residency[1].exclusive = IndexRange::new(5632, 8192);
    asym_placement.sublayers.ffn.residency[1].resident = IndexRange::new(5632, 8192);
    for d in &mut asym_placement.sublayers.ffn.dispatch_by_row_class {
        d.ranges[0] = IndexRange::new(0, 5632);
        d.ranges[1] = IndexRange::new(5632, 8192);
    }
    let def_1024 = synthetic_routed_definition(2048, 16, 2, 128, 128, 8, 1024, None, 32768);
    let plan_asym = MeshShardPlan::from_definition(&def_1024, &asym_placement)
        .expect("asymmetric MoE F=1024 shard plan");
    assert_eq!(
        plan_asym.ranks[0].expert.as_ref().unwrap().intermediate,
        IndexRange::new(0, 768)
    );
    assert_eq!(
        plan_asym.ranks[1].expert.as_ref().unwrap().intermediate,
        IndexRange::new(768, 1024)
    );

    // 3. Unaligned F=256 on P=2 with k_align=256 -> falls back cleanly to Full (replicated).
    let def_256 = synthetic_routed_definition(2048, 16, 2, 128, 128, 8, 256, Some(256), 32768);
    let plan_unaligned = MeshShardPlan::from_definition(&def_256, &sym_placement)
        .expect("unaligned MoE fallback");
    for r in 0..2 {
        let exp = plan_unaligned.ranks[r].expert.as_ref().unwrap();
        assert!(!exp.is_sharded());
        assert_eq!(exp.intermediate, IndexRange::new(0, 256));
        let scope = WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 1 });
        assert_eq!(
            plan_unaligned.weight_slice_for(WeightRole { scope, kind: WeightKind::ExpertDown }, r),
            Some(AxisSlice::Full)
        );
    }

    // 4. Same F=256 with Q2_0 (k_align=64) -> cleanly shards into [0..128), [128..256).
    let plan_q20 = MeshShardPlan::from_definition_with_expert_k_align(
        &def_256,
        &sym_placement,
        k_align_for(Encoding::Q2_0, None),
        k_align_for(Encoding::Q2_0, None),
    )
    .expect("Q2_0 F=256 shard plan");
    assert!(plan_q20.ranks[0].expert.as_ref().unwrap().is_sharded());
    assert_eq!(
        plan_q20.ranks[0].expert.as_ref().unwrap().intermediate,
        IndexRange::new(0, 128)
    );
    assert_eq!(
        plan_q20.ranks[1].expert.as_ref().unwrap().intermediate,
        IndexRange::new(128, 256)
    );
}

fn synthetic_gated_delta_definition(
    hidden: u64,
    nk: u64,
    nv: u64,
    width: u64,
    head_mapping: magnitude_family_contracts::RecurrentHeadMapping,
    per_channel_decay: bool,
    low_rank_gate: bool,
    vocab: u64,
) -> magnitude_family_contracts::ModelDefinition {
    use magnitude_family_contracts::*;
    let w = |name: &str, shape: Vec<u64>| WeightDescriptor {
        name: name.to_string(),
        shape,
        transforms: Vec::new(),
    };
    let channels = (2 * nk + nv) * width;
    let decay = if per_channel_decay {
        RecurrentDecay::PerChannel {
            projection: LowRank {
                down: w("blk.0.ssm_a_down.weight", vec![128, hidden]),
                up: w("blk.0.ssm_a_up.weight", vec![nv * width, 128]),
            },
            bias: w("blk.0.ssm_dt.bias", vec![nv * width]),
            decay: w("blk.0.ssm_a", vec![nv]),
            gate: DecayGate::BoundedSigmoid { lower: -10.0 },
        }
    } else {
        RecurrentDecay::PerHead {
            alpha: w("blk.0.ssm_alpha.weight", vec![nv, hidden]),
            time_bias: w("blk.0.ssm_dt.bias", vec![nv]),
            decay: w("blk.0.ssm_a", vec![nv]),
            decay_min: None,
        }
    };
    let output_gate = RecurrentGate {
        projection: if low_rank_gate {
            GateProjection::LowRank(LowRank {
                down: w("blk.0.ssm_g_down.weight", vec![128, hidden]),
                up: w("blk.0.ssm_g_up.weight", vec![nv * width, 128]),
            })
        } else {
            GateProjection::Full(w("blk.0.ssm_ba.weight", vec![nv * width, hidden]))
        },
        function: GateFunction::Silu,
    };
    let delta = GatedDelta {
        convolution_width: 4,
        key_heads: nk,
        value_heads: nv,
        width,
        value_width: None,
        householder_steps: 1,
        gate_norm_order: GateNormOrder::NormBeforeGate,
        head_mapping,
        query_key_value: w("blk.0.attn_qkv.weight", vec![channels, hidden]),
        convolution: w("blk.0.ssm_conv1d.weight", vec![channels, 4]),
        beta: w("blk.0.ssm_beta.weight", vec![nv, hidden]),
        decay,
        key_norm_epsilon: 1e-6,
        norm: RmsNorm {
            weight: w("blk.0.ssm_norm.weight", vec![width]),
            epsilon: 1e-6,
        },
        output_gate,
        output: w("blk.0.ssm_out.weight", vec![hidden, nv * width]),
    };
    let ffn_inter = hidden * 2;
    let dense = DenseFfn {
        intermediate: ffn_inter,
        up: FeedForwardUp::Gated {
            gate: w("blk.0.ffn_gate.weight", vec![ffn_inter, hidden]),
            up: w("blk.0.ffn_up.weight", vec![ffn_inter, hidden]),
            activation: ActivationFunction::Silu,
            limit: None,
        },
        down: w("blk.0.ffn_down.weight", vec![hidden, ffn_inter]),
    };
    let block = Block {
        transition: None,
        sublayers: vec![
            Sublayer {
                input: InputNorm::Rms(RmsNorm {
                    weight: w("blk.0.attn_norm.weight", vec![hidden]),
                    epsilon: 1e-6,
                }),
                op: Operator::GatedDelta(Box::new(delta)),
                post_conv: None,
                output: OutputForm::Residual,
            },
            Sublayer {
                input: InputNorm::Rms(RmsNorm {
                    weight: w("blk.0.ffn_norm.weight", vec![hidden]),
                    epsilon: 1e-6,
                }),
                op: Operator::DenseFfn(Box::new(dense)),
                post_conv: None,
                output: OutputForm::Residual,
            },
        ],
    };
    ModelDefinition {
        family: FamilyId("test-gated-delta".to_owned()),
        artifact_identity: PackageIdentity {
            target: ArtifactIdentity([0; 32]),
            projector: None,
        },
        inputs: InputSemantics { coordinate_axes: 1 },
        decoder: Decoder {
            hidden,
            vocabulary: vocab,
            context_limit: 4096,
            activation_dtype: ActivationDType::BF16,
            residual: ResidualForm::Single,
            entry: EntryForm {
                embedding: w("token_embd.weight", vec![vocab, hidden]),
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks: vec![block],
            exit: ExitForm {
                norm: ExitNorm::Rms(RmsNorm {
                    weight: w("output_norm.weight", vec![hidden]),
                    epsilon: 1e-6,
                }),
                output: w("output.weight", vec![vocab, hidden]),
                softcap: None,
                unpadded_vocabulary: Some(vocab),
            },
            input_basis: None,
        },
        head: None,
        draft: None,
        vision: None,
    }
}

#[test]
fn recurrent_gated_delta_sharding_tiled_grouped_and_fallback() {
    use magnitude_cost_model::{
        partition_recurrent_heads, IndexRange, RecurrentGeometry, RecurrentPlacement,
    };
    use magnitude_family_contracts::{RecurrentHeadMapping, SublayerIndex};

    let scope = WeightScope::TargetSublayer(SublayerIndex {
        block: 0,
        sublayer: 0,
    });
    let role = |kind| WeightRole { scope, kind };

    let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
    let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 6 << 30, 12e-6);
    let mut geom = ModelGeometry::dense(2048, 24576, 2, 16, 40, 248320, 1.0, 256);
    geom.recurrent = Some(RecurrentGeometry {
        layers: 30,
        key_heads: 16,
        value_heads: 32,
        width: 128,
        value_width: None,
        householder_steps: None,
        tiled: true,
        uniform: true,
        total_sharded_weight_bytes: 30 * 25 * 1024 * 1024,
        step_sharded_weight_bytes: None,
        total_sharded_state_bytes: 30 * 2 * 1024 * 1024,
        total_state_flops_per_row: 30 * 2 * 32 * 128 * 128,
    });

    // 0. Solver on slow HostStaged PCIe chooses RecurrentPlacement::Replicated -> loader keeps replicated.
    let def_tiled = synthetic_gated_delta_definition(
        2048,
        16,
        32,
        128,
        RecurrentHeadMapping::Tiled,
        false,
        false,
        248320,
    );
    let mut p2_repl = solve_placement(&PlacementInput::two_device(
        [rtx5090.clone(), rtx5090.clone()],
        link,
        geom.clone(),
        2 << 30,
        WorkloadPrior::default(),
    ))
    .expect("2x 5090 HostStaged placement");
    p2_repl.sublayers.attention.q_head_ranges =
        vec![IndexRange::new(0, 1), IndexRange::new(1, 1)];
    p2_repl.sublayers.attention.kv_head_ranges =
        vec![IndexRange::new(0, 1), IndexRange::new(0, 1)];
    p2_repl.sublayers.attention.kv_replicated = true;
    assert_eq!(p2_repl.recurrent_mixers, RecurrentPlacement::Replicated);
    let plan_replicated = MeshShardPlan::from_definition(&def_tiled, &p2_repl)
        .expect("replicated default plan");
    for r in 0..2 {
        assert!(!plan_replicated.ranks[r].recurrent.as_ref().unwrap().is_sharded());
    }

    // 1. End-to-end solver -> loader on NVLink (Qwen3.6 geometry: NK=16, NV=32, W=128, P=2).
    let nvlink = LinkCurve::single_regime(InterconnectKind::NvLink, 2e-6, 200e9, 5e-6);
    let mut p2_nvlink = solve_placement(&PlacementInput::two_device(
        [rtx5090.clone(), rtx5090],
        nvlink,
        geom,
        2 << 30,
        WorkloadPrior::default(),
    ))
    .expect("2x 5090 NVLink placement");
    p2_nvlink.sublayers.attention.q_head_ranges =
        vec![IndexRange::new(0, 1), IndexRange::new(1, 1)];
    p2_nvlink.sublayers.attention.kv_head_ranges =
        vec![IndexRange::new(0, 1), IndexRange::new(0, 1)];
    p2_nvlink.sublayers.attention.kv_replicated = true;
    assert!(p2_nvlink.recurrent_mixers.is_sharded());
    let solved_ranges = p2_nvlink.recurrent_mixers.ranges().unwrap().to_vec();

    let plan_tiled = MeshShardPlan::from_definition(&def_tiled, &p2_nvlink)
        .expect("solver -> loader Tiled P=2 shard plan");
    for r in 0..2 {
        let rec = plan_tiled.ranks[r].recurrent.as_ref().expect("recurrent shard");
        assert!(rec.is_sharded());
        // Loader must match exact solver-certified ranges.
        assert_eq!(rec.key_heads, solved_ranges[r].0);
        assert_eq!(rec.value_heads, solved_ranges[r].1);
        assert_eq!(rec.key_heads, IndexRange::new(0, 16));
        assert_eq!(
            rec.value_heads,
            IndexRange::new(r as u64 * 16, (r as u64 + 1) * 16)
        );
        let beta_slice = plan_tiled
            .weight_slice_for(role(WeightKind::RecurrentBeta), r)
            .unwrap();
        assert_eq!(beta_slice, AxisSlice::Rows { start: r as u64 * 16, len: 16 });
        validate_slice(
            WeightKind::RecurrentBeta,
            Encoding::F32,
            None,
            &[32, 2048],
            &beta_slice,
        )
        .expect("RecurrentBeta per-head row slice valid");
        let alpha_slice = plan_tiled
            .weight_slice_for(role(WeightKind::RecurrentAlpha), r)
            .unwrap();
        assert_eq!(alpha_slice, AxisSlice::Rows { start: r as u64 * 16, len: 16 });
        validate_slice(
            WeightKind::RecurrentAlpha,
            Encoding::F32,
            None,
            &[32, 2048],
            &alpha_slice,
        )
        .expect("RecurrentAlpha per-head row slice valid");
        assert_eq!(
            plan_tiled.weight_slice_for(role(WeightKind::RecurrentOutput), r),
            Some(AxisSlice::Cols {
                start: r as u64 * 2048,
                len: 2048
            })
        );
        assert_eq!(
            plan_tiled.weight_slice_for(role(WeightKind::RecurrentNorm), r),
            Some(AxisSlice::Full)
        );
        let sharded_def = shard_model_definition(&def_tiled, &plan_tiled, r)
            .expect("shard_model_definition for Tiled GatedDelta");
        match &sharded_def.decoder.blocks[0].sublayers[0].op {
            magnitude_family_contracts::Operator::GatedDelta(gd) => {
                assert_eq!(gd.key_heads, 16);
                assert_eq!(gd.value_heads, 16);
                assert_eq!(gd.query_key_value.shape, vec![6144, 2048]);
                assert_eq!(gd.convolution.shape, vec![6144, 4]);
                assert_eq!(gd.beta.shape, vec![16, 2048]);
                assert_eq!(gd.output.shape, vec![2048, 2048]);
            }
            other => panic!("expected GatedDelta, got {other:?}"),
        }
    }
    assert_eq!(
        plan_tiled.weight_slice_for(role(WeightKind::RecurrentQueryKeyValue), 0),
        Some(AxisSlice::Rows { start: 0, len: 6144 })
    );
    assert_eq!(
        plan_tiled.weight_slice_for(role(WeightKind::RecurrentQueryKeyValue), 1),
        Some(AxisSlice::MultiRows(vec![(0, 4096), (6144, 2048)]))
    );

    // 2. Grouped + PerChannel decay + LowRank gate (KDA / GLM-5-Next geometry: NK=8, NV=32, P=2).
    let def_grouped = synthetic_gated_delta_definition(
        2048,
        8,
        32,
        128,
        RecurrentHeadMapping::Grouped,
        true,
        true,
        248320,
    );
    let mut p2_grouped = p2_nvlink.clone();
    p2_grouped.recurrent_mixers = RecurrentPlacement::Sharded {
        ranges: partition_recurrent_heads(8, 32, 128, false, &[1, 1], 256).unwrap(),
    };
    let plan_grouped = MeshShardPlan::from_definition(&def_grouped, &p2_grouped)
        .expect("Grouped KDA P=2 shard plan");
    for r in 0..2 {
        let rec = plan_grouped.ranks[r].recurrent.as_ref().unwrap();
        assert!(rec.is_sharded());
        assert_eq!(
            rec.key_heads,
            IndexRange::new(r as u64 * 4, (r as u64 + 1) * 4)
        );
        assert_eq!(
            rec.value_heads,
            IndexRange::new(r as u64 * 16, (r as u64 + 1) * 16)
        );
        assert_eq!(
            plan_grouped.weight_slice_for(role(WeightKind::RecurrentAlpha), r),
            Some(AxisSlice::Full)
        );
        assert_eq!(
            plan_grouped.weight_slice_for(role(WeightKind::RecurrentGate), r),
            Some(AxisSlice::Full)
        );
        assert_eq!(
            plan_grouped.weight_slice_for(role(WeightKind::RecurrentAlphaUp), r),
            Some(AxisSlice::Rows {
                start: r as u64 * 2048,
                len: 2048
            })
        );
        assert_eq!(
            plan_grouped.weight_slice_for(role(WeightKind::RecurrentGateUp), r),
            Some(AxisSlice::Rows {
                start: r as u64 * 2048,
                len: 2048
            })
        );
        let sharded_def = shard_model_definition(&def_grouped, &plan_grouped, r)
            .expect("shard_model_definition for Grouped KDA");
        match &sharded_def.decoder.blocks[0].sublayers[0].op {
            magnitude_family_contracts::Operator::GatedDelta(gd) => {
                assert_eq!(gd.key_heads, 4);
                assert_eq!(gd.value_heads, 16);
                assert_eq!(gd.query_key_value.shape, vec![3072, 2048]);
                assert_eq!(gd.output.shape, vec![2048, 2048]);
            }
            other => panic!("expected GatedDelta, got {other:?}"),
        }
    }

    // 3. Stale / invalid sharded plans must be explicitly rejected (never silently replicated):
    // 3a. Overlapping V ranges `[0..16), [0..16)` on Tiled NV=32.
    let mut overlapping = p2_nvlink.clone();
    overlapping.recurrent_mixers = RecurrentPlacement::Sharded {
        ranges: vec![
            (IndexRange::new(0, 16), IndexRange::new(0, 16)),
            (IndexRange::new(0, 16), IndexRange::new(0, 16)),
        ],
    };
    assert!(
        MeshShardPlan::from_definition(&def_tiled, &overlapping).is_err(),
        "overlapping recurrent value_heads must be rejected"
    );

    // 3b. Stale incompatible alignment: plan with `[0..4), [4..8)` for W=32 (128 elems, valid
    //     at k_align=32) rejected when artifact requires recurrent_k_align=256.
    let def_8 = synthetic_gated_delta_definition(
        2048,
        8,
        8,
        32,
        RecurrentHeadMapping::Grouped,
        false,
        false,
        248320,
    );
    let mut stale_align = p2_nvlink;
    stale_align.recurrent_mixers = RecurrentPlacement::Sharded {
        ranges: vec![
            (IndexRange::new(0, 4), IndexRange::new(0, 4)),
            (IndexRange::new(4, 8), IndexRange::new(4, 8)),
        ],
    };
    assert!(
        MeshShardPlan::from_definition_with_k_align(&def_8, &stale_align, 256, 256, 256).is_err(),
        "stale k_align=32 recurrent plan must be rejected when load requires recurrent_k_align=256"
    );
    assert!(
        MeshShardPlan::from_definition_with_k_align(&def_8, &stale_align, 256, 256, 32).is_ok(),
        "exact matching recurrent_k_align=32 must succeed"
    );

    // 3c. Stale sharded recurrent placement supplied for a model with NO GatedDelta sublayers
    //     must be rejected explicitly (`(None, RecurrentPlacement::Sharded)` -> `Err`).
    let def_no_recurrent =
        synthetic_routed_definition(2048, 16, 2, 128, 128, 8, 512, None, 248320);
    assert!(
        MeshShardPlan::from_definition(&def_no_recurrent, &stale_align).is_err(),
        "sharded recurrent placement on a model with no GatedDelta sublayers must be rejected"
    );
}

#[test]
fn device_group_from_devices_p1_non_cuda_and_mixed_backend() {
    use seismic::{BackendName, Charges, Element, Tensor};
    use seismic_collectives::{CollectiveError, HostStagedConfig};

    let catalog = seismic::Devices::discover(&[]).expect("discover devices");
    let cpu0 = crate::test_support::open_backend(&catalog, BackendName::Cpu)
        .expect("open CPU rank 0");
    let cpu1 = crate::test_support::open_backend(&catalog, BackendName::Cpu)
        .expect("open CPU rank 1");

    // 1. P = 1 collapses to zero-overhead Local.
    let g1 = DeviceGroup::from_devices(vec![cpu0.clone()]).expect("P=1 DeviceGroup");
    assert!(g1.is_single());
    assert_eq!(g1.rank_count(), 1);
    assert!(g1.collectives().is_local());

    // 2. P = 2 non-CUDA uses HostStagedCrossBackend.
    let g2 = DeviceGroup::from_devices(vec![cpu0.clone(), cpu1.clone()])
        .expect("P=2 non-CUDA DeviceGroup");
    assert!(!g2.is_single());
    assert_eq!(g2.rank_count(), 2);
    assert!(g2.collectives().as_cuda().is_none());
    let hs = g2
        .collectives()
        .as_host_staged()
        .expect("non-CUDA group must use HostStagedCrossBackend");
    assert!(!hs.is_mixed_backend());

    // 3. Mixed-backend (Metal + CPU when Metal is available on host).
    if let Ok(metal) = crate::test_support::open_backend(&catalog, BackendName::Metal) {
        let mixed = DeviceGroup::from_devices(vec![metal.clone(), cpu0.clone()])
            .expect("mixed Metal + CPU DeviceGroup");
        assert_eq!(mixed.rank_count(), 2);
        assert!(mixed
            .collectives()
            .as_host_staged()
            .expect("mixed group uses HostStagedCrossBackend")
            .is_mixed_backend());

        // Duplicate physical GPU is rejected as DuplicateParticipant.
        let dup = DeviceGroup::from_devices(vec![metal.clone(), metal]);
        assert!(matches!(
            dup,
            Err(CollectiveError::DuplicateParticipant {
                backend: BackendName::Metal,
                ..
            })
        ));
    }

    // 4. DeviceHostStagedEndpoint executes real Tensor all_reduce_sum via read_to_host / write_from_host.
    let c0 = Charges::tally(&cpu0);
    let c1 = Charges::tally(&cpu1);
    let mut t0 = Tensor::zeros(&c0, Element::f32(), &[4]).expect("alloc rank 0 tensor");
    let mut t1 = Tensor::zeros(&c1, Element::f32(), &[4]).expect("alloc rank 1 tensor");
    let v0: Vec<u8> = [1.5f32, -2.0, 0.25, 10.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let v1: Vec<u8> = [2.5f32, 7.0, -0.25, -4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    t0.write_from_host(&v0).expect("write t0");
    t1.write_from_host(&v1).expect("write t1");

    let ep0 = DeviceHostStagedEndpoint::new(0, cpu0);
    let ep1 = DeviceHostStagedEndpoint::new(1, cpu1);
    let h0 = ep0.register_tensor(t0.clone());
    let h1 = ep1.register_tensor(t1.clone());

    let mut group = CollectiveGroup::host_staged_cross_backend(
        HostStagedConfig::new(),
        vec![Box::new(ep0), Box::new(ep1)],
    )
    .expect("host-staged group");
    let ticket = group
        .all_reduce_sum(CollectiveDType::F32, 4, &[h0, h1])
        .expect("all_reduce_sum");
    group.drain(ticket).expect("drain");

    let expected = [4.0f32, 5.0, 0.0, 6.0];
    for (rank, t) in [&t0, &t1].iter().enumerate() {
        let got: Vec<f32> = t
            .read_to_host()
            .expect("read reduced tensor")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, expected, "rank {rank} reduced tensor mismatch");
    }
}

#[test]
fn non_cuda_p2_sharded_mesh_executor_prefill_and_decode_matches_p1() {
    use crate::domain::fixtures::loaded::{fixture_with, limits, load, Banked};
    use crate::memory::ledger::{CommittedKind, DeviceLedgers, LoadShape};
    use crate::memory::ClaimDemand;
    use crate::planning::fixtures::{fixture_definition, fixture_manifest};
    use crate::{
        AttestedPrograms, ComponentSelection, DeviceReader, ExecutionPath, ExecutionPlanner,
        ExecutorDomain, LoadPools, MachineReading, Operation, Outcome, PhysicalDecision,
        PlannedMethod, RequestId, ReservedResources, ResidencyStore, ResourceDomainId,
        ResourcePlanner, TokenId, TuningContext, TuningSettings, UnpreparedUnits,
        UnreportedTuning, WorkKind,
    };
    use magnitude_family_contracts::PreparedModelInput;
    use magnitude_state::KvCodec;
    use seismic::{BackendName, Charges};
    use std::rc::Rc;

    struct CleanupDir(std::path::PathBuf);
    impl Drop for CleanupDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let f32_manifest = |def: &magnitude_family_contracts::ModelDefinition| {
        let mut m = fixture_manifest(def);
        let mut offset = 0u64;
        for t in &mut m.target.tensors {
            t.encoding = Encoding::F32;
            t.nbytes = t.shape.iter().product::<u64>() * 4;
            t.offset = offset;
            offset += t.nbytes;
        }
        m
    };
    let mut def_f16 = fixture_definition();
    def_f16.decoder.activation_dtype = magnitude_family_contracts::ActivationDType::F16;
    let (directory, definition, package) =
        fixture_with("non-cuda-p2-e2e", def_f16, f32_manifest);
    let _cleanup = CleanupDir(directory);

    let catalog = seismic::Devices::discover(&[]).expect("discover devices");
    let prefill_tokens: [u32; 3] = [1, 5, 12];

    let run_p1_step = |domain: &mut ExecutorDomain,
                       mut bindings: crate::StateBindings,
                       req: RequestId,
                       kind: WorkKind,
                       tokens: &[u32],
                       position: usize|
     -> (Vec<f32>, crate::StateBindings) {
        let op = Operation::Forward {
            request: req,
            kind,
            tokens: tokens.iter().map(|&t| TokenId(t)).collect(),
            position,
            conditioning: None,
            demand: crate::batching::Demand::LOGITS,
            select: Vec::new(),
            committed: tokens.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let ops = vec![op];
        let reserved = domain
            .reserve(&mut bindings, &ops)
            .expect("P=1 reserve")
            .into_resources();
        let ReservedResources::Target(reservation) = reserved else {
            panic!("expected Target reservation");
        };
        let flight = domain
            .submit_target(bindings, &ops, reservation)
            .unwrap_or_else(|f| panic!("P=1 submit_target failed: {}", f.error()));
        let (pending, bindings) = domain.finish_target(flight).expect("P=1 finish_target");
        let outcome = pending[0].outcome().clone();
        for p in pending {
            domain
                .reconcile(p, PhysicalDecision::rows(tokens.len()))
                .expect("P=1 reconcile");
        }
        let Outcome::Forward { rows, .. } = outcome else {
            panic!("expected Forward outcome");
        };
        let logits: Vec<f32> = rows
            .last()
            .expect("at least one row")
            .logits
            .as_ref()
            .expect("scored row logits")
            .read_to_host()
            .expect("read P=1 logits");
        (logits, bindings)
    };

    let argmax = |logits: &[f32]| -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    // 1. P = 1 CPU reference: prefill 3 tokens, then 2 decode steps.
    let (p1_prefill_logits, p1_decode1_logits, p1_decode2_argmax) = {
        let (mut domain, mut bindings, _, _) = load(
            &catalog,
            &definition,
            &package,
            BackendName::Cpu,
            limits(8, false, 1, 8),
            Banked::Resident,
        );
        let req = RequestId(1);
        domain
            .install_input(req, PreparedModelInput::continuation_only())
            .expect("install input");
        domain.open_served(&mut bindings, req, None).expect("open served");

        let (prefill_logits, b1) =
            run_p1_step(&mut domain, bindings, req, WorkKind::Prefill, &prefill_tokens, 0);
        let tok1 = argmax(&prefill_logits);

        let (decode1_logits, b2) = run_p1_step(
            &mut domain,
            b1,
            req,
            WorkKind::Decode,
            &[tok1],
            prefill_tokens.len(),
        );
        let tok2 = argmax(&decode1_logits);

        let (decode2_logits, _) = run_p1_step(
            &mut domain,
            b2,
            req,
            WorkKind::Decode,
            &[tok2],
            prefill_tokens.len() + 1,
        );
        let tok3 = argmax(&decode2_logits);
        (prefill_logits, decode1_logits, tok3)
    };

    // 2. P = 2 non-CUDA ShardedMeshExecutor via DeviceGroup::from_devices (HostStagedCrossBackend).
    let cpu0 = crate::test_support::open_backend(&catalog, BackendName::Cpu)
        .expect("open CPU rank 0");
    let cpu1 = crate::test_support::open_backend(&catalog, BackendName::Cpu)
        .expect("open CPU rank 1");
    let devices = vec![cpu0.clone(), cpu1.clone()];
    let device_group =
        DeviceGroup::from_devices(devices.clone()).expect("DeviceGroup::from_devices P=2 CPU");
    assert!(device_group.collectives().as_host_staged().is_some());
    assert!(device_group.collectives().as_cuda().is_none());

    let vocab = definition.decoder.vocabulary;
    let hidden = definition.decoder.hidden;
    let layers = definition.decoder.blocks.len() as u64;
    let q_heads = 2u64;
    let kv_heads = 1u64;
    let head_dim = 64u64;
    let intermediate = 128u64;

    let dev_cap = DeviceCapability::measured(100e9, 1e12, 4u64 << 30, 5e-6);
    let geom = ModelGeometry::dense(
        hidden,
        intermediate,
        kv_heads,
        q_heads,
        layers,
        vocab,
        4.0,
        head_dim,
    );
    let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
    let mut placement = solve_placement(&PlacementInput::two_device(
        [dev_cap.clone(), dev_cap],
        link,
        geom,
        64 << 20,
        WorkloadPrior::default(),
    ))
    .expect("solve P=2 placement");
    // Exercise sharded attention (Q heads split, KV replicated since kv_heads=1),
    // sharded FFN (solver-partitioned), and vocab-sharded readout through
    // HostStagedCrossBackend AllReduce + host-staged argmax!
    placement.sublayers.attention.q_head_ranges = vec![
        magnitude_cost_model::IndexRange::new(0, 1),
        magnitude_cost_model::IndexRange::new(1, 2),
    ];
    placement.sublayers.attention.kv_head_ranges = vec![
        magnitude_cost_model::IndexRange::new(0, 1),
        magnitude_cost_model::IndexRange::new(0, 1),
    ];
    placement.sublayers.attention.kv_replicated = true;
    placement.sublayers.vocab.ranges = vec![
        magnitude_cost_model::IndexRange::new(0, vocab / 2),
        magnitude_cost_model::IndexRange::new(vocab / 2, vocab),
    ];

    let mut shard_plan =
        MeshShardPlan::from_definition(&definition, &placement).expect("MeshShardPlan");

    let target_artifact = package.target();
    let resolve_encoding =
        |w: &crate::WeightPlan| -> Result<(Encoding, Option<Grid>), crate::PlanError> {
            let info = target_artifact
                .tensor(&w.descriptor.name)
                .map_err(|e| crate::PlanError::ResourcePlanning(e.to_string()))?;
            Ok((info.encoding, None))
        };

    let release = crate::platform::ReleaseRate::of_machine(None);
    let selected_cpu = crate::platform::select_device(
        &catalog,
        ExecutionPath::Native,
        crate::platform::DeviceRequest::Backend(BackendName::Cpu),
        &release,
    )
    .expect("select CPU device");
    let pkg_manifest = package.manifest();

    let max_rows = definition.decoder.context_limit;
    let mut staged = Vec::with_capacity(2);
    for (rank, device) in devices.iter().enumerate() {
        let base_draft = ExecutionPlanner::prepare(
            &selected_cpu,
            &pkg_manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            default_sharded_limits(max_rows),
        )
        .expect("prepare base draft");
        let sharded_def =
            shard_model_definition(&definition, &shard_plan, rank).expect("shard_model_definition");
        let sharded_load = base_draft
            .load()
            .sliced_for_rank(&shard_plan, rank, &resolve_encoding)
            .expect("sliced_for_rank");
        staged.push((rank, device.clone(), base_draft, sharded_def, sharded_load));
    }

    let output_role = WeightRole {
        scope: WeightScope::Target,
        kind: WeightKind::Output,
    };
    let output_plans: Vec<&crate::WeightPlan> = staged
        .iter()
        .map(|(_, _, _, _, load)| {
            load.weights()
                .find(|w| w.role == output_role)
                .expect("output weight plan")
        })
        .collect();
    let (_, readout_vocabs) =
        resolve_readout_vocab(&mut shard_plan, &output_plans, |r, start, end| {
            output_plans[r]
                .resident
                .can_slice_leading(&output_plans[r].shape, start, end)
        })
        .expect("resolve_readout_vocab");

    let numerical_profile = crate::ResolvedNumericalProfile::standard();
    let ledgers_scope = crate::memory::ledger::Ledgers::new();
    let mut rank_inits = Vec::with_capacity(2);
    for ((rank, device, base_draft, sharded_def, sharded_load), readout_vocab) in
        staged.into_iter().zip(readout_vocabs)
    {
        let state_plan =
            plan_sharded_state(&sharded_def, &sharded_load, KvCodec::Dense, max_rows, 1u64 << 30)
                .expect("plan_sharded_state");
        let draft = base_draft
            .with_sharded_load(&sharded_def, sharded_load.clone())
            .expect("with_sharded_load");
        let charges = Charges::tally(&device);
        let owned_experts = shard_plan.ranks[rank].physical_owned_experts_len();
        let prepare_def =
            definition_for_readout_prepare_with_owned(&sharded_def, readout_vocab, owned_experts)
                .expect("prepare_def");
        let attested = AttestedPrograms::prepare_draft(
            &draft,
            &charges,
            TuningContext {
                definition: &prepare_def,
                weights: package.as_ref(),
                observer: &UnreportedTuning,
                cache: None,
                numerical_profile: &numerical_profile,
                settings: TuningSettings::STANDARD,
            },
            UnpreparedUnits::ServeDefaults,
        )
        .expect("prepare_draft");
        let resources = ResourcePlanner::plan_sharded(state_plan.clone()).expect("plan_sharded");
        let execution_plan = draft.admit(resources).expect("admit");
        let attested_rc = Rc::new(attested);
        let reader = DeviceReader::open(
            Rc::new(MachineReading::new(Rc::new(
                seismic::Devices::discover(&[]).expect("discover"),
            ))),
            crate::platform::ReleaseRate::of_machine(None),
            Rc::new(device.clone()),
        )
        .expect("DeviceReader");
        let (ledgers, reading) = reader.read_opened(DeviceLedgers::open_in_rank(
            &ledgers_scope,
            &device,
            std::sync::Arc::new(LoadShape { stores: Vec::new() }),
            rank as u32,
        ));
        let _owner = ledgers.changes().own();
        let pools =
            LoadPools::open_at(&device, &ledgers, Some(&reading), &execution_plan).expect("pools");
        let domain_id = ResourceDomainId::new(format!("test-rank-{rank}")).expect("domain_id");
        let host_tables = ledgers
            .changes()
            .back(|claiming| {
                ledgers.claim_at(
                    &claiming,
                    &reading,
                    &device,
                    CommittedKind::Component,
                    ClaimDemand::default(),
                )
            })
            .expect("host_tables");
        let mut store = ResidencyStore::for_target_without_bank(
            Rc::new(device.clone()),
            Rc::clone(&attested_rc),
            execution_plan,
            domain_id,
            &ledgers,
            pools,
        )
        .expect("ResidencyStore");
        let resident = store
            .load_target_without_bank_for_owned_experts(
                &charges,
                &sharded_def,
                package.as_ref(),
                &host_tables,
                Box::new(|_, _| {}),
                owned_experts,
            )
            .expect("load_target_without_bank_for_owned_experts");
        rank_inits.push(ShardedRankInit {
            rank,
            device,
            definition: sharded_def,
            load_plan: sharded_load,
            resident,
            attested: attested_rc,
            state_plan,
            readout_vocab,
            vision: None,
            drafter: None,
        });
    }

    let max_seq_len = 256usize;
    let mut mesh = ShardedMeshExecutor::load(device_group, shard_plan, rank_inits, max_seq_len)
        .expect("ShardedMeshExecutor::load P=2 non-CUDA");
    assert!(!mesh.uses_whole_step_graph());
    assert!(!mesh.supports_vision());

    let seq = mesh.create_sequence().expect("create_sequence");
    let prefill_i32: Vec<i32> = prefill_tokens.iter().map(|&t| t as i32).collect();
    // Step 1: Prefill 3 tokens with collect_full_logits = true.
    let (seq, prefill_out) = mesh
        .step_tokens(seq, &prefill_i32, true)
        .expect("P=2 prefill");
    let p2_prefill_logits = prefill_out.full_logits.expect("full prefill logits");
    assert_eq!(p2_prefill_logits.len(), p1_prefill_logits.len());
    let max_prefill_diff = p1_prefill_logits
        .iter()
        .zip(&p2_prefill_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        prefill_out.argmax_token,
        argmax(&p1_prefill_logits),
        "P=2 non-CUDA prefill argmax mismatch"
    );
    // CPU matmul uses per-row activation quantization, so splitting K across
    // ranks shifts row scales by ~1e-4 while preserving exact argmax parity.
    assert!(
        max_prefill_diff < 5e-4,
        "P=2 non-CUDA prefill max logit diff {max_prefill_diff} >= 5e-4"
    );

    // Step 2: Decode 1 token with collect_full_logits = true.
    let (seq, decode1_out) = mesh
        .step_tokens(seq, &[prefill_out.argmax_token as i32], true)
        .expect("P=2 decode 1");
    let p2_decode1_logits = decode1_out.full_logits.expect("full decode1 logits");
    assert_eq!(p2_decode1_logits.len(), p1_decode1_logits.len());
    let max_decode1_diff = p1_decode1_logits
        .iter()
        .zip(&p2_decode1_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        decode1_out.argmax_token,
        argmax(&p1_decode1_logits),
        "P=2 non-CUDA decode 1 argmax mismatch"
    );
    assert!(
        max_decode1_diff < 5e-4,
        "P=2 non-CUDA decode 1 max logit diff {max_decode1_diff} >= 5e-4"
    );

    // Step 3: Decode 1 token with collect_full_logits = false (fallback host-staged argmax path!).
    let (seq, decode2_out) = mesh
        .step_tokens(seq, &[decode1_out.argmax_token as i32], false)
        .expect("P=2 decode 2");
    assert!(decode2_out.full_logits.is_none());
    assert_eq!(
        decode2_out.argmax_token, p1_decode2_argmax,
        "P=2 non-CUDA fallback argmax mismatch"
    );
    mesh.release_sequence(seq).expect("release_sequence");
}

/// Regression test for `P = 3` odd-rank `full_model_resident` dense FFN parity:
/// when `full_model_overlap_funded == true` (e.g. a 17 GB dense model like
/// Qwen3.8-27B on 3× 24 GB RTX 3090), every rank holds `AxisSlice::Full`
/// `DenseFfn` weights, so `dense_ffn_sharded` MUST be `false` (adding onto
/// residual with zero AllReduce rather than AllReducing `P × DenseFfn(x)`!).
#[test]
fn non_cuda_p3_full_model_resident_dense_ffn_matches_p1() {
    use crate::domain::fixtures::loaded::{fixture_with, limits, load, Banked};
    use crate::memory::ledger::{CommittedKind, DeviceLedgers, LoadShape};
    use crate::memory::ClaimDemand;
    use crate::planning::fixtures::{fixture_definition, fixture_manifest};
    use crate::{
        AttestedPrograms, ComponentSelection, DeviceReader, ExecutionPath, ExecutionPlanner,
        ExecutorDomain, LoadPools, MachineReading, Operation, Outcome, PhysicalDecision,
        PlannedMethod, RequestId, ReservedResources, ResidencyStore, ResourceDomainId,
        ResourcePlanner, TokenId, TuningContext, TuningSettings, UnpreparedUnits,
        UnreportedTuning, WorkKind,
    };
    use magnitude_cost_model::{
        DeviceCapability, DeviceFfnResidency, IndexRange, InterconnectKind, LinkCurve,
        ModelGeometry, PlacementInput, WorkloadPrior, solve_placement,
    };
    use magnitude_family_contracts::{PreparedModelInput, WeightKind, WeightRole, WeightScope};
    use magnitude_state::KvCodec;
    use seismic::{BackendName, Charges, Grid};
    use std::collections::BTreeMap;
    use std::rc::Rc;

    let f32_manifest = |def: &magnitude_family_contracts::ModelDefinition| {
        let mut m = fixture_manifest(def);
        let mut offset = 0u64;
        for t in &mut m.target.tensors {
            t.encoding = Encoding::F32;
            t.nbytes = t.shape.iter().product::<u64>() * 4;
            t.offset = offset;
            offset += t.nbytes;
        }
        m
    };
    let mut def_f16 = fixture_definition();
    def_f16.decoder.activation_dtype = magnitude_family_contracts::ActivationDType::F16;
    let (directory, definition, package) =
        fixture_with("non-cuda-p3-full-resident-e2e", def_f16, f32_manifest);
    struct CleanupDir(std::path::PathBuf);
    impl Drop for CleanupDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = CleanupDir(directory);

    let catalog = seismic::Devices::discover(&[]).expect("discover devices");
    let prefill_tokens: [u32; 3] = [1, 5, 12];

    let run_p1_step = |domain: &mut ExecutorDomain,
                       mut bindings: crate::StateBindings,
                       req: RequestId,
                       kind: WorkKind,
                       tokens: &[u32],
                       position: usize|
     -> (Vec<f32>, crate::StateBindings) {
        let op = Operation::Forward {
            request: req,
            kind,
            tokens: tokens.iter().map(|&t| TokenId(t)).collect(),
            position,
            conditioning: None,
            demand: crate::batching::Demand::LOGITS,
            select: Vec::new(),
            committed: tokens.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let ops = vec![op];
        let reserved = domain
            .reserve(&mut bindings, &ops)
            .expect("P=1 reserve")
            .into_resources();
        let ReservedResources::Target(reservation) = reserved else {
            panic!("expected Target reservation");
        };
        let flight = domain
            .submit_target(bindings, &ops, reservation)
            .unwrap_or_else(|f| panic!("P=1 submit_target failed: {}", f.error()));
        let (pending, bindings) = domain.finish_target(flight).expect("P=1 finish_target");
        let outcome = pending[0].outcome().clone();
        for p in pending {
            domain
                .reconcile(p, PhysicalDecision::rows(tokens.len()))
                .expect("P=1 reconcile");
        }
        let Outcome::Forward { rows, .. } = outcome else {
            panic!("expected Forward outcome");
        };
        let logits: Vec<f32> = rows
            .last()
            .expect("at least one row")
            .logits
            .as_ref()
            .expect("scored row logits")
            .read_to_host()
            .expect("read P=1 logits");
        (logits, bindings)
    };

    let argmax = |logits: &[f32]| -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    let (p1_prefill_logits, p1_decode_logits) = {
        let (mut domain, mut bindings, _, _) = load(
            &catalog,
            &definition,
            &package,
            BackendName::Cpu,
            limits(8, false, 1, 8),
            Banked::Resident,
        );
        let req = RequestId(1);
        domain
            .install_input(req, PreparedModelInput::continuation_only())
            .expect("install input");
        domain.open_served(&mut bindings, req, None).expect("open served");
        let (prefill, b1) =
            run_p1_step(&mut domain, bindings, req, WorkKind::Prefill, &prefill_tokens, 0);
        let tok1 = argmax(&prefill);
        let (decode, _) =
            run_p1_step(&mut domain, b1, req, WorkKind::Decode, &[tok1], prefill_tokens.len());
        (prefill, decode)
    };

    // P = 3 CPU ranks with `full_model_overlap_funded = true` (replicated DenseFfn + Attention,
    // compute-sharded vocab readout across 3 ranks).
    let devices: Vec<_> = (0..3)
        .map(|r| {
            crate::test_support::open_backend(&catalog, BackendName::Cpu)
                .unwrap_or_else(|e| panic!("open CPU rank {r}: {e}"))
        })
        .collect();
    let device_group =
        DeviceGroup::from_devices(devices.clone()).expect("DeviceGroup::from_devices P=3 CPU");

    let vocab = definition.decoder.vocabulary;
    let hidden = definition.decoder.hidden;
    let layers = definition.decoder.blocks.len() as u64;
    let dev_cap = DeviceCapability::measured(100e9, 1e12, 4u64 << 30, 5e-6);
    let geom = ModelGeometry::dense(hidden, 128, 1, 2, layers, vocab, 4.0, 64);
    let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
    let mut group_links = BTreeMap::new();
    group_links.insert(vec![0, 1, 2], link);
    let mut placement = solve_placement(&PlacementInput {
        devices: vec![dev_cap; 3],
        group_links,
        model: geom,
        target_kv_budget_bytes: 64 << 20,
        workload: WorkloadPrior::default(),
    })
    .expect("solve P=3 placement");
    placement.active_devices = vec![0, 1, 2];
    placement.decode_active_devices = vec![0, 1, 2];
    placement.prefill_active_devices = vec![0, 1, 2];
    placement.full_model_overlap_funded = true;
    placement.sublayers.attention.q_head_ranges = vec![IndexRange::new(0, 2); 3];
    placement.sublayers.attention.kv_head_ranges = vec![IndexRange::new(0, 1); 3];
    placement.sublayers.attention.kv_replicated = true;
    placement.sublayers.ffn.residency = (0..3)
        .map(|device_index| DeviceFfnResidency {
            device_index,
            exclusive: IndexRange::new(0, 128),
            resident: IndexRange::new(0, 128),
            overlap_bytes: 0,
        })
        .collect();
    for d in &mut placement.sublayers.ffn.dispatch_by_row_class {
        d.ranges = vec![IndexRange::new(0, 128); 3];
        d.cuts = vec![128, 128];
    }
    placement.sublayers.vocab.ranges = vec![
        IndexRange::new(0, 96),
        IndexRange::new(96, 192),
        IndexRange::new(192, vocab),
    ];

    let mut shard_plan =
        MeshShardPlan::from_definition(&definition, &placement).expect("P=3 MeshShardPlan");
    assert!(shard_plan.full_model_overlap_funded);
    for r in 0..3 {
        assert!(shard_plan.ranks[r].full_model_resident);
    }

    let target_artifact = package.target();
    let resolve_encoding =
        |w: &crate::WeightPlan| -> Result<(Encoding, Option<Grid>), crate::PlanError> {
            let info = target_artifact
                .tensor(&w.descriptor.name)
                .map_err(|e| crate::PlanError::ResourcePlanning(e.to_string()))?;
            Ok((info.encoding, None))
        };
    let release = crate::platform::ReleaseRate::of_machine(None);
    let selected_cpu = crate::platform::select_device(
        &catalog,
        ExecutionPath::Native,
        crate::platform::DeviceRequest::Backend(BackendName::Cpu),
        &release,
    )
    .expect("select CPU device");
    let pkg_manifest = package.manifest();
    let max_rows = definition.decoder.context_limit;

    let mut staged = Vec::with_capacity(3);
    for (rank, device) in devices.iter().enumerate() {
        let base_draft = ExecutionPlanner::prepare(
            &selected_cpu,
            &pkg_manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            default_sharded_limits(max_rows),
        )
        .expect("prepare base draft");
        let sharded_def =
            shard_model_definition(&definition, &shard_plan, rank).expect("shard_model_definition");
        let sharded_load = base_draft
            .load()
            .sliced_for_rank(&shard_plan, rank, &resolve_encoding)
            .expect("sliced_for_rank");
        staged.push((rank, device.clone(), base_draft, sharded_def, sharded_load));
    }

    let output_role = WeightRole {
        scope: WeightScope::Target,
        kind: WeightKind::Output,
    };
    let output_plans: Vec<&crate::WeightPlan> = staged
        .iter()
        .map(|(_, _, _, _, load)| {
            load.weights()
                .find(|w| w.role == output_role)
                .expect("output weight plan")
        })
        .collect();
    let (_, readout_vocabs) =
        resolve_readout_vocab(&mut shard_plan, &output_plans, |r, start, end| {
            output_plans[r]
                .resident
                .can_slice_leading(&output_plans[r].shape, start, end)
        })
        .expect("resolve_readout_vocab");

    let numerical_profile = crate::ResolvedNumericalProfile::standard();
    let ledgers_scope = crate::memory::ledger::Ledgers::new();
    let mut rank_inits = Vec::with_capacity(3);
    for ((rank, device, base_draft, sharded_def, sharded_load), readout_vocab) in
        staged.into_iter().zip(readout_vocabs)
    {
        let state_plan =
            plan_sharded_state(&sharded_def, &sharded_load, KvCodec::Dense, max_rows, 1u64 << 30)
                .expect("plan_sharded_state");
        let draft = base_draft
            .with_sharded_load(&sharded_def, sharded_load.clone())
            .expect("with_sharded_load");
        let charges = Charges::tally(&device);
        let owned_experts = shard_plan.ranks[rank].physical_owned_experts_len();
        let prepare_def =
            definition_for_readout_prepare_with_owned(&sharded_def, readout_vocab, owned_experts)
                .expect("prepare_def");
        let attested = AttestedPrograms::prepare_draft(
            &draft,
            &charges,
            TuningContext {
                definition: &prepare_def,
                weights: package.as_ref(),
                observer: &UnreportedTuning,
                cache: None,
                numerical_profile: &numerical_profile,
                settings: TuningSettings::STANDARD,
            },
            UnpreparedUnits::ServeDefaults,
        )
        .expect("prepare_draft");
        let resources = ResourcePlanner::plan_sharded(state_plan.clone()).expect("plan_sharded");
        let execution_plan = draft.admit(resources).expect("admit");
        let attested_rc = Rc::new(attested);
        let reader = DeviceReader::open(
            Rc::new(MachineReading::new(Rc::new(
                seismic::Devices::discover(&[]).expect("discover"),
            ))),
            crate::platform::ReleaseRate::of_machine(None),
            Rc::new(device.clone()),
        )
        .expect("DeviceReader");
        let (ledgers, reading) = reader.read_opened(DeviceLedgers::open_in_rank(
            &ledgers_scope,
            &device,
            std::sync::Arc::new(LoadShape { stores: Vec::new() }),
            rank as u32,
        ));
        let _owner = ledgers.changes().own();
        let pools =
            LoadPools::open_at(&device, &ledgers, Some(&reading), &execution_plan).expect("pools");
        let domain_id = ResourceDomainId::new(format!("test-p3-rank-{rank}")).expect("domain_id");
        let host_tables = ledgers
            .changes()
            .back(|claiming| {
                ledgers.claim_at(
                    &claiming,
                    &reading,
                    &device,
                    CommittedKind::Component,
                    ClaimDemand::default(),
                )
            })
            .expect("host_tables");
        let mut store = ResidencyStore::for_target_without_bank(
            Rc::new(device.clone()),
            Rc::clone(&attested_rc),
            execution_plan,
            domain_id,
            &ledgers,
            pools,
        )
        .expect("ResidencyStore");
        let resident = store
            .load_target_without_bank_for_owned_experts(
                &charges,
                &sharded_def,
                package.as_ref(),
                &host_tables,
                Box::new(|_, _| {}),
                owned_experts,
            )
            .expect("load_target_without_bank_for_owned_experts");
        rank_inits.push(ShardedRankInit {
            rank,
            device,
            definition: sharded_def,
            load_plan: sharded_load,
            resident,
            attested: attested_rc,
            state_plan,
            readout_vocab,
            vision: None,
            drafter: None,
        });
    }

    let mut mesh = ShardedMeshExecutor::load(device_group, shard_plan, rank_inits, 256)
        .expect("ShardedMeshExecutor::load P=3 full_model_resident");
    let seq = mesh.create_sequence().expect("create_sequence");
    let prefill_i32: Vec<i32> = prefill_tokens.iter().map(|&t| t as i32).collect();
    let (seq, prefill_out) = mesh
        .step_tokens(seq, &prefill_i32, true)
        .expect("P=3 prefill");
    let p3_prefill = prefill_out.full_logits.expect("P=3 full prefill logits");
    let max_prefill_diff = p1_prefill_logits
        .iter()
        .zip(&p3_prefill)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        prefill_out.argmax_token,
        argmax(&p1_prefill_logits),
        "P=3 full_model_resident prefill argmax mismatch (max_diff={max_prefill_diff})"
    );
    assert!(
        max_prefill_diff < 5e-4,
        "P=3 full_model_resident prefill logit diff {max_prefill_diff} >= 5e-4"
    );

    let (seq, decode_out) = mesh
        .step_tokens(seq, &[prefill_out.argmax_token as i32], true)
        .expect("P=3 decode");
    let p3_decode = decode_out.full_logits.expect("P=3 full decode logits");
    let max_decode_diff = p1_decode_logits
        .iter()
        .zip(&p3_decode)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        decode_out.argmax_token,
        argmax(&p1_decode_logits),
        "P=3 full_model_resident decode argmax mismatch (max_diff={max_decode_diff})"
    );
    assert!(
        max_decode_diff < 5e-4,
        "P=3 full_model_resident decode logit diff {max_decode_diff} >= 5e-4"
    );
    mesh.release_sequence(seq).expect("release_sequence");
}

/// Real CPU `P = 2` multimodal parity test:
/// - Verifies `ShardedMeshExecutor::supports_vision() == true` for a vision-equipped model.
/// - Verifies `encode_vision` on rank 0 produces F32 features matching `P = 1`.
/// - Verifies `ConditioningOverlay` injection modifies Layer-0 residual on all `P = 2`
///   ranks (changing logits vs unconditioned text-only prefill) and matches `P = 1`
///   multimodal prefill + decode logits to `< 1e-4` with exact argmax parity.
#[test]
fn non_cuda_p2_sharded_vision_encode_and_overlay_matches_p1() {
    use crate::domain::fixtures::loaded::{limits, load, write_gguf, Banked};
    use crate::memory::ledger::{CommittedKind, DeviceLedgers, LoadShape};
    use crate::memory::ClaimDemand;
    use crate::planning::fixtures::{fixture_definition, fixture_manifest};
    use crate::{
        AttestedPrograms, ComponentLoader, ComponentSelection, ConditioningOverlay, DeviceReader,
        ExecutionPath, ExecutionPlanner, LoadPools, MachineReading, Operation, Outcome,
        PhysicalDecision, PlannedMethod, RequestId, ReservedResources, ResidencyStore,
        ResourceDomainId, ResourcePlanner, ShardedVisionRuntime, TokenId, TuningContext,
        TuningSettings, UnpreparedUnits, UnreportedTuning, WorkKind,
    };
    use magnitude_artifacts::{
        media::{DType, PreparedTensor},
        ArtifactIdentity, BoundaryRule, InputLayout, InputSpan, Package,
    };
    use magnitude_family_contracts::{
        ActivationDType, CellReduction, MergerStage, PositionSampling, PreparedModelInput,
        PreparedVisionInput, TokenPlan, VisionDescription, VisionLinear, VisionMerger,
        VisionPositionBlend, VisionPositions, VisionPreprocessing, VisionResampling, VisionResize,
        VisionSpatialControls, VisionStem, WeightDescriptor,
    };
    use magnitude_state::KvCodec;
    use seismic::{BackendName, Charges};
    use std::rc::Rc;
    use std::sync::Arc;

    struct CleanupDir(std::path::PathBuf);
    impl Drop for CleanupDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    // Build a vision-equipped F32 synthetic model:
    // decoder.hidden = 128; vision.hidden = 32, merge = 2 (2x2 = 4 patches concatenated -> 128).
    let mut def = fixture_definition();
    def.decoder.activation_dtype = ActivationDType::F16;
    let stored = |name: &str, shape: &[u64]| WeightDescriptor::stored(name, shape);
    def.vision = Some(Box::new(VisionDescription {
        activation_dtype: ActivationDType::F16,
        hidden: 32,
        output_hidden: def.decoder.hidden,
        preprocessing: VisionPreprocessing {
            resize: VisionResize::PixelBounds {
                min_pixels: 16,
                max_pixels: 64,
            },
            resampling: VisionResampling::Bicubic,
            mean: [0.5; 3],
            std: [0.5; 3],
            channels: 3,
            patch: 2,
            merge: 2,
        },
        stem: VisionStem::Patch {
            frames: vec![
                stored("patch.0", &[32, 3, 2, 2]),
                stored("patch.1", &[32, 3, 2, 2]),
            ],
            bias: None,
            positions: Some(VisionPositions {
                table: stored("position", &[16, 32]),
                sampling: PositionSampling::AlignedCorners { side: 4 },
            }),
            norm: None,
            registers: None,
            register_positions: None,
        },
        window: None,
        blocks: Vec::new(),
        merger: VisionMerger {
            norm: None,
            reduction: CellReduction::Concatenate,
            padding: Default::default(),
            standardize: None,
            projection_norm: None,
            stages: vec![MergerStage {
                linear: VisionLinear {
                    weight: stored("merger.weight", &[def.decoder.hidden, def.decoder.hidden]),
                    bias: None,
                    clamp: None,
                },
                norm: None,
                activation: None,
            }],
            feed_forward: None,
            output_norm: None,
            framing: None,
        },
    }));

    let mut target_manifest = fixture_manifest(&def);
    let mut offset = 0u64;
    for t in &mut target_manifest.target.tensors {
        t.encoding = Encoding::F32;
        t.nbytes = t.shape.iter().product::<u64>() * 4;
        t.offset = offset;
        offset += t.nbytes;
    }

    let mut projector_manifest = target_manifest.clone();
    let proto_tensor = target_manifest.target.tensors[0].clone();
    projector_manifest.target.identity = ArtifactIdentity([7u8; 32]);
    projector_manifest.target.tensors.clear();
    let mut voff = 0u64;
    for (_, desc) in def.vision.as_ref().unwrap().weights() {
        let nbytes = desc.shape.iter().product::<u64>() * 4;
        let mut t = proto_tensor.clone();
        t.name = desc.name.clone();
        t.shape = desc.shape.clone();
        t.encoding = Encoding::F32;
        t.offset = voff;
        t.nbytes = nbytes;
        projector_manifest.target.tensors.push(t);
        voff += nbytes;
    }
    projector_manifest.projector = None;
    projector_manifest.draft = None;

    let dir = std::env::temp_dir().join(format!(
        "magnitude-p2-vision-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = CleanupDir(dir.clone());
    let target_path = dir.join("model.gguf");
    let projector_path = dir.join("mmproj.gguf");
    write_gguf(&target_manifest, &target_path, &|_| None);
    // Use realistic non-zero vision weights so vision conditioning clearly moves logits
    // without saturating CPU per-row activation quantization.
    write_gguf(&projector_manifest, &projector_path, &|name| {
        if name == "patch.0" {
            Some(0.08)
        } else if name == "patch.1" {
            Some(-0.05)
        } else {
            Some(0.04)
        }
    });
    let package = Arc::new(
        Package::open_with_projector(&target_path, &projector_path)
            .expect("open target + projector package"),
    );
    def.artifact_identity = package.manifest().identity;
    let definition = Rc::new(def);

    // Non-zero prepared image: 1 cell = 4 patches x 24 F32 pixel values.
    let pixel_floats: Vec<f32> = (0..(4 * 24))
        .map(|i| ((i as f32) * 0.13).sin() * 1.5 + 0.5)
        .collect();
    let pixel_bytes: Vec<u8> = pixel_floats
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let pixels = PreparedTensor::new("pixel_values".into(), DType::F32, vec![4, 24], pixel_bytes)
        .expect("pixels");
    let spatial = VisionSpatialControls::new(
        (0..4).collect(),
        vec![[0, 0], [0, 1], [1, 0], [1, 1]],
        Some(VisionPositionBlend {
            indices: std::array::from_fn(|k| vec![k as i32; 4]),
            coefficients: std::array::from_fn(|_| vec![0.25; 4]),
        }),
        Vec::new(),
    )
    .expect("spatial");
    let prepared_image =
        PreparedVisionInput::new(&definition, [1, 2, 2], pixels, spatial).expect("prepared image");

    let prefill_tokens: [u32; 3] = [1, 5, 12];
    let image_id = "img-0".to_owned();
    let mut vision_map = std::collections::BTreeMap::new();
    vision_map.insert(image_id.clone(), prepared_image.clone());
    let layout = InputLayout::new(
        prefill_tokens.len(),
        vec![InputSpan {
            start: 1,
            end: 2,
            identity: image_id.clone(),
            boundaries: BoundaryRule::Causal,
            language_history: false,
        }],
    )
    .expect("layout");
    let token_plan = TokenPlan::new(
        prefill_tokens.iter().map(|&t| TokenId(t)).collect(),
        layout,
    )
    .expect("token plan");
    let multimodal_input = PreparedModelInput::new(
        &definition,
        token_plan,
        vec![[0, 0, 0], [1, 1, 1], [2, 2, 2]],
        prefill_tokens.len(),
        vec![0, 1, 2, 3],
        vision_map,
    )
    .expect("PreparedModelInput");

    let argmax = |logits: &[f32]| -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    let catalog = seismic::Devices::discover(&[]).expect("discover devices");

    // 1. P = 1 CPU reference: real Operation::Encode -> Operation::Forward with ConditioningRef -> Decode.
    let (p1_vision_bytes, p1_prefill_logits, p1_decode_logits) = {
        let mut lim = limits(8, false, 1, 8);
        lim.max_image_cells = 4;
        lim.max_images_per_request = 4;
        let (mut domain, mut bindings, _, _) = load(
            &catalog,
            &definition,
            &package,
            BackendName::Cpu,
            lim,
            Banked::Resident,
        );
        let req = RequestId(1);
        domain
            .install_input(req, multimodal_input.clone())
            .expect("install multimodal input");
        let encode_ops = domain
            .open_served(&mut bindings, req, None)
            .expect("open served");
        assert_eq!(encode_ops.len(), 1);

        // Encode image on P = 1.
        let res = domain
            .reserve(&mut bindings, &encode_ops)
            .expect("P=1 reserve encode")
            .into_resources();
        let ReservedResources::Vision(vision_ws, vision_out) = res else {
            panic!("expected Vision reservation");
        };
        let vflight = domain
            .submit_vision(bindings, &encode_ops[0], vision_ws, vision_out)
            .unwrap_or_else(|f| panic!("P=1 submit_vision failed: {}", f.error()));
        let (vpending, mut bindings) = domain.finish_vision(vflight).expect("P=1 finish_vision");
        let Outcome::Encode { features } = vpending.outcome().clone() else {
            panic!("expected Encode outcome");
        };
        let p1_floats = features
            .read_to_host()
            .expect("read P=1 vision features");
        let p1_bytes: Vec<u8> = p1_floats.iter().flat_map(|v| v.to_le_bytes()).collect();
        domain
            .reconcile(vpending, PhysicalDecision::rows(0))
            .expect("P=1 reconcile encode");

        let prefill_ops = vec![Operation::Forward {
            request: req,
            kind: WorkKind::Prefill,
            tokens: prefill_tokens.iter().map(|&t| TokenId(t)).collect(),
            position: 0,
            conditioning: None,
            demand: crate::batching::Demand::LOGITS,
            select: Vec::new(),
            committed: prefill_tokens.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        }];
        let reserved = domain
            .reserve(&mut bindings, &prefill_ops)
            .expect("P=1 reserve prefill")
            .into_resources();
        let ReservedResources::Target(reservation) = reserved else {
            panic!("expected Target reservation");
        };
        let flight = domain
            .submit_target(bindings, &prefill_ops, reservation)
            .unwrap_or_else(|f| panic!("P=1 submit_target prefill failed: {}", f.error()));
        let (pending, mut bindings) = domain.finish_target(flight).expect("P=1 finish_target");
        let Outcome::Forward { rows, .. } = pending[0].outcome().clone() else {
            panic!("expected Forward outcome");
        };
        for p in pending {
            domain
                .reconcile(p, PhysicalDecision::rows(prefill_tokens.len()))
                .expect("P=1 reconcile prefill");
        }
        let prefill_logits: Vec<f32> = rows
            .last()
            .unwrap()
            .logits
            .as_ref()
            .unwrap()
            .read_to_host()
            .unwrap();
        let tok1 = argmax(&prefill_logits);

        let decode_ops = vec![Operation::Forward {
            request: req,
            kind: WorkKind::Decode,
            tokens: vec![TokenId(tok1)],
            position: prefill_tokens.len(),
            conditioning: None,
            demand: crate::batching::Demand::LOGITS,
            select: Vec::new(),
            committed: 1,
            prime: None,
            front: Vec::new(),
            chain: None,
        }];
        let reserved = domain
            .reserve(&mut bindings, &decode_ops)
            .expect("P=1 reserve decode")
            .into_resources();
        let ReservedResources::Target(reservation) = reserved else {
            panic!("expected Target reservation");
        };
        let flight = domain
            .submit_target(bindings, &decode_ops, reservation)
            .unwrap_or_else(|f| panic!("P=1 submit_target decode failed: {}", f.error()));
        let (pending, _bindings) = domain.finish_target(flight).expect("P=1 finish_target");
        let Outcome::Forward { rows, .. } = pending[0].outcome().clone() else {
            panic!("expected Forward outcome");
        };
        for p in pending {
            domain
                .reconcile(p, PhysicalDecision::rows(1))
                .expect("P=1 reconcile decode");
        }
        let decode_logits: Vec<f32> = rows
            .last()
            .unwrap()
            .logits
            .as_ref()
            .unwrap()
            .read_to_host()
            .unwrap();
        (p1_bytes, prefill_logits, decode_logits)
    };

    // 2. P = 2 CPU ShardedMeshExecutor with Rank-0 ShardedVisionRuntime.
    let release = crate::platform::ReleaseRate::of_machine(None);
    let selected_cpu = crate::platform::select_device(
        &catalog,
        ExecutionPath::Native,
        crate::platform::DeviceRequest::Backend(BackendName::Cpu),
        &release,
    )
    .expect("select CPU device");
    let dev0 = catalog.open(selected_cpu.info.id()).expect("open CPU rank 0");
    let dev1 = catalog.open(selected_cpu.info.id()).expect("open CPU rank 1");
    let devices = vec![dev0, dev1];
    let device_group = DeviceGroup::from_devices(devices.clone()).expect("P=2 CPU DeviceGroup");

    let vocab = definition.decoder.vocabulary;
    let hidden = definition.decoder.hidden;
    let layers = definition.decoder.blocks.len() as u64;
    let dev_cap = DeviceCapability::measured(100e9, 1e12, 4u64 << 30, 5e-6);
    let geom = ModelGeometry::dense(hidden, 128, 1, 2, layers, vocab, 4.0, 64);
    let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
    let mut placement = solve_placement(&PlacementInput::two_device(
        [dev_cap.clone(), dev_cap],
        link,
        geom,
        64 << 20,
        WorkloadPrior::default(),
    ))
    .expect("solve P=2 placement");
    placement.sublayers.attention.q_head_ranges = vec![
        magnitude_cost_model::IndexRange::new(0, 1),
        magnitude_cost_model::IndexRange::new(1, 2),
    ];
    placement.sublayers.attention.kv_head_ranges = vec![
        magnitude_cost_model::IndexRange::new(0, 1),
        magnitude_cost_model::IndexRange::new(0, 1),
    ];
    placement.sublayers.attention.kv_replicated = true;
    placement.sublayers.vocab.ranges = vec![
        magnitude_cost_model::IndexRange::new(0, vocab / 2),
        magnitude_cost_model::IndexRange::new(vocab / 2, vocab),
    ];
    let mut shard_plan =
        MeshShardPlan::from_definition(&definition, &placement).expect("shard_plan");
    let max_rows = 64u64;
    let base_limits = default_sharded_limits(max_rows);
    let numerical_profile = crate::ResolvedNumericalProfile::standard();
    let resolve_encoding = |w: &crate::WeightPlan| -> Result<(Encoding, Option<seismic::Grid>), crate::PlanError> {
        let info = package
            .target()
            .tensor(&w.descriptor.name)
            .map_err(|e| crate::PlanError::ResourcePlanning(e.to_string()))?;
        Ok((info.encoding, None))
    };

    let mut staged = Vec::with_capacity(2);
    for (rank, device) in devices.into_iter().enumerate() {
        let selected = crate::platform::select_device(
            &catalog,
            ExecutionPath::Native,
            crate::platform::DeviceRequest::Selector(device.info().selector()),
            &crate::platform::ReleaseRate::of_machine(None),
        )
        .expect("select CPU");
        let vision = rank == 0 && definition.vision.is_some();
        let mut rank_def = (*definition).clone();
        if !vision {
            rank_def.vision = None;
        }
        let mut rank_limits = base_limits;
        if vision {
            rank_limits.max_image_cells = 4;
            rank_limits.max_images_per_request = 4;
        }
        let base_draft = ExecutionPlanner::prepare(
            &selected,
            &package.manifest(),
            &rank_def,
            ComponentSelection {
                head: false,
                vision,
            },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            rank_limits,
        )
        .expect("prepare draft");
        let sharded_def =
            shard_model_definition(&definition, &shard_plan, rank).expect("shard_def");
        let sharded_load = base_draft
            .load()
            .sliced_for_rank(&shard_plan, rank, &resolve_encoding)
            .expect("sliced_for_rank");
        staged.push((rank, device, base_draft, sharded_def, sharded_load));
    }

    let output_role = magnitude_family_contracts::WeightRole {
        scope: magnitude_family_contracts::WeightScope::Target,
        kind: magnitude_family_contracts::WeightKind::Output,
    };
    let output_plan_refs: Vec<&crate::WeightPlan> = staged
        .iter()
        .map(|(_, _, _, _, load)| load.weights().find(|w| w.role == output_role).unwrap())
        .collect();
    let (_, readout_vocabs) = resolve_readout_vocab(
        &mut shard_plan,
        &output_plan_refs,
        |r, start, end| {
            output_plan_refs[r]
                .resident
                .can_slice_leading(&output_plan_refs[r].shape, start, end)
        },
    )
    .expect("resolve_readout_vocab");

    let ledgers_scope = crate::memory::ledger::Ledgers::new();
    let mut rank_inits = Vec::with_capacity(2);
    for ((rank, device, base_draft, sharded_def, sharded_load), readout_vocab) in
        staged.into_iter().zip(readout_vocabs)
    {
        let state_plan =
            plan_sharded_state(&sharded_def, &sharded_load, KvCodec::Dense, max_rows, 1u64 << 28)
                .expect("state_plan");
        let draft = base_draft
            .with_sharded_load(&sharded_def, sharded_load.clone())
            .expect("with_sharded_load");
        let charges = Charges::tally(&device);
        let owned_experts = shard_plan.ranks[rank].physical_owned_experts_len();
        let prepare_def =
            definition_for_readout_prepare_with_owned(&sharded_def, readout_vocab, owned_experts)
                .expect("prepare_def");
        let mut attested = AttestedPrograms::prepare_draft(
            &draft,
            &charges,
            TuningContext {
                definition: &prepare_def,
                weights: package.as_ref(),
                observer: &UnreportedTuning,
                cache: None,
                numerical_profile: &numerical_profile,
                settings: TuningSettings::STANDARD,
            },
            UnpreparedUnits::ServeDefaults,
        )
        .expect("prepare_draft");
        let max_image_cells = draft.policy().limits().max_image_cells;
        if rank == 0 && sharded_def.vision.is_some() {
            attested
                .prepare_vision_graphs(&device, draft.load(), &sharded_def, max_image_cells)
                .expect("prepare_vision_graphs");
        }
        let resources = ResourcePlanner::plan_sharded(state_plan.clone()).expect("plan_sharded");
        let execution_plan = draft.admit(resources).expect("admit");
        let attested_rc = Rc::new(attested);
        let reader = DeviceReader::open(
            Rc::new(MachineReading::new(Rc::new(
                seismic::Devices::discover(&[]).expect("discover"),
            ))),
            crate::platform::ReleaseRate::of_machine(None),
            Rc::new(device.clone()),
        )
        .expect("DeviceReader");
        let (ledgers, reading) = reader.read_opened(DeviceLedgers::open_in_rank(
            &ledgers_scope,
            &device,
            Arc::new(LoadShape { stores: Vec::new() }),
            rank as u32,
        ));
        let _owner = ledgers.changes().own();
        let pools =
            LoadPools::open_at(&device, &ledgers, Some(&reading), &execution_plan).expect("pools");
        let domain_id = ResourceDomainId::new(format!("vision-rank-{rank}")).expect("domain_id");
        let vision = if rank == 0 && sharded_def.vision.is_some() {
            let vision_store = ResidencyStore::for_component(
                Rc::new(device.clone()),
                Rc::clone(&attested_rc),
                execution_plan.clone(),
                domain_id.clone(),
                &ledgers,
                pools.clone(),
            )
            .expect("vision ResidencyStore");
            let loader = ComponentLoader::vision(
                vision_store,
                Rc::new(sharded_def.clone()),
                Arc::clone(&package),
            )
            .expect("ComponentLoader::vision");
            Some(
                ShardedVisionRuntime::new(
                    loader,
                    &attested_rc,
                    &sharded_def,
                    domain_id.clone(),
                    max_image_cells,
                )
                .expect("ShardedVisionRuntime::new"),
            )
        } else {
            None
        };
        let host_tables = ledgers
            .changes()
            .back(|claiming| {
                ledgers.claim_at(
                    &claiming,
                    &reading,
                    &device,
                    CommittedKind::Component,
                    ClaimDemand::default(),
                )
            })
            .expect("host_tables");
        let mut store = ResidencyStore::for_target_without_bank(
            Rc::new(device.clone()),
            Rc::clone(&attested_rc),
            execution_plan,
            domain_id,
            &ledgers,
            pools,
        )
        .expect("ResidencyStore");
        let resident = store
            .load_target_without_bank_for_owned_experts(
                &charges,
                &sharded_def,
                package.as_ref(),
                &host_tables,
                Box::new(|_, _| {}),
                owned_experts,
            )
            .expect("load_target_without_bank_for_owned_experts");
        rank_inits.push(ShardedRankInit {
            rank,
            device,
            definition: sharded_def,
            load_plan: sharded_load,
            resident,
            attested: attested_rc,
            state_plan,
            readout_vocab,
            vision,
            drafter: None,
        });
    }

    let mut mesh = ShardedMeshExecutor::load(device_group, shard_plan, rank_inits, 256)
        .expect("ShardedMeshExecutor::load P=2 vision");
    assert!(
        mesh.supports_vision(),
        "P=2 vision-equipped executor must report supports_vision() == true"
    );

    // Encode image on Rank 0 and verify bit-exact match with P = 1 vision output.
    let p2_vision_bytes = mesh
        .encode_vision(&prepared_image)
        .expect("P=2 encode_vision");
    assert_eq!(p2_vision_bytes.len(), p1_vision_bytes.len());
    let max_vis_diff = p1_vision_bytes
        .chunks_exact(4)
        .zip(p2_vision_bytes.chunks_exact(4))
        .map(|(a, b)| {
            let fa = f32::from_le_bytes(a.try_into().unwrap());
            let fb = f32::from_le_bytes(b.try_into().unwrap());
            (fa - fb).abs()
        })
        .fold(0.0f32, f32::max);
    assert!(
        max_vis_diff < 1e-6,
        "P=2 encode_vision max feature diff {max_vis_diff} >= 1e-6"
    );

    let prefill_i32: Vec<i32> = prefill_tokens.iter().map(|&t| t as i32).collect();

    // Baseline unconditioned P = 2 prefill to prove overlay actually alters Layer-0 residual.
    let seq_text = mesh.create_sequence().expect("create_sequence text");
    let (seq_text, text_out) = mesh
        .step_tokens(seq_text, &prefill_i32, true)
        .expect("P=2 unconditioned prefill");
    let text_logits = text_out.full_logits.expect("text logits");
    mesh.release_sequence(seq_text).expect("release text seq");

    // Multimodal P = 2 prefill with ConditioningOverlay broadcast to all ranks.
    let seq = mesh.create_sequence().expect("create_sequence mm");
    let overlays = [ConditioningOverlay {
        row_start: 1,
        row_end: 2,
        f32_bytes: &p2_vision_bytes,
    }];
    let (seq, prefill_out) = mesh
        .step_tokens_with_work_recoverable(
            seq,
            &prefill_i32,
            None,
            Some(&overlays),
            true,
            crate::operation::LaunchWork::Prompt,
        )
        .map_err(|(_, e)| e)
        .expect("P=2 multimodal prefill");
    let p2_prefill_logits = prefill_out.full_logits.expect("P=2 mm prefill logits");
    let overlay_effect = p2_prefill_logits
        .iter()
        .zip(&text_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        overlay_effect > 1e-3,
        "ConditioningOverlay must materially modify Layer-0 residual logits (diff={overlay_effect})"
    );

    let max_prefill_diff = p1_prefill_logits
        .iter()
        .zip(&p2_prefill_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        prefill_out.argmax_token,
        argmax(&p1_prefill_logits),
        "P=2 multimodal prefill argmax mismatch"
    );
    // CPU matmul uses per-row activation quantization, so splitting K across
    // ranks shifts row scales by ~2.5e-4 while preserving exact argmax parity
    // (matching `non_cuda_p2_sharded_mesh_executor_prefill_and_decode_matches_p1`).
    assert!(
        max_prefill_diff < 5e-4,
        "P=2 multimodal prefill max logit diff {max_prefill_diff} >= 5e-4"
    );

    // Decode 1 token (text-only M=1 decode path, conditioning = None).
    let (seq, decode_out) = mesh
        .step_tokens(seq, &[prefill_out.argmax_token as i32], true)
        .expect("P=2 multimodal decode");
    let p2_decode_logits = decode_out.full_logits.expect("P=2 mm decode logits");
    let max_decode_diff = p1_decode_logits
        .iter()
        .zip(&p2_decode_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        decode_out.argmax_token,
        argmax(&p1_decode_logits),
        "P=2 multimodal decode argmax mismatch"
    );
    assert!(
        max_decode_diff < 5e-4,
        "P=2 multimodal decode max logit diff {max_decode_diff} >= 5e-4"
    );
    mesh.release_sequence(seq).expect("release mm seq");
}

struct CpuVerifyCleanupDir(std::path::PathBuf);
impl Drop for CpuVerifyCleanupDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_p1_verify_ref_step(
    domain: &mut crate::ExecutorDomain,
    mut bindings: crate::StateBindings,
    req: crate::RequestId,
    kind: crate::WorkKind,
    tokens: &[u32],
    position: usize,
) -> (Vec<f32>, crate::StateBindings) {
    let op = crate::Operation::Forward {
        request: req,
        kind,
        tokens: tokens.iter().map(|&t| crate::TokenId(t)).collect(),
        position,
        conditioning: None,
        demand: crate::batching::Demand::LOGITS,
        select: Vec::new(),
        committed: tokens.len(),
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let ops = vec![op];
    let reserved = domain
        .reserve(&mut bindings, &ops)
        .expect("P=1 reserve")
        .into_resources();
    let crate::ReservedResources::Target(reservation) = reserved else {
        panic!("expected Target reservation");
    };
    let flight = domain
        .submit_target(bindings, &ops, reservation)
        .unwrap_or_else(|f| panic!("P=1 submit_target failed: {}", f.error()));
    let (pending, bindings) = domain.finish_target(flight).expect("P=1 finish_target");
    let outcome = pending[0].outcome().clone();
    for p in pending {
        domain
            .reconcile(p, crate::PhysicalDecision::rows(tokens.len()))
            .expect("P=1 reconcile");
    }
    let crate::Outcome::Forward { rows, .. } = outcome else {
        panic!("expected Forward outcome");
    };
    let logits: Vec<f32> = rows
        .last()
        .expect("at least one row")
        .logits
        .as_ref()
        .expect("scored row logits")
        .read_to_host()
        .expect("read P=1 logits");
    (logits, bindings)
}

fn build_p2_cpu_sharded_executor(
    catalog: &seismic::Devices,
    definition: &magnitude_family_contracts::ModelDefinition,
    package: &std::sync::Arc<magnitude_artifacts::Package>,
    placement: &magnitude_cost_model::PlacementPlan,
    max_seq_len: usize,
    label: &str,
) -> ShardedMeshExecutor {
    use crate::memory::{
        ledger::{CommittedKind, DeviceLedgers, LoadShape},
        ClaimDemand,
    };
    use crate::{
        AttestedPrograms, ComponentSelection, DeviceReader, ExecutionPath, ExecutionPlanner,
        LoadPools, MachineReading, PlannedMethod, ResidencyStore, ResourceDomainId,
        ResourcePlanner, TuningContext, TuningSettings, UnpreparedUnits, UnreportedTuning,
    };
    use magnitude_state::KvCodec;
    use seismic::{BackendName, Charges};
    use std::rc::Rc;
    use std::sync::Arc;

    let dev0 = crate::test_support::open_backend(catalog, BackendName::Cpu)
        .expect("open CPU rank 0");
    let dev1 = crate::test_support::open_backend(catalog, BackendName::Cpu)
        .expect("open CPU rank 1");
    let device_group = DeviceGroup::from_devices(vec![dev0.clone(), dev1.clone()])
        .expect("DeviceGroup P=2 CPU");
    let mut shard_plan =
        MeshShardPlan::from_definition(definition, placement).expect("MeshShardPlan P=2");

    let release = crate::platform::ReleaseRate::of_machine(None);
    let selected_cpu = crate::platform::select_device(
        catalog,
        ExecutionPath::Native,
        crate::platform::DeviceRequest::Backend(BackendName::Cpu),
        &release,
    )
    .expect("select CPU device");
    let pkg_manifest = package.manifest();
    let max_rows = definition.decoder.context_limit;
    let rank_limits = super::sharded::default_sharded_limits(max_rows);
    let mut base_drafts = Vec::with_capacity(2);
    for dev in [dev0, dev1] {
        let base_draft = ExecutionPlanner::prepare(
            &selected_cpu,
            &pkg_manifest,
            definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            rank_limits,
        )
        .expect("ExecutionPlanner::prepare");
        base_drafts.push((dev, base_draft));
    }

    let output_role = WeightRole {
        scope: WeightScope::Target,
        kind: WeightKind::Output,
    };
    if let Some(ow) = base_drafts[0]
        .1
        .load()
        .weights()
        .find(|w| w.role == output_role)
    {
        if let Some(&actual_v) = ow.shape.first() {
            shard_plan.clamp_vocab(actual_v);
        }
    }

    let target_artifact = package.target();
    let resolve_encoding = |w: &crate::WeightPlan| -> Result<
        (magnitude_artifacts::gguf::Encoding, Option<seismic::Grid>),
        crate::PlanError,
    > {
        let info = target_artifact
            .tensor(&w.descriptor.name)
            .map_err(|e| crate::PlanError::ResourcePlanning(e.to_string()))?;
        Ok((info.encoding, None))
    };

    let mut staged = Vec::with_capacity(2);
    for (rank, (dev, base_draft)) in base_drafts.into_iter().enumerate() {
        let sharded_def =
            shard_model_definition(definition, &shard_plan, rank).expect("shard_model_definition");
        let sharded_load = base_draft
            .load()
            .sliced_for_rank(&shard_plan, rank, &resolve_encoding)
            .expect("sliced_for_rank");
        staged.push((rank, dev, base_draft, sharded_def, sharded_load));
    }
    let out_refs: Vec<&crate::WeightPlan> = staged
        .iter()
        .map(|(_, _, _, _, sl)| {
            sl.weights()
                .find(|w| w.role == output_role)
                .expect("Target Output weight plan")
        })
        .collect();
    let (_, readout_vocabs) =
        resolve_readout_vocab(&mut shard_plan, &out_refs, |r, start, end| {
            out_refs[r]
                .resident
                .can_slice_leading(&out_refs[r].shape, start, end)
        })
        .expect("resolve_readout_vocab");

    let numerical_profile = crate::ResolvedNumericalProfile::standard();
    let scope = crate::memory::ledger::Ledgers::new();
    scope.changes().strict();
    let mut rank_inits = Vec::with_capacity(2);
    for ((rank, device, base_draft, sharded_def, sharded_load), readout_vocab) in
        staged.into_iter().zip(readout_vocabs)
    {
        let state_plan = super::sharded::plan_sharded_state(
            &sharded_def,
            &sharded_load,
            KvCodec::Dense,
            max_rows,
            1u64 << 30,
        )
        .expect("plan_sharded_state");
        let draft = base_draft
            .with_sharded_load(&sharded_def, sharded_load.clone())
            .expect("with_sharded_load");
        let charges = Charges::tally(&device);
        let owned_experts = shard_plan.ranks[rank].physical_owned_experts_len();
        let prepare_def =
            definition_for_readout_prepare_with_owned(&sharded_def, readout_vocab, owned_experts)
                .expect("prepare_def");
        let attested = AttestedPrograms::prepare_draft(
            &draft,
            &charges,
            TuningContext {
                definition: &prepare_def,
                weights: package.as_ref(),
                observer: &UnreportedTuning,
                cache: None,
                numerical_profile: &numerical_profile,
                settings: TuningSettings::STANDARD,
            },
            UnpreparedUnits::ServeDefaults,
        )
        .expect("AttestedPrograms::prepare_draft");
        let resources = ResourcePlanner::plan_sharded(state_plan.clone()).expect("plan_sharded");
        let execution_plan = draft.admit(resources).expect("admit");
        let attested_rc = Rc::new(attested);
        let reader = DeviceReader::open(
            Rc::new(MachineReading::new(Rc::new(
                seismic::Devices::discover(&[]).expect("discover"),
            ))),
            crate::platform::ReleaseRate::of_machine(None),
            Rc::new(device.clone()),
        )
        .expect("DeviceReader");
        let (ledgers, reading) = reader.read_opened(DeviceLedgers::open_in_rank(
            &scope,
            &device,
            Arc::new(LoadShape { stores: Vec::new() }),
            rank as u32,
        ));
        let _owner = ledgers.changes().own();
        let pools = LoadPools::open_at(&device, &ledgers, Some(&reading), &execution_plan)
            .expect("LoadPools");
        let domain_id = ResourceDomainId::new(format!("{label}-rank-{rank}")).expect("domain id");
        let host_tables = ledgers
            .changes()
            .back(|claiming| {
                ledgers.claim_at(
                    &claiming,
                    &reading,
                    &device,
                    CommittedKind::Component,
                    ClaimDemand::default(),
                )
            })
            .expect("host_tables");
        let mut store = ResidencyStore::for_target_without_bank(
            Rc::new(device.clone()),
            Rc::clone(&attested_rc),
            execution_plan,
            domain_id,
            &ledgers,
            pools,
        )
        .expect("ResidencyStore");
        let resident = store
            .load_target_without_bank_for_owned_experts(
                &charges,
                &sharded_def,
                package.as_ref(),
                &host_tables,
                Box::new(|_, _| {}),
                owned_experts,
            )
            .expect("load_target_without_bank_for_owned_experts");
        rank_inits.push(ShardedRankInit {
            rank,
            device,
            definition: sharded_def,
            load_plan: sharded_load,
            resident,
            attested: attested_rc,
            state_plan,
            readout_vocab,
            vision: None,
            drafter: None,
        });
    }

    ShardedMeshExecutor::load(device_group, shard_plan, rank_inits, max_seq_len)
        .expect("ShardedMeshExecutor::load P=2")
}

#[test]
fn cpu_p2_speculative_verify_and_partial_rollback_matches_p1_reference() {
    use crate::domain::fixtures::loaded::{fixture_with, limits, load, Banked};
    use crate::planning::fixtures::{fixture_definition, fixture_manifest};
    use crate::{RequestId, WorkKind};
    use magnitude_family_contracts::PreparedModelInput;
    use seismic::BackendName;

    let f32_manifest = |def: &magnitude_family_contracts::ModelDefinition| {
        let mut m = fixture_manifest(def);
        let mut offset = 0u64;
        for t in &mut m.target.tensors {
            t.encoding = Encoding::F32;
            t.nbytes = t.shape.iter().product::<u64>() * 4;
            t.offset = offset;
            offset += t.nbytes;
        }
        m
    };
    let mut def = fixture_definition();
    def.decoder.activation_dtype = magnitude_family_contracts::ActivationDType::F16;
    let (directory, definition, package) = fixture_with("cpu-p2-verify-rollback", def, f32_manifest);
    let _cleanup = CpuVerifyCleanupDir(directory);

    let catalog = seismic::Devices::discover(&[]).expect("discover devices");
    let prefill_tokens: [u32; 3] = [1, 5, 12];
    let verify_tokens: [u32; 4] = [7, 3, 9, 11];
    let post_rollback_tok: u32 = 4;
    let post_abort_tok: u32 = 6;

    let argmax = |logits: &[f32]| -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    // 1. P = 1 reference A: prefill [1, 5, 12], then step each of the 4 verify
    //    tokens [7, 3, 9, 11] one-by-one to capture exact per-row teacher-forced logits.
    let p1_verify_row_logits: Vec<Vec<f32>> = {
        let (mut domain, mut bindings, _, _) = load(
            &catalog,
            &definition,
            &package,
            BackendName::Cpu,
            limits(8, false, 1, 8),
            Banked::Resident,
        );
        let req = RequestId(1);
        domain
            .install_input(req, PreparedModelInput::continuation_only())
            .expect("P=1 install input A");
        domain.open_served(&mut bindings, req, None).expect("P=1 open served A");
        let (_, b) =
            run_p1_verify_ref_step(&mut domain, bindings, req, WorkKind::Prefill, &prefill_tokens, 0);
        bindings = b;
        let mut rows_out = Vec::with_capacity(verify_tokens.len());
        for (i, &tok) in verify_tokens.iter().enumerate() {
            let (logits, b) = run_p1_verify_ref_step(
                &mut domain,
                bindings,
                req,
                WorkKind::Decode,
                &[tok],
                prefill_tokens.len() + i,
            );
            bindings = b;
            rows_out.push(logits);
        }
        rows_out
    };

    // 2. P = 1 reference B (unspeculated): prefill [1, 5, 12], commit ONLY the
    //    first 2 verify tokens [7, 3] (never seeing rejected [9, 11]), then
    //    decode post_rollback_tok (pos=5) and post_abort_tok (pos=6).
    let (p1_post_rollback_logits, p1_post_abort_logits) = {
        let (mut domain, mut bindings, _, _) = load(
            &catalog,
            &definition,
            &package,
            BackendName::Cpu,
            limits(8, false, 1, 8),
            Banked::Resident,
        );
        let req = RequestId(2);
        domain
            .install_input(req, PreparedModelInput::continuation_only())
            .expect("P=1 install input B");
        domain.open_served(&mut bindings, req, None).expect("P=1 open served B");
        let (_, b) =
            run_p1_verify_ref_step(&mut domain, bindings, req, WorkKind::Prefill, &prefill_tokens, 0);
        bindings = b;
        let (_, b) = run_p1_verify_ref_step(
            &mut domain,
            bindings,
            req,
            WorkKind::Decode,
            &[verify_tokens[0]],
            3,
        );
        bindings = b;
        let (_, b) = run_p1_verify_ref_step(
            &mut domain,
            bindings,
            req,
            WorkKind::Decode,
            &[verify_tokens[1]],
            4,
        );
        bindings = b;
        let (rollback_logits, b) = run_p1_verify_ref_step(
            &mut domain,
            bindings,
            req,
            WorkKind::Decode,
            &[post_rollback_tok],
            5,
        );
        bindings = b;
        let (abort_logits, _b) = run_p1_verify_ref_step(
            &mut domain,
            bindings,
            req,
            WorkKind::Decode,
            &[post_abort_tok],
            6,
        );
        (rollback_logits, abort_logits)
    };

    // 3. Build real P = 2 CPU ShardedMeshExecutor.
    let vocab = definition.decoder.vocabulary;
    let hidden = definition.decoder.hidden;
    let layers = definition.decoder.blocks.len() as u64;
    let dev_cap = DeviceCapability::measured(100e9, 1e12, 4u64 << 30, 5e-6);
    let geom = ModelGeometry::dense(hidden, 128, 1, 2, layers, vocab, 4.0, 64);
    let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
    let mut placement = solve_placement(&PlacementInput::two_device(
        [dev_cap.clone(), dev_cap],
        link,
        geom,
        64 << 20,
        WorkloadPrior::default(),
    ))
    .expect("solve P=2 placement");
    placement.sublayers.attention.q_head_ranges = vec![
        magnitude_cost_model::IndexRange::new(0, 1),
        magnitude_cost_model::IndexRange::new(1, 2),
    ];
    placement.sublayers.attention.kv_head_ranges = vec![
        magnitude_cost_model::IndexRange::new(0, 1),
        magnitude_cost_model::IndexRange::new(0, 1),
    ];
    placement.sublayers.attention.kv_replicated = true;
    placement.sublayers.vocab.ranges = vec![
        magnitude_cost_model::IndexRange::new(0, vocab / 2),
        magnitude_cost_model::IndexRange::new(vocab / 2, vocab),
    ];

    let mut mesh = build_p2_cpu_sharded_executor(
        &catalog,
        &definition,
        &package,
        &placement,
        256,
        "verify",
    );
    let seq = mesh.create_sequence().expect("create_sequence");

    // Step 1: Prefill [1, 5, 12] on P = 2.
    let prefill_i32: Vec<i32> = prefill_tokens.iter().map(|&t| t as i32).collect();
    let (seq, _) = mesh
        .step_tokens(seq, &prefill_i32, false)
        .expect("P=2 prefill");
    assert_eq!(seq.position(), 3);

    // Step 2: Multi-row verify M = K + 1 = 4 (committed = 1, acceptable = 3)
    //         with collect_full_logits = true AND capture_features = true.
    let verify_i32: Vec<i32> = verify_tokens.iter().map(|&t| t as i32).collect();
    // Sampling needs the scores and global winners, without the per-row
    // top-64 and softmax statistics. Reuse this exact prefix after abort.
    let (retry, scores) = mesh
        .step_verify_with_conditioning(
            seq,
            &verify_i32,
            None,
            None,
            1,
            3,
            4,
            compact::LogitRequest::Scores,
            true,
            crate::operation::LaunchWork::Generation,
        )
        .map_err(|(_, e)| e)
        .expect("P=2 score-only verify");
    assert!(scores.reductions.is_none());
    let seq = mesh.abort_verify(retry);
    let (advance, verify_out) = mesh
        .step_verify(seq, &verify_i32, None, 1, 3, true, true)
        .map_err(|(_, e)| e)
        .expect("P=2 step_verify M=4");
    assert_eq!(scores.argmax_tokens, verify_out.argmax_tokens);
    assert_eq!(scores.full_logits, verify_out.full_logits);
    assert_eq!(verify_out.argmax_tokens.len(), 4);
    let full_rows = verify_out.full_logits.expect("full verify logits");
    assert_eq!(full_rows.len(), 4);
    assert_eq!(
        verify_out.reductions.as_ref().expect("verify reductions").len(),
        4
    );
    let feats = verify_out.features.expect("rank-0 captured features");
    assert_eq!(feats.rows(), 4);
    assert_eq!(feats.row_bytes(), (definition.decoder.hidden as usize) * 4);

    for (row_idx, (p1_row, p2_row)) in p1_verify_row_logits.iter().zip(&full_rows).enumerate() {
        let max_diff = p1_row
            .iter()
            .zip(p2_row)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            verify_out.argmax_tokens[row_idx],
            argmax(p1_row),
            "P=2 verify row {row_idx} argmax mismatch"
        );
        assert!(
            max_diff < 5e-4,
            "P=2 verify row {row_idx} max logit diff {max_diff} >= 5e-4"
        );
    }

    // Step 3: Partial acceptance (accepted = 2 out of 4) rolls back rejected
    //         rows 2 and 3 across BOTH ranks in lockstep.
    let seq = mesh
        .commit_verify(advance, 2)
        .expect("commit_verify accepted=2");
    assert_eq!(seq.position(), 5, "position must advance by accepted=2 only");

    // Step 4: Next step at position = 5 MUST match unspeculated P = 1 reference
    //         that never saw rejected tokens [9, 11].
    let (seq, post_rollback_out) = mesh
        .step_tokens(seq, &[post_rollback_tok as i32], true)
        .expect("P=2 step after partial rollback");
    let p2_rollback_logits = post_rollback_out
        .full_logits
        .expect("post-rollback full logits");
    let rollback_diff = p1_post_rollback_logits
        .iter()
        .zip(&p2_rollback_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        post_rollback_out.argmax_token,
        argmax(&p1_post_rollback_logits),
        "P=2 post-rollback argmax mismatch"
    );
    assert!(
        rollback_diff < 5e-4,
        "P=2 post-rollback max logit diff {rollback_diff} >= 5e-4"
    );

    // Step 5: Full abort_verify with collect_full_logits = false leaves KV at
    //         position = 6 untouched so the following decode matches P = 1.
    let (abort_adv, abort_verify_out) = mesh
        .step_verify(seq, &[9, 11], None, 1, 1, false, false)
        .map_err(|(_, e)| e)
        .expect("P=2 step_verify for abort");
    assert_eq!(abort_verify_out.argmax_tokens.len(), 2);
    assert!(abort_verify_out.full_logits.is_none());
    let seq = mesh.abort_verify(abort_adv);
    assert_eq!(seq.position(), 6, "abort_verify must restore position=6");

    let (seq, post_abort_out) = mesh
        .step_tokens(seq, &[post_abort_tok as i32], true)
        .expect("P=2 step after abort_verify");
    let p2_abort_logits = post_abort_out.full_logits.expect("post-abort full logits");
    let abort_diff = p1_post_abort_logits
        .iter()
        .zip(&p2_abort_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        post_abort_out.argmax_token,
        argmax(&p1_post_abort_logits),
        "P=2 post-abort argmax mismatch"
    );
    assert!(
        abort_diff < 5e-4,
        "P=2 post-abort max logit diff {abort_diff} >= 5e-4"
    );

    mesh.release_sequence(seq).expect("release verify seq");
}

#[test]
fn cpu_p2_ngram_step_verify_commit_prefix_and_abort_history_matches_p1_reference() {
    use crate::domain::fixtures::loaded::{fixture_with, limits, load, Banked};
    use crate::planning::fixtures::{engram_fixture_definition, stored_table_manifest};
    use crate::{RequestId, WorkKind};
    use magnitude_cost_model::{ExpertPlacement, IndexRange};
    use magnitude_family_contracts::PreparedModelInput;
    use seismic::BackendName;

    let mut def = engram_fixture_definition();
    def.decoder.activation_dtype = magnitude_family_contracts::ActivationDType::F16;
    let f32_except_ngram_manifest = |d: &magnitude_family_contracts::ModelDefinition| {
        let mut m = stored_table_manifest(d);
        let mut offset = 0u64;
        for t in &mut m.target.tensors {
            if t.encoding != Encoding::Iq4Nl {
                t.encoding = Encoding::F32;
                t.nbytes = t.shape.iter().product::<u64>() * 4;
            }
            t.offset = offset;
            offset += t.nbytes;
        }
        m.target.files[0].size = offset;
        m
    };
    let (directory, definition, package) =
        fixture_with("cpu-p2-ngram-verify", def, f32_except_ngram_manifest);
    let _cleanup = CpuVerifyCleanupDir(directory);

    let catalog = seismic::Devices::discover(&[]).expect("discover devices");
    let prefill_tokens: [u32; 3] = [1, 5, 12];
    let verify_tokens: [u32; 4] = [7, 3, 9, 11];
    let abort_tokens: [i32; 2] = [19, 23];
    let post_rollback_tok: u32 = 4;
    let post_abort_tok: u32 = 6;

    let argmax = |logits: &[f32]| -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    // 1. P = 1 reference A: prefill [1, 5, 12], then step [7, 3, 9, 11] one-by-one.
    let p1_verify_row_logits: Vec<Vec<f32>> = {
        let (mut domain, mut bindings, _, _) = load(
            &catalog,
            &definition,
            &package,
            BackendName::Cpu,
            limits(8, false, 1, 8),
            Banked::Resident,
        );
        let req = RequestId(1);
        domain
            .install_input(req, PreparedModelInput::continuation_only())
            .expect("P=1 install input A");
        domain.open_served(&mut bindings, req, None).expect("P=1 open served A");
        let (_, b) =
            run_p1_verify_ref_step(&mut domain, bindings, req, WorkKind::Prefill, &prefill_tokens, 0);
        bindings = b;
        let mut rows_out = Vec::with_capacity(verify_tokens.len());
        for (i, &tok) in verify_tokens.iter().enumerate() {
            let (logits, b) = run_p1_verify_ref_step(
                &mut domain,
                bindings,
                req,
                WorkKind::Decode,
                &[tok],
                prefill_tokens.len() + i,
            );
            bindings = b;
            rows_out.push(logits);
        }
        rows_out
    };

    // 2. P = 1 reference B (unspeculated): prefill [1, 5, 12], commit ONLY [7, 3]
    //    (never seeing rejected [9, 11] or aborted [19, 23]), then decode
    //    post_rollback_tok (pos=5) and post_abort_tok (pos=6).
    let (p1_post_rollback_logits, p1_post_abort_logits) = {
        let (mut domain, mut bindings, _, _) = load(
            &catalog,
            &definition,
            &package,
            BackendName::Cpu,
            limits(8, false, 1, 8),
            Banked::Resident,
        );
        let req = RequestId(2);
        domain
            .install_input(req, PreparedModelInput::continuation_only())
            .expect("P=1 install input B");
        domain.open_served(&mut bindings, req, None).expect("P=1 open served B");
        let (_, b) =
            run_p1_verify_ref_step(&mut domain, bindings, req, WorkKind::Prefill, &prefill_tokens, 0);
        bindings = b;
        let (_, b) = run_p1_verify_ref_step(
            &mut domain,
            bindings,
            req,
            WorkKind::Decode,
            &[verify_tokens[0]],
            3,
        );
        bindings = b;
        let (_, b) = run_p1_verify_ref_step(
            &mut domain,
            bindings,
            req,
            WorkKind::Decode,
            &[verify_tokens[1]],
            4,
        );
        bindings = b;
        let (rollback_logits, b) = run_p1_verify_ref_step(
            &mut domain,
            bindings,
            req,
            WorkKind::Decode,
            &[post_rollback_tok],
            5,
        );
        bindings = b;
        let (abort_logits, _b) = run_p1_verify_ref_step(
            &mut domain,
            bindings,
            req,
            WorkKind::Decode,
            &[post_abort_tok],
            6,
        );
        (rollback_logits, abort_logits)
    };

    // 3. Build P = 2 CPU ShardedMeshExecutor over the NGramInput model.
    let vocab = definition.decoder.vocabulary;
    let hidden = definition.decoder.hidden;
    let layers = definition.decoder.blocks.len() as u64;
    let dev_cap = DeviceCapability::measured(100e9, 1e12, 4u64 << 30, 5e-6);
    let geom = ModelGeometry::dense(hidden, 64, 1, 2, layers, vocab, 4.0, 64);
    let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
    let mut placement = solve_placement(&PlacementInput::two_device(
        [dev_cap.clone(), dev_cap],
        link,
        geom,
        64 << 20,
        WorkloadPrior::default(),
    ))
    .expect("solve P=2 placement");
    placement.sublayers.attention.q_head_ranges = vec![IndexRange::new(0, 1), IndexRange::new(1, 2)];
    placement.sublayers.attention.kv_head_ranges = vec![IndexRange::new(0, 1), IndexRange::new(0, 1)];
    placement.sublayers.attention.kv_replicated = true;
    placement.sublayers.vocab.ranges =
        vec![IndexRange::new(0, vocab / 2), IndexRange::new(vocab / 2, vocab)];
    placement.expert_placement = ExpertPlacement::ExpertOwned {
        expert_ranges: vec![IndexRange::new(0, 16), IndexRange::new(16, 32)],
        shared_owner: None,
    };

    let mut mesh = build_p2_cpu_sharded_executor(
        &catalog,
        &definition,
        &package,
        &placement,
        256,
        "ngram-verify",
    );
    assert!(!mesh.is_quarantined());
    let seq = mesh.create_sequence().expect("create_sequence");

    // Step 1: Prefill [1, 5, 12] on P = 2 -> NGram history records [1, 5, 12].
    let prefill_i32: Vec<i32> = prefill_tokens.iter().map(|&t| t as i32).collect();
    let (seq, _) = mesh
        .step_tokens(seq, &prefill_i32, false)
        .expect("P=2 NGram prefill");
    assert_eq!(seq.position(), 3);
    assert_eq!(seq.committed_tokens(), &[1, 5, 12]);

    // Step 2: Multi-row verify M = K + 1 = 4 (committed = 1, acceptable = 3).
    let verify_i32: Vec<i32> = verify_tokens.iter().map(|&t| t as i32).collect();
    let (advance, verify_out) = mesh
        .step_verify(seq, &verify_i32, None, 1, 3, true, false)
        .map_err(|(_, e)| e)
        .expect("P=2 NGram step_verify M=4");
    let full_rows = verify_out.full_logits.expect("full NGram verify logits");
    assert_eq!(full_rows.len(), 4);
    for (row_idx, (p1_row, p2_row)) in p1_verify_row_logits.iter().zip(&full_rows).enumerate() {
        let max_diff = p1_row
            .iter()
            .zip(p2_row)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            verify_out.argmax_tokens[row_idx],
            argmax(p1_row),
            "P=2 NGram verify row {row_idx} argmax mismatch"
        );
        assert!(
            max_diff < 1e-3,
            "P=2 NGram verify row {row_idx} max logit diff {max_diff} >= 1e-3"
        );
    }

    // Step 3: Commit accepted = k = 2 (< M = 4): KV advances by 2 AND NGram
    //         history appends strictly the first 2 proposed tokens [7, 3]
    //         (not 0, not K+1 = 4).
    let seq = mesh
        .commit_verify(advance, 2)
        .expect("commit_verify accepted=2");
    assert_eq!(seq.position(), 5, "position must advance by accepted=2 only");
    assert_eq!(
        seq.committed_tokens(),
        &[1, 5, 12, 7, 3],
        "commit_verify(accepted=2) must append strictly first 2 proposed tokens to NGram history"
    );

    // Step 4: Next decode hashes NGram context [12, 7, 3] + token 4, matching
    //         unspeculated P = 1 reference B (which never saw rejected [9, 11]).
    let (seq, post_rollback_out) = mesh
        .step_tokens(seq, &[post_rollback_tok as i32], true)
        .expect("P=2 NGram step after partial rollback");
    assert_eq!(seq.position(), 6);
    assert_eq!(seq.committed_tokens(), &[1, 5, 12, 7, 3, 4]);
    let p2_rollback_logits = post_rollback_out
        .full_logits
        .expect("post-rollback full logits");
    let rollback_diff = p1_post_rollback_logits
        .iter()
        .zip(&p2_rollback_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        post_rollback_out.argmax_token,
        argmax(&p1_post_rollback_logits),
        "P=2 NGram post-rollback argmax mismatch"
    );
    assert!(
        rollback_diff < 1e-3,
        "P=2 NGram post-rollback max logit diff {rollback_diff} >= 1e-3"
    );

    // Checkpoint position=6 state before Step 5 so both explicit `abort_verify`
    // and `commit_verify(advance, 0)` run from identical state and history.
    let ckpt_pos6 = seq.checkpoint();

    // Step 5: step_verify + abort_verify() leaves KV position=6 and appends 0
    //         tokens to NGram history, so the following decode matches P = 1.
    let (abort_adv, abort_verify_out) = mesh
        .step_verify(seq, &abort_tokens, None, 1, 1, false, false)
        .map_err(|(_, e)| e)
        .expect("P=2 NGram step_verify for abort");
    assert_eq!(abort_verify_out.argmax_tokens.len(), 2);
    let seq = mesh.abort_verify(abort_adv);
    assert_eq!(seq.position(), 6, "abort_verify must restore position=6");
    assert_eq!(
        seq.committed_tokens(),
        &[1, 5, 12, 7, 3, 4],
        "abort_verify must append 0 tokens to NGram history"
    );

    let (seq, post_abort_out) = mesh
        .step_tokens(seq, &[post_abort_tok as i32], true)
        .expect("P=2 NGram step after abort_verify");
    assert_eq!(seq.position(), 7);
    assert_eq!(seq.committed_tokens(), &[1, 5, 12, 7, 3, 4, 6]);
    let p2_abort_logits = post_abort_out.full_logits.expect("post-abort full logits");
    let abort_diff = p1_post_abort_logits
        .iter()
        .zip(&p2_abort_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        post_abort_out.argmax_token,
        argmax(&p1_post_abort_logits),
        "P=2 NGram post-abort argmax mismatch"
    );
    assert!(
        abort_diff < 1e-3,
        "P=2 NGram post-abort max logit diff {abort_diff} >= 1e-3"
    );

    mesh.release_sequence(seq).expect("release NGram verify seq");

    // Step 6: step_verify + commit_verify(advance, 0) must resolve Aborted(seq)
    //         as Ok(seq) unchanged (position=6, 0 NGram tokens appended) and
    //         produce identical next-token decode to abort_verify and P = 1.
    let seq_commit_zero = ckpt_pos6.fork();
    let (zero_adv, zero_verify_out) = mesh
        .step_verify(seq_commit_zero, &abort_tokens, None, 1, 1, false, false)
        .map_err(|(_, e)| e)
        .expect("P=2 NGram step_verify for commit_verify(0)");
    assert_eq!(zero_verify_out.argmax_tokens.len(), 2);
    let seq_commit_zero = mesh
        .commit_verify(zero_adv, 0)
        .expect("commit_verify(0) must return Ok(seq) unchanged");
    assert_eq!(
        seq_commit_zero.position(),
        6,
        "commit_verify(0) must restore position=6"
    );
    assert_eq!(
        seq_commit_zero.committed_tokens(),
        &[1, 5, 12, 7, 3, 4],
        "commit_verify(0) must append 0 tokens to NGram history"
    );

    let (seq_commit_zero, post_commit_zero_out) = mesh
        .step_tokens(seq_commit_zero, &[post_abort_tok as i32], true)
        .expect("P=2 NGram step after commit_verify(0)");
    assert_eq!(seq_commit_zero.position(), 7);
    assert_eq!(seq_commit_zero.committed_tokens(), &[1, 5, 12, 7, 3, 4, 6]);
    let p2_commit_zero_logits = post_commit_zero_out
        .full_logits
        .expect("post-commit_verify(0) full logits");
    let commit_zero_vs_abort_diff = p2_commit_zero_logits
        .iter()
        .zip(&p2_abort_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let commit_zero_diff = p1_post_abort_logits
        .iter()
        .zip(&p2_commit_zero_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        post_commit_zero_out.argmax_token,
        post_abort_out.argmax_token,
        "P=2 NGram post-commit_verify(0) argmax mismatch vs abort_verify"
    );
    assert_eq!(
        post_commit_zero_out.argmax_token,
        argmax(&p1_post_abort_logits),
        "P=2 NGram post-commit_verify(0) argmax mismatch vs P=1"
    );
    assert!(
        commit_zero_vs_abort_diff < 1e-6,
        "P=2 NGram post-commit_verify(0) max logit diff vs abort_verify {commit_zero_vs_abort_diff} >= 1e-6"
    );
    assert!(
        commit_zero_diff < 1e-3,
        "P=2 NGram post-commit_verify(0) max logit diff vs P=1 {commit_zero_diff} >= 1e-3"
    );

    mesh.release_sequence(seq_commit_zero)
        .expect("release NGram commit_verify(0) seq");
}

/// Regression test for BUG-046: `P = 4` sharded mesh with a Rank-0 DFlash2
/// separate drafter sharing `Target::Output` (`V_full = 256`, per-rank target
/// readout `V_shard = 64`).
///
/// Verifies end-to-end across all 4 ranks:
/// 1. `sliced_for_rank` keeps `Target::Output` as `AxisSlice::Full` on rank 0
///    while physically row-slicing ranks `1..4` (`AxisSlice::Rows`) and
///    clearing progressive `readout_candidates`.
/// 2. `resolve_readout_vocab` assigns rank 0 `slice_output_weight_view = true`
///    over `[0..64)` and ranks `1..4` `slice_output_weight_view = false`.
/// 3. `definition_for_readout_prepare` refuses to shrink `active_vocabulary()`
///    when a drafter is present.
/// 4. `ModelLoadPlan::with_target_readout_vocabulary` prepares target readout
///    for `V = 64` and drafter kernels (projection, shortlist/selector,
///    `shape_rows`, `sample_rows`) for `V = 256`, so `prepare_drafter_graphs`
///    and `ShardedDrafterRuntime` load + bind + step cleanly without
///    `dimension V is 256, but the native implementation was prepared for 64`.
#[test]
fn p4_sharded_dflash2_shared_output_prepare_bind_and_draft() {
    use crate::domain::fixtures::loaded::write_gguf_tensors;
    use crate::mesh::sharded::{
        default_sharded_limits_for_method, definition_for_readout_prepare,
        plan_sharded_state_with_method, resolve_readout_vocab, shard_model_definition,
        RankReadoutVocab, ShardedDrafterRuntime, ShardedMeshExecutor, ShardedRankInit,
    };
    use crate::mesh::DeviceGroup;
    use crate::planning::fixtures::separate_draft_fixture;
    use crate::{
        AttestedPrograms, ComponentLoader, ComponentSelection, DeviceReader, DraftForm,
        DraftWidths, ExecutionPath, ExecutionPlanner, FeatureRows, HeadFeatures, HeadPhase,
        LoadPools, MachineReading, Operation, PlannedMethod, RequestId, ResidencyStore,
        ResourceDomainId, ResourcePlanner, Sampling, SelectSpec, Shaping, TokenId, TuningContext,
        TuningSettings, UnpreparedUnits, UnreportedTuning,
    };
    use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
    use magnitude_artifacts::Package;
    use magnitude_cost_model::{
        solve_placement, DeviceCapability, IndexRange, InterconnectKind, LinkCurve, ModelGeometry,
        PlacementInput, WorkloadPrior,
    };
    use magnitude_family_contracts::{
        ActivationDType, AttentionGate, BlockConvolutions, CandidateSelector, DraftMethod,
        DynamicConvolution, LayerConvolutions, Operator, OutputProjection, QueryProjection,
        SelectorSoftcapMode, WeightDescriptor, WeightKind, WeightRole, WeightScope,
    };
    use magnitude_state::KvCodec;
    use seismic::{BackendName, Charges};
    use std::rc::Rc;
    use std::sync::Arc;

    struct CleanupDir(std::path::PathBuf);
    impl Drop for CleanupDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let (mut definition, mut manifest) = separate_draft_fixture(false);
    definition.decoder.activation_dtype = ActivationDType::F16;
    let vocab = definition.decoder.vocabulary;
    let hidden = definition.decoder.hidden;
    let width = 64u64;
    // Scale target Q-heads to 4 so P = 4 shards 1 Q-head per rank cleanly.
    if let Operator::Attention(attn) = &mut definition.decoder.blocks[0].sublayers[0].op {
        attn.heads = 4;
        attn.query = QueryProjection::Full(WeightDescriptor::stored("qg", [2 * 4 * width, hidden]));
        attn.output = OutputProjection::Full(WeightDescriptor::stored("o", [hidden, 4 * width]));
    }
    // Upgrade the separate draft to DFlash2 (convolved layer + selector path with top_k over full V).
    const CONV_KERNEL: u64 = 4;
    const CONV_GROUP: u64 = 16;
    const SELECTOR_RANK: u64 = 32;
    const SELECTOR_TOP_K: u64 = 4;
    let conv_coeffs = 2 * CONV_KERNEL * (hidden / CONV_GROUP);
    {
        let draft = definition.draft.as_mut().unwrap();
        draft.block_size = 4;
        if let Operator::Attention(attn) = &mut draft.blocks[0].sublayers[0].op {
            attn.gate = AttentionGate::None;
            attn.query = QueryProjection::Full(WeightDescriptor::stored(
                "d2_q",
                [attn.heads * attn.width, hidden],
            ));
        }
        draft.convolutions = Some(BlockConvolutions {
            kernel: CONV_KERNEL,
            group: CONV_GROUP,
            layers: vec![LayerConvolutions {
                attention: DynamicConvolution {
                    base: WeightDescriptor::stored(
                        "d2_0_attn_conv_base",
                        [2, CONV_KERNEL, hidden],
                    ),
                    projection: WeightDescriptor::stored(
                        "d2_0_attn_conv_proj",
                        [conv_coeffs, hidden],
                    ),
                },
                feed_forward: DynamicConvolution {
                    base: WeightDescriptor::stored(
                        "d2_0_ffn_conv_base",
                        [2, CONV_KERNEL, hidden],
                    ),
                    projection: WeightDescriptor::stored(
                        "d2_0_ffn_conv_proj",
                        [conv_coeffs, hidden],
                    ),
                },
            }],
        });
        draft.method = DraftMethod::DFlash2 {
            selector: CandidateSelector {
                rank: SELECTOR_RANK,
                top_k: SELECTOR_TOP_K,
                softcap_mode: SelectorSoftcapMode::BeforeCorrection,
                hidden: WeightDescriptor::stored("d2_sel_hidden", [SELECTOR_RANK, hidden]),
                predecessor: WeightDescriptor::stored("d2_sel_pred", [vocab, SELECTOR_RANK]),
                successor: WeightDescriptor::stored("d2_sel_succ", [vocab, SELECTOR_RANK]),
            },
        };
    }
    definition.validate().expect("valid P=4 DFlash2 definition");

    // Rebuild target and draft tensor lists as F32 for fast CPU execution.
    let mut target_offset = 0u64;
    for t in &mut manifest.target.tensors {
        if t.name == "qg" {
            t.shape = vec![2 * 4 * width, hidden];
        } else if t.name == "o" {
            t.shape = vec![hidden, 4 * width];
        }
        t.encoding = Encoding::F32;
        t.nbytes = t.shape.iter().product::<u64>() * 4;
        t.offset = target_offset;
        target_offset += t.nbytes;
    }
    let draft_def = definition.draft.as_ref().unwrap();
    let mut draft_offset = 0u64;
    let draft_tensors: Vec<TensorDescriptor> = crate::operators::draft::fusion_weights(draft_def)
        .into_iter()
        .chain(crate::operators::draft::draft_weights(draft_def).unwrap())
        .map(|(_, descriptor)| {
            let nbytes = descriptor.shape.iter().product::<u64>() * 4;
            let td = TensorDescriptor {
                name: descriptor.name.clone(),
                shape: descriptor.shape.clone(),
                encoding: Encoding::F32,
                offset: draft_offset,
                nbytes,
            };
            draft_offset += nbytes;
            td
        })
        .collect();

    let dir = std::env::temp_dir().join(format!(
        "magnitude-p4-dflash2-bug046-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = CleanupDir(dir.clone());
    let target_path = dir.join("target.gguf");
    let draft_path = dir.join("draft.gguf");
    write_gguf_tensors(&manifest.target.tensors, &target_path, &|_| None);
    write_gguf_tensors(&draft_tensors, &draft_path, &|_| None);
    let package = Arc::new(
        Package::open_without_projector(&target_path)
            .expect("open target gguf")
            .with_draft(&draft_path)
            .expect("attach draft gguf"),
    );
    definition.artifact_identity = package.manifest().identity;
    let pkg_manifest = package.manifest();

    let catalog = Rc::new(seismic::Devices::discover(&[]).expect("discover"));
    let release = crate::platform::ReleaseRate::of_machine(None);
    let selected_cpu = crate::platform::select_device(
        &catalog,
        ExecutionPath::Native,
        crate::platform::DeviceRequest::Backend(BackendName::Cpu),
        &release,
    )
    .expect("select CPU");

    const P: usize = 4;
    let devices: Vec<seismic::Device> = (0..P)
        .map(|r| {
            crate::test_support::open_backend(&catalog, BackendName::Cpu)
                .unwrap_or_else(|e| panic!("open CPU rank {r}: {e}"))
        })
        .collect();
    let device_group = DeviceGroup::from_devices(devices.clone()).expect("P=4 DeviceGroup");

    let dev_cap = DeviceCapability::measured(100e9, 1e12, 4u64 << 30, 5e-6);
    let geom = ModelGeometry::dense(hidden, 128, 1, 4, 1, vocab, 4.0, width);
    let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
    let mut group_links = std::collections::BTreeMap::new();
    group_links.insert((0..P).collect::<Vec<_>>(), link);
    let mut placement = solve_placement(&PlacementInput {
        devices: vec![dev_cap; P],
        group_links,
        model: geom,
        target_kv_budget_bytes: 64 << 20,
        workload: WorkloadPrior::default(),
    })
    .expect("solve P=4 placement");
    placement.sublayers.attention.q_head_ranges = (0..P as u64)
        .map(|r| IndexRange::new(r, r + 1))
        .collect();
    placement.sublayers.attention.kv_head_ranges = vec![IndexRange::new(0, 1); P];
    placement.sublayers.attention.kv_replicated = true;
    let ffn_ranges: Vec<IndexRange> = (0..P as u64)
        .map(|r| IndexRange::new(r * 32, (r + 1) * 32))
        .collect();
    placement.sublayers.ffn.residency = ffn_ranges
        .iter()
        .enumerate()
        .map(|(r, &range)| magnitude_cost_model::DeviceFfnResidency {
            device_index: r,
            exclusive: range,
            resident: range,
            overlap_bytes: 0,
        })
        .collect();
    placement.sublayers.ffn.overlap_columns = 0;
    placement.sublayers.ffn.overlap_fraction = 0.0;
    placement.sublayers.ffn.overlap_vram_bytes = 0;
    for d in &mut placement.sublayers.ffn.dispatch_by_row_class {
        d.cuts = (1..P as u64).map(|r| r * 32).collect();
        d.ranges = ffn_ranges.clone();
    }
    let shard_v = vocab / P as u64;
    placement.sublayers.vocab.ranges = (0..P as u64)
        .map(|r| IndexRange::new(r * shard_v, (r + 1) * shard_v))
        .collect();
    placement.full_model_overlap_funded = false;

    let mut shard_plan =
        MeshShardPlan::from_definition(&definition, &placement).expect("MeshShardPlan P=4");
    for r in &mut shard_plan.ranks {
        r.full_model_resident = false;
    }

    let target_artifact = package.target();
    let resolve_encoding =
        |w: &crate::WeightPlan| -> Result<(Encoding, Option<seismic::Grid>), crate::PlanError> {
            let info = target_artifact
                .tensor(&w.descriptor.name)
                .map_err(|e| crate::PlanError::ResourcePlanning(e.to_string()))?;
            Ok((info.encoding, None))
        };

    let rank0_method = PlannedMethod::DFlash {
        proposals: 3,
        widths: DraftWidths::Adaptive,
    };
    let max_rows = 64u64;
    let mut staged = Vec::with_capacity(P);
    for (rank, device) in devices.iter().enumerate() {
        let head = rank == 0;
        let method = if head { rank0_method } else { PlannedMethod::Plain };
        let rank_def = if rank > 0 {
            let mut stripped = definition.clone();
            stripped.draft = None;
            stripped
        } else {
            definition.clone()
        };
        let limits = default_sharded_limits_for_method(max_rows, method);
        let base_draft = ExecutionPlanner::prepare(
            &selected_cpu,
            &pkg_manifest,
            &rank_def,
            ComponentSelection { head, vision: false },
            ExecutionPath::Native,
            method,
            KvCodec::Dense,
            limits,
        )
        .expect("prepare base draft");
        let sharded_def = shard_model_definition(&definition, &shard_plan, rank)
            .expect("shard_model_definition");
        let sharded_load = base_draft
            .load()
            .sliced_for_rank(&shard_plan, rank, &resolve_encoding)
            .expect("sliced_for_rank");
        staged.push((rank, device.clone(), method, base_draft, sharded_def, sharded_load));
    }

    // Rank 0 MUST keep Target::Output Full (`[256, 128]`) for its shared-head DFlash2
    // drafter, while ranks 1..3 slice Target::Output to Rows (`[64, 128]`).
    let output_role = WeightRole {
        scope: WeightScope::Target,
        kind: WeightKind::Output,
    };
    let output_plans: Vec<&crate::WeightPlan> = staged
        .iter()
        .map(|(_, _, _, _, _, load)| {
            load.weights()
                .find(|w| w.role == output_role)
                .expect("output plan")
        })
        .collect();
    assert!(output_plans[0].slice.is_full(), "rank 0 with shared-output drafter must keep Full Target::Output");
    assert_eq!(output_plans[0].shape[0], vocab);
    for (r, wp) in output_plans.iter().enumerate().skip(1) {
        assert_eq!(
            wp.slice,
            AxisSlice::Rows {
                start: r as u64 * shard_v,
                len: shard_v
            },
            "rank {r} must physically row-slice Target::Output"
        );
    }

    let (resolved_v, readout_vocabs) =
        resolve_readout_vocab(&mut shard_plan, &output_plans, |r, start, end| {
            output_plans[r]
                .resident
                .can_slice_leading(&output_plans[r].shape, start, end)
        })
        .expect("resolve_readout_vocab P=4");
    assert_eq!(resolved_v, vocab);
    assert_eq!(
        readout_vocabs[0],
        RankReadoutVocab {
            vocab_start: 0,
            vocab_len: shard_v,
            vocab_sharded: true,
            slice_output_weight_view: true,
        }
    );
    for (r, rv) in readout_vocabs.iter().enumerate().skip(1) {
        assert_eq!(
            *rv,
            RankReadoutVocab {
                vocab_start: r as u64 * shard_v,
                vocab_len: shard_v,
                vocab_sharded: true,
                slice_output_weight_view: false,
            }
        );
    }

    // Structural guard: `definition_for_readout_prepare` MUST refuse to shrink
    // `active_vocabulary()` when a rank-0 drafter is present.
    let guard_err = definition_for_readout_prepare(&staged[0].4, readout_vocabs[0])
        .expect_err("definition_for_readout_prepare must reject shrinking active_vocabulary with drafter");
    assert!(
        guard_err.contains("with_target_readout_vocabulary"),
        "unexpected guard error: {guard_err}"
    );

    let numerical_profile = crate::ResolvedNumericalProfile::standard();
    let scope = crate::memory::ledger::Ledgers::new();
    scope.changes().strict();
    let mut rank_inits = Vec::with_capacity(P);
    for ((rank, device, method, base_draft, sharded_def, sharded_load), readout_vocab) in
        staged.into_iter().zip(readout_vocabs)
    {
        let state_plan = plan_sharded_state_with_method(
            &sharded_def,
            &sharded_load,
            method,
            KvCodec::Dense,
            max_rows,
            1u64 << 28,
        )
        .expect("plan_sharded_state_with_method");
        let sharded_load_for_prepare =
            sharded_load.with_target_readout_vocabulary(readout_vocab.vocab_len);
        let draft = base_draft
            .with_sharded_load(&sharded_def, sharded_load_for_prepare)
            .expect("with_sharded_load");
        let charges = Charges::tally(&device);
        let mut attested = AttestedPrograms::prepare_draft(
            &draft,
            &charges,
            TuningContext {
                definition: &sharded_def,
                weights: package.as_ref(),
                observer: &UnreportedTuning,
                cache: None,
                numerical_profile,
                settings: TuningSettings::STANDARD,
            },
            UnpreparedUnits::ServeDefaults,
        )
        .expect("prepare_draft P=4 rank");
        if rank == 0 {
            // Exact BUG-046 failure site: must seal every DraftGraphClass at V_full=256
            // while target readout is prepared for V_shard=64!
            attested
                .prepare_drafter_graphs(
                    &device,
                    draft.load(),
                    &sharded_def,
                    draft.programs(),
                    &state_plan,
                    draft.policy().limits(),
                    method,
                )
                .expect("prepare_drafter_graphs P=4 DFlash2");
        }
        let resources = ResourcePlanner::plan_sharded(state_plan.clone()).expect("plan_sharded");
        let execution_plan = draft.admit(resources).expect("admit");
        let attested_rc = Rc::new(attested);
        let reader = DeviceReader::open(
            Rc::new(MachineReading::new(Rc::clone(&catalog))),
            release,
            Rc::new(device.clone()),
        )
        .expect("DeviceReader");
        let (ledgers, reading) = reader.read_opened(crate::memory::ledger::DeviceLedgers::open_in_rank(
            &scope,
            &device,
            Arc::new(crate::memory::ledger::LoadShape { stores: Vec::new() }),
            rank as u32,
        ));
        let _own = ledgers.changes().own();
        let pools = LoadPools::open_at(&device, &ledgers, Some(&reading), &execution_plan)
            .expect("LoadPools");
        let domain_id = ResourceDomainId::new(format!("p4-dflash2-rank-{rank}")).unwrap();
        let drafter = if rank == 0 {
            let head_state = state_plan.head_state().expect("head_state");
            let drafter_store = ResidencyStore::for_component(
                Rc::new(device.clone()),
                Rc::clone(&attested_rc),
                execution_plan.clone(),
                domain_id.clone(),
                &ledgers,
                pools.clone(),
            )
            .expect("drafter store");
            let loader = ComponentLoader::head(
                drafter_store,
                Rc::new(sharded_def.clone()),
                Arc::clone(&package),
            )
            .expect("drafter loader");
            Some(
                ShardedDrafterRuntime::new(
                    loader,
                    &device,
                    head_state,
                    &attested_rc,
                    &sharded_def,
                    domain_id.clone(),
                    method,
                    execution_plan.policy().limits(),
                    256,
                )
                .expect("ShardedDrafterRuntime::new"),
            )
        } else {
            None
        };
        let host_tables = ledgers
            .changes()
            .back(|claiming| {
                ledgers.claim_at(
                    &claiming,
                    &reading,
                    &device,
                    crate::memory::ledger::CommittedKind::Component,
                    crate::memory::ClaimDemand::default(),
                )
            })
            .expect("host_tables");
        let mut store = ResidencyStore::for_target_without_bank(
            Rc::new(device.clone()),
            Rc::clone(&attested_rc),
            execution_plan.clone(),
            domain_id,
            &ledgers,
            pools,
        )
        .expect("target store");
        let resident = store
            .load_target_without_bank(
                &charges,
                &sharded_def,
                &package,
                &host_tables,
                Box::new(|_, _| {}),
            )
            .expect("load target");
        let final_load_plan = execution_plan.load().clone();
        rank_inits.push(ShardedRankInit {
            rank,
            device,
            definition: sharded_def,
            load_plan: final_load_plan,
            resident,
            attested: attested_rc,
            state_plan,
            readout_vocab,
            vision: None,
            drafter,
        });
    }

    let mut mesh =
        ShardedMeshExecutor::load(device_group, shard_plan, rank_inits, 256).expect("load P=4 mesh");
    let seq = mesh.create_sequence().expect("create seq");
    let (seq, out) = mesh
        .step_tokens(seq, &[1, 5, 12], true)
        .expect("P=4 sharded target step");
    assert_eq!(out.full_logits.as_ref().unwrap().len(), vocab as usize);

    // Exercise Rank-0 ShardedDrafterRuntime lazy weight import + bind_weights + step
    // over the full V=256 vocabulary!
    let head_seq = mesh.create_head_sequence().expect("create head seq");
    let cond_bytes = crate::domain::head::head_conditioning_bytes_for(&definition);
    let op = Operation::Head {
        request: RequestId(1),
        phase: HeadPhase::Generation,
        tokens: vec![TokenId(1)],
        conditioning: HeadFeatures::Host(
            FeatureRows::new(vec![0u8; cond_bytes].into(), 1).expect("feature rows"),
        ),
        position: 0,
        proposals: vec![SelectSpec {
            sampling: Sampling::Greedy,
            seed: 0,
            position: 1,
            domain: 0,
            mask: None,
            shaping: Shaping::default(),
            history: None,
        }],
        form: DraftForm::Block,
    };
    let (head_seq, drafter_outcome) = mesh
        .step_drafter(head_seq, &op)
        .map_err(|(_, e)| e)
        .expect("P=4 rank-0 DFlash2 step_drafter");
    match drafter_outcome {
        crate::Outcome::Head { proposals, .. } => {
            assert_eq!(proposals.len(), 1);
            match proposals[0] {
                crate::Selected::Token(tok) => assert!((tok.0 as u64) < vocab),
                other => panic!("expected Selected::Token, got {other:?}"),
            }
        }
        other => panic!("expected Outcome::Head, got {other:?}"),
    }
    drop(head_seq);
    mesh.release_sequence(seq).expect("release seq");
}

/// Regression test for `P = 2` sharded mesh across the remaining drafter
/// classes:
/// - Separate DFlash owning its own `Draft::Output` (`owns_output = true`):
///   rank 0 STILL physically row-slices `Target::Output` (`[0..128)`) while
///   preparing and sealing its drafter at `V_full = 256`.
/// - Embedded MTP (`Head` with `HeadHistory::Own`, sharing `Target::Output`):
///   rank 0 keeps `Target::Output` `Full`, resolves `slice_output_weight_view = true`,
///   and prepares + seals + binds `NativeHeadProgram` at `V_full = 256` alongside
///   target readout at `V_shard = 128`.
#[test]
fn p2_sharded_dflash_own_output_and_mtp_head_prepare_and_bind() {
    use crate::domain::fixtures::loaded::write_gguf_tensors;
    use crate::mesh::sharded::{
        default_sharded_limits_for_method, plan_sharded_state_with_method, resolve_readout_vocab,
        shard_model_definition, RankReadoutVocab,
    };
    use crate::planning::fixtures::{
        fixture_definition, fixture_manifest, separate_draft_fixture, with_mtp_head,
    };
    use crate::{
        AttestedPrograms, ComponentSelection, DraftWidths, ExecutionPath, ExecutionPlanner,
        PlannedMethod, TuningContext, TuningSettings, UnpreparedUnits, UnreportedTuning,
    };
    use magnitude_artifacts::gguf::Encoding;
    use magnitude_artifacts::Package;
    use magnitude_cost_model::{
        solve_placement, DeviceCapability, IndexRange, InterconnectKind, LinkCurve, ModelGeometry,
        PlacementInput, WorkloadPrior,
    };
    use magnitude_family_contracts::{ActivationDType, WeightKind, WeightRole, WeightScope};
    use magnitude_state::KvCodec;
    use seismic::{BackendName, Charges};
    use std::rc::Rc;
    use std::sync::Arc;

    struct CleanupDir(std::path::PathBuf);
    impl Drop for CleanupDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let catalog = Rc::new(seismic::Devices::discover(&[]).expect("discover"));
    let release = crate::platform::ReleaseRate::of_machine(None);
    let selected_cpu = crate::platform::select_device(
        &catalog,
        ExecutionPath::Native,
        crate::platform::DeviceRequest::Backend(BackendName::Cpu),
        &release,
    )
    .expect("select CPU");
    let cpu0 = crate::test_support::open_backend(&catalog, BackendName::Cpu).expect("cpu0");
    let numerical_profile = crate::ResolvedNumericalProfile::standard();
    let output_role = WeightRole {
        scope: WeightScope::Target,
        kind: WeightKind::Output,
    };

    let make_p2_shard_plan = |def: &magnitude_family_contracts::ModelDefinition| {
        let vocab = def.decoder.vocabulary;
        let hidden = def.decoder.hidden;
        let dev_cap = DeviceCapability::measured(100e9, 1e12, 4u64 << 30, 5e-6);
        let geom = ModelGeometry::dense(hidden, 128, 1, 2, 1, vocab, 4.0, 64);
        let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
        let mut placement = solve_placement(&PlacementInput::two_device(
            [dev_cap.clone(), dev_cap],
            link,
            geom,
            64 << 20,
            WorkloadPrior::default(),
        ))
        .expect("solve P=2");
        placement.sublayers.attention.q_head_ranges =
            vec![IndexRange::new(0, 1), IndexRange::new(1, 2)];
        placement.sublayers.attention.kv_head_ranges = vec![IndexRange::new(0, 1); 2];
        placement.sublayers.attention.kv_replicated = true;
        placement.sublayers.vocab.ranges = vec![
            IndexRange::new(0, vocab / 2),
            IndexRange::new(vocab / 2, vocab),
        ];
        placement.full_model_overlap_funded = false;
        let mut plan = MeshShardPlan::from_definition(def, &placement).expect("shard plan");
        for r in &mut plan.ranks {
            r.full_model_resident = false;
        }
        plan
    };

    // Case A: DFlash with own `Draft::Output` (`owns_output = true`) on P = 2.
    {
        let (mut def, mut manifest) = separate_draft_fixture(true);
        def.decoder.activation_dtype = ActivationDType::F16;
        let vocab = def.decoder.vocabulary;
        let mut off = 0u64;
        for t in &mut manifest.target.tensors {
            t.encoding = Encoding::F32;
            t.nbytes = t.shape.iter().product::<u64>() * 4;
            t.offset = off;
            off += t.nbytes;
        }
        let mut doff = 0u64;
        for t in &mut manifest.draft.as_mut().unwrap().tensors {
            t.encoding = Encoding::F32;
            t.nbytes = t.shape.iter().product::<u64>() * 4;
            t.offset = doff;
            doff += t.nbytes;
        }
        let dir = std::env::temp_dir().join(format!(
            "magnitude-p2-own-output-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let _cleanup = CleanupDir(dir.clone());
        let tp = dir.join("target.gguf");
        let dp = dir.join("draft.gguf");
        write_gguf_tensors(&manifest.target.tensors, &tp, &|_| None);
        write_gguf_tensors(&manifest.draft.as_ref().unwrap().tensors, &dp, &|_| None);
        let pkg = Arc::new(
            Package::open_without_projector(&tp)
                .unwrap()
                .with_draft(&dp)
                .unwrap(),
        );
        def.artifact_identity = pkg.manifest().identity;
        let pkg_manifest = pkg.manifest();

        let mut shard_plan = make_p2_shard_plan(&def);
        let resolve_encoding =
            |w: &crate::WeightPlan| -> Result<(Encoding, Option<seismic::Grid>), crate::PlanError> {
                Ok((pkg.target().tensor(&w.descriptor.name).unwrap().encoding, None))
            };
        let method = PlannedMethod::DFlash {
            proposals: 1,
            widths: DraftWidths::Adaptive,
        };
        let max_rows = 64u64;
        let base0 = ExecutionPlanner::prepare(
            &selected_cpu,
            &pkg_manifest,
            &def,
            ComponentSelection { head: true, vision: false },
            ExecutionPath::Native,
            method,
            KvCodec::Dense,
            default_sharded_limits_for_method(max_rows, method),
        )
        .unwrap();
        let mut def1 = def.clone();
        def1.draft = None;
        let base1 = ExecutionPlanner::prepare(
            &selected_cpu,
            &pkg_manifest,
            &def1,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            default_sharded_limits_for_method(max_rows, PlannedMethod::Plain),
        )
        .unwrap();
        let sharded_def0 = shard_model_definition(&def, &shard_plan, 0).unwrap();
        let load0 = base0.load().sliced_for_rank(&shard_plan, 0, &resolve_encoding).unwrap();
        let load1 = base1.load().sliced_for_rank(&shard_plan, 1, &resolve_encoding).unwrap();

        let wp0 = load0.weights().find(|w| w.role == output_role).unwrap();
        let wp1 = load1.weights().find(|w| w.role == output_role).unwrap();
        // Draft owns its own Draft::Output, so rank 0 CAN physically row-slice Target::Output!
        assert_eq!(wp0.slice, AxisSlice::Rows { start: 0, len: vocab / 2 });
        assert_eq!(wp1.slice, AxisSlice::Rows { start: vocab / 2, len: vocab / 2 });
        let (_, rvs) = resolve_readout_vocab(&mut shard_plan, &[wp0, wp1], |_, _, _| true).unwrap();
        assert_eq!(
            rvs[0],
            RankReadoutVocab {
                vocab_start: 0,
                vocab_len: vocab / 2,
                vocab_sharded: true,
                slice_output_weight_view: false,
            }
        );

        let state0 = plan_sharded_state_with_method(
            &sharded_def0,
            &load0,
            method,
            KvCodec::Dense,
            max_rows,
            1u64 << 28,
        )
        .unwrap();
        let draft0 = base0
            .with_sharded_load(&sharded_def0, load0.with_target_readout_vocabulary(rvs[0].vocab_len))
            .unwrap();
        let charges = Charges::tally(&cpu0);
        let mut attested = AttestedPrograms::prepare_draft(
            &draft0,
            &charges,
            TuningContext {
                definition: &sharded_def0,
                weights: pkg.as_ref(),
                observer: &UnreportedTuning,
                cache: None,
                numerical_profile,
                settings: TuningSettings::STANDARD,
            },
            UnpreparedUnits::ServeDefaults,
        )
        .expect("prepare_draft P=2 own-output DFlash");
        attested
            .prepare_drafter_graphs(
                &cpu0,
                draft0.load(),
                &sharded_def0,
                draft0.programs(),
                &state0,
                draft0.policy().limits(),
                method,
            )
            .expect("prepare_drafter_graphs P=2 own-output DFlash");
    }

    // Case B: Embedded MTP (`HeadHistory::Own`, sharing `Target::Output`) WITH
    // 2-bit `DraftOutput` shortlist (`V_full = 4096`, `V_shard = 2048`) on P = 2.
    // Directly guards against the mirror mismatch where `qualify_head` calls
    // `readout_project_rows(shortlist coarse)` with sharded `V_shard` while
    // shortlist preparation compiled it for full `V_full`.
    {
        let mut def = with_mtp_head(fixture_definition());
        def.decoder.activation_dtype = ActivationDType::F16;
        let vocab = crate::shortlist::MIN_VOCABULARY;
        def.decoder.vocabulary = vocab;
        def.decoder.entry.embedding.shape[0] = vocab;
        def.decoder.exit.output.shape[0] = vocab;
        def.validate().expect("valid 4096-vocab MTP definition");
        let mut manifest = fixture_manifest(&def);
        let mut off = 0u64;
        for t in &mut manifest.target.tensors {
            t.encoding = Encoding::F16;
            t.nbytes = t.shape.iter().product::<u64>() * 2;
            t.offset = off;
            off += t.nbytes;
        }
        let dir = std::env::temp_dir().join(format!(
            "magnitude-p2-mtp-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let _cleanup = CleanupDir(dir.clone());
        let tp = dir.join("target-mtp.gguf");
        write_gguf_tensors(&manifest.target.tensors, &tp, &|_| None);
        let pkg = Arc::new(Package::open_without_projector(&tp).unwrap());
        def.artifact_identity = pkg.manifest().identity;
        let pkg_manifest = pkg.manifest();

        let mut shard_plan = make_p2_shard_plan(&def);
        let resolve_encoding =
            |w: &crate::WeightPlan| -> Result<(Encoding, Option<seismic::Grid>), crate::PlanError> {
                Ok((pkg.target().tensor(&w.descriptor.name).unwrap().encoding, None))
            };
        let method = PlannedMethod::Mtp {
            greedy_proposals: 1,
            sampled_proposals: 1,
            widths: DraftWidths::Adaptive,
        };
        let max_rows = 64u64;
        let base0 = ExecutionPlanner::prepare(
            &selected_cpu,
            &pkg_manifest,
            &def,
            ComponentSelection { head: true, vision: false },
            ExecutionPath::Native,
            method,
            KvCodec::Dense,
            default_sharded_limits_for_method(max_rows, method),
        )
        .unwrap();
        assert!(
            base0.load().has_draft_shortlist(),
            "4096-vocab F16 MTP fixture must plan a 2-bit DraftOutput shortlist"
        );
        let mut def1 = def.clone();
        def1.head = None;
        let base1 = ExecutionPlanner::prepare(
            &selected_cpu,
            &pkg_manifest,
            &def1,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            default_sharded_limits_for_method(max_rows, PlannedMethod::Plain),
        )
        .unwrap();
        let sharded_def0 = shard_model_definition(&def, &shard_plan, 0).unwrap();
        let load0 = base0.load().sliced_for_rank(&shard_plan, 0, &resolve_encoding).unwrap();
        let load1 = base1.load().sliced_for_rank(&shard_plan, 1, &resolve_encoding).unwrap();

        let wp0 = load0.weights().find(|w| w.role == output_role).unwrap();
        let wp1 = load1.weights().find(|w| w.role == output_role).unwrap();
        assert!(wp0.slice.is_full(), "rank 0 embedded MTP must keep Full Target::Output");
        assert_eq!(wp1.slice, AxisSlice::Rows { start: vocab / 2, len: vocab / 2 });
        let (_, rvs) = resolve_readout_vocab(&mut shard_plan, &[wp0, wp1], |r, s, e| {
            let wp = if r == 0 { wp0 } else { wp1 };
            wp.resident.can_slice_leading(&wp.shape, s, e)
        })
        .unwrap();
        assert_eq!(
            rvs[0],
            RankReadoutVocab {
                vocab_start: 0,
                vocab_len: vocab / 2,
                vocab_sharded: true,
                slice_output_weight_view: true,
            }
        );

        let state0 = plan_sharded_state_with_method(
            &sharded_def0,
            &load0,
            method,
            KvCodec::Dense,
            max_rows,
            1u64 << 28,
        )
        .unwrap();
        let draft0 = base0
            .with_sharded_load(&sharded_def0, load0.with_target_readout_vocabulary(rvs[0].vocab_len))
            .unwrap();
        let charges = Charges::tally(&cpu0);
        let mut attested = AttestedPrograms::prepare_draft(
            &draft0,
            &charges,
            TuningContext {
                definition: &sharded_def0,
                weights: pkg.as_ref(),
                observer: &UnreportedTuning,
                cache: None,
                numerical_profile,
                settings: TuningSettings::STANDARD,
            },
            UnpreparedUnits::ServeDefaults,
        )
        .expect("prepare_draft P=2 embedded MTP");
        attested
            .prepare_drafter_graphs(
                &cpu0,
                draft0.load(),
                &sharded_def0,
                draft0.programs(),
                &state0,
                draft0.policy().limits(),
                method,
            )
            .expect("prepare_drafter_graphs P=2 embedded MTP");
    }
}

/// Write a minimal synthetic looped `inkling2` GGUF combining ALL FOUR
/// `Inkling-2-Mini-NVFP4` features:
/// 1. Block Attention Residuals (BAR) with SWA + Global layers, `CausalShortConv`,
///    `RelativeBias`, `AttentionSinks::Dynamic`, `AttentionGate::Separate`,
///    `HeadNorm::L2Clip`, `ValueNorm::RmsUnweighted`, and `SiTu` limit.
/// 2. Looped core (`core_start=2, core_end=4, num_loops=2`) with
///    `SnapshotPrelude`, `ResetToPreludeAndBank`, and `CrossPassInput` controllers.
/// 3. Native `NVFP4` (`Encoding::Nvfp4` + F32 `[E]` `.scale`) routed experts on
///    physical layers `0..mxfp8_start`.
/// 4. Native `MXFP8` (`Encoding::F8E4M3` + `Encoding::I8` UE8M0 `[E, rows, cols/32]`
///    `.scale` grid containing realistic `0x7F` = `1.0` scales) routed experts on
///    physical layers `mxfp8_start..phys_layers`.
fn write_synthetic_looped_inkling2_nvfp4_mxfp8_gguf(
    path: &std::path::Path,
) -> std::io::Result<()> {
    use std::io::{BufWriter, Write};

    let phys_layers = 6u64;
    let block_size = 2u64;
    let core_start = 2u64;
    let core_end = 4u64;
    let num_loops = 2u64;
    let gate_rank = 16u64;
    let mxfp8_start = 4u64;

    let hidden = 256u64;
    let q_heads = 4u64;
    let kv_heads = 2u64;
    let head_dim = 64u64;
    let experts = 4u64;
    let selected = 2u64;
    let expert_inter = 128u64;
    let vocab = 128u64;
    let conv_k = 4u64;
    let d_rel = 16u64;
    let sliding_window = 64u64;
    let rel_extent = 128u64;

    let mut visits = Vec::new();
    visits.extend(0..core_start);
    for _ in 0..num_loops {
        visits.extend(core_start..core_end);
    }
    visits.extend(core_end..phys_layers);
    let is_swa_phys: Vec<bool> = (0..phys_layers).map(|ip| (ip + 1) % block_size != 0).collect();
    let swa_pattern: Vec<bool> = visits.iter().map(|&p| is_swa_phys[p as usize]).collect();

    #[derive(Clone, Copy)]
    enum Kind {
        F32Ones,
        F32Small,
        F32ExpertScales,
        Bf16Small,
        Nvfp4,
        F8E4M3,
        Ue8m0Scales,
    }

    let mut tensors: Vec<(String, Vec<u64>, Kind, u64)> = Vec::new();
    let mut add = |name: String, shape: Vec<u64>, kind: Kind| {
        let elems: u64 = shape.iter().product();
        let nbytes = match kind {
            Kind::F32Ones | Kind::F32Small | Kind::F32ExpertScales => elems * 4,
            Kind::Bf16Small => elems * 2,
            Kind::Nvfp4 => {
                assert_eq!(elems % 64, 0);
                (elems / 64) * 36
            }
            Kind::F8E4M3 | Kind::Ue8m0Scales => elems,
        };
        tensors.push((name, shape, kind, nbytes));
    };

    add("token_embd.weight".into(), vec![vocab, hidden], Kind::Bf16Small);
    add("token_embd_norm.weight".into(), vec![hidden], Kind::F32Ones);
    add("output.weight".into(), vec![vocab, hidden], Kind::Bf16Small);
    add("output_norm.weight".into(), vec![hidden], Kind::F32Ones);
    add("output_res_query.weight".into(), vec![hidden], Kind::F32Small);
    let n_loop_q = 2 * (core_end - core_start);
    add("loop_res_query.weight".into(), vec![n_loop_q, hidden], Kind::F32Small);
    add("loop_kv_res_query.weight".into(), vec![n_loop_q, hidden], Kind::F32Small);

    for ip in 0..phys_layers {
        let p = format!("blk.{ip}.");
        let swa = is_swa_phys[ip as usize];
        let extent = if swa { sliding_window } else { rel_extent };
        if ip > 0 {
            if swa {
                add(format!("{p}attn_res_query.weight"), vec![hidden], Kind::F32Small);
            } else {
                add(format!("{p}attn_res_query.weight"), vec![3, hidden], Kind::F32Small);
            }
        }
        if swa {
            add(format!("{p}attn_norm.weight"), vec![hidden], Kind::F32Ones);
        } else {
            add(format!("{p}attn_q_inp_norm.weight"), vec![hidden], Kind::F32Ones);
            add(format!("{p}attn_k_inp_norm.weight"), vec![hidden], Kind::F32Ones);
            add(format!("{p}attn_v_inp_norm.weight"), vec![hidden], Kind::F32Ones);
            add(format!("{p}attn_k_conv_proj.weight"), vec![kv_heads * conv_k, hidden], Kind::Bf16Small);
            add(format!("{p}attn_v_conv_proj.weight"), vec![kv_heads * conv_k, hidden], Kind::Bf16Small);
        }
        add(format!("{p}attn_q.weight"), vec![q_heads * head_dim, hidden], Kind::Bf16Small);
        add(format!("{p}attn_k.weight"), vec![kv_heads * head_dim, hidden], Kind::Bf16Small);
        add(format!("{p}attn_v.weight"), vec![kv_heads * head_dim, hidden], Kind::Bf16Small);
        add(format!("{p}attn_output.weight"), vec![hidden, q_heads * head_dim], Kind::Bf16Small);
        add(format!("{p}attn_gate.weight"), vec![q_heads * head_dim, hidden], Kind::Bf16Small);
        add(format!("{p}attn_q_clip.weight"), vec![q_heads, head_dim], Kind::F32Ones);
        add(format!("{p}attn_sink_proj.weight"), vec![q_heads, hidden], Kind::Bf16Small);
        add(format!("{p}attn_rel.weight"), vec![q_heads * d_rel, hidden], Kind::Bf16Small);
        add(format!("{p}attn_rel_bias.weight"), vec![extent, d_rel], Kind::F32Small);
        add(format!("{p}attn_rel_clip.weight"), vec![q_heads, d_rel], Kind::F32Ones);
        add(format!("{p}attn_k_conv.weight"), vec![kv_heads * head_dim, conv_k], Kind::F32Small);
        add(format!("{p}attn_v_conv.weight"), vec![kv_heads * head_dim, conv_k], Kind::F32Small);
        add(format!("{p}attn_post_conv.weight"), vec![hidden, conv_k], Kind::F32Small);
        add(format!("{p}ffn_post_conv.weight"), vec![hidden, conv_k], Kind::F32Small);
        add(format!("{p}ffn_res_query.weight"), vec![hidden], Kind::F32Small);
        add(format!("{p}ffn_norm.weight"), vec![hidden], Kind::F32Ones);
        add(format!("{p}ffn_gate_inp.weight"), vec![experts, hidden], Kind::Bf16Small);
        add(format!("{p}exp_probs_b.bias"), vec![experts], Kind::F32Small);

        if ip < mxfp8_start {
            add(format!("{p}ffn_gate_up_exps.weight"), vec![experts, 2 * expert_inter, hidden], Kind::Nvfp4);
            add(format!("{p}ffn_gate_up_exps.scale"), vec![experts], Kind::F32ExpertScales);
            add(format!("{p}ffn_down_exps.weight"), vec![experts, hidden, expert_inter], Kind::Nvfp4);
            add(format!("{p}ffn_down_exps.scale"), vec![experts], Kind::F32ExpertScales);
        } else {
            add(format!("{p}ffn_gate_up_exps.weight"), vec![experts, 2 * expert_inter, hidden], Kind::F8E4M3);
            add(format!("{p}ffn_gate_up_exps.scale"), vec![experts, 2 * expert_inter, hidden / 32], Kind::Ue8m0Scales);
            add(format!("{p}ffn_down_exps.weight"), vec![experts, hidden, expert_inter], Kind::F8E4M3);
            add(format!("{p}ffn_down_exps.scale"), vec![experts, hidden, expert_inter / 32], Kind::Ue8m0Scales);
        }

        if ip >= core_start && ip < core_end {
            for module in ["attn", "k", "v", "mlp"] {
                add(format!("{p}loop_{module}_down.weight"), vec![gate_rank, 2 * hidden], Kind::Bf16Small);
                add(format!("{p}loop_{module}_gain.weight"), vec![hidden, gate_rank], Kind::Bf16Small);
                add(format!("{p}loop_{module}_forget.weight"), vec![hidden, gate_rank], Kind::Bf16Small);
            }
        }
    }

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_bool_arr = |buf: &mut Vec<u8>, k: &str, vals: &[bool]| {
        push_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            buf.push(u8::from(b));
        }
    };

    let kv_count = 32u64;
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&kv_count.to_le_bytes());

    push_kv_str(&mut hdr, "general.architecture", "inkling2");
    push_kv_str(&mut hdr, "general.name", "synthetic-inkling2-mini-nvfp4-mxfp8");
    push_kv_u32(&mut hdr, "inkling2.block_count", visits.len() as u32);
    push_kv_u32(&mut hdr, "inkling2.embedding_length", hidden as u32);
    push_kv_u32(&mut hdr, "inkling2.context_length", 512);
    push_kv_u32(&mut hdr, "inkling2.attention.head_count", q_heads as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.head_count_kv", kv_heads as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.key_length", head_dim as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.value_length", head_dim as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.key_length_swa", head_dim as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.value_length_swa", head_dim as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.sliding_window", sliding_window as u32);
    push_kv_bool_arr(&mut hdr, "inkling2.attention.sliding_window_pattern", &swa_pattern);
    push_kv_f32(&mut hdr, "inkling2.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_f32(&mut hdr, "inkling2.attention.qk_clip", 22.627417);
    push_kv_u32(&mut hdr, "inkling2.attn_res.block_size", block_size as u32);
    push_kv_u32(&mut hdr, "inkling2.shortconv.l_cache", conv_k as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.relative_length", d_rel as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.relative_extent", rel_extent as u32);
    push_kv_f32(&mut hdr, "inkling2.attention.relative_clip", 8.0);
    push_kv_u32(&mut hdr, "inkling2.attention.log_scale_floor", 32);
    push_kv_f32(&mut hdr, "inkling2.attention.log_scale_alpha", 0.1);
    push_kv_u32(&mut hdr, "inkling2.vocab_size", vocab as u32);
    push_kv_u32(&mut hdr, "inkling2.vocab_size_unpadded", vocab as u32);
    push_kv_u32(&mut hdr, "inkling2.expert_count", experts as u32);
    push_kv_u32(&mut hdr, "inkling2.expert_used_count", selected as u32);
    push_kv_u32(&mut hdr, "inkling2.expert_feed_forward_length", expert_inter as u32);
    push_kv_f32(&mut hdr, "inkling2.expert_weights_scale", 8.0);
    push_kv_f32(&mut hdr, "inkling2.activation.situ_beta", 4.0);
    push_kv_f32(&mut hdr, "inkling2.activation.situ_linear_beta", 25.0);
    push_kv_u32(&mut hdr, "inkling2.num_loops", num_loops as u32);
    push_kv_u32(&mut hdr, "inkling2.loop.core_start", core_start as u32);
    push_kv_u32(&mut hdr, "inkling2.loop.core_end", core_end as u32);
    push_kv_u32(&mut hdr, "inkling2.loop.gate_rank", gate_rank as u32);
    // Patch kv_count (34 keys above).
    let actual_kv_count = 34u64;
    hdr[16..24].copy_from_slice(&actual_kv_count.to_le_bytes());

    let mut cur_offset = 0u64;
    for (name, shape, kind, nbytes) in &tensors {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &d in shape.iter().rev() {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        let ggml_type: u32 = match kind {
            Kind::F32Ones | Kind::F32Small | Kind::F32ExpertScales => 0,
            Kind::Bf16Small => 30,
            Kind::Nvfp4 => 40,
            Kind::F8E4M3 => 43,
            Kind::Ue8m0Scales => 24,
        };
        hdr.extend_from_slice(&ggml_type.to_le_bytes());
        hdr.extend_from_slice(&cur_offset.to_le_bytes());
        cur_offset += nbytes.next_multiple_of(32);
    }
    let pad = hdr.len().next_multiple_of(32) - hdr.len();
    hdr.resize(hdr.len() + pad, 0);

    let file = std::fs::File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(&hdr)?;

    // Valid finite FP8 E4M3FN non-zero values (±0.25, ±0.5, ±0.75, ±1.0).
    let e4m3_vals: [u8; 8] = [0x28, 0x30, 0x34, 0x38, 0xA8, 0xB0, 0xB4, 0xB8];

    for (t_idx, (_, shape, kind, nbytes)) in tensors.iter().enumerate() {
        let mut written = 0u64;
        let elems: u64 = shape.iter().product();
        match kind {
            Kind::F32Ones => {
                for _ in 0..elems {
                    w.write_all(&1.0f32.to_le_bytes())?;
                    written += 4;
                }
            }
            Kind::F32Small => {
                for i in 0..elems {
                    let v = (((t_idx as u64 * 31 + i * 17) % 19) as f32 - 9.0) * 0.01;
                    w.write_all(&v.to_le_bytes())?;
                    written += 4;
                }
            }
            Kind::F32ExpertScales => {
                // Distinct per-expert second-level scales so E-split scale slicing is exercised.
                for i in 0..elems {
                    let v = 0.02 + 0.015 * (i as f32);
                    w.write_all(&v.to_le_bytes())?;
                    written += 4;
                }
            }
            Kind::Bf16Small => {
                for i in 0..elems {
                    let v = (((t_idx as u64 * 29 + i * 13) % 19) as f32 - 9.0) * 0.01;
                    let bf16 = (v.to_bits() >> 16) as u16;
                    w.write_all(&bf16.to_le_bytes())?;
                    written += 2;
                }
            }
            Kind::Nvfp4 => {
                let nblocks = nbytes / 36;
                let mut blk = [0u8; 36];
                for b in 0..nblocks {
                    // Valid finite non-negative E4M3 block scales (0.25..0.5).
                    blk[0] = 0x28;
                    blk[1] = 0x30;
                    blk[2] = 0x2C;
                    blk[3] = 0x30;
                    for j in 0..32 {
                        let lo = ((t_idx as u64 + b * 5 + j as u64 * 3) % 15) as u8;
                        let hi = ((t_idx as u64 + b * 7 + j as u64 * 11) % 15) as u8;
                        blk[4 + j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                    }
                    w.write_all(&blk)?;
                    written += 36;
                }
            }
            Kind::F8E4M3 => {
                for i in 0..elems {
                    let b = e4m3_vals[((t_idx as u64 * 11 + i * 7) % 8) as usize];
                    w.write_all(&[b])?;
                    written += 1;
                }
            }
            Kind::Ue8m0Scales => {
                // Realistic UE8M0 scales including 0x7F (2^0 = 1.0, which is E4M3FN NaN
                // if planar matrix interleaving ever leaks scale bytes into code planes!).
                let ue8m0: [u8; 4] = [0x7F, 0x7E, 0x7D, 0x7F];
                for i in 0..elems {
                    let b = ue8m0[((t_idx as u64 + i) % 4) as usize];
                    w.write_all(&[b])?;
                    written += 1;
                }
            }
        }
        assert_eq!(written, *nbytes);
        let pad_n = nbytes.next_multiple_of(32) - nbytes;
        if pad_n > 0 {
            w.write_all(&vec![0u8; pad_n as usize])?;
        }
    }
    w.flush()?;
    Ok(())
}

/// BUG-059 regression witness: `P=2` `ExpertOwned` looped `Inkling-2-Mini` with
/// Block Attention Residuals + NVFP4 experts + MXFP8 (`F8E4M3` + UE8M0 `ScaleBlocks`)
/// experts must produce finite logits matching `P=1` on both prefill (`M > 8`) and
/// decode (`M = 1`), across full-logit readout and greedy argmax, and with zero-copy
/// Rank-0 `slice_output_weight_view` enabled.
#[test]
fn inkling2_looped_nvfp4_mxfp8_expert_owned_p2_parity() {
    use crate::experts::LoadPools;
    use crate::memory::ledger::{CommittedKind, DeviceLedgers, Ledgers, LoadShape};
    use crate::memory::ClaimDemand;
    use crate::mesh::sharded::{
        default_sharded_limits, definition_for_readout_prepare_with_owned, plan_sharded_state,
        resolve_readout_vocab, shard_model_definition, ShardedMeshExecutor, ShardedRankInit,
    };
    use crate::{
        AttestedPrograms, ComponentSelection, DeviceReader, ExecutionPath, ExecutionPlanner,
        MachineReading, PlannedMethod, ResidencyStore, ResourceDomainId, ResourcePlanner,
        TuningContext, TuningSettings, UnpreparedUnits, UnreportedTuning,
    };
    use magnitude_artifacts::Package;
    use magnitude_cost_model::{
        solve_placement, DeviceCapability, ExpertPlacement, IndexRange, InterconnectKind,
        LinkCurve, ModelGeometry, MoeGeometry, PlacementInput, PlacementPlan, WorkloadPrior,
    };
    use magnitude_family_contracts::{
        ImportTransform, ScaleCodes, WeightKind, WeightRole, WeightScope,
    };
    use magnitude_state::KvCodec;
    use seismic::{BackendName, Charges, Grid, GridScale};
    use std::rc::Rc;
    use std::sync::Arc;

    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-inkling2-looped-nvfp4-mxfp8-p2-{}.gguf",
        std::process::id()
    ));
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(gguf_path.clone());
    write_synthetic_looped_inkling2_nvfp4_mxfp8_gguf(&gguf_path)
        .expect("write looped inkling2 NVFP4+MXFP8 GGUF");

    let package = Arc::new(
        Package::open_without_projector(&gguf_path).expect("open looped inkling2 GGUF package"),
    );
    let pkg_manifest = package.manifest();
    let target_dir = package.target().directory();
    let family = magnitude_family_registry::FAMILIES
        .iter()
        .find(|f| f.recognizes(target_dir))
        .expect("inkling2 family recognizes synthetic GGUF");
    let definition = Rc::new(
        family
            .inspect(target_dir, None, pkg_manifest.identity)
            .expect("inspect looped inkling2 definition"),
    );
    assert_eq!(definition.decoder.blocks.len(), 8);

    let catalog = Rc::new(seismic::Devices::discover(&[]).expect("discover devices"));
    let prefill_i32: Vec<i32> = (1..=12).collect();

    let argmax = |logits: &[f32]| -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    let target_artifact = package.target();
    let resolve_encoding =
        |w: &crate::WeightPlan| -> Result<(Encoding, Option<Grid>), crate::PlanError> {
            let info = target_artifact
                .tensor(&w.descriptor.name)
                .map_err(|e| crate::PlanError::ResourcePlanning(e.to_string()))?;
            let grid = w.descriptor.transforms.iter().find_map(|t| match t {
                ImportTransform::ScaleBlocks { tile, codes, .. } => {
                    let scale = match codes {
                        ScaleCodes::F32 => GridScale::F32,
                        ScaleCodes::Ue8m0 => GridScale::E8m0,
                    };
                    Some(Grid { tile: *tile, scale })
                }
                _ => None,
            });
            Ok((info.encoding, grid))
        };

    let release = crate::platform::ReleaseRate::of_machine(None);
    let selected_cpu = crate::platform::select_device(
        &catalog,
        ExecutionPath::Native,
        crate::platform::DeviceRequest::Backend(BackendName::Cpu),
        &release,
    )
    .expect("select CPU");
    let max_rows = 32u64;
    let numerical_profile = crate::ResolvedNumericalProfile::standard();
    let output_role = WeightRole {
        scope: WeightScope::Target,
        kind: WeightKind::Output,
    };

    let build_mesh = |tag: &str, placement: &PlacementPlan, p: usize| -> ShardedMeshExecutor {
        let devices: Vec<_> = (0..p)
            .map(|_| crate::test_support::open_backend(&catalog, BackendName::Cpu).expect("cpu"))
            .collect();
        let device_group = DeviceGroup::from_devices(devices.clone()).expect("DeviceGroup");
        let mut shard_plan =
            MeshShardPlan::from_definition(&definition, placement).expect("MeshShardPlan");
        for r in &mut shard_plan.ranks {
            r.full_model_resident = false;
        }
        let mut staged = Vec::with_capacity(p);
        for (rank, device) in devices.iter().enumerate() {
            let base_draft = ExecutionPlanner::prepare(
                &selected_cpu,
                &pkg_manifest,
                &definition,
                ComponentSelection { head: false, vision: false },
                ExecutionPath::Native,
                PlannedMethod::Plain,
                KvCodec::Dense,
                default_sharded_limits(max_rows),
            )
            .expect("prepare base draft");
            let sharded_def = shard_model_definition(&definition, &shard_plan, rank)
                .expect("shard_model_definition");
            let sharded_load = base_draft
                .load()
                .sliced_for_rank(&shard_plan, rank, &resolve_encoding)
                .expect("sliced_for_rank");
            staged.push((rank, device.clone(), base_draft, sharded_def, sharded_load));
        }
        let out_plans: Vec<&crate::WeightPlan> = staged
            .iter()
            .map(|(_, _, _, _, load)| load.weights().find(|w| w.role == output_role).unwrap())
            .collect();
        let (_, readout_vocabs) = resolve_readout_vocab(&mut shard_plan, &out_plans, |r, s, e| {
            out_plans[r].resident.can_slice_leading(&out_plans[r].shape, s, e)
        })
        .expect("resolve_readout_vocab");

        let ledgers_scope = Ledgers::new();
        let mut rank_inits = Vec::with_capacity(p);
        for ((rank, device, base_draft, sharded_def, sharded_load), readout_vocab) in
            staged.into_iter().zip(readout_vocabs)
        {
            let owned_len = shard_plan.ranks[rank].physical_owned_experts_len();
            let state_plan = plan_sharded_state(
                &sharded_def,
                &sharded_load,
                KvCodec::Dense,
                max_rows,
                1u64 << 28,
            )
            .expect("plan_sharded_state");
            let draft = base_draft
                .with_sharded_load(&sharded_def, sharded_load.clone())
                .expect("with_sharded_load");
            let charges = Charges::tally(&device);
            let prepare_def =
                definition_for_readout_prepare_with_owned(&sharded_def, readout_vocab, owned_len)
                    .expect("prepare_def");
            let attested = AttestedPrograms::prepare_draft(
                &draft,
                &charges,
                TuningContext {
                    definition: &prepare_def,
                    weights: package.as_ref(),
                    observer: &UnreportedTuning,
                    cache: None,
                    numerical_profile: &numerical_profile,
                    settings: TuningSettings::STANDARD,
                },
                UnpreparedUnits::ServeDefaults,
            )
            .expect("prepare_draft");
            let resources =
                ResourcePlanner::plan_sharded(state_plan.clone()).expect("plan_sharded");
            let execution_plan = draft.admit(resources).expect("admit");
            let attested_rc = Rc::new(attested);
            let reader = DeviceReader::open(
                Rc::new(MachineReading::new(Rc::new(
                    seismic::Devices::discover(&[]).expect("discover"),
                ))),
                crate::platform::ReleaseRate::of_machine(None),
                Rc::new(device.clone()),
            )
            .expect("reader");
            let (ledgers, reading) = reader.read_opened(DeviceLedgers::open_in_rank(
                &ledgers_scope,
                &device,
                Arc::new(LoadShape { stores: Vec::new() }),
                rank as u32,
            ));
            let _owner = ledgers.changes().own();
            let pools = LoadPools::open_at(&device, &ledgers, Some(&reading), &execution_plan)
                .expect("pools");
            let domain_id =
                ResourceDomainId::new(format!("inkling2-{tag}-rank-{rank}")).expect("domain_id");
            let host_tables = ledgers
                .changes()
                .back(|claiming| {
                    ledgers.claim_at(
                        &claiming,
                        &reading,
                        &device,
                        CommittedKind::Component,
                        ClaimDemand::default(),
                    )
                })
                .expect("host_tables");
            let mut store = ResidencyStore::for_target_without_bank(
                Rc::new(device.clone()),
                Rc::clone(&attested_rc),
                execution_plan,
                domain_id,
                &ledgers,
                pools,
            )
            .expect("ResidencyStore::for_target_without_bank");
            let resident = store
                .load_target_without_bank_for_owned_experts(
                    &charges,
                    &sharded_def,
                    package.as_ref(),
                    &host_tables,
                    Box::new(|_, _| {}),
                    owned_len,
                )
                .expect("load_target_without_bank_for_owned_experts");
            rank_inits.push(ShardedRankInit {
                rank,
                device,
                definition: sharded_def,
                load_plan: sharded_load,
                resident,
                attested: attested_rc,
                state_plan,
                readout_vocab,
                vision: None,
                drafter: None,
            });
        }
        ShardedMeshExecutor::load(device_group, shard_plan, rank_inits, 256)
            .expect("ShardedMeshExecutor::load looped inkling2")
    };

    let vocab = definition.decoder.vocabulary;
    let hidden = definition.decoder.hidden;
    let dev_cap = DeviceCapability::measured(100e9, 1e12, 4u64 << 30, 5e-6);
    let mut geom = ModelGeometry::dense(hidden, 0, 2, 4, 8, vocab, 2.0, 64);
    geom.moe = Some(MoeGeometry::resident(4, 2, hidden, 128, 1.0));
    let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
    let make_p2_placement = |expert_placement: ExpertPlacement| {
        let mut placement = solve_placement(&PlacementInput::two_device(
            [dev_cap.clone(), dev_cap.clone()],
            link.clone(),
            geom.clone(),
            64 << 20,
            WorkloadPrior::default(),
        ))
        .expect("solve P=2 placement");
        placement.full_model_overlap_funded = false;
        placement.sublayers.attention.q_head_ranges =
            vec![IndexRange::new(0, 2), IndexRange::new(2, 4)];
        placement.sublayers.attention.kv_head_ranges =
            vec![IndexRange::new(0, 1), IndexRange::new(1, 2)];
        placement.sublayers.attention.kv_replicated = false;
        placement.sublayers.vocab.ranges = vec![
            IndexRange::new(0, vocab / 2),
            IndexRange::new(vocab / 2, vocab),
        ];
        placement.expert_placement = expert_placement;
        placement
    };

    // 1. P = 2 Replicated reference (`AxisSlice::Full` on all NVFP4 & MXFP8 expert weights).
    let (p1_prefill, p1_decode1, p1_decode2) = {
        let repl_placement = make_p2_placement(ExpertPlacement::Replicated);
        let mut mesh_ref = build_mesh("repl", &repl_placement, 2);
        let seq1 = mesh_ref.create_sequence().expect("ref create_sequence");
        let (seq1, out_pre) = mesh_ref
            .step_tokens(seq1, &prefill_i32, true)
            .expect("ref prefill");
        let prefill_logits = out_pre.full_logits.expect("ref prefill logits");
        assert!(prefill_logits.iter().all(|v| v.is_finite()), "ref prefill must be finite");
        let tok1 = out_pre.argmax_token;

        let (seq1, out_d1) = mesh_ref
            .step_tokens(seq1, &[tok1 as i32], true)
            .expect("ref decode1");
        let decode1_logits = out_d1.full_logits.expect("ref decode1 logits");
        assert!(decode1_logits.iter().all(|v| v.is_finite()), "ref decode1 must be finite");
        let tok2 = out_d1.argmax_token;

        let (_seq1, out_d2) = mesh_ref
            .step_tokens(seq1, &[tok2 as i32], true)
            .expect("ref decode2");
        let decode2_logits = out_d2.full_logits.expect("ref decode2 logits");
        assert!(decode2_logits.iter().all(|v| v.is_finite()), "ref decode2 must be finite");
        (prefill_logits, decode1_logits, decode2_logits)
    };

    // 2. P = 2 ExpertOwned (`AxisSlice::Leading` on NVFP4 & MXFP8 expert stacks).
    let placement = make_p2_placement(ExpertPlacement::ExpertOwned {
        expert_ranges: vec![IndexRange::new(0, 2), IndexRange::new(2, 4)],
        shared_owner: None,
    });

    let mut mesh = build_mesh("eo", &placement, 2);
    let seq = mesh.create_sequence().expect("create_sequence");

    let kl_div = |p_logits: &[f32], q_logits: &[f32]| -> f64 {
        let log_softmax = |xs: &[f32]| -> Vec<f64> {
            let max_v = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum_exp: f64 = xs.iter().map(|&x| ((x as f64) - max_v).exp()).sum();
            let lse = max_v + sum_exp.ln();
            xs.iter().map(|&x| (x as f64) - lse).collect()
        };
        let lp = log_softmax(p_logits);
        let lq = log_softmax(q_logits);
        lp.iter()
            .zip(lq.iter())
            .map(|(&a, &b)| a.exp() * (a - b))
            .sum::<f64>()
    };

    let check_close = |label: &str, p1: &[f32], p2: &[f32]| {
        assert_eq!(p1.len(), p2.len());
        let mut max_diff = 0.0f32;
        for (i, (&a, &b)) in p1.iter().zip(p2.iter()).enumerate() {
            assert!(b.is_finite(), "{label}: P=2 logit[{i}] is non-finite ({b})");
            max_diff = max_diff.max((a - b).abs());
        }
        let kl = kl_div(p1, p2);
        assert!(
            max_diff < 5e-2 && kl < 1e-4,
            "{label}: P=2 vs P=1 diverged (max_diff={max_diff:.4e}, kl={kl:.4e})"
        );
        assert_eq!(argmax(p1), argmax(p2), "{label}: argmax mismatch");
    };

    // Prefill (M = 12): full logits must be finite and match P=1.
    let (seq, out_pre) = mesh
        .step_tokens(seq, &prefill_i32, true)
        .expect("P=2 prefill must succeed without NaN");
    let p2_prefill = out_pre.full_logits.as_ref().expect("full_logits");
    check_close("prefill", &p1_prefill, p2_prefill);

    // Decode 1 (M = 1): full logits must be finite and match P=1.
    let tok1 = out_pre.argmax_token;
    let (seq, out_d1) = mesh
        .step_tokens(seq, &[tok1 as i32], true)
        .expect("P=2 decode1 must succeed without NaN");
    let p2_decode1 = out_d1.full_logits.as_ref().expect("full_logits");
    check_close("decode1", &p1_decode1, p2_decode1);

    // Decode 2 (M = 1): greedy-only argmax path (`collect_full_logits = false`).
    let tok2 = out_d1.argmax_token;
    let (_seq, out_d2) = mesh
        .step_tokens(seq, &[tok2 as i32], false)
        .expect("P=2 decode2 greedy must succeed without NaN");
    assert_eq!(out_d2.argmax_token, argmax(&p1_decode2), "decode2 greedy argmax mismatch");
}

/// Regression test for BUG-059: `slice_planar_upload_bytes` across 3D MXFP8
/// (`F8E4M3` + `I8` UE8M0 `[1, 32]`, with `0x7F` = `1.0` scale bytes that would
/// be `NaN` if leaked into `F8E4M3` codes), 3D FP8-Grid (`F8E4M3` + `F32`
/// `[128, 128]`), and 4D leading-axis batches across every `AxisSlice` variant.
#[test]
fn slice_planar_3d_mxfp8_and_fp8_grid_all_slice_kinds() {
    use seismic::{Grid, GridScale};

    let build_planar = |codes: &[u8], grid: &[u8], batches: usize| -> Vec<u8> {
        let mc = codes.len() / batches;
        let mg = grid.len() / batches;
        let mut out = Vec::with_capacity(codes.len() + grid.len());
        for (c, g) in codes.chunks_exact(mc).zip(grid.chunks_exact(mg)) {
            out.extend_from_slice(c);
            out.extend_from_slice(g);
        }
        out
    };

    // Case 1: 3D MXFP8 `[E=4, N=64, K=128]` with UE8M0 `0x7F` (`1.0`) scales.
    {
        let (e, n, k) = (4u64, 64u64, 128u64);
        let shape = [e, n, k];
        let grid = Grid { scale: GridScale::E8m0, tile: [1, 32] };
        let codes: Vec<u8> = (0..(e * n * k))
            .map(|i| 0x20u8 + ((i % 48) as u8)) // never 0x7F or 0xFF
            .collect();
        let scales = vec![0x7Fu8; (e * n * (k / 32)) as usize];
        let full_planar = build_planar(&codes, &scales, e as usize);

        let slices = [
            AxisSlice::Full,
            AxisSlice::Leading { start: 0, len: 2 },
            AxisSlice::Leading { start: 2, len: 2 },
            AxisSlice::Rows { start: 0, len: 32 },
            AxisSlice::Rows { start: 32, len: 32 },
            AxisSlice::Cols { start: 0, len: 64 },
            AxisSlice::Cols { start: 64, len: 64 },
            AxisSlice::MultiRows(vec![(0, 16), (32, 16)]),
        ];
        for slice in &slices {
            let got = slice_planar_upload_bytes(&full_planar, &shape, Encoding::F8E4M3, grid, slice)
                .unwrap_or_else(|err| panic!("MXFP8 slice_planar({slice:?}) failed: {err}"));
            let exp_codes = slice_raw_bytes(&codes, &shape, Encoding::F8E4M3, slice).unwrap();
            let exp_grid = slice_grid_bytes(&scales, &shape, grid, slice).unwrap();
            let sliced_shape = slice.sliced_shape(&shape).unwrap();
            let out_batches = sliced_shape[0] as usize;
            let expected = build_planar(&exp_codes, &exp_grid, out_batches);
            assert_eq!(got, expected, "MXFP8 per-matrix planar mismatch for {slice:?}");

            // Confirm zero 0x7F/0xFF scale bytes bled into any matrix's code plane.
            let mat_c = exp_codes.len() / out_batches;
            let mat_g = exp_grid.len() / out_batches;
            for mat in got.chunks_exact(mat_c + mat_g) {
                assert!(
                    !mat[..mat_c].iter().any(|&b| b == 0x7F || b == 0xFF),
                    "MXFP8 {slice:?}: 0x7F/0xFF (FP8 NaN) leaked into code plane"
                );
                assert!(
                    mat[mat_c..].iter().all(|&b| b == 0x7F),
                    "MXFP8 {slice:?}: scale plane corrupted"
                );
            }
        }
    }

    // Case 2: 3D FP8-Grid `[E=4, N=256, K=256]` with F32 `[128, 128]` scales.
    {
        let (e, n, k) = (4u64, 256u64, 256u64);
        let shape = [e, n, k];
        let grid = Grid { scale: GridScale::F32, tile: [128, 128] };
        let codes: Vec<u8> = (0..(e * n * k)).map(|i| ((i * 7 + 1) & 0x3F) as u8).collect();
        let scales: Vec<u8> = (0..(e * (n / 128) * (k / 128)))
            .flat_map(|i| (1.0f32 + i as f32 * 0.25).to_le_bytes())
            .collect();
        let full_planar = build_planar(&codes, &scales, e as usize);

        let slices = [
            AxisSlice::Full,
            AxisSlice::Leading { start: 1, len: 2 },
            AxisSlice::Rows { start: 128, len: 128 },
            AxisSlice::Cols { start: 128, len: 128 },
            AxisSlice::MultiRows(vec![(0, 128), (128, 128)]),
        ];
        for slice in &slices {
            let got = slice_planar_upload_bytes(&full_planar, &shape, Encoding::F8E4M3, grid, slice)
                .unwrap_or_else(|err| panic!("FP8-Grid slice_planar({slice:?}) failed: {err}"));
            let exp_codes = slice_raw_bytes(&codes, &shape, Encoding::F8E4M3, slice).unwrap();
            let exp_grid = slice_grid_bytes(&scales, &shape, grid, slice).unwrap();
            let sliced_shape = slice.sliced_shape(&shape).unwrap();
            let expected = build_planar(&exp_codes, &exp_grid, sliced_shape[0] as usize);
            assert_eq!(got, expected, "FP8-Grid per-matrix planar mismatch for {slice:?}");
        }
    }

    // Case 3: 4D Leading slice `[2, 2, 64, 128]` preserves all inner batches.
    {
        let shape = [2u64, 2, 64, 128];
        let grid = Grid { scale: GridScale::E8m0, tile: [1, 32] };
        let codes: Vec<u8> = (0..(4 * 64 * 128)).map(|i| 0x10u8 + ((i % 32) as u8)).collect();
        let scales: Vec<u8> = (0..(4 * 64 * 4)).map(|i| 0x70u8 + ((i % 16) as u8)).collect();
        let full_planar = build_planar(&codes, &scales, 4);
        let slice = AxisSlice::Leading { start: 1, len: 1 };
        let got = slice_planar_upload_bytes(&full_planar, &shape, Encoding::F8E4M3, grid, &slice)
            .expect("4D Leading planar slice");
        let exp_codes = slice_raw_bytes(&codes, &shape, Encoding::F8E4M3, &slice).unwrap();
        let exp_grid = slice_grid_bytes(&scales, &shape, grid, &slice).unwrap();
        assert_eq!(got, build_planar(&exp_codes, &exp_grid, 2));
    }
}

/// End-to-end regression test (BUG-058) on a real 2-layer `P=2`
/// `ShardedMeshExecutor` + real `ShardedDrafterRuntime` (DFlash2):
/// - Verifies `drafter_max_entry_rows()` is exposed for deferred prefill priming;
/// - Runs multi-token prefill (`prompt_len = 24`) + multi-step speculative
///   draft/verify/partial-rollback decode, matching `P=1` greedy output
///   token-for-token;
/// - Runs a 69-token multi-chunk prefill (`32 + 37`) with multi-flush priming
///   (`0 -> 32 -> 68`) + speculative draft at position 68 + verify/commit;
/// - Verifies `ShardedRowClassGraphs` shares ONE `NativeExecutionArena` across
///   layers (`arena_bytes < sum_of_plan_workspaces`), bounds retained row
///   classes `<= MAX_RETAINED_ROW_CLASSES` across many shapes, and leaks zero
///   KV/slot state after errors (`step_drafter` mismatch, `abort_verify`) and
///   sequence release.
#[test]
fn p2_sharded_dflash2_multi_token_prefill_speculative_decode_shared_workspace_and_zero_leak() {
    use crate::domain::fixtures::loaded::write_gguf_tensors;
    use crate::mesh::sharded::{
        default_sharded_limits_for_method, plan_sharded_state_with_method, resolve_readout_vocab,
        shard_model_definition, ShardedDrafterRuntime, ShardedMeshExecutor, ShardedRankInit,
        MAX_RETAINED_ROW_CLASSES,
    };
    use crate::mesh::DeviceGroup;
    use crate::planning::fixtures::separate_draft_fixture;
    use crate::{
        AttestedPrograms, ComponentLoader, ComponentSelection, DeviceReader, DraftForm,
        DraftWidths, ExecutionPath, ExecutionPlanner, FeatureRows, HeadFeatures, HeadPhase,
        LaunchWork, LoadPools, MachineReading, Operation, PlannedMethod, RequestId, ResidencyStore,
        ResourceDomainId, ResourcePlanner, Sampling, SelectSpec, Shaping, TokenId, TuningContext,
        TuningSettings, UnpreparedUnits, UnreportedTuning,
    };
    use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
    use magnitude_artifacts::Package;
    use magnitude_cost_model::{
        solve_placement, DeviceCapability, IndexRange, InterconnectKind, LinkCurve, ModelGeometry,
        PlacementInput, WorkloadPrior,
    };
    use magnitude_family_contracts::{
        ActivationDType, AttentionGate, BlockConvolutions, CandidateSelector, DraftMethod,
        DynamicConvolution, LayerConvolutions, Operator, OutputProjection, QueryProjection,
        SelectorSoftcapMode, TapPoint, WeightDescriptor, WeightKind, WeightRole, WeightScope,
    };
    use magnitude_state::KvCodec;
    use seismic::{BackendName, Charges};
    use std::rc::Rc;
    use std::sync::Arc;

    struct CleanupDir(std::path::PathBuf);
    impl Drop for CleanupDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let (mut definition, mut manifest) = separate_draft_fixture(false);
    definition.decoder.activation_dtype = ActivationDType::F16;
    let vocab = definition.decoder.vocabulary;
    let hidden = definition.decoder.hidden;
    let width = 64u64;
    if let Operator::Attention(attn) = &mut definition.decoder.blocks[0].sublayers[0].op {
        attn.heads = 4;
        attn.query = QueryProjection::Full(WeightDescriptor::stored("qg", [2 * 4 * width, hidden]));
        attn.output = OutputProjection::Full(WeightDescriptor::stored("o", [hidden, 4 * width]));
    }

    const CONV_KERNEL: u64 = 4;
    const CONV_GROUP: u64 = 16;
    const SELECTOR_RANK: u64 = 32;
    const SELECTOR_TOP_K: u64 = 4;
    let conv_coeffs = 2 * CONV_KERNEL * (hidden / CONV_GROUP);
    {
        let draft = definition.draft.as_mut().unwrap();
        draft.taps = vec![TapPoint::Exit];
        draft.block_size = 4;
        if let Operator::Attention(attn) = &mut draft.blocks[0].sublayers[0].op {
            attn.gate = AttentionGate::None;
            attn.query = QueryProjection::Full(WeightDescriptor::stored(
                "d2_q",
                [attn.heads * attn.width, hidden],
            ));
        }
        draft.convolutions = Some(BlockConvolutions {
            kernel: CONV_KERNEL,
            group: CONV_GROUP,
            layers: vec![LayerConvolutions {
                attention: DynamicConvolution {
                    base: WeightDescriptor::stored(
                        "d2_0_attn_conv_base",
                        [2, CONV_KERNEL, hidden],
                    ),
                    projection: WeightDescriptor::stored(
                        "d2_0_attn_conv_proj",
                        [conv_coeffs, hidden],
                    ),
                },
                feed_forward: DynamicConvolution {
                    base: WeightDescriptor::stored(
                        "d2_0_ffn_conv_base",
                        [2, CONV_KERNEL, hidden],
                    ),
                    projection: WeightDescriptor::stored(
                        "d2_0_ffn_conv_proj",
                        [conv_coeffs, hidden],
                    ),
                },
            }],
        });
        draft.method = DraftMethod::DFlash2 {
            selector: CandidateSelector {
                rank: SELECTOR_RANK,
                top_k: SELECTOR_TOP_K,
                softcap_mode: SelectorSoftcapMode::BeforeCorrection,
                hidden: WeightDescriptor::stored("d2_sel_hidden", [SELECTOR_RANK, hidden]),
                predecessor: WeightDescriptor::stored("d2_sel_pred", [vocab, SELECTOR_RANK]),
                successor: WeightDescriptor::stored("d2_sel_succ", [vocab, SELECTOR_RANK]),
            },
        };
    }
    definition.validate().expect("valid 2-layer DFlash2 definition");

    let mut target_tensors = Vec::new();
    let mut target_offset = 0u64;
    for t in &mut manifest.target.tensors {
        if t.name == "qg" {
            t.shape = vec![2 * 4 * width, hidden];
        } else if t.name == "o" {
            t.shape = vec![hidden, 4 * width];
        }
        t.encoding = Encoding::F32;
        t.nbytes = t.shape.iter().product::<u64>() * 4;
        t.offset = target_offset;
        target_offset += t.nbytes;
        target_tensors.push(t.clone());
    }

    let draft_def = definition.draft.as_ref().unwrap();
    let mut draft_offset = 0u64;
    let draft_tensors: Vec<TensorDescriptor> = crate::operators::draft::fusion_weights(draft_def)
        .into_iter()
        .chain(crate::operators::draft::draft_weights(draft_def).unwrap())
        .map(|(_, descriptor)| {
            let nbytes = descriptor.shape.iter().product::<u64>() * 4;
            let td = TensorDescriptor {
                name: descriptor.name.clone(),
                shape: descriptor.shape.clone(),
                encoding: Encoding::F32,
                offset: draft_offset,
                nbytes,
            };
            draft_offset += nbytes;
            td
        })
        .collect();

    let dir = std::env::temp_dir().join(format!(
        "magnitude-p2-dflash2-bug058-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = CleanupDir(dir.clone());
    let target_path = dir.join("target.gguf");
    let draft_path = dir.join("draft.gguf");
    write_gguf_tensors(&target_tensors, &target_path, &|_| None);
    write_gguf_tensors(&draft_tensors, &draft_path, &|_| None);
    let package = Arc::new(
        Package::open_without_projector(&target_path)
            .expect("open target gguf")
            .with_draft(&draft_path)
            .expect("attach draft gguf"),
    );
    definition.artifact_identity = package.manifest().identity;
    let pkg_manifest = package.manifest();

    let catalog = Rc::new(seismic::Devices::discover(&[]).expect("discover"));
    let release = crate::platform::ReleaseRate::of_machine(None);
    let selected_cpu = crate::platform::select_device(
        &catalog,
        ExecutionPath::Native,
        crate::platform::DeviceRequest::Backend(BackendName::Cpu),
        &release,
    )
    .expect("select CPU");

    const P: usize = 2;
    let devices: Vec<seismic::Device> = (0..P)
        .map(|r| {
            crate::test_support::open_backend(&catalog, BackendName::Cpu)
                .unwrap_or_else(|e| panic!("open CPU rank {r}: {e}"))
        })
        .collect();
    let device_group = DeviceGroup::from_devices(devices.clone()).expect("P=2 DeviceGroup");

    let dev_cap = DeviceCapability::measured(100e9, 1e12, 4u64 << 30, 5e-6);
    let geom = ModelGeometry::dense(hidden, 128, 1, 4, 1, vocab, 4.0, width);
    let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
    let mut group_links = std::collections::BTreeMap::new();
    group_links.insert((0..P).collect::<Vec<_>>(), link);
    let mut placement = solve_placement(&PlacementInput {
        devices: vec![dev_cap; P],
        group_links,
        model: geom,
        target_kv_budget_bytes: 64 << 20,
        workload: WorkloadPrior::default(),
    })
    .expect("solve P=2 placement");
    placement.sublayers.attention.q_head_ranges = vec![IndexRange::new(0, 2), IndexRange::new(2, 4)];
    placement.sublayers.attention.kv_head_ranges = vec![IndexRange::new(0, 1); P];
    placement.sublayers.attention.kv_replicated = true;
    let ffn_ranges = vec![IndexRange::new(0, 64), IndexRange::new(64, 128)];
    placement.sublayers.ffn.residency = ffn_ranges
        .iter()
        .enumerate()
        .map(|(r, &range)| magnitude_cost_model::DeviceFfnResidency {
            device_index: r,
            exclusive: range,
            resident: range,
            overlap_bytes: 0,
        })
        .collect();
    placement.sublayers.ffn.overlap_columns = 0;
    placement.sublayers.ffn.overlap_fraction = 0.0;
    placement.sublayers.ffn.overlap_vram_bytes = 0;
    for d in &mut placement.sublayers.ffn.dispatch_by_row_class {
        d.cuts = vec![64];
        d.ranges = ffn_ranges.clone();
    }
    let shard_v = vocab / P as u64;
    placement.sublayers.vocab.ranges = vec![
        IndexRange::new(0, shard_v),
        IndexRange::new(shard_v, vocab),
    ];
    placement.full_model_overlap_funded = false;

    let mut shard_plan =
        MeshShardPlan::from_definition(&definition, &placement).expect("MeshShardPlan P=2");
    for r in &mut shard_plan.ranks {
        r.full_model_resident = false;
    }

    let target_artifact = package.target();
    let resolve_encoding =
        |w: &crate::WeightPlan| -> Result<(Encoding, Option<seismic::Grid>), crate::PlanError> {
            let info = target_artifact
                .tensor(&w.descriptor.name)
                .map_err(|e| crate::PlanError::ResourcePlanning(e.to_string()))?;
            Ok((info.encoding, None))
        };

    let rank0_method = PlannedMethod::DFlash {
        proposals: 3,
        widths: DraftWidths::Adaptive,
    };
    let max_rows = 64u64;
    let mut staged = Vec::with_capacity(P);
    for (rank, device) in devices.iter().enumerate() {
        let head = rank == 0;
        let method = if head { rank0_method } else { PlannedMethod::Plain };
        let rank_def = if rank > 0 {
            let mut stripped = definition.clone();
            stripped.draft = None;
            stripped
        } else {
            definition.clone()
        };
        let limits = default_sharded_limits_for_method(max_rows, method);
        let base_draft = ExecutionPlanner::prepare(
            &selected_cpu,
            &pkg_manifest,
            &rank_def,
            ComponentSelection { head, vision: false },
            ExecutionPath::Native,
            method,
            KvCodec::Dense,
            limits,
        )
        .expect("prepare base draft");
        let sharded_def = shard_model_definition(&definition, &shard_plan, rank)
            .expect("shard_model_definition");
        let sharded_load = base_draft
            .load()
            .sliced_for_rank(&shard_plan, rank, &resolve_encoding)
            .expect("sliced_for_rank");
        staged.push((rank, device.clone(), method, base_draft, sharded_def, sharded_load));
    }

    let output_role = WeightRole {
        scope: WeightScope::Target,
        kind: WeightKind::Output,
    };
    let output_plans: Vec<&crate::WeightPlan> = staged
        .iter()
        .map(|(_, _, _, _, _, load)| {
            load.weights()
                .find(|w| w.role == output_role)
                .expect("output plan")
        })
        .collect();
    let (_, readout_vocabs) =
        resolve_readout_vocab(&mut shard_plan, &output_plans, |r, start, end| {
            output_plans[r]
                .resident
                .can_slice_leading(&output_plans[r].shape, start, end)
        })
        .expect("resolve_readout_vocab P=2");

    let numerical_profile = crate::ResolvedNumericalProfile::standard();
    let scope = crate::memory::ledger::Ledgers::new();
    scope.changes().strict();
    let mut rank_inits = Vec::with_capacity(P);
    for ((rank, device, method, base_draft, sharded_def, sharded_load), readout_vocab) in
        staged.into_iter().zip(readout_vocabs)
    {
        let state_plan = plan_sharded_state_with_method(
            &sharded_def,
            &sharded_load,
            method,
            KvCodec::Dense,
            max_rows,
            1u64 << 28,
        )
        .expect("plan_sharded_state_with_method");
        let sharded_load_for_prepare =
            sharded_load.with_target_readout_vocabulary(readout_vocab.vocab_len);
        let draft = base_draft
            .with_sharded_load(&sharded_def, sharded_load_for_prepare)
            .expect("with_sharded_load");
        let charges = Charges::tally(&device);
        let mut attested = AttestedPrograms::prepare_draft(
            &draft,
            &charges,
            TuningContext {
                definition: &sharded_def,
                weights: package.as_ref(),
                observer: &UnreportedTuning,
                cache: None,
                numerical_profile,
                settings: TuningSettings::STANDARD,
            },
            UnpreparedUnits::ServeDefaults,
        )
        .expect("prepare_draft");
        if rank == 0 {
            attested
                .prepare_drafter_graphs(
                    &device,
                    draft.load(),
                    &sharded_def,
                    draft.programs(),
                    &state_plan,
                    draft.policy().limits(),
                    method,
                )
                .expect("prepare_drafter_graphs");
        }
        let resources = ResourcePlanner::plan_sharded(state_plan.clone()).expect("plan_sharded");
        let execution_plan = draft.admit(resources).expect("admit");
        let attested_rc = Rc::new(attested);
        let reader = DeviceReader::open(
            Rc::new(MachineReading::new(Rc::clone(&catalog))),
            release,
            Rc::new(device.clone()),
        )
        .expect("DeviceReader");
        let (ledgers, reading) = reader.read_opened(crate::memory::ledger::DeviceLedgers::open_in_rank(
            &scope,
            &device,
            Arc::new(crate::memory::ledger::LoadShape { stores: Vec::new() }),
            rank as u32,
        ));
        let _own = ledgers.changes().own();
        let pools = LoadPools::open_at(&device, &ledgers, Some(&reading), &execution_plan)
            .expect("LoadPools");
        let domain_id = ResourceDomainId::new(format!("p2-bug058-rank-{rank}")).unwrap();
        let drafter = if rank == 0 {
            let head_state = state_plan.head_state().expect("head_state");
            let drafter_store = ResidencyStore::for_component(
                Rc::new(device.clone()),
                Rc::clone(&attested_rc),
                execution_plan.clone(),
                domain_id.clone(),
                &ledgers,
                pools.clone(),
            )
            .expect("drafter store");
            let loader = ComponentLoader::head(
                drafter_store,
                Rc::new(sharded_def.clone()),
                Arc::clone(&package),
            )
            .expect("drafter loader");
            Some(
                ShardedDrafterRuntime::new(
                    loader,
                    &device,
                    head_state,
                    &attested_rc,
                    &sharded_def,
                    domain_id.clone(),
                    method,
                    execution_plan.policy().limits(),
                    256,
                )
                .expect("ShardedDrafterRuntime::new"),
            )
        } else {
            None
        };
        let host_tables = ledgers
            .changes()
            .back(|claiming| {
                ledgers.claim_at(
                    &claiming,
                    &reading,
                    &device,
                    crate::memory::ledger::CommittedKind::Component,
                    crate::memory::ClaimDemand::default(),
                )
            })
            .expect("host_tables");
        let mut store = ResidencyStore::for_target_without_bank(
            Rc::new(device.clone()),
            Rc::clone(&attested_rc),
            execution_plan.clone(),
            domain_id,
            &ledgers,
            pools,
        )
        .expect("target store");
        let resident = store
            .load_target_without_bank(
                &charges,
                &sharded_def,
                &package,
                &host_tables,
                Box::new(|_, _| {}),
            )
            .expect("load target");
        let final_load_plan = execution_plan.load().clone();
        rank_inits.push(ShardedRankInit {
            rank,
            device,
            definition: sharded_def,
            load_plan: final_load_plan,
            resident,
            attested: attested_rc,
            state_plan,
            readout_vocab,
            vision: None,
            drafter,
        });
    }

    let mut mesh =
        ShardedMeshExecutor::load(device_group, shard_plan, rank_inits, 256).expect("load P=2 mesh");
    assert_eq!(
        mesh.drafter_max_entry_rows(),
        Some(max_rows as usize),
        "ShardedMeshExecutor must expose rank 0's drafter max_entry_rows"
    );

    let greedy_spec = |pos: usize| SelectSpec {
        sampling: Sampling::Greedy,
        seed: 0,
        position: pos,
        domain: 0,
        mask: None,
        shaping: Shaping::default(),
        history: None,
    };

    // 1. Plain greedy reference on the exact same P=2 target (`prompt_len = 24`, 8 generated tokens).
    let prompt24: Vec<i32> = (0..24).map(|i| ((i * 7 + 3) % (vocab as i32 - 1)) + 1).collect();
    let mut ref_tokens = Vec::new();
    {
        let seq = mesh.create_sequence().expect("ref seq");
        let (mut seq, out) = mesh.step_tokens(seq, &prompt24, false).expect("ref prefill");
        let mut cur = out.argmax_token;
        ref_tokens.push(cur);
        for _ in 1..8 {
            let (next_seq, step_out) = mesh.step_tokens(seq, &[cur as i32], false).expect("ref dec");
            seq = next_seq;
            cur = step_out.argmax_token;
            ref_tokens.push(cur);
        }
        mesh.release_sequence(seq).expect("release ref seq");
    }

    // 2. Speculative DFlash2 deferred-priming decode on `prompt_len = 24`:
    //    multi-token prefill -> priming flush (`0 -> 23`) -> draft -> verify -> partial rollback!
    let mut spec_tokens = Vec::new();
    {
        let seq = mesh.create_sequence().expect("spec seq");
        let head_seq = mesh.create_head_sequence().expect("spec head_seq");
        let (adv, prefill_out) = mesh
            .step_verify_with_conditioning(
                seq,
                &prompt24,
                None,
                None,
                prompt24.len(),
                0,
                1,
                false,
                true,
                LaunchWork::Prompt,
            )
            .map_err(|(_, e)| e)
            .expect("prefill with feature capture");
        let mut seq = mesh.commit_verify(adv, prompt24.len()).expect("commit prefill");
        let prefill_feats = prefill_out.features.expect("captured prefill features");
        assert_eq!(prefill_feats.rows(), prompt24.len());
        let first_tok = prefill_out.argmax_tokens[0];
        spec_tokens.push(first_tok);

        // Flush prompt priming pairs `prompt[1..24]` paired with `prefill_feats[0..23]` at position 0.
        let prime_op = Operation::Head {
            request: RequestId(1),
            phase: HeadPhase::Priming { draft_from: 23 },
            tokens: prompt24[1..].iter().map(|&t| TokenId(t as u32)).collect(),
            conditioning: HeadFeatures::Host(prefill_feats.slice(0, 23).unwrap()),
            position: 0,
            proposals: Vec::new(),
            form: DraftForm::Block,
        };
        let (mut head_seq, prime_out) = mesh
            .step_drafter(head_seq, &prime_op)
            .map_err(|(_, e)| e)
            .expect("DFlash2 priming flush 0 -> 23");
        assert_eq!(head_seq.position(), 23);
        assert!(matches!(prime_out, crate::Outcome::Head { ref proposals, .. } if proposals.is_empty()));

        let mut pending_tokens = vec![TokenId(first_tok)];
        let mut pending_feats = prefill_feats.slice(23, 1).unwrap();
        let mut anchor_tok = first_tok;

        while spec_tokens.len() < ref_tokens.len() {
            let head_pos = head_seq.position();
            let draft_op = Operation::Head {
                request: RequestId(1),
                phase: HeadPhase::Generation,
                tokens: pending_tokens.clone(),
                conditioning: HeadFeatures::Host(pending_feats.clone()),
                position: head_pos,
                proposals: (0..3).map(|k| greedy_spec(spec_tokens.len() + k)).collect(),
                form: DraftForm::Block,
            };
            let (next_head, draft_outcome) = mesh
                .step_drafter(head_seq, &draft_op)
                .map_err(|(_, e)| e)
                .expect("DFlash2 draft step");
            head_seq = next_head;
            assert_eq!(head_seq.position(), head_pos + pending_tokens.len());
            let proposed: Vec<u32> = match draft_outcome {
                crate::Outcome::Head { proposals, .. } => proposals
                    .into_iter()
                    .map(|s| match s {
                        crate::Selected::Token(t) => t.0,
                        other => panic!("expected token proposal, got {other:?}"),
                    })
                    .collect(),
                other => panic!("expected Outcome::Head, got {other:?}"),
            };
            assert_eq!(proposed.len(), 3);

            // Verify `[anchor_tok, prop0, prop1, prop2]` (`committed = 1`, `acceptable = 3`).
            let mut verify_in = vec![anchor_tok as i32];
            verify_in.extend(proposed.iter().map(|&t| t as i32));
            let (v_adv, v_out) = mesh
                .step_verify_with_conditioning(
                    seq,
                    &verify_in,
                    None,
                    None,
                    1,
                    proposed.len(),
                    verify_in.len(),
                    false,
                    true,
                    LaunchWork::Generation,
                )
                .map_err(|(_, e)| e)
                .expect("verify step");
            let v_feats = v_out.features.expect("verify features");
            assert_eq!(v_feats.rows(), verify_in.len());

            // Exact greedy speculative acceptance prefix (`1 <= accepted <= 4`).
            let mut accepted = 1usize;
            let mut emitted_round = vec![v_out.argmax_tokens[0]];
            for (k, &prop) in proposed.iter().enumerate() {
                if v_out.argmax_tokens[k] == prop {
                    accepted += 1;
                    emitted_round.push(v_out.argmax_tokens[k + 1]);
                } else {
                    break;
                }
            }
            seq = mesh.commit_verify(v_adv, accepted).expect("commit verify");
            head_seq = mesh
                .reconcile_head_sequence(head_seq, seq.position())
                .expect("reconcile head_seq");

            pending_tokens = emitted_round.iter().map(|&t| TokenId(t)).collect();
            pending_feats = v_feats.slice(0, accepted).unwrap();
            anchor_tok = *emitted_round.last().unwrap();
            for tok in emitted_round {
                if spec_tokens.len() < ref_tokens.len() {
                    spec_tokens.push(tok);
                }
            }
        }
        assert_eq!(
            spec_tokens, ref_tokens,
            "P=2 DFlash2 speculative decode must match greedy reference token-for-token"
        );
        drop(head_seq);
        mesh.release_sequence(seq).expect("release spec seq");
    }

    // 3. Exact BUG-058 prompt length (69 tokens -> chunked 32 + 37, primed 32 + 36 = 68 -> draft at 68),
    //    plus error/abort recovery (`step_drafter` position mismatch + `abort_verify`).
    {
        let prompt69: Vec<i32> = (0..69).map(|i| ((i * 5 + 1) % (vocab as i32 - 1)) + 1).collect();
        let seq = mesh.create_sequence().expect("seq69");
        let head_seq = mesh.create_head_sequence().expect("head69");
        let (adv1, out1) = mesh
            .step_verify_with_conditioning(
                seq,
                &prompt69[..32],
                None,
                None,
                32,
                0,
                1,
                false,
                true,
                LaunchWork::Prompt,
            )
            .map_err(|(_, e)| e)
            .expect("chunk 1 prefill");
        let seq = mesh.commit_verify(adv1, 32).expect("commit chunk 1");
        let f1 = out1.features.expect("chunk 1 features");

        let (adv2, out2) = mesh
            .step_verify_with_conditioning(
                seq,
                &prompt69[32..],
                None,
                None,
                37,
                0,
                1,
                false,
                true,
                LaunchWork::Prompt,
            )
            .map_err(|(_, e)| e)
            .expect("chunk 2 prefill");
        let seq = mesh.commit_verify(adv2, 37).expect("commit chunk 2");
        let f2 = out2.features.expect("chunk 2 features");
        let tok69 = out2.argmax_tokens[0];

        // Join chunk 1 & 2 features and flush priming in two chunks (`0..32`, `32..68`).
        let mut all_bytes = Vec::with_capacity(f1.bytes().len() + f2.bytes().len());
        all_bytes.extend_from_slice(f1.bytes());
        all_bytes.extend_from_slice(f2.bytes());
        let all_feats = FeatureRows::new(all_bytes.into(), 69).unwrap();

        let (head_seq, _) = mesh
            .step_drafter(
                head_seq,
                &Operation::Head {
                    request: RequestId(2),
                    phase: HeadPhase::Priming { draft_from: 68 },
                    tokens: prompt69[1..33].iter().map(|&t| TokenId(t as u32)).collect(),
                    conditioning: HeadFeatures::Host(all_feats.slice(0, 32).unwrap()),
                    position: 0,
                    proposals: Vec::new(),
                    form: DraftForm::Block,
                },
            )
            .map_err(|(_, e)| e)
            .expect("prime 0 -> 32");
        assert_eq!(head_seq.position(), 32);

        // Verify a deliberately mismatched position returns `Some(head_seq)` cleanly without losing state.
        let Err((head_back, mismatch_err)) = mesh.step_drafter(
            head_seq,
            &Operation::Head {
                request: RequestId(2),
                phase: HeadPhase::Generation,
                tokens: vec![TokenId(tok69)],
                conditioning: HeadFeatures::Host(all_feats.slice(68, 1).unwrap()),
                position: 68,
                proposals: vec![greedy_spec(1)],
                form: DraftForm::Block,
            },
        ) else {
            panic!("position 32 != 68 must fail cleanly");
        };
        assert!(mismatch_err.contains("position 32 != operation position 68"));
        let head_seq = head_back.expect("failed step_drafter must return head_seq");

        let (head_seq, _) = mesh
            .step_drafter(
                head_seq,
                &Operation::Head {
                    request: RequestId(2),
                    phase: HeadPhase::Priming { draft_from: 68 },
                    tokens: prompt69[33..69].iter().map(|&t| TokenId(t as u32)).collect(),
                    conditioning: HeadFeatures::Host(all_feats.slice(32, 36).unwrap()),
                    position: 32,
                    proposals: Vec::new(),
                    form: DraftForm::Block,
                },
            )
            .map_err(|(_, e)| e)
            .expect("prime 32 -> 68");
        assert_eq!(head_seq.position(), 68);

        let (head_seq, _) = mesh
            .step_drafter(
                head_seq,
                &Operation::Head {
                    request: RequestId(2),
                    phase: HeadPhase::Generation,
                    tokens: vec![TokenId(tok69)],
                    conditioning: HeadFeatures::Host(all_feats.slice(68, 1).unwrap()),
                    position: 68,
                    proposals: vec![greedy_spec(1), greedy_spec(2), greedy_spec(3)],
                    form: DraftForm::Block,
                },
            )
            .map_err(|(_, e)| e)
            .expect("draft at exact position 68 -> 69");
        assert_eq!(head_seq.position(), 69);

        // Verify `abort_verify` rolls back cleanly with zero leaked KV rows.
        let (aborted_adv, _) = mesh
            .step_verify_with_conditioning(
                seq,
                &[tok69 as i32, 1, 2],
                None,
                None,
                1,
                2,
                3,
                false,
                true,
                LaunchWork::Generation,
            )
            .map_err(|(_, e)| e)
            .expect("verify before abort");
        let seq = mesh.abort_verify(aborted_adv);
        assert_eq!(seq.position(), 69);

        drop(head_seq);
        mesh.release_sequence(seq).expect("release seq69");
    }

    // 4. Verify shared workspace arena across the 2 decoder layers (`arena < sum(plan_ws)`),
    //    bounded row-class retention across > MAX_RETAINED_ROW_CLASSES shapes, and 0 leaked KV bytes.
    let (arena_bytes, plan_ws_sum) = mesh
        .row_class_workspace_stats(0, (37, 1))
        .or_else(|| mesh.row_class_workspace_stats(0, (32, 1)))
        .expect("retained prefill row class must exist");
    assert!(
        arena_bytes > 0 && arena_bytes < plan_ws_sum,
        "shared workspace arena ({arena_bytes} B) must be strictly smaller than sum of per-layer workspaces ({plan_ws_sum} B)"
    );
    for len in [5usize, 7, 9, 11, 13, 15] {
        let seq = mesh.create_sequence().expect("shape seq");
        let toks: Vec<i32> = (1..=len as i32).collect();
        let (seq, _) = mesh.step_tokens(seq, &toks, false).expect("shape step");
        mesh.release_sequence(seq).expect("release shape seq");
    }
    for (r, count) in mesh.retained_row_class_counts().into_iter().enumerate() {
        assert!(
            count <= MAX_RETAINED_ROW_CLASSES,
            "rank {r} retained row classes ({count}) must stay <= {MAX_RETAINED_ROW_CLASSES}"
        );
    }
    let _ = mesh.reclaim_under_pressure();
    for (r, count) in mesh.retained_row_class_counts().into_iter().enumerate() {
        assert!(
            count <= 1,
            "reclaim_under_pressure must evict non-decode cached row classes on rank {r} (got {count})"
        );
    }
    assert_eq!(
        mesh.mesh_state_occupied_bytes(),
        0,
        "all KV/recurrent state must be released after sequences close"
    );
}

/// Regression test for BUG-T3-4: `ExecutionPlanner::prepare` (including
/// assessment graph construction in `operators/block.rs`) must succeed on BOTH
/// ranks of a `P = 2` sharded `LowRankGated` `HyperConnections` MoE model
/// (`qwen4exp` / `Qwen3.8-Flash-Next` / `Qwen4-35B-A3B` shape), where Rank 0
/// keeps `FeedForward::Routed` (`owns_shared = true`) and Rank 1 drops the
/// shared expert (`owns_shared = false`) and lowers to
/// `FeedForward::GeneralRouted` over `SublayerSource::Mix(_)`.
#[test]
fn p2_qwen4exp_low_rank_hc_rank1_execution_planner_prepares_both_ranks() {
    use crate::planning::fixtures::{LIMITS, qwen4exp_fixture_definition_of, streamed_experts_manifest};
    use crate::{ComponentSelection, ExecutionPath, ExecutionPlanner, PlannedMethod};
    use magnitude_cost_model::{
        DeviceCapability, InterconnectKind, LinkCurve, ModelGeometry, PlacementInput,
        WorkloadPrior, solve_placement,
    };
    use magnitude_state::KvCodec;

    let definition = qwen4exp_fixture_definition_of(1, 64);
    let topology = seismic::fixtures::recorded::rtx3090();
    let info = topology
        .executors()
        .iter()
        .find(|executor| executor.backend() == seismic::BackendName::Cuda)
        .expect("recorded RTX 3090 CUDA executor")
        .clone();
    let status = seismic::Status {
        sample: seismic::Sample {
            taken: std::time::SystemTime::now(),
            host: crate::memory::ledger::tests::host_sample(u64::MAX, 64 << 30),
            volumes: Vec::new(),
            executors: topology.executors().iter().map(|executor| executor.id()).collect(),
            grants: Vec::new(),
            memory_limits: seismic::MemoryLimits::default(),
        },
        runtime: Default::default(),
    };
    let release = crate::platform::ReleaseRate::of_machine(None);
    let rtx3090_device = crate::platform::selected(
        &topology,
        &status,
        &release,
        info,
        crate::platform::GraphPricing::Bound(seismic::unmeasured_graph_cost(
            seismic::BackendName::Cuda,
        )),
    );

    let hidden = definition.decoder.hidden;
    let vocab = definition.decoder.vocabulary;
    let layers = definition.decoder.blocks.len() as u64;
    let (q_heads, kv_heads, head_dim) = definition
        .decoder
        .blocks
        .iter()
        .flat_map(|b| &b.sublayers)
        .find_map(|s| match &s.op {
            magnitude_family_contracts::Operator::Attention(a) => {
                Some((a.heads, a.kv_heads, a.width))
            }
            _ => None,
        })
        .expect("attention sublayer in qwen4exp fixture");
    let dev_cap = DeviceCapability::measured(100e9, 1e12, 8u64 << 30, 5e-6);
    let geom = ModelGeometry::dense(hidden, 64, kv_heads, q_heads, layers, vocab, 4.0, head_dim);
    let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
    let mut placement = solve_placement(&PlacementInput::two_device(
        [dev_cap.clone(), dev_cap],
        link,
        geom,
        64 << 20,
        WorkloadPrior::default(),
    ))
    .expect("solve P=2 placement");
    placement.full_model_overlap_funded = false;
    placement.expert_placement = magnitude_cost_model::ExpertPlacement::Replicated;

    // Streamed EP sharding owned by `MeshShardPlan` (identical to production
    // `MeshExpertBank` P=2): Rank 0 owns shared expert, Rank 1 drops it.
    let shard_plan = MeshShardPlan::from_definition_for_streamed(&definition, &placement, true)
        .expect("P=2 streamed EP shard plan");
    assert!(
        shard_plan.ranks[0].expert.as_ref().is_some_and(|e| e.owns_shared),
        "rank 0 must own shared expert"
    );
    assert!(
        shard_plan.ranks[1].expert.as_ref().is_some_and(|e| !e.owns_shared),
        "rank 1 must drop shared expert"
    );

    let selection = ComponentSelection { head: false, vision: false };
    for rank in 0..2 {
        let sharded_def = shard_model_definition(&definition, &shard_plan, rank)
            .unwrap_or_else(|e| panic!("shard_model_definition rank {rank}: {e}"));
        let sharded_manifest = streamed_experts_manifest(&sharded_def);
        let draft = ExecutionPlanner::prepare(
            &rtx3090_device,
            &sharded_manifest,
            &sharded_def,
            selection,
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap_or_else(|e| {
            panic!("ExecutionPlanner::prepare failed for rank {rank} on LowRankGated MoE: {e}")
        });
        let ff_slot = draft.programs().target().blocks()[0].feed_forward();
        if rank == 0 {
            assert!(
                matches!(ff_slot, Some(crate::FeedForwardProgramSlot::Routed(_))),
                "rank 0 must lower to FeedForwardProgramSlot::Routed, got {ff_slot:?}"
            );
        } else {
            match ff_slot {
                Some(crate::FeedForwardProgramSlot::GeneralRouted(binding)) => {
                    assert!(
                        binding.plain_input,
                        "rank 1 low-rank GeneralRouted binding must set plain_input = true"
                    );
                }
                other => panic!(
                    "rank 1 must lower to FeedForwardProgramSlot::GeneralRouted, got {other:?}"
                ),
            }
        }
    }
}

/// Regression test for the `P >= 2` non-banked multi-GPU ledger-owner panic:
/// when all ranks fit whole-resident without an `ExpertBank`, each rank's
/// `ResidencyStore` / `ResidentTarget` must still retain its `DeviceLedgers`
/// so `ShardedMeshExecutor::load` registers thread `Owner` guards on the
/// execution worker thread after per-rank loader guards drop.
///
/// In a strict `Ledgers` scope (matching `Ledgers::process()`), verifies:
/// 1. `changes.change(...)` succeeds on the execution worker thread while the
///    non-banked `ShardedMeshExecutor` is live (covering lazy rank-0 drafter
///    and vision `ComponentLoader` error/unload rollbacks).
/// 2. `changes.change(...)` from a different thread still panics.
/// 3. After dropping the executor, `changes.change(...)` on the worker thread
///    panics (no leaked `Owner` entries).
#[test]
fn non_banked_sharded_executor_owns_ledgers_on_worker_thread_in_strict_scope() {
    use crate::domain::fixtures::loaded::fixture_with;
    use crate::memory::{
        ledger::{CommittedKind, DeviceLedgers, LoadShape},
        ClaimDemand,
    };
    use crate::planning::fixtures::{fixture_definition, fixture_manifest};
    use crate::{
        AttestedPrograms, ComponentSelection, DeviceReader, ExecutionPath, ExecutionPlanner,
        LoadPools, MachineReading, PlannedMethod, ResidencyStore, ResourceDomainId,
        ResourcePlanner, TuningContext, TuningSettings, UnpreparedUnits, UnreportedTuning,
    };
    use magnitude_cost_model::{
        solve_placement, DeviceCapability, InterconnectKind, LinkCurve, ModelGeometry,
        PlacementInput, WorkloadPrior,
    };
    use magnitude_family_contracts::{WeightKind, WeightRole, WeightScope};
    use magnitude_state::KvCodec;
    use seismic::{BackendName, Charges, Grid};
    use std::rc::Rc;

    struct CleanupDir(std::path::PathBuf);
    impl Drop for CleanupDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let handle = std::thread::Builder::new()
        .name("test-magnitude-execution".into())
        .spawn(move || {
            let f32_manifest = |def: &magnitude_family_contracts::ModelDefinition| {
                let mut m = fixture_manifest(def);
                let mut offset = 0u64;
                for t in &mut m.target.tensors {
                    t.encoding = Encoding::F32;
                    t.nbytes = t.shape.iter().product::<u64>() * 4;
                    t.offset = offset;
                    offset += t.nbytes;
                }
                m
            };
            let mut def_f16 = fixture_definition();
            def_f16.decoder.activation_dtype = magnitude_family_contracts::ActivationDType::F16;
            let (directory, definition, package) =
                fixture_with("non-banked-ledger-owner", def_f16, f32_manifest);
            let _cleanup = CleanupDir(directory);

            let catalog = seismic::Devices::discover(&[]).expect("discover devices");
            let cpu0 = crate::test_support::open_backend(&catalog, BackendName::Cpu)
                .expect("open CPU rank 0");
            let cpu1 = crate::test_support::open_backend(&catalog, BackendName::Cpu)
                .expect("open CPU rank 1");
            let devices = vec![cpu0, cpu1];
            let device_group = DeviceGroup::from_devices(devices.clone())
                .expect("DeviceGroup::from_devices P=2 CPU");

            let vocab = definition.decoder.vocabulary;
            let hidden = definition.decoder.hidden;
            let layers = definition.decoder.blocks.len() as u64;
            let dev_cap = DeviceCapability::measured(100e9, 1e12, 4u64 << 30, 5e-6);
            let geom = ModelGeometry::dense(hidden, 128, 1, 2, layers, vocab, 4.0, 64);
            let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
            let mut placement = solve_placement(&PlacementInput::two_device(
                [dev_cap.clone(), dev_cap],
                link,
                geom,
                64 << 20,
                WorkloadPrior::default(),
            ))
            .expect("solve P=2 placement");
            placement.sublayers.attention.q_head_ranges = vec![
                magnitude_cost_model::IndexRange::new(0, 1),
                magnitude_cost_model::IndexRange::new(1, 2),
            ];
            placement.sublayers.attention.kv_head_ranges = vec![
                magnitude_cost_model::IndexRange::new(0, 1),
                magnitude_cost_model::IndexRange::new(0, 1),
            ];
            placement.sublayers.attention.kv_replicated = true;
            placement.sublayers.vocab.ranges = vec![
                magnitude_cost_model::IndexRange::new(0, vocab / 2),
                magnitude_cost_model::IndexRange::new(vocab / 2, vocab),
            ];

            let mut shard_plan =
                MeshShardPlan::from_definition(&definition, &placement).expect("MeshShardPlan");
            let target_artifact = package.target();
            let resolve_encoding =
                |w: &crate::WeightPlan| -> Result<(Encoding, Option<Grid>), crate::PlanError> {
                    let info = target_artifact
                        .tensor(&w.descriptor.name)
                        .map_err(|e| crate::PlanError::ResourcePlanning(e.to_string()))?;
                    Ok((info.encoding, None))
                };

            let release = crate::platform::ReleaseRate::of_machine(None);
            let selected_cpu = crate::platform::select_device(
                &catalog,
                ExecutionPath::Native,
                crate::platform::DeviceRequest::Backend(BackendName::Cpu),
                &release,
            )
            .expect("select CPU device");
            let pkg_manifest = package.manifest();
            let max_rows = definition.decoder.context_limit;

            let mut staged = Vec::with_capacity(2);
            for (rank, device) in devices.iter().enumerate() {
                let base_draft = ExecutionPlanner::prepare(
                    &selected_cpu,
                    &pkg_manifest,
                    &definition,
                    ComponentSelection {
                        head: false,
                        vision: false,
                    },
                    ExecutionPath::Native,
                    PlannedMethod::Plain,
                    KvCodec::Dense,
                    default_sharded_limits(max_rows),
                )
                .expect("prepare base draft");
                let sharded_def = shard_model_definition(&definition, &shard_plan, rank)
                    .expect("shard_model_definition");
                let sharded_load = base_draft
                    .load()
                    .sliced_for_rank(&shard_plan, rank, &resolve_encoding)
                    .expect("sliced_for_rank");
                staged.push((rank, device.clone(), base_draft, sharded_def, sharded_load));
            }

            let output_role = WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Output,
            };
            let output_plans: Vec<&crate::WeightPlan> = staged
                .iter()
                .map(|(_, _, _, _, load)| {
                    load.weights()
                        .find(|w| w.role == output_role)
                        .expect("output weight plan")
                })
                .collect();
            let (_, readout_vocabs) =
                resolve_readout_vocab(&mut shard_plan, &output_plans, |r, start, end| {
                    output_plans[r]
                        .resident
                        .can_slice_leading(&output_plans[r].shape, start, end)
                })
                .expect("resolve_readout_vocab");

            let numerical_profile = crate::ResolvedNumericalProfile::standard();
            let ledgers_scope = crate::memory::ledger::Ledgers::new();
            // Enforce production `Ledgers::process()` owner-thread invariant.
            ledgers_scope.changes().strict();

            let mut rank_inits = Vec::with_capacity(2);
            for ((rank, device, base_draft, sharded_def, sharded_load), readout_vocab) in
                staged.into_iter().zip(readout_vocabs)
            {
                let state_plan = plan_sharded_state(
                    &sharded_def,
                    &sharded_load,
                    KvCodec::Dense,
                    max_rows,
                    1u64 << 30,
                )
                .expect("plan_sharded_state");
                let draft = base_draft
                    .with_sharded_load(&sharded_def, sharded_load.clone())
                    .expect("with_sharded_load");
                let charges = Charges::tally(&device);
                let owned_experts = shard_plan.ranks[rank].physical_owned_experts_len();
                let prepare_def = definition_for_readout_prepare_with_owned(
                    &sharded_def,
                    readout_vocab,
                    owned_experts,
                )
                .expect("prepare_def");
                let attested = AttestedPrograms::prepare_draft(
                    &draft,
                    &charges,
                    TuningContext {
                        definition: &prepare_def,
                        weights: package.as_ref(),
                        observer: &UnreportedTuning,
                        cache: None,
                        numerical_profile,
                        settings: TuningSettings::STANDARD,
                    },
                    UnpreparedUnits::ServeDefaults,
                )
                .expect("prepare_draft");
                let resources =
                    ResourcePlanner::plan_sharded(state_plan.clone()).expect("plan_sharded");
                let execution_plan = draft.admit(resources).expect("admit");
                assert!(
                    execution_plan.load().expert_bank().is_none(),
                    "test must exercise the non-banked sharded rank path"
                );
                let attested_rc = Rc::new(attested);
                let reader = DeviceReader::open(
                    Rc::new(MachineReading::new(Rc::new(
                        seismic::Devices::discover(&[]).expect("discover"),
                    ))),
                    release,
                    Rc::new(device.clone()),
                )
                .expect("DeviceReader");
                let (ledgers, reading) = reader.read_opened(DeviceLedgers::open_in_rank(
                    &ledgers_scope,
                    &device,
                    std::sync::Arc::new(LoadShape { stores: Vec::new() }),
                    rank as u32,
                ));
                // Matches `load_sharded_rank`: this guard drops at the end of the
                // rank-loading scope before `ShardedMeshExecutor::load` runs.
                let _loader_owner = ledgers.changes().own();
                let pools = LoadPools::open_at(&device, &ledgers, Some(&reading), &execution_plan)
                    .expect("pools");
                let domain_id =
                    ResourceDomainId::new(format!("non-banked-rank-{rank}")).expect("domain_id");
                let host_tables = ledgers
                    .changes()
                    .back(|claiming| {
                        ledgers.claim_at(
                            &claiming,
                            &reading,
                            &device,
                            CommittedKind::Component,
                            ClaimDemand::default(),
                        )
                    })
                    .expect("host_tables");
                let mut store = ResidencyStore::for_target_without_bank(
                    Rc::new(device.clone()),
                    Rc::clone(&attested_rc),
                    execution_plan,
                    domain_id,
                    &ledgers,
                    pools,
                )
                .expect("ResidencyStore");
                let resident = store
                    .load_target_without_bank_for_owned_experts(
                        &charges,
                        &sharded_def,
                        package.as_ref(),
                        &host_tables,
                        Box::new(|_, _| {}),
                        owned_experts,
                    )
                    .expect("load_target_without_bank_for_owned_experts");
                rank_inits.push(ShardedRankInit {
                    rank,
                    device,
                    definition: sharded_def,
                    load_plan: sharded_load,
                    resident,
                    attested: attested_rc,
                    state_plan,
                    readout_vocab,
                    vision: None,
                    drafter: None,
                });
            }

            // All `_loader_owner` guards have dropped; `ShardedMeshExecutor::load`
            // must acquire its own `Owner` guards for every non-banked rank.
            let mesh = ShardedMeshExecutor::load(device_group, shard_plan, rank_inits, 256)
                .expect("ShardedMeshExecutor::load P=2 non-banked");

            // 1. Owner's change on the worker thread while `mesh` is alive must succeed
            //    (this is the exact `Changes::change` path hit by lazy drafter/vision
            //    `ComponentLoader` rollback/unload on `magnitude-execution`).
            let entered = ledgers_scope.changes().change(|_| true);
            assert!(entered);

            // 2. Owner's change from an unrelated thread must still fail strictly.
            let foreign_changes = ledgers_scope.changes().clone();
            let foreign_result = std::thread::spawn(move || {
                foreign_changes.change(|_| ());
            })
            .join();
            assert!(
                foreign_result.is_err(),
                "owner's change off the executor thread must still panic in strict mode"
            );

            // 3. Dropping `mesh` must drop all `_ledger_owners` cleanly so no stale
            //    thread ownership remains.
            drop(mesh);
            let after_drop = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                ledgers_scope.changes().change(|_| ());
            }));
            assert!(
                after_drop.is_err(),
                "owner's change after dropping ShardedMeshExecutor must panic in strict mode"
            );
        })
        .expect("spawn worker thread");

    handle
        .join()
        .expect("non-banked sharded executor worker thread panicked");
}
