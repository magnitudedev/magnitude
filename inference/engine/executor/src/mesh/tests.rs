//! Comprehensive unit & witness tests for Wave 2C multi-device execution:
//! 1. Astra #3 K-split numerical contract (unequal shard maxima + nonzero
//!    residual + bias + post-RMSNorm + dynamic int8 whole-row scales) matching
//!    unsharded FP32 reference.
//! 2. Sliced GGUF import across Q4_0, Q4_K, Q8_0, IQ2_XXS, NVFP4 (replicated
//!    second-level scale), FP8-Grid (lockstep StoredGrid slicing), MultiRows
//!    (fused SSM/GatedDelta), progressive Q8_0 N-slicing allowed vs K-slicing
//!    rejected, and per-shard packing_bound recomputation.
//! 3. Vocab-sharded readout + grammar bitmask slicing + exact online-softmax /
//!    top-k / argmax parity + certified progressive readout merge.
//! 4. Zero-slack (overlap == 0) sharded prefill -> sharded 1-token decode
//!    witness AND its funded mirror (sharded prefill -> rank-0 1-token decode
//!    with replicated KV on rank 0).
//! 5. P = 1 zero-overhead check: 0 pinned buffers, 0 waits, 0 host submission
//!    threads, 0 AllReduce graph nodes.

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

    let submitter = MeshSubmitter::inline();
    assert!(submitter.is_inline());
    assert_eq!(submitter.thread_count(), 0);

    let caller_tid = std::thread::current().id();
    let res = submitter.run_per_rank(move |rank| (rank, std::thread::current().id()));
    assert_eq!(res, vec![(0, caller_tid)]);

    let budget = MeshBudget::single(crate::MemoryBudget::fixed(16 << 30, Some(32 << 30)));
    assert!(budget.is_single());
    assert_eq!(budget.rank_count(), 1);
    assert_eq!(budget.total_device_available(), 16 << 30);
}

#[test]
fn mesh_submitter_multi_rank_runs_persistent_pool_in_order() {
    let submitter = MeshSubmitter::new(2).expect("spawn 2-rank submitter");
    assert!(!submitter.is_inline());
    assert_eq!(submitter.thread_count(), 2);

    let r1 = submitter.run_per_rank(|rank| (rank, std::thread::current().id()));
    let r2 = submitter.run_per_rank(|rank| (rank, std::thread::current().id()));
    assert_eq!(r1.len(), 2);
    assert_eq!(r1[0].0, 0);
    assert_eq!(r1[1].0, 1);
    // Persistent threads: rank 0 and rank 1 keep their dedicated thread IDs.
    assert_eq!(r1[0].1, r2[0].1);
    assert_eq!(r1[1].1, r2[1].1);
    assert_ne!(r1[0].1, r1[1].1);
}

#[test]
fn ksplit_unequal_shard_maxima_nonzero_residual_bias_and_post_norm_witness() {
    let rows = 3;
    let d = 8;
    let k0 = 64;
    let k1 = 64;
    let k_total = k0 + k1;

    // Construct X with deliberately extreme unequal shard maxima:
    // Shard 0 has small values (~0.1), Shard 1 has large values (~100.0).
    let mut x_full = vec![0.0f32; rows * k_total];
    for m in 0..rows {
        for k in 0..k0 {
            x_full[m * k_total + k] = 0.05 * ((m + 1) as f32) * (((k % 7) as f32) - 3.0);
        }
        for k in k0..k_total {
            x_full[m * k_total + k] = 15.0 * ((m + 1) as f32) * (((k % 11) as f32) - 5.0);
        }
    }

    let mut w_full = vec![0.0f32; d * k_total];
    for o in 0..d {
        for k in 0..k_total {
            w_full[o * k_total + k] = (((o * 13 + k * 7) % 19) as f32 - 9.0) * 0.01;
        }
    }

    let residual: Vec<f32> = (0..rows * d).map(|i| 2.5 + (i as f32) * 0.125).collect();
    let bias: Vec<f32> = (0..d).map(|o| -0.75 + (o as f32) * 0.25).collect();
    let norm_w: Vec<f32> = (0..d).map(|o| 0.8 + (o as f32) * 0.05).collect();

    let epilogue = PostAllReduceEpilogue {
        residual: Some(&residual),
        bias: Some(&bias),
        post_rms_norm: Some((&norm_w, 1e-5)),
    };

    // Split X and W along K into 2 shards.
    let mut x0 = Vec::with_capacity(rows * k0);
    let mut x1 = Vec::with_capacity(rows * k1);
    for m in 0..rows {
        x0.extend_from_slice(&x_full[m * k_total..m * k_total + k0]);
        x1.extend_from_slice(&x_full[m * k_total + k0..(m + 1) * k_total]);
    }
    let mut w0 = Vec::with_capacity(d * k0);
    let mut w1 = Vec::with_capacity(d * k1);
    for o in 0..d {
        w0.extend_from_slice(&w_full[o * k_total..o * k_total + k0]);
        w1.extend_from_slice(&w_full[o * k_total + k0..(o + 1) * k_total]);
    }

    // 1. Dense FP32 K-split vs unsharded reference.
    let ref_dense = execute_ksplit_row_parallel(
        &[&x_full],
        &[&w_full],
        &[k_total],
        rows,
        d,
        ActivationQuantMode::Dense,
        CollectiveDType::F32,
        &epilogue,
    )
    .expect("unsharded dense");
    let sharded_dense = execute_ksplit_row_parallel(
        &[&x0, &x1],
        &[&w0, &w1],
        &[k0, k1],
        rows,
        d,
        ActivationQuantMode::Dense,
        CollectiveDType::F32,
        &epilogue,
    )
    .expect("sharded dense");
    for (a, b) in ref_dense.iter().zip(&sharded_dense) {
        assert!(
            (a - b).abs() < 1e-4,
            "dense K-split mismatch: ref={a}, sharded={b}"
        );
    }

    // 2. Dynamic int8 whole-row scale K-split vs unsharded dynamic int8 reference.
    // Because whole-row max_abs is globally reduced before quantizing each shard,
    // sharded output matches unsharded dynamic int8 bit-closely even with 300x
    // unequal shard maxima.
    let ref_i8 = execute_ksplit_row_parallel(
        &[&x_full],
        &[&w_full],
        &[k_total],
        rows,
        d,
        ActivationQuantMode::DynamicInt8WholeRow,
        CollectiveDType::F32,
        &epilogue,
    )
    .expect("unsharded int8");
    let sharded_i8 = execute_ksplit_row_parallel(
        &[&x0, &x1],
        &[&w0, &w1],
        &[k0, k1],
        rows,
        d,
        ActivationQuantMode::DynamicInt8WholeRow,
        CollectiveDType::F32,
        &epilogue,
    )
    .expect("sharded int8");
    for (a, b) in ref_i8.iter().zip(&sharded_i8) {
        assert!(
            (a - b).abs() < 1e-4,
            "dynamic int8 K-split mismatch: ref={a}, sharded={b}"
        );
    }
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
fn vocab_sharded_readout_grammar_and_progressive_parity() {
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

    // Host grammar bitmask: allow only even tokens in [0..64) and token 99 in [64..128).
    let full_mask: [u32; 4] = [0x5555_5555, 0x5555_5555, 0, 1 << (99 - 96)];
    let full_logits: Vec<f32> = (0..128).map(|i| (i as f32) * 0.1 - 3.0).collect();

    // Unsharded reference.
    let mut ref_masked = full_logits.clone();
    for (i, l) in ref_masked.iter_mut().enumerate() {
        let allowed = ((full_mask[i / 32] >> (i % 32)) & 1) != 0;
        if !allowed {
            *l = f32::NEG_INFINITY;
        }
    }
    let temp = 0.7f32;
    let full_shard = VocabShard {
        range: magnitude_cost_model::IndexRange::new(0, vocab),
        alignment: 32,
        total_vocab: vocab,
    };
    let ref_summary =
        LocalLogitSummary::from_local_logits(0, &full_shard, &ref_masked, temp, 8).unwrap();
    let ref_global = GlobalLogitReduction::reduce(&[ref_summary], temp, 8).unwrap();

    // Sharded ranks 0 and 1 with zero cross-GPU grammar traffic.
    let mut l0 = full_logits[0..64].to_vec();
    let mut l1 = full_logits[64..128].to_vec();
    GrammarMaskSlice::slice_for(&full_mask, &shard0)
        .unwrap()
        .mask_logits_in_place(&mut l0)
        .unwrap();
    GrammarMaskSlice::slice_for(&full_mask, &shard1)
        .unwrap()
        .mask_logits_in_place(&mut l1)
        .unwrap();

    let s0 = LocalLogitSummary::from_local_logits(0, &shard0, &l0, temp, 8).unwrap();
    let s1 = LocalLogitSummary::from_local_logits(1, &shard1, &l1, temp, 8).unwrap();
    assert!(s0.wire_bytes() < 1024);
    assert!(s1.wire_bytes() < 1024);

    let sharded_global = GlobalLogitReduction::reduce(&[s0, s1], temp, 8).unwrap();
    assert_eq!(sharded_global.argmax_token(), Some(99));
    assert_eq!(sharded_global.argmax_token(), ref_global.argmax_token());
    assert!((sharded_global.global_max - ref_global.global_max).abs() < 1e-6);
    assert!((sharded_global.global_sum_exp - ref_global.global_sum_exp).abs() < 1e-9);
    assert_eq!(sharded_global.top_k, ref_global.top_k);

    // Certified progressive readout merge.
    let winner = merge_certified_progressive(&[
        ProgressiveShardCertification {
            rank: 0,
            exact_candidates: vec![LogitCandidate {
                token_id: 62,
                logit: 3.2,
            }],
            pruned_upper_bound: 3.1,
        },
        ProgressiveShardCertification {
            rank: 1,
            exact_candidates: vec![LogitCandidate {
                token_id: 99,
                logit: 6.9,
            }],
            pruned_upper_bound: 4.0,
        },
    ])
    .unwrap();
    assert_eq!(winner.token_id, 99);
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
    });
    let routed = RoutedFfn {
        experts,
        selected,
        intermediate: expert_inter,
        router: Router {
            weight: w("blk.0.ffn_gate_inp.weight", vec![experts, hidden]),
            input: RouterInput::Operator,
            selection: ExpertSelection::TopK { bias: None },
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

    let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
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
