//! Mesh tests exercise rank-local decoder launches and the shared communicator.

use super::*;
use crate::mesh::{DeviceGroup, GlobalLogitReduction, LocalLogitSummary, MeshShardPlan};
use crate::operators::streams::StreamsGeometry;
use crate::programs::decoder::RowClass;
use crate::{ModelLoadPlan, PlannedMethod, ResourcePlanner};
use magnitude_family_contracts::{
    ModelDefinition, Operator, SublayerIndex, WeightKind, WeightRole, WeightScope,
};
use magnitude_kernels::entries;
use magnitude_state::{KvCodec, MeshSequenceState, MeshStateStore, StatePools, StateStore};
use seismic::kernel::{CertifiedTensor, RowRegime};
use seismic::{Charges, Contract, Device, Element, Pool, PoolCharges, PrecisionContract, Tensor};
use std::sync::Arc;
use std::time::Instant;

#[test]
fn rank_prefill_keeps_state_pools_disjoint_and_prices_padding() {
    let history = PoolOpening { bytes: 512, block: 256 };
    let banks = PoolOpening { bytes: 192, block: 96 };
    // Four reusable history blocks cannot back an unallocated bank.
    assert_eq!(history.remaining(4, 0) + banks.remaining(0, 1), 192);
    // A new block can also satisfy the opening, so count it only once.
    assert_eq!(history.remaining(1, 1), 256);
    assert_eq!(history.remaining(1, 2), 512);
    assert_eq!(banks.remaining(2, 0), 0);
}

#[test]
fn rank_prefill_credits_only_owned_workspace_once() {
    use crate::memory::ledger::{CommittedKind, Ledgers, LoadShape};
    use crate::memory::supply::Reading;
    use std::time::Duration;
    let scope = Ledgers::new();
    let rank = || scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
    let first = rank();
    let peer = rank();
    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    first.read(first.sampled(Instant::now()), Reading::device(1 << 30, 1 << 30, lag));
    let claim = |ledger: &crate::memory::ledger::Ledger, kind, bytes| {
        ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, kind, bytes)).unwrap()
    };
    let _constant = claim(&first, CommittedKind::Component, 17);
    let _peer = claim(&peer, CommittedKind::Scratch, 31);
    assert_eq!(first.estimate().rank_workspace_gap(128), 128);
    let workspace = claim(&first, CommittedKind::Scratch, 80);
    assert_eq!(first.estimate().rank_workspace_gap(128), 48);
    assert_eq!(first.estimate().rank_workspace_gap(64), 0);
    assert_eq!(peer.estimate().rank_workspace_gap(128), 97);
    drop(workspace);
    assert_eq!(first.estimate().rank_workspace_gap(128), 128);
}

fn open_cpu() -> Device {
    crate::test_support::open_backend(
        &seismic::Devices::discover(&[]).unwrap(),
        seismic::BackendName::Cpu,
    )
    .expect("open CPU rank")
}

fn f32_values(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn f32_tensor(charges: &Charges, shape: &[u64], values: impl IntoIterator<Item = f32>) -> Tensor {
    let bytes: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
    Tensor::from_host(charges, Element::f32(), shape, &bytes).unwrap()
}

#[test]
fn reduce_shard_argmax_rejects_nan_and_neg_inf_before_vocab_offset() {
    // All-NaN shard on nonzero `vocab_start` with sentinel `u32::MAX` MUST
    // return Err without overflowing `vocab_start + u32::MAX`.
    let err = reduce_shard_argmax(&[(0, 0, 1.5, 3), (1, 16384, f32::NAN, u32::MAX)])
        .expect_err("all-NaN shard must fail");
    assert!(err.contains("non-finite or empty shard"));

    // Partial-NaN shard (`val = NaN, local_idx = u32::MAX`) must fail.
    assert!(reduce_shard_argmax(&[(0, 0, f32::NAN, u32::MAX)]).is_err());

    // All-`-inf` shard must fail rather than silently emitting token 0.
    assert!(reduce_shard_argmax(&[(0, 0, f32::NEG_INFINITY, 0)]).is_err());
    assert!(reduce_shard_argmax(&[(1, 32768, f32::NEG_INFINITY, 0)]).is_err());

    // `+inf` shard must fail.
    assert!(reduce_shard_argmax(&[(1, 32768, f32::INFINITY, 5)]).is_err());

    // Valid finite shards with tie-break pick lowest global token id.
    assert_eq!(
        reduce_shard_argmax(&[(0, 0, 4.25, 10), (1, 16384, 4.25, 2)]).unwrap(),
        10
    );
    assert_eq!(
        reduce_shard_argmax(&[(0, 0, 4.25, 10), (1, 16384, 5.0, 2)]).unwrap(),
        16386
    );
}

#[test]
fn split_prefill_preserves_fragmented_causal_and_sliding_window_history() {
    use crate::domain::{HistoryAdvance, SlotAppends, row_histories};
    use magnitude_state::{HistoryDomainId, HistoryDomainLayout, OwnedAdvanceBindings};

    struct Fragmented {
        committed: Vec<usize>,
        destinations: [Vec<usize>; 1],
    }
    impl HistoryAdvance for Fragmented {
        fn position(&self) -> usize {
            self.committed.len()
        }
        fn bindings(&self) -> OwnedAdvanceBindings<'_> {
            OwnedAdvanceBindings {
                recurrent: &[],
                previous_bank: 0,
                previous_tape: 0,
                following_bank: 0,
                stop: self.destinations[0].len(),
                history: &[],
                destinations: &self.destinations,
            }
        }
        fn visible_ranges(&self, domain: HistoryDomainId, from: usize) -> Vec<(usize, usize)> {
            assert_eq!(domain.0, 0);
            self.committed
                .iter()
                .skip(from)
                .map(|&row| (row, 1))
                .collect()
        }
    }
    let advance = Fragmented {
        committed: (100..107).chain(40..45).chain(210..217).collect(),
        destinations: [(300..303)
            .chain(50..53)
            .chain(88..90)
            .chain(400..404)
            .chain(12..16)
            .collect()],
    };
    let physical: Vec<_> = advance
        .committed
        .iter()
        .chain(&advance.destinations[0])
        .copied()
        .collect();
    let device = open_cpu();
    let charges = Charges::tally(&device);
    let def = crate::planning::fixtures::fixture_definition();
    let load = ModelLoadPlan::derive(
        &crate::planning::fixtures::fixture_manifest(&def),
        &def,
        crate::ComponentSelection {
            head: false,
            vision: false,
        },
        crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cpu),
        PlannedMethod::Plain,
        default_sharded_limits(64),
    )
    .unwrap();
    let plan = plan_sharded_state(&def, &load, KvCodec::Dense, 64, 64 << 20).unwrap();
    let state = plan.target_state();
    for window in [None, Some(5), Some(12), Some(64)] {
        let mut domain = state.history[0].clone();
        domain.logical_rows = 2048;
        if let Some(rows) = window {
            let HistoryDomainLayout::Token { components } = domain.layout else {
                panic!("fixture must have token history")
            };
            domain.layout = HistoryDomainLayout::Window { rows, components };
        }
        let pool = Pool::open(
            &PoolCharges::one(&charges),
            Contract::DeviceOnly,
            state.granule,
            64 * state.granule,
        )
        .unwrap();
        let (store, _bindings) = StateStore::new(
            &charges,
            StatePools {
                history: pool,
                recurrent: None,
            },
            2048,
            2048,
            vec![domain],
            state.recurrent_components.clone(),
            state.bank_capacity,
        )
        .unwrap();
        let ordinary = SlotAppends::of(&store, &advance);
        let split = SlotAppends::every_domain(&store, &advance);
        for row in 0..16 {
            let end = advance.position() + row + 1;
            let expected = &physical[end.saturating_sub(window.unwrap_or(end))..end];
            for (appends, pass_start) in [(&ordinary, 0), (&split, row / 8 * 8)] {
                let histories =
                    row_histories(&store, &advance, appends, row, pass_start, None, &[]).unwrap();
                let history = &histories[0];
                assert_eq!(history.destination as usize, advance.destinations[0][row]);
                let stored = history
                    .visible
                    .iter()
                    .flat_map(|&[lo, hi]| lo as usize..hi as usize);
                let fresh = advance.destinations[0]
                    [pass_start + history.fresh_start as usize..=row]
                    .iter()
                    .copied();
                assert_eq!(
                    stored.chain(fresh).collect::<Vec<_>>(),
                    expected,
                    "window={window:?} row={row} pass={pass_start}"
                );
            }
        }
    }
}

// The fixture fixes the rank cohort. Comparing a requested two-rank topology
// against either indistinguishable singleton can legitimately be unresolved.
fn fixed_rank_placement(
    geom: &magnitude_cost_model::ModelGeometry,
    ranks: usize,
    full_model_overlap_funded: bool,
) -> magnitude_cost_model::PlacementPlan {
    use magnitude_cost_model::{
        DeviceCapability, InterconnectKind, LinkCurve, PlacementInput, WorkloadPrior,
        placement::select_placement,
    };
    let gpu = DeviceCapability::measured(1792e9, 419e12, 30 << 30, 10e-6);
    let workload = WorkloadPrior::request(2048, 1).uniform_scenario();
    let input = match ranks {
        1 => PlacementInput::single_device(gpu, geom.clone(), 256 << 20, workload),
        2 => PlacementInput::two_device(
            [gpu.clone(), gpu],
            LinkCurve::single_regime(InterconnectKind::PcieP2p, 10e-6, 24e9, 12e-6),
            geom.clone(),
            256 << 20,
            workload,
        ),
        _ => panic!("unsupported fixture rank count {ranks}"),
    };
    let mut placement = select_placement(&input, |plan| {
        Ok((plan.active_devices.len() == ranks).then_some(((), None)))
    })
    .expect("solve placement for the requested cohort")
    .plan;
    placement.full_model_overlap_funded = full_model_overlap_funded;
    placement
}

fn test_mesh_shard_plan(
    p: usize,
    decoder_vocab: u64,
    vocab_ranges: Vec<magnitude_cost_model::IndexRange>,
    full_model_overlap_funded: bool,
) -> MeshShardPlan {
    let geom = magnitude_cost_model::ModelGeometry::dense(256, 512, 4, 4, 4, decoder_vocab, 0.5625, 32);
    let mut placement = fixed_rank_placement(&geom, p, full_model_overlap_funded);
    placement.sublayers.vocab.ranges = vocab_ranges;
    placement.sublayers.vocab.alignment = 32;
    MeshShardPlan::from_placement(
        &placement,
        geom.q_heads,
        geom.kv_heads,
        geom.effective_head_dim(),
        geom.ffn_intermediate,
        geom.vocab,
    )
    .expect("MeshShardPlan from test placement")
}

fn test_output_weight_plan(
    rows: u64,
    hidden: u64,
    slice: crate::mesh::AxisSlice,
) -> crate::planning::WeightPlan {
    let bytes = rows * hidden * 4;
    crate::planning::WeightPlan {
        role: WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::Output,
        },
        component: crate::planning::ArtifactComponent {
            kind: crate::planning::ArtifactComponentKind::Target,
            identity: magnitude_artifacts::ArtifactIdentity([0; 32]),
        },
        source: Element::f32(),
        upload: Element::f32(),
        resident: Element::f32(),
        shape: vec![rows, hidden],
        descriptor: magnitude_family_contracts::WeightDescriptor::stored(
            "output.weight",
            [rows, hidden],
        ),
        source_bytes: bytes,
        resident_bytes: bytes,
        scale: None,
        bound: 0,
        holding: crate::planning::Holding::Whole,
        slice,
    }
}

#[test]
fn compute_sharded_full_output_tied_and_resident_greedy_tiebreak_and_full_logits() {
    use magnitude_cost_model::IndexRange;

    let device = crate::test_support::open_backend(
        &seismic::Devices::discover(&[]).unwrap(),
        seismic::BackendName::Cpu,
    )
    .unwrap();
    let charges = seismic::Charges::tally(&device);

    // Uneven physical output.weight rows: physical_vocab = 195 < decoder.vocabulary = 256.
    let decoder_vocab = 256u64;
    let physical_vocab = 195u64;
    let hidden = 8u64;

    // Build deterministic F32 weight matrix [195, 8] and hidden vector [8]
    // with a deliberate exact tie between rank 0 (token 17) and rank 1
    // (token 128 + 3 = 131), plus a second hidden vector where rank 1
    // strictly wins at token 128 + 42 = 170.
    let mut weights_host = vec![0.0f32; (physical_vocab * hidden) as usize];
    for v in 0..physical_vocab as usize {
        for h in 0..hidden as usize {
            weights_host[v * hidden as usize + h] = (((v * 13 + h * 7) % 19) as f32 - 9.0) * 0.05;
        }
    }
    // Force row 17 (rank 0) and row 131 (rank 1) to identical high dot product
    // with hidden_tie = [1, 0, ...], and row 170 (rank 1) to win on hidden_r1 = [0, 1, ...].
    for h in 0..hidden as usize {
        weights_host[17 * hidden as usize + h] = if h == 0 { 10.0 } else { 0.0 };
        weights_host[131 * hidden as usize + h] = if h == 0 { 10.0 } else { 0.0 };
        weights_host[170 * hidden as usize + h] = if h == 1 { 12.5 } else { 0.0 };
    }
    let weight_bytes: Vec<u8> = weights_host.iter().flat_map(|f| f.to_le_bytes()).collect();
    let mut full_weight_tensor =
        Tensor::zeros(&charges, Element::f32(), &[physical_vocab, hidden]).unwrap();
    full_weight_tensor.write_from_host(&weight_bytes).unwrap();

    let matvec_from_tensor = |t: &Tensor, hidden_vec: &[f32]| -> Vec<f32> {
        let rows = t.extents()[0] as usize;
        let cols = t.extents()[1] as usize;
        let raw = t.read_to_host().unwrap();
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|c| vals[r * cols + c] * hidden_vec[c])
                    .sum::<f32>()
            })
            .collect()
    };

    let hidden_tie = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let hidden_r1 = [0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let p1_logits_tie = matvec_from_tensor(&full_weight_tensor, &hidden_tie);
    let p1_logits_r1 = matvec_from_tensor(&full_weight_tensor, &hidden_r1);
    assert_eq!(p1_logits_tie.len(), physical_vocab as usize);

    // Test BOTH tied-embedding (full_model_overlap_funded = false, Full output)
    // AND full_model_resident (full_model_overlap_funded = true, Full output).
    for full_model_overlap_funded in [false, true] {
        // Deliberately un-clamped shard_plan (256 > 195) to verify clamping!
        let mut shard_plan = test_mesh_shard_plan(
            2,
            decoder_vocab,
            vec![IndexRange::new(0, 128), IndexRange::new(128, 256)],
            full_model_overlap_funded,
        );
        let wp0 = test_output_weight_plan(physical_vocab, hidden, crate::mesh::AxisSlice::Full);
        let wp1 = test_output_weight_plan(physical_vocab, hidden, crate::mesh::AxisSlice::Full);
        let (vocab, assignments) =
            resolve_readout_vocab(&mut shard_plan, &[&wp0, &wp1], |_r, s, e| {
                full_weight_tensor.slice_leading(s, e).is_ok()
            })
            .expect("resolve_readout_vocab");

        assert_eq!(vocab, physical_vocab);
        assert_eq!(shard_plan.total_vocab, physical_vocab);
        assert_eq!(
            assignments,
            vec![
                RankReadoutVocab {
                    vocab_start: 0,
                    vocab_len: 128,
                    vocab_sharded: true,
                    slice_output_weight_view: true,
                },
                RankReadoutVocab {
                    vocab_start: 128,
                    vocab_len: 67,
                    vocab_sharded: true,
                    slice_output_weight_view: true,
                },
            ]
        );
        assert_eq!(
            assignments.iter().map(|a| a.vocab_len).sum::<u64>(),
            physical_vocab
        );

        // Slice the full weight tensor zero-copy per rank and verify BOTH
        // ordinary greedy argmax AND full-logit GlobalLogitReduction parity with P=1.
        for (hidden_vec, ref_logits, expected_tok) in [
            (&hidden_tie, &p1_logits_tie, 17u32),
            (&hidden_r1, &p1_logits_r1, 170u32),
        ] {
            let mut argmax_shards = Vec::new();
            let mut summaries = Vec::new();
            let mut assembled_full = vec![0.0f32; vocab as usize];

            for (r_idx, a) in assignments.iter().enumerate() {
                let sliced = full_weight_tensor
                    .slice_leading(a.vocab_start, a.vocab_start + a.vocab_len)
                    .expect("zero-copy slice_leading");
                assert_eq!(sliced.extents(), &[a.vocab_len, hidden]);
                let local_logits = matvec_from_tensor(&sliced, hidden_vec);
                assert_eq!(local_logits.len(), a.vocab_len as usize);

                // Local argmax with lowest-index tie-break (matching device kernel).
                let mut best_val = f32::NEG_INFINITY;
                let mut best_idx = 0u32;
                for (i, &v) in local_logits.iter().enumerate() {
                    if v > best_val {
                        best_val = v;
                        best_idx = i as u32;
                    }
                }
                argmax_shards.push((r_idx, a.vocab_start, best_val, best_idx));

                let shard = crate::mesh::VocabShard {
                    range: IndexRange::new(a.vocab_start, a.vocab_start + a.vocab_len),
                    alignment: shard_plan.ranks[r_idx].vocab.alignment,
                    total_vocab: vocab,
                };
                summaries.push(
                    LocalLogitSummary::from_local_logits(r_idx, &shard, &local_logits, 1.0, 64)
                        .unwrap(),
                );
                let start = a.vocab_start as usize;
                let end = start + local_logits.len();
                assembled_full[start..end].copy_from_slice(&local_logits);
            }

            // 1. Greedy readout matches expected global token ID (and lowest-ID tie-break).
            let greedy_tok = reduce_shard_argmax(&argmax_shards).unwrap();
            assert_eq!(greedy_tok, expected_tok);

            // 2. Full logits match P=1 exact length and bit-for-bit values.
            assert_eq!(assembled_full.len(), physical_vocab as usize);
            assert_eq!(assembled_full, *ref_logits);

            // 3. GlobalLogitReduction matches P=1 reference.
            let ref_shard = crate::mesh::VocabShard {
                range: IndexRange::new(0, physical_vocab),
                alignment: 32,
                total_vocab: physical_vocab,
            };
            let ref_summary =
                LocalLogitSummary::from_local_logits(0, &ref_shard, ref_logits, 1.0, 64).unwrap();
            let ref_red = GlobalLogitReduction::reduce(&[ref_summary], 1.0, 64).unwrap();
            let sharded_red = GlobalLogitReduction::reduce(&summaries, 1.0, 64).unwrap();
            assert_eq!(sharded_red.argmax_token(), Some(expected_tok));
            assert_eq!(sharded_red.argmax_token(), ref_red.argmax_token());
            assert!((sharded_red.global_max - ref_red.global_max).abs() < 1e-6);
            assert!((sharded_red.global_sum_exp - ref_red.global_sum_exp).abs() < 1e-9);
            assert_eq!(sharded_red.top_k, ref_red.top_k);
        }
    }

    // Also verify Inkling-2-Mini scale uneven physical vocab (200058 < 201024).
    let mut inkling_plan = test_mesh_shard_plan(
        2,
        201_024,
        vec![
            IndexRange::new(0, 100_512),
            IndexRange::new(100_512, 201_024),
        ],
        false,
    );
    let wp0 = test_output_weight_plan(200_058, 64, crate::mesh::AxisSlice::Full);
    let wp1 = test_output_weight_plan(200_058, 64, crate::mesh::AxisSlice::Full);
    let (vocab, assignments) =
        resolve_readout_vocab(&mut inkling_plan, &[&wp0, &wp1], |_, _, _| true).unwrap();
    assert_eq!(vocab, 200_058);
    assert_eq!(inkling_plan.total_vocab, 200_058);
    assert_eq!(assignments[0].vocab_start, 0);
    assert_eq!(assignments[0].vocab_len, 100_512);
    assert_eq!(assignments[1].vocab_start, 100_512);
    assert_eq!(assignments[1].vocab_len, 99_546);
    assert!(
        assignments
            .iter()
            .all(|a| a.vocab_sharded && a.slice_output_weight_view)
    );
}

#[test]
fn compute_sharded_full_output_fallbacks_and_p1_invariance() {
    use magnitude_cost_model::IndexRange;

    // 1. P = 1: completely unchanged (not sharded, no view slice).
    let mut p1_plan = test_mesh_shard_plan(1, 256, vec![IndexRange::new(0, 256)], true);
    let wp0 = test_output_weight_plan(256, 64, crate::mesh::AxisSlice::Full);
    let (vocab, assign) = resolve_readout_vocab(&mut p1_plan, &[&wp0], |_, _, _| true).unwrap();
    assert_eq!(vocab, 256);
    assert_eq!(
        assign,
        vec![RankReadoutVocab {
            vocab_start: 0,
            vocab_len: 256,
            vocab_sharded: false,
            slice_output_weight_view: false,
        }]
    );

    // 2. P = 2 with physical_vocab < 64: fails closed with Err.
    let mut tiny_plan = test_mesh_shard_plan(
        2,
        48,
        vec![IndexRange::new(0, 32), IndexRange::new(32, 48)],
        false,
    );
    let wp_tiny = test_output_weight_plan(48, 64, crate::mesh::AxisSlice::Full);
    assert!(resolve_readout_vocab(&mut tiny_plan, &[&wp_tiny, &wp_tiny], |_, _, _| true).is_err());

    // 3. P = 2 with unsupported layout on rank 1 (can_slice returns false): fails closed with Err.
    let mut exotic_plan = test_mesh_shard_plan(
        2,
        256,
        vec![IndexRange::new(0, 128), IndexRange::new(128, 256)],
        false,
    );
    let wp_full = test_output_weight_plan(256, 64, crate::mesh::AxisSlice::Full);
    assert!(resolve_readout_vocab(&mut exotic_plan, &[&wp_full, &wp_full], |r, _, _| r == 0).is_err());

    // 4. P = 2 with physically row-sliced output.weight (AxisSlice::Rows):
    //    keeps slice_output_weight_view = false and clamps total_vocab to summed rows.
    let mut sliced_plan = test_mesh_shard_plan(
        2,
        256,
        vec![IndexRange::new(0, 128), IndexRange::new(128, 256)],
        false,
    );
    let wp_r0 =
        test_output_weight_plan(128, 64, crate::mesh::AxisSlice::Rows { start: 0, len: 128 });
    let wp_r1 = test_output_weight_plan(
        67,
        64,
        crate::mesh::AxisSlice::Rows {
            start: 128,
            len: 67,
        },
    );
    let (vocab, assign) =
        resolve_readout_vocab(&mut sliced_plan, &[&wp_r0, &wp_r1], |_, _, _| false).unwrap();
    assert_eq!(vocab, 195);
    assert_eq!(sliced_plan.total_vocab, 195);
    assert_eq!(
        assign,
        vec![
            RankReadoutVocab {
                vocab_start: 0,
                vocab_len: 128,
                vocab_sharded: true,
                slice_output_weight_view: false,
            },
            RankReadoutVocab {
                vocab_start: 128,
                vocab_len: 67,
                vocab_sharded: true,
                slice_output_weight_view: false,
            },
        ]
    );
}

#[test]
fn readout_vocab_sole_nonzero_rank_survivor_and_malformed_partition_rejection() {
    use crate::mesh::AxisSlice;
    use magnitude_cost_model::IndexRange;

    // 1. Sole nonzero-rank survivor: rank 0 has Rows [0, 0), rank 1 has Rows [0, 128).
    //    Participation is derived solely from `RankReadoutVocab` (`vocab_len > 0`),
    //    so rank 1 (and ONLY rank 1) runs readout and produces exact greedy + full logits.
    let vocab_v = 128u64;
    let mut plan = test_mesh_shard_plan(
        2,
        vocab_v,
        vec![IndexRange::new(0, 0), IndexRange::new(0, vocab_v)],
        false,
    );
    let wp_r0 = test_output_weight_plan(0, 64, AxisSlice::Rows { start: 0, len: 0 });
    let wp_r1 = test_output_weight_plan(
        vocab_v,
        64,
        AxisSlice::Rows {
            start: 0,
            len: vocab_v,
        },
    );
    let (vocab, assign) = resolve_readout_vocab(&mut plan, &[&wp_r0, &wp_r1], |_, _, _| false)
        .expect("sole nonzero-rank survivor must resolve cleanly");
    assert_eq!(vocab, vocab_v);
    assert_eq!(assign[0].vocab_len, 0);
    assert_eq!(assign[1].vocab_start, 0);
    assert_eq!(assign[1].vocab_len, vocab_v);
    assert!(!assign[1].vocab_sharded);
    assert!(!assign[1].slice_output_weight_view);

    // Simulate runtime readout over participating ranks only (`vocab_len > 0`):
    // rank 0 skipped, rank 1 supplies all 128 logits with peak at token 93.
    let mut ref_logits = vec![-1.0f32; vocab_v as usize];
    ref_logits[93] = 7.25;
    let mut argmax_shards = Vec::new();
    let mut summaries = Vec::new();
    let mut full = vec![0.0f32; vocab as usize];
    for (r_idx, a) in assign.iter().enumerate() {
        if a.vocab_len == 0 {
            continue;
        }
        let local = &ref_logits[a.vocab_start as usize..(a.vocab_start + a.vocab_len) as usize];
        let (best_idx, &best_val) = local
            .iter()
            .enumerate()
            .max_by(|(ia, va), (ib, vb)| va.total_cmp(vb).then_with(|| ib.cmp(ia)))
            .unwrap();
        argmax_shards.push((r_idx, a.vocab_start, best_val, best_idx as u32));
        let shard = crate::mesh::VocabShard {
            range: IndexRange::new(a.vocab_start, a.vocab_start + a.vocab_len),
            alignment: 32,
            total_vocab: vocab,
        };
        summaries
            .push(LocalLogitSummary::from_local_logits(r_idx, &shard, local, 1.0, 64).unwrap());
        full[a.vocab_start as usize..(a.vocab_start + a.vocab_len) as usize].copy_from_slice(local);
    }
    assert_eq!(argmax_shards.len(), 1);
    assert_eq!(argmax_shards[0].0, 1);
    assert_eq!(reduce_shard_argmax(&argmax_shards).unwrap(), 93);
    assert_eq!(full, ref_logits);
    let red = GlobalLogitReduction::reduce(&summaries, 1.0, 64).unwrap();
    assert_eq!(red.argmax_token(), Some(93));

    // 2. Malformed physical partitions MUST return explicit Err:
    let base_plan = || {
        test_mesh_shard_plan(
            2,
            128,
            vec![IndexRange::new(0, 64), IndexRange::new(64, 128)],
            false,
        )
    };

    // 2a. Gap: [0, 64) + [96, 128).
    let wp_gap0 = test_output_weight_plan(64, 64, AxisSlice::Rows { start: 0, len: 64 });
    let wp_gap1 = test_output_weight_plan(32, 64, AxisSlice::Rows { start: 96, len: 32 });
    let err = resolve_readout_vocab(&mut base_plan(), &[&wp_gap0, &wp_gap1], |_, _, _| true)
        .expect_err("gap must fail");
    assert!(
        err.contains("breaks contiguous partition"),
        "unexpected: {err}"
    );

    // 2b. Overlap: [0, 96) + [64, 128).
    let wp_ov0 = test_output_weight_plan(96, 64, AxisSlice::Rows { start: 0, len: 96 });
    let wp_ov1 = test_output_weight_plan(64, 64, AxisSlice::Rows { start: 64, len: 64 });
    let err = resolve_readout_vocab(&mut base_plan(), &[&wp_ov0, &wp_ov1], |_, _, _| true)
        .expect_err("overlap must fail");
    assert!(
        err.contains("breaks contiguous partition"),
        "unexpected: {err}"
    );

    // 2c. Rank-0 Full (e.g. rank-0 drafter sharing Target::Output) + ranks 1..P Rows:
    // valid when contiguous and matching physical_vocab, with rank 0 slicing its view;
    // falls back to rank-0-only full readout when rank 0 cannot slice; rejects malformed
    // mixes (Rows on rank 0 + Full on rank 1, or mismatched physical_vocab).
    let wp_full = test_output_weight_plan(128, 64, AxisSlice::Full);
    let wp_rows = test_output_weight_plan(64, 64, AxisSlice::Rows { start: 64, len: 64 });
    let (v_mixed, assign_mixed) =
        resolve_readout_vocab(&mut base_plan(), &[&wp_full, &wp_rows], |_, _, _| true)
            .expect("valid rank-0 Full + rank-1 Rows must succeed");
    assert_eq!(v_mixed, 128);
    assert_eq!(
        assign_mixed,
        vec![
            RankReadoutVocab {
                vocab_start: 0,
                vocab_len: 64,
                vocab_sharded: true,
                slice_output_weight_view: true,
            },
            RankReadoutVocab {
                vocab_start: 64,
                vocab_len: 64,
                vocab_sharded: true,
                slice_output_weight_view: false,
            },
        ]
    );
    let (v_fb, assign_fb) =
        resolve_readout_vocab(&mut base_plan(), &[&wp_full, &wp_rows], |_, _, _| false)
            .expect("rank-0 Full + rank-1 Rows must fall back when rank 0 cannot slice");
    assert_eq!(v_fb, 128);
    assert_eq!(
        assign_fb,
        vec![
            RankReadoutVocab {
                vocab_start: 0,
                vocab_len: 128,
                vocab_sharded: false,
                slice_output_weight_view: false,
            },
            RankReadoutVocab {
                vocab_start: 0,
                vocab_len: 0,
                vocab_sharded: false,
                slice_output_weight_view: false,
            },
        ]
    );
    let err = resolve_readout_vocab(&mut base_plan(), &[&wp_gap0, &wp_full], |_, _, _| true)
        .expect_err("Rows on rank 0 + Full on rank 1 must fail");
    assert!(err.contains("invalid slice"), "unexpected: {err}");
    let wp_full_wrong = test_output_weight_plan(96, 64, AxisSlice::Full);
    let err = resolve_readout_vocab(&mut base_plan(), &[&wp_full_wrong, &wp_rows], |_, _, _| {
        true
    })
    .expect_err("rank-0 Full with wrong physical_vocab must fail");
    assert!(err.contains("!= partitioned vocab"), "unexpected: {err}");

    // 2d. Non-Rows slice (Cols).
    let wp_cols = test_output_weight_plan(64, 32, AxisSlice::Cols { start: 0, len: 32 });
    let err = resolve_readout_vocab(&mut base_plan(), &[&wp_gap0, &wp_cols], |_, _, _| true)
        .expect_err("Cols slice must fail");
    assert!(err.contains("invalid slice"), "unexpected: {err}");

    // 2e. Extent mismatch (shape[0] != Rows.len).
    let wp_mismatch = test_output_weight_plan(32, 64, AxisSlice::Rows { start: 0, len: 64 });
    let err = resolve_readout_vocab(&mut base_plan(), &[&wp_mismatch, &wp_rows], |_, _, _| true)
        .expect_err("extent mismatch must fail");
    assert!(err.contains("!= AxisSlice::Rows len"), "unexpected: {err}");

    // 2f. Zero total vocab (all Full with 0 rows, and all Rows with 0 len).
    let wp_zero_full = test_output_weight_plan(0, 64, AxisSlice::Full);
    let err = resolve_readout_vocab(
        &mut base_plan(),
        &[&wp_zero_full, &wp_zero_full],
        |_, _, _| true,
    )
    .expect_err("zero-row Full must fail");
    assert!(err.contains("0 rows"), "unexpected: {err}");

    let wp_zero_rows = test_output_weight_plan(0, 64, AxisSlice::Rows { start: 0, len: 0 });
    let err = resolve_readout_vocab(
        &mut base_plan(),
        &[&wp_zero_rows, &wp_zero_rows],
        |_, _, _| true,
    )
    .expect_err("zero-row Rows must fail");
    assert!(err.contains("0 total rows"), "unexpected: {err}");
}

#[test]
fn tied_and_resident_readout_matches_single_rank_on_cpu() {
    use magnitude_cost_model::IndexRange;

    let device = crate::test_support::open_backend(
        &seismic::Devices::discover(&[]).unwrap(),
        seismic::BackendName::Cpu,
    )
    .unwrap();
    let charges = seismic::Charges::tally(&device);

    // 1. Verify `shard_model_definition` propagates per-rank `active_vocabulary()`
    //    for BOTH tied-embedding (`full_model_overlap_funded = false`) and
    //    `full_model_resident` (`full_model_overlap_funded = true`) while keeping
    //    `decoder.vocabulary` full-size for `token_embd` lookup.
    let base_def = crate::planning::fixtures::fixture_definition();
    let full_vocab = base_def.decoder.vocabulary;
    let shard_vocab = full_vocab / 2;
    assert!(
        shard_vocab >= 32 && shard_vocab.is_multiple_of(32),
        "fixture vocab {full_vocab} must split on 32-token boundary"
    );
    let hidden = base_def.decoder.hidden;
    for full_model_overlap_funded in [false, true] {
        let mut placement = test_placement_for_definition(
            &base_def,
            magnitude_cost_model::ExpertPlacement::Replicated,
            full_model_overlap_funded,
        );
        placement.sublayers.attention.q_head_ranges =
            vec![IndexRange::new(0, 1), IndexRange::new(1, 2)];
        placement.sublayers.attention.kv_head_ranges =
            vec![IndexRange::new(0, 1), IndexRange::new(0, 1)];
        placement.sublayers.attention.kv_replicated = true;
        placement.sublayers.vocab.ranges = vec![
            IndexRange::new(0, shard_vocab),
            IndexRange::new(shard_vocab, full_vocab),
        ];
        placement.sublayers.vocab.alignment = 32;
        let mut shard_plan = MeshShardPlan::from_definition(&base_def, &placement)
            .expect("MeshShardPlan from fixture_definition");
        let wp0 = test_output_weight_plan(full_vocab, hidden, crate::mesh::AxisSlice::Full);
        let wp1 = test_output_weight_plan(full_vocab, hidden, crate::mesh::AxisSlice::Full);
        let (resolved_v, readout_vocabs) =
            resolve_readout_vocab(&mut shard_plan, &[&wp0, &wp1], |r, s, e| {
                let wp = if r == 0 { &wp0 } else { &wp1 };
                wp.resident.can_slice_leading(&wp.shape, s, e)
            })
            .expect("resolve_readout_vocab");
        assert_eq!(resolved_v, full_vocab);
        let base_exit_desc = crate::operators::exit_output_descriptor(&base_def.decoder).unwrap();
        for (rank, &rv) in readout_vocabs.iter().enumerate() {
            let sharded_def = shard_model_definition(&base_def, &shard_plan, rank)
                .expect("shard_model_definition");
            // Physical weight-import definition MUST keep `exit_output_descriptor`
            // identical to `base_def` so banked `load_target_with_placement` and
            // non-banked weight import match the admitted `WeightPlan` descriptor.
            assert_eq!(
                crate::operators::exit_output_descriptor(&sharded_def.decoder).unwrap(),
                base_exit_desc,
                "shard_model_definition must not alter exit_output_descriptor identity"
            );
            let prepare_def = definition_for_readout_prepare(&sharded_def, rv)
                .expect("definition_for_readout_prepare");
            assert_eq!(
                prepare_def.decoder.vocabulary, full_vocab,
                "decoder.vocabulary must remain full-size for token_embd lookup"
            );
            assert_eq!(
                prepare_def.decoder.active_vocabulary(),
                shard_vocab,
                "prepare active_vocabulary() must match rank {rank} compute-sharded readout V"
            );
        }
    }

    let kernel = device
        .prepare_kernel_with_regime::<entries::readout_head_rows::Entry>(
            &crate::operators::compiled::readout_head_spec(
                Element::f32(),
                Element::f32(),
                Element::f32(),
                true,
                false,
                None,
                PrecisionContract::default(),
            ),
            RowRegime::Decode,
        )
        .unwrap();
    let full_weight = f32_tensor(
        &charges,
        &[full_vocab, hidden],
        (0..full_vocab * hidden).map(|i| (((i * 17 + 3) % 29) as f32 - 14.) * 0.05),
    );
    let hidden_t = f32_tensor(
        &charges,
        &[1, 1, hidden],
        (0..hidden).map(|i| i as f32 * 0.13 - 1.5),
    );
    let norm_t = f32_tensor(
        &charges,
        &[hidden],
        (0..hidden).map(|i| 0.8 + i as f32 * 0.02),
    );
    let out_rows = Tensor::from_host(&charges, Element::u32(), &[1], &0u32.to_le_bytes()).unwrap();
    let run_readout = |v_rows: u64, weight: &Tensor| {
        let mut out = Tensor::zeros(&charges, Element::f32(), &[1, v_rows]).unwrap();
        kernel
            .dispatch_in_place(&entries::readout_head_rows::Args {
                hidden: &hidden_t,
                norm: Some(&norm_t),
                weight,
                out_rows: CertifiedTensor::host(&out_rows),
                weight_scale: None,
                eps: 1e-5,
                out: &mut out,
            })
            .unwrap();
        f32_values(&out)
    };
    let ref_logits = run_readout(full_vocab, &full_weight);
    let view0 = full_weight.slice_leading(0, shard_vocab).unwrap();
    let view1 = full_weight.slice_leading(shard_vocab, full_vocab).unwrap();
    let sharded0 = run_readout(shard_vocab, &view0);
    let sharded1 = run_readout(shard_vocab, &view1);
    assert_eq!(ref_logits.len(), full_vocab as usize);
    assert_eq!(sharded0.len(), shard_vocab as usize);
    assert_eq!(sharded1.len(), shard_vocab as usize);
    let mut combined = Vec::with_capacity(full_vocab as usize);
    combined.extend_from_slice(&sharded0);
    combined.extend_from_slice(&sharded1);
    assert_eq!(combined, ref_logits);

    // When rank 1 cannot slice a tied weight, resolve_readout_vocab fails closed.
    {
        let mut plan = test_mesh_shard_plan(
            2,
            full_vocab,
            vec![
                IndexRange::new(0, shard_vocab),
                IndexRange::new(shard_vocab, full_vocab),
            ],
            false,
        );
        let wp = test_output_weight_plan(full_vocab, hidden, crate::mesh::AxisSlice::Full);
        assert!(resolve_readout_vocab(&mut plan, &[&wp, &wp], |r, _, _| r == 0).is_err());
    }

    // A padded token vocabulary can exceed the number of physical output rows.
    {
        let physical_vocab = shard_vocab + 32; // e.g. 96 < 128 (or full_vocab/2 + 32)
        assert!(physical_vocab < full_vocab);
        let mut placement = test_placement_for_definition(
            &base_def,
            magnitude_cost_model::ExpertPlacement::Replicated,
            false,
        );
        placement.sublayers.attention.q_head_ranges =
            vec![IndexRange::new(0, 1), IndexRange::new(1, 2)];
        placement.sublayers.attention.kv_head_ranges =
            vec![IndexRange::new(0, 1), IndexRange::new(0, 1)];
        placement.sublayers.attention.kv_replicated = true;
        placement.sublayers.vocab.ranges = vec![
            IndexRange::new(0, shard_vocab),
            IndexRange::new(shard_vocab, full_vocab),
        ];
        placement.sublayers.vocab.alignment = 32;
        let mut plan = MeshShardPlan::from_definition(&base_def, &placement)
            .expect("MeshShardPlan from fixture_definition");
        let wp = test_output_weight_plan(physical_vocab, hidden, crate::mesh::AxisSlice::Full);
        let (resolved_v, vocabs) = resolve_readout_vocab(&mut plan, &[&wp, &wp], |_, s, e| {
            wp.resident.can_slice_leading(&wp.shape, s, e)
        })
        .unwrap();
        assert_eq!(resolved_v, physical_vocab);
        assert_eq!(vocabs[0].vocab_len, shard_vocab);
        assert_eq!(vocabs[1].vocab_len, 32);

        let sharded0 = shard_model_definition(&base_def, &plan, 0).unwrap();
        let sharded1 = shard_model_definition(&base_def, &plan, 1).unwrap();
        let def0 = definition_for_readout_prepare(&sharded0, vocabs[0]).unwrap();
        let def1 = definition_for_readout_prepare(&sharded1, vocabs[1]).unwrap();
        assert_eq!(def0.decoder.vocabulary, full_vocab);
        assert_eq!(def0.decoder.active_vocabulary(), shard_vocab);
        assert_eq!(def1.decoder.vocabulary, full_vocab);
        assert_eq!(def1.decoder.active_vocabulary(), 32);

        let phys_weight = full_weight.slice_leading(0, physical_vocab).unwrap();
        let phys_ref = run_readout(physical_vocab, &phys_weight);
        let v0 = phys_weight.slice_leading(0, shard_vocab).unwrap();
        let v1 = phys_weight
            .slice_leading(shard_vocab, physical_vocab)
            .unwrap();
        let s0 = run_readout(def0.decoder.active_vocabulary(), &v0);
        let s1 = run_readout(def1.decoder.active_vocabulary(), &v1);
        let mut phys_combined = Vec::with_capacity(physical_vocab as usize);
        phys_combined.extend_from_slice(&s0);
        phys_combined.extend_from_slice(&s1);
        assert_eq!(phys_combined, phys_ref);
    }
}

#[test]
fn decoder_row_form_and_launch_work_are_independent() {
    use crate::operation::{LaunchWork, WorkKind};
    for (rows, work, grouped, label) in [
        (1, WorkKind::Prefill, false, LaunchWork::Prompt),
        (4, WorkKind::Verify, false, LaunchWork::Generation),
        (64, WorkKind::Verify, true, LaunchWork::Generation),
        (64, WorkKind::Prefill, true, LaunchWork::Prompt),
        (1, WorkKind::Decode, false, LaunchWork::Generation),
    ] {
        assert_eq!(RowClass::from_shape(rows, 1).is_prefill(), grouped);
        assert_eq!(LaunchWork::of([work]), label);
    }
}

#[test]
fn streamed_decode_chunk_size_bounds_prompt_tail_to_bank_decode_rows() {
    // `M > VERIFY_ROWS` (`!decodes(M)`): returns `None` for Prefill and
    // zero-acceptable Verify -> runs directly through `StepRoute::Grouped`.
    assert_eq!(max_streamed_rows_for(64, Some(1), StreamedChunkMode::Prefill), None);
    assert_eq!(max_streamed_rows_for(17, Some(1), StreamedChunkMode::Prefill), None);
    assert_eq!(max_streamed_rows_for(64, Some(32), StreamedChunkMode::Prefill), None);
    assert_eq!(max_streamed_rows_for(64, Some(1), StreamedChunkMode::Verify { acceptable: 0 }), None);
    // `decode_rows < M <= VERIFY_ROWS`: returns `Some(decode_rows)` for BOTH
    // Prefill and Verify (including `step_tokens_all_row_logits`).
    assert_eq!(max_streamed_rows_for(16, Some(1), StreamedChunkMode::Prefill), Some(1));
    assert_eq!(max_streamed_rows_for(10, Some(4), StreamedChunkMode::Prefill), Some(4));
    assert_eq!(max_streamed_rows_for(10, Some(4), StreamedChunkMode::Verify { acceptable: 0 }), Some(4));
    assert_eq!(max_streamed_rows_for(10, Some(4), StreamedChunkMode::Verify { acceptable: 3 }), Some(4));
    assert_eq!(max_streamed_rows_for(20, Some(4), StreamedChunkMode::Verify { acceptable: 3 }), Some(4));
    // Within decode_rows or non-streamed/resident (None): no chunking.
    assert_eq!(max_streamed_rows_for(1, Some(1), StreamedChunkMode::Prefill), None);
    assert_eq!(max_streamed_rows_for(4, Some(4), StreamedChunkMode::Prefill), None);
    assert_eq!(max_streamed_rows_for(64, None, StreamedChunkMode::Prefill), None);
    assert_eq!(max_streamed_rows_for(16, None, StreamedChunkMode::Prefill), None);

    // Bidirectional conditioning overlays are never split across chunks and
    // fail closed if a single overlay exceeds max chunk capacity.
    let bytes = vec![0u8; 3 * 16];
    let overlay = ConditioningOverlay {
        row_start: 2,
        row_end: 5,
        f32_bytes: &bytes,
    };
    let chunks = plan_streamed_chunks(8, 4, Some(&[overlay])).unwrap();
    assert_eq!(chunks, vec![0..2, 2..6, 6..8]);
    assert!(plan_streamed_chunks(8, 2, Some(&[overlay])).is_err());
}

#[test]
fn transactional_multi_chunk_validates_rolls_back_on_refusal_and_aggregates_timings() {
    // 1. Whole-call validation rejects empty tokens, short/extra coords,
    //    and context overflow BEFORE any chunking or slice indexing.
    assert!(validate_step_inputs(0, 64, &[], None).is_err());
    assert!(
        validate_step_inputs(0, 64, &[1, 2, 3, 4], Some(&[[0; 3]; 2])).is_err(),
        "short coords must fail before chunking"
    );
    assert!(
        validate_step_inputs(0, 64, &[1, 2], Some(&[[0; 3]; 4])).is_err(),
        "extra coords must fail before chunking"
    );
    assert!(
        validate_step_inputs(62, 64, &[1, 2, 3, 4], None).is_err(),
        "context overflow must fail before committing any chunk prefix"
    );
    assert!(validate_step_inputs(5, 64, &[1, 2, 3, 4, 5, 6], Some(&[[0; 3]; 6])).is_ok());

    // 2. Real 2-rank CPU MeshStateStore at non-page-aligned initial position 5
    //    with committed NGram tokens [10, 20, 30, 40, 50]:
    //    Inject refusal on chunk 2 of a 3-chunk step, verify `seq` is 100%
    //    unmutated (position, NGram committed_tokens, occupied rows), then
    //    retry the exact same input and verify exact parity with an
    //    uninterrupted run plus additive timing aggregation.
    let catalog = seismic::Devices::discover(&[]).unwrap();
    let (dev0, tally0) = seismic::testing::open_backend_tallied(
        &catalog,
        seismic::BackendName::Cpu,
        Default::default(),
    )
    .unwrap();
    let (dev1, tally1) = seismic::testing::open_backend_tallied(
        &catalog,
        seismic::BackendName::Cpu,
        Default::default(),
    )
    .unwrap();
    let base_def = crate::planning::fixtures::fixture_definition();
    let manifest = crate::planning::fixtures::fixture_manifest(&base_def);
    let load = ModelLoadPlan::derive(
        &manifest,
        &base_def,
        crate::ComponentSelection {
            head: false,
            vision: false,
        },
        crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cpu),
        crate::PlannedMethod::Plain,
        default_sharded_limits(64),
    )
    .unwrap();
    let state_plan = plan_sharded_state(&base_def, &load, KvCodec::Dense, 64, 64 << 20).unwrap();
    let make_cpu_store = |dev: &Device, base_tally: &seismic::memory::Tally| {
        let entry: Arc<dyn seismic::memory::Entry> = Arc::new(base_tally.clone());
        let charges = dev.charges_in(Contract::DeviceOnly, entry);
        let pool_charges = PoolCharges::one(&charges);
        let target_state = state_plan.target_state();
        let granule = target_state.granule;
        let mut sized_domains = Vec::with_capacity(target_state.history.len());
        for mut dom in target_state.history.clone() {
            dom.logical_rows = 2048;
            sized_domains.push(dom);
        }
        let history_pool =
            Pool::open(&pool_charges, Contract::DeviceOnly, granule, granule * 64).unwrap();
        let (_store, bindings) = StateStore::new(
            &charges,
            StatePools {
                history: history_pool,
                recurrent: None,
            },
            2048,
            2048,
            sized_domains,
            target_state.recurrent_components.clone(),
            target_state.bank_capacity,
        )
        .unwrap();
        bindings
    };
    let mut mesh_state = MeshStateStore::new(vec![
        make_cpu_store(&dev0, &tally0),
        make_cpu_store(&dev1, &tally1),
    ])
    .unwrap();

    let commit_adv =
        |ms: &MeshStateStore, adv: magnitude_state::MeshOwnedAdvance| match ms.commit_all(adv) {
            Ok(magnitude_state::MeshAdvanceResolution::Committed(s)) => s,
            Ok(magnitude_state::MeshAdvanceResolution::Aborted(_)) => {
                panic!("unexpected abort")
            }
            Err((_, e)) => panic!("commit_all failed: {e}"),
        };

    // Advance initial sequence to non-page-aligned position 5 with NGram history,
    // and write deterministic sentinel bytes into both ranks' KV plane rows 0..5.
    let init_tokens = [10i32, 20, 30, 40, 50];
    let mut seq = mesh_state.create().unwrap();
    mesh_state
        .provision(&seq.demands(init_tokens.len()), 0)
        .unwrap();
    let adv0 = match mesh_state.prepare_advance(seq, init_tokens.len()) {
        Ok(a) => a,
        Err((_, e)) => panic!("prepare_advance init: {e}"),
    };
    let mut sentinel_rows: Vec<Vec<u8>> = Vec::with_capacity(2);
    for r_idx in 0..2 {
        let b = adv0.bindings(r_idx);
        let plane = &b.history[0].buffer;
        let dests = &b.destinations[0];
        let start_row = dests[0] as u64;
        let end_row = start_row + (dests.len() as u64);
        let mut slice = plane.physical_slab_slice(start_row, end_row).unwrap();
        let bytes: Vec<u8> = (0..slice.byte_len() as usize)
            .map(|i| {
                let b = ((r_idx * 37 + i * 13 + 7) & 0xFF) as u8;
                if i % 2 == 1 { b & 0x3B } else { b }
            })
            .collect();
        slice.write_from_host(&bytes).unwrap();
        sentinel_rows.push(bytes);
    }
    seq = commit_adv(&mesh_state, adv0);
    seq.record_committed_tokens(&init_tokens);
    assert_eq!(seq.position(), 5);
    assert_eq!(seq.committed_tokens(), &[10, 20, 30, 40, 50]);

    // Also build an uninterrupted reference sequence starting at the same state,
    // AND verify that copying an ENTIRE slab (`[0..slab_rows)`) via
    // `physical_slab_slice` + `submit_fill_copies` succeeds and preserves every
    // sentinel byte (whereas `slice_leading(0, slab_rows)` stays a slab view
    // that `submit_fill_copies` refuses!).
    let slab_rows = mesh_state.history_page_rows(magnitude_state::HistoryDomainId(0)) as u64;
    let mut ref_seq = mesh_state.create().unwrap();
    mesh_state
        .provision(&ref_seq.demands(init_tokens.len()), 0)
        .unwrap();
    let adv_ref0 = match mesh_state.prepare_advance(ref_seq, init_tokens.len()) {
        Ok(a) => a,
        Err((_, e)) => panic!("prepare_advance ref init: {e}"),
    };
    {
        let b = adv_ref0.bindings(0);
        let plane = &b.history[0].buffer;
        let dst_slab_start = ((b.destinations[0][0] as u64) / slab_rows) * slab_rows;
        assert_ne!(
            dst_slab_start, 0,
            "ref_seq must occupy a distinct slab from seq"
        );
        let mut full_src = plane.physical_slab_slice(0, slab_rows).unwrap();
        let full_slab_bytes: Vec<u8> = (0..full_src.byte_len() as usize)
            .map(|i| {
                let b = ((i * 29 + 11) & 0xFF) as u8;
                if i % 2 == 1 { b & 0x3B } else { b }
            })
            .collect();
        full_src.write_from_host(&full_slab_bytes).unwrap();
        let full_dst = plane
            .physical_slab_slice(dst_slab_start, dst_slab_start + slab_rows)
            .unwrap();
        // Whole-slab `slice_leading` stays a slab view and is refused by `submit_fill_copies`.
        let slab_view_src = plane.slice_leading(0, slab_rows).unwrap();
        let slab_view_dst = plane
            .slice_leading(dst_slab_start, dst_slab_start + slab_rows)
            .unwrap();
        assert!(
            dev0.submit_fill_copies(&[seismic::TransferRun {
                source: &slab_view_src,
                source_offset: 0,
                destination: &slab_view_dst,
                destination_offset: 0,
                bytes: full_src.byte_len(),
            }])
            .is_err(),
            "whole-slab slice_leading must remain a slab view refused by submit_fill_copies"
        );
        // `physical_slab_slice` succeeds on the exact same full-slab run and copies bit-for-bit!
        dev0.submit_fill_copies(&[seismic::TransferRun {
            source: &full_src,
            source_offset: 0,
            destination: &full_dst,
            destination_offset: 0,
            bytes: full_src.byte_len(),
        }])
        .unwrap()
        .wait()
        .unwrap();
        assert_eq!(full_dst.read_to_host().unwrap(), full_slab_bytes);
        // Restore seq's sentinel bytes in rows 0..5 on rank 0 after full-slab witness.
        let mut restore = plane
            .physical_slab_slice(0, init_tokens.len() as u64)
            .unwrap();
        restore.write_from_host(&sentinel_rows[0]).unwrap();
    }
    ref_seq = commit_adv(&mesh_state, adv_ref0);
    ref_seq.record_committed_tokens(&init_tokens);

    let step_tokens = [101i32, 102, 103, 104, 105, 106];
    let step_coords: Vec<[i32; 3]> = (5..11).map(|p| [p, p, p]).collect();

    struct ChunkCtx<'a> {
        mesh_state: &'a mut MeshStateStore,
        devices: [&'a Device; 2],
        fail_on_chunk: Option<usize>,
        chunks_seen: usize,
    }

    let exec_chunk =
        |ctx: &mut ChunkCtx<'_>,
         s: MeshSequenceState,
         toks: &[i32],
         _coords: Option<&[[i32; 3]]>,
         want_full: bool|
         -> Result<(MeshSequenceState, MeshStepOutput), (MeshSequenceState, String)> {
            let chunk_idx = ctx.chunks_seen;
            ctx.chunks_seen += 1;
            if ctx.fail_on_chunk == Some(chunk_idx) {
                return Err((s, format!("injected refusal on chunk {chunk_idx}")));
            }
            if let Err(e) = ctx.mesh_state.provision(&s.demands(toks.len()), 0) {
                return Err((s, e.to_string()));
            }
            let adv = match ctx.mesh_state.prepare_advance(s, toks.len()) {
                Ok(a) => a,
                Err((sb, e)) => return Err((sb, e.to_string())),
            };
            let mut committed = commit_adv(ctx.mesh_state, adv);
            committed.record_committed_tokens(toks);
            let last_tok = *toks.last().unwrap() as u32;
            let timing = MeshStepTiming {
                host_enqueue_ms: 1.5,
                host_upload_ms: 0.25,
                host_queue_ms: 0.75,
                host_submit_ms: 0.5,
                device_drain_ms: 2.0,
                first_launch_to_last_done_ms: 2.5,
                readout_ms: 0.5,
                other_host_ms: 0.25,
                wall_ms: 4.25,
            };
            let out = MeshStepOutput {
                argmax_token: last_tok + 1000,
                reduction: None,
                full_logits: want_full.then(|| vec![last_tok as f32; 4]),
                timing,
            };
            Ok((committed, out))
        };

    // 2a. Inject refusal on chunk 2 (index 1): MUST roll back cleanly and
    //     return original `seq` unmutated (position=5, NGram=[10..50]),
    //     retiring the aborted ephemeral working fork's request_id without
    //     retiring or committing into the caller's request_id.
    let orig_caller_id = seq.request_id();
    let mut ctx_fail = ChunkCtx {
        mesh_state: &mut mesh_state,
        devices: [&dev0, &dev1],
        fail_on_chunk: Some(1),
        chunks_seen: 0,
    };
    let chunks = plan_streamed_chunks(step_tokens.len(), 2, None).unwrap();
    let (seq_after_fail, err) = match run_transactional_chunks(
        &mut ctx_fail,
        Instant::now(),
        seq,
        &step_tokens,
        Some(&step_coords),
        &chunks,
        true,
        |ctx, forked| relocate_mesh_blocked_tails(ctx.mesh_state, &ctx.devices, forked),
        |ctx, cur_seq, _range, chunk_tokens, chunk_coords, collect| {
            exec_chunk(ctx, cur_seq, chunk_tokens, chunk_coords, collect)
        },
    ) {
        Ok(_) => panic!("chunk 2 refusal must fail whole call"),
        Err(e) => e,
    };
    assert!(
        err.contains("injected refusal on chunk 1"),
        "unexpected: {err}"
    );
    assert_eq!(seq_after_fail.request_id(), orig_caller_id);
    assert_eq!(
        seq_after_fail.position(),
        5,
        "original seq position must stay unmutated"
    );
    assert_eq!(
        seq_after_fail.committed_tokens(),
        &[10, 20, 30, 40, 50],
        "original seq NGram history must stay unmutated"
    );

    // 2b. Retry exact same 3-chunk input on `seq_after_fail` without refusal,
    //     with a consistent outer duration (`outer_wall_ms >= 15.0 > 12.0` sum
    //     of chunk phases) and verifying relocated KV sentinel bytes on BOTH ranks!
    let mut ctx_retry = ChunkCtx {
        mesh_state: &mut mesh_state,
        devices: [&dev0, &dev1],
        fail_on_chunk: None,
        chunks_seen: 0,
    };
    let outer_start = Instant::now()
        .checked_sub(std::time::Duration::from_millis(15))
        .unwrap_or_else(Instant::now);
    let (retried_seq, retried_out) = match run_transactional_chunks(
        &mut ctx_retry,
        outer_start,
        seq_after_fail,
        &step_tokens,
        Some(&step_coords),
        &chunks,
        true,
        |ctx, forked| relocate_mesh_blocked_tails(ctx.mesh_state, &ctx.devices, forked),
        |ctx, cur_seq, _range, chunk_tokens, chunk_coords, collect| {
            exec_chunk(ctx, cur_seq, chunk_tokens, chunk_coords, collect)
        },
    ) {
        Ok(v) => v,
        Err((_, e)) => panic!("retry after rollback must succeed: {e}"),
    };
    assert_eq!(retried_seq.request_id(), orig_caller_id);
    // Verify relocated KV rows 0..5 on BOTH ranks preserved the exact sentinel bytes!
    {
        mesh_state.provision(&retried_seq.demands(1), 0).unwrap();
        let probe = match mesh_state.prepare_advance(retried_seq, 1) {
            Ok(a) => a,
            Err((_, e)) => panic!("probe advance failed: {e}"),
        };
        for (r_idx, expected) in sentinel_rows.iter().enumerate() {
            let b = probe.bindings(r_idx);
            let plane = &b.history[0].buffer;
            let (vis_start, vis_len) = probe
                .rank(r_idx)
                .unwrap()
                .visible_ranges(magnitude_state::HistoryDomainId(0), 0)[0];
            assert!(vis_len >= init_tokens.len());
            let readback = plane
                .physical_slab_slice(vis_start as u64, (vis_start + init_tokens.len()) as u64)
                .unwrap()
                .read_to_host()
                .unwrap();
            assert_eq!(
                &readback, expected,
                "rank {r_idx} relocated KV tail sentinel bytes did not match"
            );
        }
        let retried_seq_back = mesh_state.abort(probe);

        // 2c. Run uninterrupted reference on `ref_seq`.
        let mut ctx_ref = ChunkCtx {
            mesh_state: &mut mesh_state,
            devices: [&dev0, &dev1],
            fail_on_chunk: None,
            chunks_seen: 0,
        };
        let (ref_final_seq, ref_out) = match run_transactional_chunks(
            &mut ctx_ref,
            outer_start,
            ref_seq,
            &step_tokens,
            Some(&step_coords),
            &chunks,
            true,
            |ctx, forked| relocate_mesh_blocked_tails(ctx.mesh_state, &ctx.devices, forked),
            |ctx, cur_seq, _range, chunk_tokens, chunk_coords, collect| {
                exec_chunk(ctx, cur_seq, chunk_tokens, chunk_coords, collect)
            },
        ) {
            Ok(v) => v,
            Err((_, e)) => panic!("uninterrupted reference run must succeed: {e}"),
        };

        // Verify exact parity between retried run and uninterrupted run.
        assert_eq!(retried_seq_back.position(), 11);
        assert_eq!(retried_seq_back.position(), ref_final_seq.position());
        assert_eq!(
            retried_seq_back.committed_tokens(),
            &[10, 20, 30, 40, 50, 101, 102, 103, 104, 105, 106]
        );
        assert_eq!(
            retried_seq_back.committed_tokens(),
            ref_final_seq.committed_tokens()
        );
        assert_eq!(retried_out.argmax_token, 1106);
        assert_eq!(retried_out.argmax_token, ref_out.argmax_token);
        assert_eq!(retried_out.full_logits, ref_out.full_logits);

        // 3. Verify additive timing aggregation across 3 chunks without wall_ms inflation.
        let t = retried_out.timing;
        assert!((t.host_enqueue_ms - 4.5).abs() < 1e-9);
        assert!((t.host_upload_ms - 0.75).abs() < 1e-9);
        assert!((t.host_queue_ms - 2.25).abs() < 1e-9);
        assert!((t.host_submit_ms - 1.5).abs() < 1e-9);
        assert!((t.device_drain_ms - 6.0).abs() < 1e-9);
        assert!((t.first_launch_to_last_done_ms - 7.5).abs() < 1e-9);
        assert!((t.readout_ms - 1.5).abs() < 1e-9);
        assert!(
            t.wall_ms >= 15.0,
            "wall_ms must preserve measured outer duration"
        );
        assert!(t.other_host_ms >= 3.0 - 1e-6);
        assert!(
            ((t.host_enqueue_ms + t.device_drain_ms + t.readout_ms + t.other_host_ms) - t.wall_ms)
                .abs()
                < 1e-9,
            "4-row timing invariant violated: {t:?}"
        );
        retried_seq_back.close();
        ref_final_seq.close();
    }
}

#[test]
fn finalize_with_wall_ms_preserves_outer_wall_when_phase_sum_exceeds_outer() {
    let mut agg = MeshStepTiming::default();
    agg.accumulate_chunk(MeshStepTiming {
        host_enqueue_ms: 4.0,
        host_upload_ms: 1.0,
        host_queue_ms: 1.5,
        host_submit_ms: 1.5,
        device_drain_ms: 6.0,
        first_launch_to_last_done_ms: 7.0,
        readout_ms: 2.0,
        other_host_ms: 0.5,
        wall_ms: 12.5,
    });
    // Phase sum (4 + 6 + 2 = 12.0 ms) exceeds outer_wall_ms (9.5 ms):
    // finalize_with_wall_ms must preserve outer_wall_ms without max() inflation.
    let fin = agg.finalize_with_wall_ms(9.5);
    assert!((fin.wall_ms - 9.5).abs() < 1e-9);
    assert!((fin.other_host_ms - 0.0).abs() < 1e-9);
}

#[test]
fn moe_bf16_published_fsplit_double_rounding_vs_esplit_exact_parity() {
    // Reproduces `routed.seismic` `decode_output_published` / `routed_experts`
    // contract (`published: tensor[..., H] bf16` before score weighting):
    // - P=1 rounds each expert's full-F down projection ONCE to BF16.
    // - P=2 F-split rounds each F/2 half to BF16 before AllReduce, injecting
    //   ~1e-4 per-layer error under cancellation.
    // - P=2 E-split (Expert Ownership) rounds each owned expert's full-F down
    //   projection ONCE to BF16 (bit-identical to P=1), reducing error to
    //   pure F32 addition associativity across K=8 (~1e-7).
    fn round_bf16(v: f32) -> f32 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
        f32::from_bits(rounded)
    }
    let h = 2048usize;
    let f = 512usize;
    let k = 8usize;
    let scores = [0.22f32, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05];
    let mut p1 = vec![0.0f32; h];
    let mut fsplit = vec![0.0f32; h];
    let mut esplit_r0 = vec![0.0f32; h];
    let mut esplit_r1 = vec![0.0f32; h];
    for (choice, &score) in scores.iter().enumerate() {
        let owned_by_r0 = choice < 4;
        for col in 0..h {
            let mut half0 = 0.0f32;
            let mut half1 = 0.0f32;
            for feat in 0..f {
                let seed = ((choice * 131 + col * 17 + feat * 7) % 1009) as f32;
                let term = ((seed / 504.5) - 1.0) * 0.02;
                if feat < f / 2 {
                    half0 += term;
                } else {
                    half1 += term;
                }
            }
            let full_bf16 = round_bf16(half0 + half1);
            p1[col] += score * full_bf16;
            fsplit[col] += score * round_bf16(half0) + score * round_bf16(half1);
            if owned_by_r0 {
                esplit_r0[col] += score * full_bf16;
            } else {
                esplit_r1[col] += score * full_bf16;
            }
        }
    }
    let mut fsplit_l2 = 0.0f64;
    let mut fsplit_max = 0.0f32;
    let mut esplit_l2 = 0.0f64;
    let mut esplit_max = 0.0f32;
    for col in 0..h {
        let df = (p1[col] - fsplit[col]).abs();
        fsplit_l2 += (df as f64) * (df as f64);
        fsplit_max = fsplit_max.max(df);
        let de = (p1[col] - (esplit_r0[col] + esplit_r1[col])).abs();
        esplit_l2 += (de as f64) * (de as f64);
        esplit_max = esplit_max.max(de);
    }
    let fsplit_l2 = fsplit_l2.sqrt();
    let esplit_l2 = esplit_l2.sqrt();
    assert!(
        fsplit_l2 > 1e-4 && fsplit_max > 5e-5,
        "F-split BF16 double-rounding must reproduce ~1e-4 layer-0 error: l2={fsplit_l2:.3e} max={fsplit_max:.3e}"
    );
    assert!(
        esplit_l2 < 1e-6 && esplit_max < 1e-6,
        "E-split expert ownership must preserve P=1 single-round BF16 to F32 associativity: l2={esplit_l2:.3e} max={esplit_max:.3e}"
    );
}

fn test_routed_moe_definition(
    experts: u64,
    selected: u64,
    hidden: u64,
    intermediate: u64,
    shared_mode: Option<bool>, // None = no shared, Some(false) = ungated (GeneralRouted), Some(true) = sigmoid-gated (fused)
) -> ModelDefinition {
    use crate::planning::fixtures::{RoutedShape, descriptor, routed_fixture_definition};
    use magnitude_family_contracts::{
        ActivationFunction, FeedForwardUp, Operator, SharedExpert, SharedExpertGate,
    };
    let mut def = routed_fixture_definition(RoutedShape {
        layers: 1,
        experts,
        selected,
        hidden,
        intermediate,
    });
    if let Some(sigmoid_gated) = shared_mode {
        let Operator::RoutedFfn(routed) = &mut def.decoder.blocks[0].sublayers[1].op else {
            panic!("routed_fixture_definition sublayer 1 must be RoutedFfn");
        };
        routed.shared = Some(SharedExpert {
            intermediate,
            up: FeedForwardUp::Gated {
                activation: ActivationFunction::Silu,
                limit: None,
                gate: descriptor("blk.0.ffn_gate_shexp", &[intermediate, hidden]),
                up: descriptor("blk.0.ffn_up_shexp", &[intermediate, hidden]),
            },
            down: descriptor("blk.0.ffn_down_shexp", &[hidden, intermediate]),
            gate: if sigmoid_gated {
                SharedExpertGate::Sigmoid(descriptor("blk.0.ffn_gate_inp_shexp", &[hidden]))
            } else {
                SharedExpertGate::None
            },
            output_norm: None,
        });
    }
    def.validate().expect("test routed MoE definition valid");
    def
}

fn test_placement_for_definition(
    def: &ModelDefinition,
    expert_placement: magnitude_cost_model::ExpertPlacement,
    full_model_overlap_funded: bool,
) -> magnitude_cost_model::PlacementPlan {
    use magnitude_cost_model::{IndexRange, ModelGeometry};
    let (q_heads, kv_heads, head_dim) = def
        .decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            Operator::Attention(a) => Some((a.heads, a.kv_heads, a.width)),
            _ => None,
        })
        .expect("definition has Attention");
    let ffn_inter = def
        .decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            Operator::DenseFfn(d) => Some(d.intermediate),
            Operator::RoutedFfn(r) => Some(r.intermediate),
            _ => None,
        })
        .unwrap_or(def.decoder.hidden * 4);
    let vocab = def.decoder.vocabulary;
    let mut geom = ModelGeometry::dense(
        def.decoder.hidden,
        ffn_inter.max(64),
        1,
        q_heads,
        kv_heads,
        vocab,
        0.5625,
        32,
    );
    geom.head_dim = std::num::NonZeroU64::new(head_dim).unwrap();
    let mut placement = fixed_rank_placement(&geom, 2, full_model_overlap_funded);
    let q_mid = q_heads / 2;
    placement.sublayers.attention.q_head_ranges =
        vec![IndexRange::new(0, q_mid), IndexRange::new(q_mid, q_heads)];
    if kv_heads >= 2 {
        let kv_mid = kv_heads / 2;
        placement.sublayers.attention.kv_head_ranges = vec![
            IndexRange::new(0, kv_mid),
            IndexRange::new(kv_mid, kv_heads),
        ];
        placement.sublayers.attention.kv_replicated = false;
    } else {
        placement.sublayers.attention.kv_head_ranges =
            vec![IndexRange::new(0, kv_heads), IndexRange::new(0, kv_heads)];
        placement.sublayers.attention.kv_replicated = true;
    }
    let v_mid = (vocab / 2) & !31;
    placement.sublayers.vocab.ranges =
        vec![IndexRange::new(0, v_mid), IndexRange::new(v_mid, vocab)];
    placement.sublayers.vocab.alignment = 32;
    placement.expert_ownership =
        magnitude_cost_model::ExpertOwnership::Resident(expert_placement);
    placement
}

#[test]
fn full_resident_streams_geom_attention_keeps_full_heads_and_zero_all_reduce() {
    // Replicated attention has no partial output for the group to reduce.
    let def = crate::planning::fixtures::sinkhorn_fixture_definition(1);
    let geom = StreamsGeometry::of(&def.decoder)
        .expect("streams geometry")
        .expect("sinkhorn fixture must have StreamsGeometry");
    assert!(geom.streams > 1);
    let Operator::Attention(base_attn) = &def.decoder.blocks[0].sublayers[0].op else {
        panic!("sinkhorn fixture sublayer 0 must be Attention");
    };
    let (full_q, full_kv) = (base_attn.heads, base_attn.kv_heads);

    let placement = test_placement_for_definition(
        &def,
        magnitude_cost_model::ExpertPlacement::Replicated,
        true,
    );
    let shard_plan = MeshShardPlan::from_definition(&def, &placement).expect("MeshShardPlan");
    assert!(shard_plan.full_model_overlap_funded);

    let attn_scope = WeightScope::TargetSublayer(SublayerIndex {
        block: 0,
        sublayer: 0,
    });
    for rank in 0..2 {
        assert!(shard_plan.ranks[rank].full_model_resident);
        let flags =
            resolve_rank_sharding_flags(rank, &shard_plan, false, false).expect("resolve flags");
        assert!(
            !flags.attention_sharded,
            "rank {rank}: full_model_resident must keep attention_sharded == false"
        );
        assert!(
            !flags.dense_ffn_sharded,
            "rank {rank}: full_model_resident must keep dense_ffn_sharded == false (no P*FFN AllReduce)"
        );
        let sharded_def =
            shard_model_definition(&def, &shard_plan, rank).expect("shard_model_definition");
        let Operator::Attention(rank_attn) = &sharded_def.decoder.blocks[0].sublayers[0].op else {
            panic!("sublayer 0 must remain Attention");
        };
        assert_eq!(rank_attn.heads, full_q);
        assert_eq!(rank_attn.kv_heads, full_kv);
        for kind in [
            WeightKind::Query,
            WeightKind::Key,
            WeightKind::Value,
            WeightKind::AttentionOutput,
        ] {
            assert_eq!(
                shard_plan.weight_slice_for(
                    WeightRole {
                        scope: attn_scope,
                        kind
                    },
                    rank
                ),
                Some(crate::mesh::AxisSlice::Full),
                "rank {rank} {kind:?} must remain Full when full_model_resident"
            );
        }
    }
}

#[test]
fn expert_owned_rejects_streamed_expert_bank() {
    // Witness for `md5hxh`: `ExpertOwned` placement combined with a streamed
    // expert bank (`load_plan.expert_bank().is_some()` or `resident.bank.is_some()`)
    // MUST return an explicit `Err` rather than silently dropping the
    // ownership filter.
    use crate::planning::fixtures::{
        LIMITS, qwen4exp_fixture_definition_of, streamed_experts_manifest,
    };
    use magnitude_cost_model::{ExpertPlacement, IndexRange};

    let def = qwen4exp_fixture_definition_of(1, 4);
    let manifest = streamed_experts_manifest(&def);
    let backend = seismic::BackendName::Cpu;
    let resident_load = ModelLoadPlan::derive(
        &manifest,
        &def,
        crate::ComponentSelection {
            head: false,
            vision: false,
        },
        crate::resident_layout(crate::ExecutionPath::Native, backend),
        crate::PlannedMethod::Plain,
        LIMITS,
    )
    .expect("derive resident load plan");
    assert!(resident_load.expert_bank().is_none());

    let substrate = crate::BankSubstrate::new(
        backend,
        seismic::NativeAllocations::EXACT,
        crate::HostTier::Linked,
    );
    let streamed_load = resident_load
        .clone()
        .with_expert_bank_at_floor(&def, substrate)
        .expect("derive streamed expert bank load plan");
    assert!(
        streamed_load.expert_bank().is_some(),
        "fixture must produce a streamed expert bank"
    );

    let placement = test_placement_for_definition(
        &def,
        ExpertPlacement::ExpertOwned {
            expert_ranges: vec![IndexRange::new(0, 2), IndexRange::new(2, 4)],
            shared_owner: magnitude_cost_model::SharedExpertOwner::Rank(0),
        },
        false,
    );
    let shard_plan =
        MeshShardPlan::from_definition(&def, &placement).expect("ExpertOwned MeshShardPlan");

    for rank in 0..2 {
        // 1. Streamed load_plan.expert_bank() -> explicit Err.
        let err_planned = resolve_rank_sharding_flags(
            rank,
            &shard_plan,
            false,
            streamed_load.expert_bank().is_some(),
        )
        .expect_err("ExpertOwned + planned streamed bank must fail");
        assert!(
            err_planned.contains("ExpertOwned placement is resident-only"),
            "unexpected error: {err_planned}"
        );

        // 2. Live resident.bank -> explicit Err.
        let err_resident = resolve_rank_sharding_flags(rank, &shard_plan, true, false)
            .expect_err("ExpertOwned + resident streamed bank must fail");
        assert!(
            err_resident.contains("ExpertOwned placement is resident-only"),
            "unexpected error: {err_resident}"
        );

        // 3. Resident-only (no bank) -> Ok with expected owned_experts range.
        let ok_flags = resolve_rank_sharding_flags(
            rank,
            &shard_plan,
            false,
            resident_load.expert_bank().is_some(),
        )
        .expect("ExpertOwned without streamed bank must succeed");
        assert!(ok_flags.expert_sharded);
        let expected = if rank == 0 { (0, 2) } else { (2, 4) };
        assert_eq!(ok_flags.owned_experts, Some(expected));
    }
}

#[test]
fn expert_owned_plan_and_rank_definition_slice_asymmetric_experts_and_drop_non_owner_shared() {
    // Witness for `muuqmw` & `mfvxtd`: asymmetric `ExpertOwned` with E=3, K=2,
    // `expert_ranges = [0..2, 2..3]`, `shared_owner = Some(0)`:
    // - Rank 0 owns `[0..2)` (`Leading { start: 0, len: 2 }`), `owns_shared == true`,
    //   keeps `routed.shared = Some(...)`, keeps global `routed.experts == 3`.
    // - Rank 1 owns `[2..3)` (`Leading { start: 2, len: 1 }`), `owns_shared == false`,
    //   `shard_model_definition` sets `routed.shared = None` (0 shared weight roles/bytes
    //   and 0 shared launches, lowers to no-shared `GeneralRouted`), keeps global
    //   `routed.experts == 3`, and `GeneralRoutedShape::of` preserves
    //   `experts == 3`, `local_experts == 1`, `selected == 2`, `shared == None`.
    use crate::mesh::AxisSlice;
    use magnitude_cost_model::{ExpertPlacement, IndexRange};

    let (experts, selected, hidden, intermediate) = (3u64, 2u64, 64u64, 32u64);
    let def = test_routed_moe_definition(experts, selected, hidden, intermediate, Some(true));
    let placement = test_placement_for_definition(
        &def,
        ExpertPlacement::ExpertOwned {
            expert_ranges: vec![IndexRange::new(0, 2), IndexRange::new(2, 3)],
            shared_owner: magnitude_cost_model::SharedExpertOwner::Rank(0),
        },
        false,
    );
    let shard_plan = MeshShardPlan::from_definition_with_k_align(&def, &placement, 32, 32, 32)
        .expect("ExpertOwned MeshShardPlan");

    let ffn_scope = WeightScope::TargetSublayer(SublayerIndex {
        block: 0,
        sublayer: 1,
    });

    // Rank 0 checks.
    let exp0 = shard_plan.ranks[0]
        .expert
        .as_ref()
        .expect("rank 0 expert shard");
    assert!(exp0.is_sharded());
    assert!(exp0.is_expert_owned());
    assert_eq!(exp0.owned_experts, Some(IndexRange::new(0, 2)));
    assert!(exp0.owns_shared);
    assert_eq!(
        exp0.expert_up_slice(),
        AxisSlice::Leading { start: 0, len: 2 }
    );
    assert_eq!(
        exp0.expert_down_slice(),
        AxisSlice::Leading { start: 0, len: 2 }
    );
    for kind in [
        WeightKind::ExpertGate,
        WeightKind::ExpertUp,
        WeightKind::ExpertDown,
    ] {
        assert_eq!(
            shard_plan.weight_slice_for(
                WeightRole {
                    scope: ffn_scope,
                    kind
                },
                0
            ),
            Some(AxisSlice::Leading { start: 0, len: 2 })
        );
    }
    let def0 = shard_model_definition(&def, &shard_plan, 0).expect("rank 0 definition");
    let Operator::RoutedFfn(r0) = &def0.decoder.blocks[0].sublayers[1].op else {
        panic!("rank 0 sublayer 1 must be RoutedFfn");
    };
    assert_eq!(r0.experts, 3, "rank 0 must keep global E=3 for Router");
    assert_eq!(r0.selected, 2);
    assert_eq!(r0.expert_down.shape[0], 2);
    assert!(
        r0.shared.is_some(),
        "rank 0 shared_owner must keep routed.shared"
    );
    assert!(crate::operators::routed::is_fused(r0));

    // Rank 1 checks (asymmetric E_owned = 1 < global K = 2, e_start = 2, non-owner of shared).
    let exp1 = shard_plan.ranks[1]
        .expert
        .as_ref()
        .expect("rank 1 expert shard");
    assert!(exp1.is_sharded());
    assert!(exp1.is_expert_owned());
    assert_eq!(exp1.owned_experts, Some(IndexRange::new(2, 3)));
    assert!(!exp1.owns_shared);
    assert_eq!(
        exp1.expert_up_slice(),
        AxisSlice::Leading { start: 2, len: 1 }
    );
    assert_eq!(
        exp1.expert_down_slice(),
        AxisSlice::Leading { start: 2, len: 1 }
    );
    for kind in [
        WeightKind::ExpertGate,
        WeightKind::ExpertUp,
        WeightKind::ExpertDown,
    ] {
        assert_eq!(
            shard_plan.weight_slice_for(
                WeightRole {
                    scope: ffn_scope,
                    kind
                },
                1
            ),
            Some(AxisSlice::Leading { start: 2, len: 1 })
        );
    }
    let def1 = shard_model_definition(&def, &shard_plan, 1).expect("rank 1 definition");
    let Operator::RoutedFfn(r1) = &def1.decoder.blocks[0].sublayers[1].op else {
        panic!("rank 1 sublayer 1 must be RoutedFfn");
    };
    assert_eq!(r1.experts, 3, "rank 1 must keep global E=3 for Router");
    assert_eq!(r1.selected, 2);
    assert_eq!(
        r1.expert_down.shape[0], 1,
        "rank 1 physical stack has 1 owned expert"
    );
    assert!(
        r1.shared.is_none(),
        "non-owner rank 1 must drop routed.shared completely (0 shared bytes / 0 shared launches)"
    );
    assert!(
        !crate::operators::routed::is_fused(r1),
        "rank 1 without shared expert lowers to no-shared GeneralRouted"
    );
    let shape1 = crate::GeneralRoutedShape::of(hidden, r1).expect("GeneralRoutedShape::of");
    assert_eq!(shape1.experts, 3);
    assert_eq!(shape1.local_experts, 1);
    assert_eq!(shape1.selected, 2);
    assert_eq!(shape1.shared, None);

    // Witness for `mgjexa`: `validate_sharded_definition` rejects undersized
    // `ExpertOwned` definitions without an authorized range, accepts the exact
    // matching owned expert count, and rejects any mismatched range.
    assert!(
        crate::mesh::plan::validate_sharded_definition(&def1, None).is_err(),
        "undersized ExpertOwned definition must be rejected without ownership"
    );
    crate::mesh::plan::validate_sharded_definition(&def1, Some(1))
        .expect("matching authorized ExpertOwned range must be accepted");
    assert!(
        crate::mesh::plan::validate_sharded_definition(&def1, Some(2)).is_err(),
        "mismatched authorized ExpertOwned range must be rejected"
    );

    // Verify rank 1's sliced ModelLoadPlan (derived canonically from full `&def`,
    // then sliced via `sliced_for_rank`) has ZERO shared-expert weight roles.
    let full_manifest = crate::planning::fixtures::fixture_manifest(&def);
    let full_load = ModelLoadPlan::derive(
        &full_manifest,
        &def,
        crate::ComponentSelection {
            head: false,
            vision: false,
        },
        crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cpu),
        crate::PlannedMethod::Plain,
        default_sharded_limits(32),
    )
    .expect("derive canonical full load plan");
    let load1 = full_load
        .sliced_for_rank(&shard_plan, 1, &|w| {
            let tensor = full_manifest
                .target
                .tensors
                .iter()
                .find(|t| t.name == w.descriptor.name)
                .ok_or_else(|| {
                    crate::PlanError::ResourcePlanning(format!(
                        "missing fixture tensor {}",
                        w.descriptor.name
                    ))
                })?;
            Ok((tensor.encoding, None))
        })
        .expect("slice load plan for rank 1");
    for shared_kind in [
        WeightKind::SharedGate,
        WeightKind::SharedUp,
        WeightKind::SharedDown,
        WeightKind::SharedRouter,
    ] {
        assert!(
            load1
                .weight_by_role(WeightRole {
                    scope: ffn_scope,
                    kind: shared_kind,
                })
                .is_none(),
            "non-owner rank 1 must have 0 weight roles/bytes for {shared_kind:?}"
        );
    }
}

#[test]
fn unsharded_replicated_rank_with_owns_shared_false_drops_shared_expert_even_when_full_resident() {
    use magnitude_cost_model::ExpertPlacement;

    let def = test_routed_moe_definition(4, 2, 64, 32, Some(true));
    let ffn_scope = WeightScope::TargetSublayer(SublayerIndex {
        block: 0,
        sublayer: 1,
    });
    for full_resident in [false, true] {
        let placement =
            test_placement_for_definition(&def, ExpertPlacement::Replicated, full_resident);
        let mut shard_plan =
            MeshShardPlan::from_definition_with_k_align(&def, &placement, 32, 32, 32)
                .expect("replicated shard plan");
        let exp1 = shard_plan.ranks[1].expert.as_mut().expect("rank 1 expert");
        assert!(!exp1.is_sharded());
        exp1.owns_shared = false;
        exp1.shared_intermediate = None;

        let def0 = shard_model_definition(&def, &shard_plan, 0).expect("rank 0 def");
        let def1 = shard_model_definition(&def, &shard_plan, 1).expect("rank 1 def");
        let Operator::RoutedFfn(r0) = &def0.decoder.blocks[0].sublayers[1].op else {
            panic!("rank 0 sublayer 1 must be RoutedFfn");
        };
        let Operator::RoutedFfn(r1) = &def1.decoder.blocks[0].sublayers[1].op else {
            panic!("rank 1 sublayer 1 must be RoutedFfn");
        };
        assert!(r0.shared.is_some());
        assert!(
            r1.shared.is_none(),
            "rank 1 with !owns_shared (full_resident={full_resident}) must drop routed.shared"
        );
        for shared_kind in [
            WeightKind::SharedGate,
            WeightKind::SharedUp,
            WeightKind::SharedDown,
            WeightKind::SharedRouter,
        ] {
            assert!(
                shard_plan
                    .weight_slice_for(
                        WeightRole {
                            scope: ffn_scope,
                            kind: shared_kind
                        },
                        1
                    )
                    .is_none(),
                "rank 1 with !owns_shared (full_resident={full_resident}) must omit {shared_kind:?}"
            );
            assert!(
                shard_plan
                    .weight_slice_for_shape(
                        WeightRole {
                            scope: ffn_scope,
                            kind: shared_kind
                        },
                        1,
                        &[32, 64],
                    )
                    .is_none(),
                "weight_slice_for_shape on rank 1 with !owns_shared (full_resident={full_resident}) must omit {shared_kind:?}"
            );
        }
    }
}

fn assert_rank_dispatch(mesh: &ShardedMeshExecutor, rows: usize) {
    for rank in mesh.ranks.iter() {
        assert!(
            rank.program().has_row_count(rows as u64),
            "rank {} must cache a plan for {rows} rows",
            rank.rank
        );
    }
}

/// Decode and grouped prefill publish different index tables. Exercise both
/// through the same mixed, empty and reactivated assignments, reusing all outputs.
#[test]
fn owned_expert_routes_rebase_scale_and_overwrite_inactive_rank_outputs() {
    use crate::programs::decoder::{ROUTED_TILE_ROWS, routed_group_max_blocks};
    use entries::{
        routed_combine, routed_down, routed_experts, routed_gate_up, routed_group, routed_output,
        routed_own_routes, routed_own_sources, routed_route_shared, routed_scatter,
    };
    let backend = seismic::testing::requested_backend().unwrap_or(seismic::BackendName::Cpu);
    let device =
        crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), backend)
            .unwrap();
    let charges = Charges::tally(&device);
    let f = Element::f32();
    let zeros = |ty, shape: &[u64]| Tensor::zeros(&charges, ty, shape).unwrap();
    const H: u64 = 8;
    const F: u64 = 2;
    let shared_router = f32_tensor(&charges, &[H], (0..H).map(|i| 0.02 * i as f32));
    let shared_gate = f32_tensor(&charges, &[F, H], (0..F * H).map(|_| 0.12));
    let shared_up = f32_tensor(&charges, &[F, H], (0..F * H).map(|_| 0.18));
    let shared_down = f32_tensor(&charges, &[H, F], (0..F * H).map(|_| 0.14));
    for rows in [1u64, 4, 20] {
        let regime = RowClass::from_shape(rows as usize, 1).regime();
        let owned_slots = device
            .prepare_kernel_with_regime::<routed_own_sources::Entry>(
                &routed_own_sources::Spec {
                    precision: PrecisionContract::Exact,
                },
                regime,
            )
            .unwrap();
        let owned_routes = device
            .prepare_kernel_with_regime::<routed_own_routes::Entry>(
                &routed_own_routes::Spec {
                    precision: PrecisionContract::Exact,
                    rebase: true,
                },
                regime,
            )
            .unwrap();
        let reduce = device
            .prepare_kernel_with_regime::<routed_down::Entry>(
                &routed_down::Spec {
                    a: f,
                    r: f,
                    edw: f,
                    has_tier_down: false,
                    precision: PrecisionContract::Exact,
                },
                regime,
            )
            .unwrap();
        let with_shared = device
            .prepare_kernel_with_regime::<routed_output::Entry>(
                &routed_output::Spec {
                    a: f,
                    edw: f,
                    sdw: f,
                    has_inject: false,
                    has_tier_down: false,
                    precision: PrecisionContract::Exact,
                },
                regime,
            )
            .unwrap();
        let group = device
            .prepare_kernel_with_regime::<routed_group::Entry>(
                &routed_group::Spec {
                    precision: PrecisionContract::Exact,
                },
                regime,
            )
            .unwrap();

        for (experts, split, shared, scaled) in [
            (3u64, 2u64, true, false),
            (4, 2, false, false),
            (8, 4, true, false),
            (8, 4, true, true),
        ] {
            let k = split;
            let mk = [rows, k];
            let route = device
                .prepare_kernel_with_regime::<routed_route_shared::Entry>(
                    &routed_route_shared::Spec {
                        k: u32::try_from(k).unwrap(),
                        a: f,
                        nw: f,
                        rw: f,
                        srw: f,
                        sgw: f,
                        suw: f,
                        normalize: true,
                        has_norm: false,
                        has_expert_scale: scaled,
                        precision: PrecisionContract::Exact,
                    },
                    regime,
                )
                .unwrap();
            let expand = device
                .prepare_kernel_with_regime::<routed_gate_up::Entry>(
                    &routed_gate_up::Spec {
                        act: routed_gate_up::GluActivation::Silu,
                        glu_limit: None,
                        gate_cap: None,
                        up_cap: None,
                        a: f,
                        egw: f,
                        euw: f,
                        has_tier_gate: false,
                        has_tier_up: false,
                        has_gate_scale: scaled,
                        has_up_scale: scaled,
                        precision: PrecisionContract::Exact,
                    },
                    regime,
                )
                .unwrap();
            let grouped = (regime == RowRegime::Prefill).then(|| {
                let experts = device
                    .prepare_kernel_with_regime::<routed_experts::Entry>(
                        &routed_experts::Spec {
                            act: routed_experts::GluActivation::Silu,
                            glu_limit: None,
                            gate_cap: None,
                            up_cap: None,
                            a: f,
                            egw: f,
                            euw: f,
                            edw: f,
                            has_records_gate: false,
                            has_records_up: false,
                            has_records_down: false,
                            has_gate_scale: scaled,
                            has_up_scale: scaled,
                            precision: PrecisionContract::Exact,
                        },
                        regime,
                    )
                    .unwrap();
                let combine = device
                    .prepare_kernel_with_regime::<routed_combine::Entry>(
                        &routed_combine::Spec {
                            a: f,
                            sgw: f,
                            suw: f,
                            sdw: f,
                            has_inject: false,
                            precision: PrecisionContract::Exact,
                        },
                        regime,
                    )
                    .unwrap();
                let scatter = device
                    .prepare_kernel_with_regime::<routed_scatter::Entry>(
                        &routed_scatter::Spec {
                            a: f,
                            r: f,
                            precision: PrecisionContract::Exact,
                        },
                        regime,
                    )
                    .unwrap();
                (experts, combine, scatter)
            });
            let router = f32_tensor(
                &charges,
                &[experts, H],
                (0..experts * H).map(|i| if i / H == i % H { 1.0 } else { 0.0 }),
            );
            let down_scale = f32_tensor(
                &charges,
                &[experts],
                (0..experts).map(|i| 1.0 + 0.1 * i as f32),
            );

            // Choose the experts through the real router. The identity projection
            // makes the largest coordinates select the desired global IDs.
            let mixed: Vec<_> = (0..k - 1).chain([experts - 1]).collect();
            let left: Vec<_> = (0..k).collect();
            let mut cases = vec![mixed, left.clone()];
            if experts - split >= k {
                cases.push((split..split + k).collect());
                cases.push(left);
            }
            let batches: Vec<_> = cases
                .iter()
                .map(|chosen| {
                    let residual = f32_tensor(
                        &charges,
                        &[rows, H],
                        (0..rows * H).map(|i| {
                            chosen
                                .iter()
                                .position(|&e| e == i % H)
                                .map_or(0.1, |order| 2.5 - order as f32 * 0.4 + i as f32 * 1e-4)
                        }),
                    );
                    let mut normalized = zeros(f, &[rows, H]);
                    let mut routes = zeros(Element::u32(), &mk);
                    let mut scores = zeros(f, &mk);
                    let mut coefficient = zeros(f, &[rows]);
                    let mut shared_product = zeros(f, &[rows, F]);
                    route
                        .dispatch_in_place(&routed_route_shared::Args {
                            residual: &residual,
                            norm: None,
                            router: &router,
                            shared_router: &shared_router,
                            shared_gate: &shared_gate,
                            shared_up: &shared_up,
                            expert_scale: scaled.then_some(&down_scale),
                            eps: 1e-6,
                            normalized: &mut normalized,
                            routes: &mut routes,
                            scores: &mut scores,
                            coefficient: &mut coefficient,
                            shared_product: &mut shared_product,
                        })
                        .unwrap();
                    let bytes = routes.read_to_host().unwrap();
                    let ids: Vec<_> = bytes
                        .chunks_exact(4)
                        .map(|b| u64::from(u32::from_le_bytes(b.try_into().unwrap())))
                        .collect();
                    for row in ids.chunks_exact(k as usize) {
                        assert!(chosen.iter().all(|id| row.contains(id)));
                    }
                    seismic::kernel::record_host_tensor_shadow(&routes, &bytes);
                    (
                        ids,
                        residual.reshape(&[rows, 1, H]).unwrap(),
                        normalized,
                        routes,
                        scores,
                        coefficient,
                        shared_product,
                    )
                })
                .collect();
            let run_rank = |start: u64, end: u64| {
                let count = end - start;
                let weights = |shape: &[u64], stride: u64| {
                    f32_tensor(
                        &charges,
                        shape,
                        (start * F * H..end * F * H)
                            .map(|i| 0.03 + ((stride * i) % 19) as f32 * 0.005),
                    )
                };
                let gate = weights(&[count, F, H], 3);
                let up = weights(&[count, F, H], 5);
                let down = weights(&[count, H, F], 7);
                let scale = f32_tensor(
                    &charges,
                    &[count],
                    (start..end).map(|i| 0.7 + 0.1 * i as f32),
                );
                let base = zeros(f, &[rows, H]);
                let has_shared = shared && start == 0;
                let mut local = zeros(Element::u32(), &mk);
                let mut sources = zeros(Element::i32(), &mk);
                let mut owned = zeros(Element::i32(), &mk);
                let mut product = zeros(f, &[rows, k, F]);
                let mut out = zeros(f, &[rows, H]);
                let mut shared_out = zeros(f, &[rows, 1, H]);
                let capacity = routed_group_max_blocks(rows as usize, k, count);
                let mut counts = zeros(Element::u32(), &[count]);
                let mut order = zeros(Element::i32(), &[capacity, ROUTED_TILE_ROWS]);
                let mut inverse = zeros(Element::i32(), &mk);
                let mut blocks = zeros(Element::u32(), &[capacity]);
                let mut used = zeros(Element::u32(), &[1]);
                let resident_slots: Vec<_> = (0..count)
                    .flat_map(|i| (-2 - i as i32).to_le_bytes())
                    .collect();
                let placement =
                    Tensor::from_host(&charges, Element::i32(), &[count], &resident_slots).unwrap();
                let mut projection = zeros(f, &[capacity, ROUTED_TILE_ROWS, H]);
                let mut grouped_output = if has_shared {
                    zeros(f, &[rows, 1, H])
                } else {
                    zeros(f, &[rows, H])
                };
                let mut results = Vec::new();
                for (ids, residual, normalized, routes, scores, coefficient, shared_product) in
                    &batches
                {
                    owned_slots
                        .dispatch_with_dims(
                            &routed_own_sources::Args {
                                routes: CertifiedTensor::host(routes),
                                e_start: start as u32,
                                local: &mut local,
                                sources: &mut sources,
                            },
                            &Default::default(),
                            &[("E", experts), ("R", count)],
                        )
                        .unwrap();
                    owned_routes
                        .dispatch_with_dims(
                            &routed_own_routes::Args {
                                routes: CertifiedTensor::host(routes),
                                e_start: start as u32,
                                e_end: end as u32,
                                owned: &mut owned,
                            },
                            &Default::default(),
                            &[("E", experts), ("R", count)],
                        )
                        .unwrap();
                    let rebased = local.read_to_host().unwrap();
                    let slots = sources.read_to_host().unwrap();
                    let owned_ids = owned.read_to_host().unwrap();
                    for (i, &id) in ids.iter().enumerate() {
                        let index = (start..end).contains(&id).then(|| (id - start) as u32);
                        let bytes = i * 4..i * 4 + 4;
                        assert_eq!(rebased[bytes.clone()], index.unwrap_or(0).to_le_bytes());
                        assert_eq!(
                            slots[bytes.clone()],
                            index.unwrap_or(u32::MAX).to_le_bytes()
                        );
                        assert_eq!(owned_ids[bytes], index.unwrap_or(u32::MAX).to_le_bytes());
                    }
                    seismic::kernel::record_host_tensor_shadow(&local, &rebased);
                    seismic::kernel::record_host_tensor_shadow(&sources, &slots);
                    seismic::kernel::record_host_tensor_shadow(&owned, &owned_ids);
                    group
                        .dispatch_in_place(&routed_group::Args {
                            first: 0,
                            active_rows: rows as u32,
                            routes: CertifiedTensor::host(&owned),
                            counts: &mut counts,
                            order: &mut order,
                            inverse: &mut inverse,
                            blocks: &mut blocks,
                            used: &mut used,
                        })
                        .unwrap();
                    let read_words = |t: &Tensor| {
                        let bytes = t.read_to_host().unwrap();
                        seismic::kernel::record_host_tensor_shadow(t, &bytes);
                        bytes
                            .chunks_exact(4)
                            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                            .collect::<Vec<_>>()
                    };
                    let live = read_words(&used)[0] as usize;
                    let expert_ids = read_words(&blocks);
                    let row_ids = read_words(&order);
                    for (i, slot) in read_words(&inverse).into_iter().enumerate() {
                        if !(start..end).contains(&ids[i]) {
                            assert_eq!(slot, u32::MAX);
                        } else {
                            let block = slot as usize / ROUTED_TILE_ROWS as usize;
                            assert!(block < live);
                            assert_eq!(u64::from(expert_ids[block]), ids[i] - start);
                            assert_eq!(u64::from(row_ids[slot as usize]), i as u64 / k);
                        }
                    }
                    expand
                        .dispatch_with_dims(
                            &routed_gate_up::Args {
                                normalized,
                                routes: CertifiedTensor::host(&local),
                                sources: CertifiedTensor::host(&sources),
                                expert_gate: &gate,
                                expert_up: &up,
                                tier_gate: None,
                                tier_up: None,
                                gate_scale: scaled.then_some(&scale),
                                up_scale: scaled.then_some(&scale),
                                product: &mut product,
                            },
                            &Default::default(),
                            &[("E", count), ("TR", 0)],
                        )
                        .unwrap();
                    let values = if has_shared {
                        with_shared
                            .dispatch_with_dims(
                                &routed_output::Args {
                                    residual,
                                    inject: None,
                                    expert_product: &product,
                                    shared_product,
                                    sources: CertifiedTensor::host(&sources),
                                    scores,
                                    coefficient,
                                    expert_down: &down,
                                    tier_down: None,
                                    shared_down: &shared_down,
                                    out: &mut shared_out,
                                },
                                &Default::default(),
                                &[("TR", 0)],
                            )
                            .unwrap();
                        f32_values(&shared_out)
                    } else {
                        reduce
                            .dispatch_with_dims(
                                &routed_down::Args {
                                    base: &base,
                                    product: &product,
                                    sources: CertifiedTensor::host(&sources),
                                    weights: scores,
                                    expert_down: &down,
                                    tier_down: None,
                                    out: &mut out,
                                },
                                &Default::default(),
                                &[("TR", 0)],
                            )
                            .unwrap();
                        f32_values(&out)
                    };
                    // Compare grouped publication to the independently indexed decode output
                    // before either is added to the other rank. Keep projection dirty.
                    if let Some((experts, combine, scatter)) = &grouped {
                        experts
                            .dispatch_with_dims(
                                &routed_experts::Args {
                                    normalized,
                                    order: CertifiedTensor::host(&order),
                                    blocks: CertifiedTensor::host(&blocks),
                                    used: &used,
                                    placement: CertifiedTensor::host(&placement),
                                    expert_gate: &gate,
                                    expert_up: &up,
                                    expert_down: &down,
                                    records_gate: None,
                                    records_up: None,
                                    records_down: None,
                                    gate_scale: scaled.then_some(&scale),
                                    up_scale: scaled.then_some(&scale),
                                    out: &mut projection,
                                },
                                &Default::default(),
                                &[("R", 0)],
                            )
                            .unwrap();
                        if has_shared {
                            combine
                                .dispatch_in_place(&routed_combine::Args {
                                    residual,
                                    inject: None,
                                    expert_output: &projection,
                                    inverse: CertifiedTensor::host(&inverse),
                                    used: &used,
                                    scores,
                                    normalized,
                                    coefficient,
                                    shared_gate: &shared_gate,
                                    shared_up: &shared_up,
                                    shared_down: &shared_down,
                                    out: &mut grouped_output,
                                })
                                .unwrap();
                        } else {
                            scatter
                                .dispatch_in_place(&routed_scatter::Args {
                                    base: &base,
                                    expert_output: &projection,
                                    inverse: CertifiedTensor::host(&inverse),
                                    used: &used,
                                    weights: scores,
                                    out: &mut grouped_output,
                                })
                                .unwrap();
                        }
                        for (a, b) in f32_values(&grouped_output).iter().zip(&values) {
                            assert!(
                                (a - b).abs() < 1e-5,
                                "rank {start}..{end} grouped={a} decode={b}"
                            );
                        }
                    }
                    if ids.iter().all(|id| !(start..end).contains(id)) {
                        assert_eq!(live, 0);
                        assert!(f32_values(&product).iter().all(|&x| x == 0.0));
                        if !has_shared {
                            assert!(values.iter().all(|&x| x == 0.0));
                        }
                    } else {
                        assert!(values.iter().all(|&x| x > 0.0));
                    }
                    results.extend(values);
                }
                results
            };
            let full = run_rank(0, experts);
            let left = run_rank(0, split);
            let right = run_rank(split, experts);
            for ((reference, a), b) in full.into_iter().zip(left).zip(right) {
                assert!(
                    (reference - a - b).abs() < 1e-5,
                    "rows={rows} E={experts} scaled={scaled}: {reference} vs {a}+{b}"
                );
            }
        }
    }
}

struct CleanupDir(std::path::PathBuf);
impl Drop for CleanupDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_streamed_bank_ep_p2_equivalence(
    test_name: &str,
    whole_bank: bool,
    rank0_fronts_target: bool,
) {
    let _placement = crate::test_support::process_placement();
    use crate::domain::fixtures::loaded::{Banked, fixture_valued, limits, load};
    use crate::memory::ClaimDemand;
    use crate::memory::ledger::{CommittedKind, DeviceLedgers, LoadShape};
    use crate::planning::Parking;
    use crate::planning::fixtures::streamed_experts_manifest;
    use crate::{
        AttestedPrograms, ComponentSelection, DeviceReader, ExecutionPath, ExecutionPlanner,
        ExecutorDomain, FlightDepth, HostTier, LoadPools, MachineReading, Operation, Outcome,
        PhysicalDecision, PlannedMethod, RequestId, ReservedResources, ResidencyStore,
        ResourceDomainId, ResourcePlanner, TokenId, TuningContext, UnreportedTuning, WorkKind,
    };
    use magnitude_artifacts::Package;
    use magnitude_artifacts::gguf::Encoding;
    use magnitude_cost_model::{ExpertPlacement, IndexRange};
    use magnitude_family_contracts::PreparedModelInput;
    use magnitude_state::KvCodec;
    use seismic::{BackendName, Charges, Grid};
    use std::rc::Rc;

    let catalog = seismic::Devices::discover(&[]).expect("discover devices");
    let release = crate::platform::ReleaseRate::of_machine(None);
    let gpu_backend = [BackendName::Metal, BackendName::Vulkan, BackendName::Cuda]
        .into_iter()
        .find(|&b| {
            crate::platform::select_device(
                &catalog,
                ExecutionPath::Native,
                crate::platform::DeviceRequest::Backend(b),
                &release,
            )
            .is_ok()
        })
        .expect(
            "at least one GPU backend (Metal/Vulkan/Cuda) required for streamed ExpertBank test",
        );

    let (experts, selected, hidden, inter) = (128u64, 4u64, 64u64, 64u64);
    let mut definition = test_routed_moe_definition(experts, selected, hidden, inter, Some(true));
    definition.decoder.context_limit = 256;
    let vocab = definition.decoder.vocabulary;
    let (directory, base_def, base_package) = fixture_valued(
        test_name,
        definition,
        streamed_experts_manifest,
        &|name| match name {
            "blk.0.ffn_norm" => Some(1.0),
            "output_norm" => Some(8.0),
            _ => None,
        },
    );
    let _cleanup = CleanupDir(directory.clone());

    // Patch Q8_0 block scales on expert stacks from `1/1024` (`0x1400`) to `1/512` (`0x1800`)
    // so `routed(x)` makes a large, non-tiny contribution to output logits (and produce a
    // zeroed-routed counterfactual GGUF to verify `max_diff > 0.1` so 2x doubling cannot hide).
    let patch_q8_scales = |path: &std::path::Path, pkg: &Package, d_bits: u16, only_down: bool| {
        use std::io::{Read, Seek, SeekFrom, Write};
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .expect("open GGUF for Q8_0 scale patch");
        let d_bytes = d_bits.to_le_bytes();
        for name in [
            "blk.0.ffn_gate_exps",
            "blk.0.ffn_up_exps",
            "blk.0.ffn_down_exps",
        ] {
            if only_down && name != "blk.0.ffn_down_exps" {
                continue;
            }
            let slice = pkg.target().tensor(name).expect("expert Q8_0 tensor");
            assert_eq!(slice.encoding, Encoding::Q8_0);
            let mut buf = vec![0u8; slice.nbytes as usize];
            file.seek(SeekFrom::Start(slice.offset))
                .expect("seek tensor");
            file.read_exact(&mut buf).expect("read Q8_0 payload");
            for block in buf.chunks_exact_mut(34) {
                block[..2].copy_from_slice(&d_bytes);
            }
            file.seek(SeekFrom::Start(slice.offset))
                .expect("seek tensor write");
            file.write_all(&buf).expect("write Q8_0 payload");
        }
        file.flush().expect("flush Q8_0 patch");
    };

    let main_gguf = directory.join("qwen4exp-fixture.gguf");
    let zero_gguf = directory.join("qwen4exp-zero-routed.gguf");
    patch_q8_scales(&main_gguf, base_package.as_ref(), 0x1800, false);
    std::fs::copy(&main_gguf, &zero_gguf).expect("copy zero-routed counterfactual GGUF");
    patch_q8_scales(&zero_gguf, base_package.as_ref(), 0x0000, true);
    drop(base_package);

    let package =
        Arc::new(Package::open_without_projector(&main_gguf).expect("reopen patched GGUF"));
    let mut def_owned = (*base_def).clone();
    def_owned.artifact_identity = package.manifest().identity;
    let definition = Rc::new(def_owned);

    let zero_package =
        Arc::new(Package::open_without_projector(&zero_gguf).expect("open zero GGUF"));
    let mut zero_def_owned = (*base_def).clone();
    zero_def_owned.artifact_identity = zero_package.manifest().identity;
    let zero_definition = Rc::new(zero_def_owned);

    let prefill_rows = (magnitude_kernels::entries::constants::VERIFY_ROWS + 4) as usize; // 20 > VERIFY_ROWS -> GroupedStreamed
    let prefill_tokens: Vec<u32> = (0..prefill_rows)
        .map(|i| ((i as u64 * 7 + 3) % vocab) as u32)
        .collect();
    let cold_decode_tok = 5u32 % vocab as u32;

    let argmax = |logits: &[f32]| -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i as u32)
            .unwrap()
    };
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

    // 0. Counterfactual check: zeroing routed expert down weights must shift M=1 decode logits by > 0.1,
    // proving `2 * routed(x)` doubling cannot pass under the `1e-3` equivalence check.
    let p1_zero_decode_logits = {
        let (mut domain, mut bindings, _, _) = load(
            &catalog,
            &zero_definition,
            &zero_package,
            gpu_backend,
            limits(32, false, 1, 32),
            Banked::Resident,
        );
        let req = RequestId(9);
        domain
            .install_input(req, PreparedModelInput::continuation_only())
            .expect("install zero input");
        domain
            .open_served(&mut bindings, req, None)
            .expect("open zero served");
        let (logits, _) = run_p1_step(
            &mut domain,
            bindings,
            req,
            WorkKind::Decode,
            &[cold_decode_tok],
            0,
        );
        logits
    };

    // 1. P = 1 unsplit ground-truth reference:
    //    - cold M = 1 decode at pos = 0;
    //    - (for partial bank) M = 20 prefill at pos = 1 + warm M = 1 decode at pos = 21.
    let (p1_cold_decode_logits, p1_prefill_logits, p1_warm_decode_logits) = {
        let (mut domain, mut bindings, _, _) = load(
            &catalog,
            &definition,
            &package,
            gpu_backend,
            limits(32, false, 1, 32),
            Banked::Resident,
        );
        let req = RequestId(1);
        domain
            .install_input(req, PreparedModelInput::continuation_only())
            .expect("install input");
        domain
            .open_served(&mut bindings, req, None)
            .expect("open served");

        let (cold_logits, b1) = run_p1_step(
            &mut domain,
            bindings,
            req,
            WorkKind::Decode,
            &[cold_decode_tok],
            0,
        );
        if whole_bank {
            (cold_logits, None, None)
        } else {
            let (prefill_logits, b2) =
                run_p1_step(&mut domain, b1, req, WorkKind::Prefill, &prefill_tokens, 1);
            let tok_next = argmax(&prefill_logits);
            let (warm_logits, _) = run_p1_step(
                &mut domain,
                b2,
                req,
                WorkKind::Decode,
                &[tok_next],
                1 + prefill_tokens.len(),
            );
            (cold_logits, Some(prefill_logits), Some(warm_logits))
        }
    };

    let routed_contribution_max_diff = p1_cold_decode_logits
        .iter()
        .zip(&p1_zero_decode_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        routed_contribution_max_diff > 0.1,
        "fixture routed contribution {routed_contribution_max_diff:.4e} must exceed 0.1 so 2x doubling cannot mask under 1e-3"
    );

    // 2. P = 2 streamed ExpertBank ShardedMeshExecutor with Single-Owner EP:
    //    - Rank 0: owned_experts = [0..64), owns_shared = true (fused Routed)
    //    - Rank 1: owned_experts = [64..128), owns_shared = false (GeneralRouted)
    let dev0 = crate::test_support::open_backend(&catalog, gpu_backend).expect("open GPU rank 0");
    let dev1 = crate::test_support::open_backend(&catalog, gpu_backend).expect("open GPU rank 1");
    let devices = vec![dev0, dev1];
    let device_group = DeviceGroup::virtual_ranks(devices.clone()).expect("two host-staged ranks");

    let mut placement =
        test_placement_for_definition(&definition, ExpertPlacement::Replicated, false);
    placement.sublayers.attention.q_head_ranges =
        vec![IndexRange::new(0, 4), IndexRange::new(4, 8)];
    placement.sublayers.attention.kv_head_ranges =
        vec![IndexRange::new(0, 1), IndexRange::new(1, 2)];
    placement.sublayers.attention.kv_replicated = false;
    placement.sublayers.vocab.ranges = vec![
        IndexRange::new(0, vocab / 2),
        IndexRange::new(vocab / 2, vocab),
    ];
    let mut shard_plan =
        MeshShardPlan::from_definition_with_k_align(&definition, &placement, 32, 32, 32)
            .expect("MeshShardPlan");
    let ranges = [IndexRange::new(0, 64), IndexRange::new(64, 128)];
    for r_idx in 0..2 {
        let exp = shard_plan.ranks[r_idx]
            .expert
            .as_mut()
            .expect("expert shard");
        exp.intermediate = IndexRange::new(0, inter);
        exp.owned_experts = Some(ranges[r_idx]);
        exp.sharded = true;
        exp.streamed_bank = true;
        exp.owns_shared = r_idx == 0;
        exp.shared_intermediate = (r_idx == 0).then(|| IndexRange::new(0, inter));
    }

    // Verify resolve_rank_sharding_flags enforces disjoint owned_experts when streamed_bank_ep == true.
    for r_idx in 0..2 {
        let flags = resolve_rank_sharding_flags(r_idx, &shard_plan, true, true)
            .expect("streamed EP flags must resolve");
        assert!(flags.expert_sharded);
        assert!(flags.streamed_bank_ep);
        assert_eq!(
            flags.owned_experts,
            Some((ranges[r_idx].start, ranges[r_idx].end))
        );
    }
    let mut broken_plan = shard_plan.clone();
    broken_plan.ranks[1].expert.as_mut().unwrap().owned_experts = None;
    assert!(
        resolve_rank_sharding_flags(1, &broken_plan, true, true).is_err(),
        "streamed_bank EP without owned_experts on P >= 2 must be rejected"
    );

    let target_artifact = package.target();
    let resolve_encoding =
        |w: &crate::WeightPlan| -> Result<(Encoding, Option<Grid>), crate::PlanError> {
            let info = target_artifact
                .tensor(&w.descriptor.name)
                .map_err(|e| crate::PlanError::ResourcePlanning(e.to_string()))?;
            Ok((info.encoding, None))
        };
    let pkg_manifest = package.manifest();
    let max_rows = definition.decoder.context_limit;
    let selected_dev = crate::platform::select_device(
        &catalog,
        ExecutionPath::Native,
        crate::platform::DeviceRequest::Backend(gpu_backend),
        &release,
    )
    .expect("select GPU device");
    let host_tier = match gpu_backend {
        BackendName::Metal => HostTier::Unified(Parking::InKernels),
        _ => HostTier::Linked,
    };
    let substrate = crate::planning::bank_substrate(
        gpu_backend,
        seismic::NativeAllocations::EXACT,
        Some(host_tier),
        gpu_backend.fills_beside_compute(),
        false,
        &definition,
    )
    .expect("bank_substrate for GPU backend");

    let mut staged = Vec::with_capacity(2);
    for (rank, device) in devices.iter().enumerate() {
        let sharded_def =
            shard_model_definition(&definition, &shard_plan, rank).expect("shard_model_definition");
        let rank_method = if rank == 0 && rank0_fronts_target {
            PlannedMethod::Mtp {
                greedy_proposals: 2,
                sampled_proposals: 2,
                widths: crate::DraftWidths::Adaptive,
            }
        } else {
            PlannedMethod::Plain
        };
        let base_draft = ExecutionPlanner::prepare(
            &selected_dev,
            &pkg_manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            ExecutionPath::Native,
            rank_method,
            KvCodec::Dense,
            default_sharded_limits_for_method(max_rows, rank_method),
        )
        .expect("prepare base draft");
        if rank == 0 && rank0_fronts_target {
            assert!(
                base_draft.load().fronts_target(),
                "MTP rank 0 streamed load plan must set fronts_target() so StepInputs.guesses is emitted"
            );
        }
        let whole = base_draft
            .load()
            .clone()
            .with_whole_expert_bank(&definition, Some(32), 1, FlightDepth::PIPELINED, substrate)
            .expect("derive whole streamed bank load plan");
        let banked_load = if whole_bank {
            whole
        } else {
            let floor = whole
                .expert_bank()
                .expect("banked load must have expert bank")
                .floor();
            whole
                .with_bank_slots(floor, floor)
                .expect("shrink streamed bank load plan to floor")
        };
        let bank_plan = banked_load
            .expert_bank()
            .expect("banked load must have expert bank");
        assert_eq!(
            bank_plan.whole(),
            whole_bank,
            "rank {rank}: expert bank whole() mismatch (expected {whole_bank})"
        );
        let sharded_load = banked_load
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
        let prepare_def =
            definition_for_readout_prepare(&sharded_def, readout_vocab).expect("prepare_def");
        let (draft, attested) = AttestedPrograms::prepare_draft(
            draft,
            &charges,
            TuningContext {
                definition: &prepare_def,
                weights: package.as_ref(),
                observer: &UnreportedTuning,
                cache: None,
                numerical_profile: &numerical_profile,
            },
        )
        .expect("prepare_draft");
        let resources = ResourcePlanner::plan_sharded(state_plan.clone()).expect("plan_sharded");
        let execution_plan = draft.admit(resources).expect("admit");
        let attested_rc = Rc::new(attested);
        let reader = DeviceReader::open(
            Rc::new(MachineReading::new(Rc::new(
                seismic::Devices::discover(&[]).expect("discover"),
            ))),
            Rc::new(device.clone()),
        )
        .expect("DeviceReader");
        let (ledgers, reading) = reader.read_opened(DeviceLedgers::open_in_rank(
            &ledgers_scope,
            &device,
            std::sync::Arc::new(LoadShape::of(&execution_plan)),
            rank as u32,
        ));
        let _owner = ledgers.changes().own();
        let pools =
            LoadPools::open_at(&device, &ledgers, Some(&reading), &execution_plan).expect("pools");
        let domain_id =
            ResourceDomainId::new(format!("streamed-ep-rank-{rank}")).expect("domain_id");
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
        let mut weight_demand = execution_plan.load().weight_demands().expect("demands")[0];
        let host_tier = execution_plan.load().host_tier_bytes().expect("host_tier");
        weight_demand.host = weight_demand
            .host
            .checked_add(host_tier)
            .expect("host demand");
        let mut weights = ledgers
            .changes()
            .back(|claiming| {
                ledgers.claim_at(
                    &claiming,
                    &reading,
                    &device,
                    CommittedKind::Component,
                    weight_demand,
                )
            })
            .expect("claim banked weights");
        let mut store = ResidencyStore::for_target(
            Rc::new(device.clone()),
            Rc::clone(&attested_rc),
            execution_plan,
            domain_id,
            &ledgers,
            &mut weights,
            pools,
        )
        .expect("ResidencyStore::for_target");
        let resident = weights
            .allocate(&device, |bank_charges| {
                store.load_target_with_placement(
                    bank_charges,
                    &sharded_def,
                    package.as_ref(),
                    &host_tables,
                    Box::new(|_, _| {}),
                    rank == 0,
                )
            })
            .expect("load_target_with_placement");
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

    let mut mesh =
        crate::mesh::tests::load_calibrated_mesh(device_group, shard_plan, rank_inits, 256)
            .expect("ShardedMeshExecutor::load streamed EP");
    assert!(
        mesh.ranks.iter().all(|r| r.bank.is_some()),
        "both ranks must carry streamed ExpertBank"
    );
    // Deferred runtime headroom reserve must be non-zero before Request 1
    // builds row plans and KV slabs, then shrink once the plans exist.
    let workspace_gap = |rank: &ShardedRank| {
        let ledgers = rank.resident.ledgers.as_ref().expect("rank ledger");
        ledgers.device().estimate().rank_workspace_gap(rank.growth.workspace.0)
    };
    let initial_reserves: Vec<u64> = mesh.ranks.iter().map(workspace_gap).collect();
    assert!(
        initial_reserves.iter().all(|&b| b > 0),
        "streamed ranks must reserve deferred runtime headroom before Request 1: {initial_reserves:?}"
    );

    let seq = mesh.create_sequence().expect("create_sequence");

    // 2a. Cold M = 1 streamed `Whole` decode at position 0 (all Tier-0 misses on partial bank).
    let (seq, cold_decode_out) = mesh
        .step_tokens(seq, &[cold_decode_tok as i32], true)
        .expect("P=2 cold streamed Whole decode");
    assert_rank_dispatch(&mesh, 1);
    let p2_cold_decode_logits = cold_decode_out.full_logits.expect("cold decode logits");
    let max_cold_diff = p1_cold_decode_logits
        .iter()
        .zip(&p2_cold_decode_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        cold_decode_out.argmax_token,
        argmax(&p1_cold_decode_logits),
        "P=2 cold streamed Whole decode argmax mismatch vs P=1"
    );
    assert!(
        max_cold_diff < 1e-3,
        "P=2 cold streamed Whole decode diverged (max diff {max_cold_diff:.4e} >= 1e-3 — 2*routed(x) doubling?)"
    );

    if !whole_bank {
        let p1_prefill_logits = p1_prefill_logits.expect("p1 prefill logits");
        let p1_warm_decode_logits = p1_warm_decode_logits.expect("p1 warm decode logits");

        // 2b. M = 20 GroupedStreamed prefill.
        let prefill_i32: Vec<i32> = prefill_tokens.iter().map(|&t| t as i32).collect();
        let (seq, prefill_out) = mesh
            .step_tokens(seq, &prefill_i32, true)
            .expect("P=2 GroupedStreamed prefill");
        assert_rank_dispatch(&mesh, prefill_rows as usize);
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
            "P=2 streamed GroupedStreamed prefill argmax mismatch vs P=1"
        );
        assert!(
            max_prefill_diff < 1e-3,
            "P=2 streamed GroupedStreamed prefill diverged (max diff {max_prefill_diff:.4e} >= 1e-3 — 2*routed(x) doubling?)"
        );

        // 2c. Warm M = 1 streamed `Whole` decode after prefill (Tier-0 hits + misses).
        let (seq, warm_decode_out) = mesh
            .step_tokens(seq, &[prefill_out.argmax_token as i32], true)
            .expect("P=2 warm streamed decode");
        let p2_warm_decode_logits = warm_decode_out.full_logits.expect("warm decode logits");
        let max_warm_diff = p1_warm_decode_logits
            .iter()
            .zip(&p2_warm_decode_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            warm_decode_out.argmax_token,
            argmax(&p1_warm_decode_logits),
            "P=2 warm streamed decode argmax mismatch vs P=1"
        );
        assert!(
            max_warm_diff < 1e-3,
            "P=2 warm streamed decode max diff {max_warm_diff:.4e} >= 1e-3"
        );
        mesh.release_sequence(seq).expect("release_sequence");

        // 2d. BUG-T3-5 regression: verify `reclaim_under_pressure` synchronously
        //     evicts above-floor streamed bank slots via `DeviceLedgers::reclaim`
        //     (`BankReclaimer` -> `ShrinkRequest::SyncReclaim`), arms per-rank
        //     growth backoff so an immediate `poll_streamed_banks` does not
        //     sawtooth-regrow, and preserves exact decode parity afterwards.
        let after_plan_reserves: Vec<u64> = mesh.ranks.iter().map(workspace_gap)
            .collect();
        for (r_idx, (&before, &after)) in initial_reserves
            .iter()
            .zip(&after_plan_reserves)
            .enumerate()
        {
            assert!(
                after < before,
                "rank {r_idx} deferred reserve must drop once plans are allocated ({after} < {before})"
            );
            let rank = &mesh.ranks[r_idx];
            let program = rank.program();
            let charge = program.rank_workspace().expect("rank declarations");
            let stores = rank.resident.ledgers.as_ref().unwrap();
            assert_eq!(before, stores.placed(&rank.device, charge).0);
        }
        let pre_reclaim_slots: Vec<(u64, u64)> = mesh
            .ranks
            .iter()
            .map(|r| {
                let b = r.bank.as_ref().expect("bank");
                (b.slots(), b.plan().floor())
            })
            .collect();
        let reclaimed_bytes = mesh.reclaim_under_pressure();
        let post_reclaim_reserves: Vec<u64> = mesh.ranks.iter().map(workspace_gap)
            .collect();
        for (r_idx, (&with_prefill, &after_evict)) in after_plan_reserves
            .iter()
            .zip(&post_reclaim_reserves)
            .enumerate()
        {
            assert!(
                after_evict <= initial_reserves[r_idx] && after_evict > with_prefill,
                "rank {r_idx} must restore prefill class reserve once non-decode plans are evicted ({after_evict} > {with_prefill})"
            );
        }
        let post_reclaim_slots: Vec<u64> = mesh
            .ranks
            .iter()
            .map(|r| r.bank.as_ref().expect("bank").slots())
            .collect();
        let any_above_floor = pre_reclaim_slots
            .iter()
            .any(|&(slots, floor)| slots > floor);
        if any_above_floor {
            assert!(
                reclaimed_bytes > 0,
                "reclaim_under_pressure must synchronously reclaim evictable bank bytes when above floor (pre={pre_reclaim_slots:?}, post={post_reclaim_slots:?})"
            );
            assert!(
                pre_reclaim_slots
                    .iter()
                    .zip(&post_reclaim_slots)
                    .any(|(&(before, floor), &after)| before > floor && after < before),
                "at least one rank above floor must shrink slots (pre={pre_reclaim_slots:?}, post={post_reclaim_slots:?})"
            );
            let _ = mesh.poll_streamed_banks(&|| crate::CompletionWake::new(|| {}));
            let post_poll_slots: Vec<u64> = mesh
                .ranks
                .iter()
                .map(|r| r.bank.as_ref().expect("bank").slots())
                .collect();
            for (r_idx, (&after_reclaim, &after_poll)) in
                post_reclaim_slots.iter().zip(&post_poll_slots).enumerate()
            {
                assert!(
                    after_poll <= after_reclaim,
                    "rank {r_idx} growth backoff must prevent immediate sawtooth regrowth ({after_poll} <= {after_reclaim})"
                );
            }
        }
        let seq_post = mesh
            .create_sequence()
            .expect("create_sequence post-reclaim");
        let (seq_post, post_reclaim_out) = mesh
            .step_tokens(seq_post, &[cold_decode_tok as i32], true)
            .expect("P=2 decode after synchronous bank reclaim");
        assert_eq!(
            post_reclaim_out.argmax_token,
            argmax(&p1_cold_decode_logits),
            "post-reclaim decode argmax mismatch vs P=1"
        );
        let post_reclaim_logits = post_reclaim_out.full_logits.expect("post-reclaim logits");
        let post_diff = p1_cold_decode_logits
            .iter()
            .zip(&post_reclaim_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            post_diff < 1e-3,
            "post-reclaim decode logits diverged (max diff {post_diff:.4e} >= 1e-3)"
        );
        mesh.release_sequence(seq_post)
            .expect("release_sequence post-reclaim");
    } else {
        mesh.release_sequence(seq).expect("release_sequence");
    }
}

#[test]
fn streamed_bank_grouped_prefill_p2_matches_p1_no_doubling() {
    run_streamed_bank_ep_p2_equivalence("streamed-bank-ep-p2-partial", false, false);
}

#[test]
fn streamed_bank_whole_decode_p2_matches_p1_no_doubling() {
    run_streamed_bank_ep_p2_equivalence("streamed-bank-ep-p2-whole", true, false);
}

#[test]
fn streamed_bank_whole_decode_p2_mtp_fronts_target_binds_zero_guesses() {
    run_streamed_bank_ep_p2_equivalence("streamed-bank-ep-p2-mtp-guesses", true, true);
}

#[test]
fn clamp_bank_capacity_reconciles_asymmetric_sharded_ranks_for_mesh_state_store() {
    let catalog = seismic::Devices::discover(&[]).expect("discover devices");
    let (dev0, _t0) = seismic::testing::open_backend_tallied(
        &catalog,
        seismic::BackendName::Cpu,
        Default::default(),
    )
    .expect("open CPU rank 0");
    let (dev1, _t1) = seismic::testing::open_backend_tallied(
        &catalog,
        seismic::BackendName::Cpu,
        Default::default(),
    )
    .expect("open CPU rank 1");
    let def = crate::planning::fixtures::fixture_definition();
    let manifest = crate::planning::fixtures::fixture_manifest(&def);
    let load = ModelLoadPlan::derive(
        &manifest,
        &def,
        crate::ComponentSelection {
            head: false,
            vision: false,
        },
        crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cpu),
        crate::PlannedMethod::Plain,
        default_sharded_limits(64),
    )
    .expect("derive fixture load plan");

    let mut plan_r0 =
        plan_sharded_state(&def, &load, KvCodec::Dense, 64, 64 << 20).expect("plan rank 0 state");
    let mut plan_r1 =
        plan_sharded_state(&def, &load, KvCodec::Dense, 64, 64 << 20).expect("plan rank 1 state");
    let cap_r0 = magnitude_state::BankCapacity {
        active: 32,
        in_flight: 32,
        retained: 64,
    };
    let cap_r1 = magnitude_state::BankCapacity {
        active: 16,
        in_flight: 16,
        retained: 32,
    };
    plan_r0.clamp_bank_capacity(cap_r0).unwrap();
    plan_r1.clamp_bank_capacity(cap_r1).unwrap();
    assert_eq!(plan_r0.target_state().bank_capacity, cap_r0);
    assert_eq!(plan_r1.target_state().bank_capacity, cap_r1);

    clamp_state_plan_bank_capacities(vec![(0, &mut plan_r0), (1, &mut plan_r1)])
        .expect("clamp cross-rank bank capacities");
    assert_eq!(plan_r0.target_state().bank_capacity, cap_r1);
    assert_eq!(plan_r1.target_state().bank_capacity, cap_r1);

    let b0 = build_state_store_for_rank(&dev0, &plan_r0).expect("rank 0 StateStore");
    let b1 = build_state_store_for_rank(&dev1, &plan_r1).expect("rank 1 StateStore");
    MeshStateStore::new(vec![b0, b1]).expect("clamped ranks satisfy MeshStateStore invariant");
}

#[test]
fn build_state_store_uses_block_bytes_not_full_context_capacity() {
    // Regression test:
    // 1. Models with huge logical context lengths (e.g. Qwen4-35B-A3B at 1M
    //    tokens) must open their history pool with `seismic::block_bytes`
    //    rather than `total_logical_rows * row_bytes`, so startup backs only
    //    the initial slabs instead of attempting a multi-GiB single-block
    //    allocation.
    // 2. `build_state_store_from_plan` must pass `store_plan.context_rows`,
    //    `store_plan.max_advance`, and `store_plan.history` (never
    //    overwriting `max_advance` with `context_rows`), so `Window` and
    //    `Block` domains keep their planned `page_rows <= granule`.
    // 3. Asymmetric ranks (different KV budgets / KV head counts) clamped
    //    via `clamp_state_plan_bank_capacities` must reconcile history
    //    `logical_rows` cleanly for `MeshStateStore::new`.
    let catalog = seismic::Devices::discover(&[]).expect("discover devices");
    let (dev0, _t0) = seismic::testing::open_backend_tallied(
        &catalog,
        seismic::BackendName::Cpu,
        Default::default(),
    )
    .expect("open CPU rank 0");
    let (dev1, _t1) = seismic::testing::open_backend_tallied(
        &catalog,
        seismic::BackendName::Cpu,
        Default::default(),
    )
    .expect("open CPU rank 1");
    let mut def = crate::planning::fixtures::fixture_definition();
    let huge_context = 1_048_576usize;
    def.decoder.context_limit = huge_context as u64;
    // Also add a sliding-window attention layer to exercise `Window` domain
    // `page_rows` consistency under `max_advance << context_limit`.
    if let Some(sub) = def.decoder.blocks[0].sublayers.first_mut() {
        if let magnitude_family_contracts::Operator::Attention(ref mut attn) = sub.op {
            if let magnitude_family_contracts::HistoryRows::Own(
                magnitude_family_contracts::RowProducer::Projected(ref mut proj),
            ) = attn.history[0].rows
            {
                proj.domain = magnitude_family_contracts::TokenDomain::Window { tokens: 1024 };
            }
        }
    }
    let manifest = crate::planning::fixtures::fixture_manifest(&def);
    let load = ModelLoadPlan::derive(
        &manifest,
        &def,
        crate::ComponentSelection {
            head: false,
            vision: false,
        },
        crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cpu),
        crate::PlannedMethod::Plain,
        default_sharded_limits(64),
    )
    .expect("derive fixture load plan");
    let mut plan_r0 =
        plan_sharded_state(&def, &load, KvCodec::Dense, 64, 16 << 30).expect("plan rank 0 state");
    let mut plan_r1 =
        plan_sharded_state(&def, &load, KvCodec::Dense, 64, 8 << 30).expect("plan rank 1 state");
    clamp_state_plan_bank_capacities(vec![(0, &mut plan_r0), (1, &mut plan_r1)])
        .expect("reconcile asymmetric rank bank capacities");
    clamp_state_plan_history_rows(vec![(0, &mut plan_r0), (1, &mut plan_r1)])
        .expect("reconcile asymmetric rank history capacities");

    let target = plan_r0.target_state();
    let expected_block = seismic::block_bytes(seismic::BlockSizing {
        granule: target.granule,
        allocations: dev0.native_allocations(),
    })
    .expect("size history block");
    let full_context_bytes: u64 = target
        .domains
        .iter()
        .map(|d| d.row_bytes.saturating_mul(huge_context as u64))
        .sum();
    assert!(
        full_context_bytes > expected_block.bytes * 4,
        "fixture must exercise full_context_bytes ({full_context_bytes}) >> block_bytes ({})",
        expected_block.bytes
    );

    let b0 = build_state_store_from_plan(&dev0, plan_r0.target_state())
        .expect("open 1M-context Window StateStore without page>granule or multi-GiB block");
    let b1 = build_state_store_from_plan(&dev1, plan_r1.target_state())
        .expect("open rank 1 1M-context Window StateStore");
    assert!(
        b0.committed_bytes() < full_context_bytes / 4,
        "committed startup bytes ({}) must stay near block size ({}), not full logical context ({})",
        b0.committed_bytes(),
        expected_block.bytes,
        full_context_bytes
    );
    MeshStateStore::new(vec![b0, b1])
        .expect("reconciled asymmetric 1M-context Window ranks satisfy MeshStateStore");
}

fn hybrid_gated_delta_attention_def(
    attn_layers: usize,
    delta_layers: usize,
    kv_heads: u64,
    q_heads: u64,
    head_width: u64,
    context_limit: u64,
) -> ModelDefinition {
    use magnitude_family_contracts::{
        Attention, AttentionGate, AttentionSinks, Block, GateFunction, GateProjection, GatedDelta,
        HeadNorm, HistoryRows, HistorySource, InputNorm, MediaRowAttention, Operator, OutputForm,
        OutputProjection, ProjectedRows, QueryKeys, QueryProjection, RecurrentDecay, RecurrentGate,
        RecurrentHeadMapping, RmsNorm, Rotary, RowProducer, RowRounding, Sublayer, TokenDomain,
        ValueNorm, ValueSource, WeightDescriptor,
    };
    let mut def = crate::planning::fixtures::fixture_definition();
    let hidden = def.decoder.hidden;
    def.decoder.context_limit = context_limit;
    let desc = |name: String, shape: &[u64]| WeightDescriptor {
        name,
        shape: shape.to_vec(),
        transforms: Vec::new(),
    };
    let rms = |name: String, w: u64| RmsNorm {
        weight: desc(name, &[w]),
        epsilon: 1e-6,
    };
    let ffn_template = def.decoder.blocks[0].sublayers[1].clone();
    let mut blocks = Vec::with_capacity(attn_layers + delta_layers);
    let state = 64u64;
    let (rec_k, rec_v) = (1u64, 4u64);
    let rec_channels = (2 * rec_k + rec_v) * state;
    for idx in 0..(attn_layers + delta_layers) {
        let mixer = if idx < delta_layers {
            Operator::GatedDelta(Box::new(GatedDelta {
                convolution_width: 4,
                key_heads: rec_k,
                value_heads: rec_v,
                width: state,
                head_mapping: RecurrentHeadMapping::Tiled,
                query_key_value: desc(format!("blk.{idx}.attn_qkv"), &[rec_channels, hidden]),
                beta: desc(format!("blk.{idx}.ssm_beta"), &[rec_v, hidden]),
                convolution: desc(format!("blk.{idx}.ssm_conv1d"), &[rec_channels, 4]),
                decay: RecurrentDecay::PerHead {
                    alpha: desc(format!("blk.{idx}.ssm_alpha"), &[rec_v, hidden]),
                    time_bias: desc(format!("blk.{idx}.ssm_dt"), &[rec_v]),
                    decay: desc(format!("blk.{idx}.ssm_a"), &[rec_v]),
                },
                key_norm_epsilon: 1e-6 * state as f64,
                norm: rms(format!("blk.{idx}.ssm_norm"), state),
                output_gate: RecurrentGate {
                    projection: GateProjection::Full(desc(
                        format!("blk.{idx}.attn_gate"),
                        &[rec_v * state, hidden],
                    )),
                    function: GateFunction::Sigmoid,
                },
                output: desc(format!("blk.{idx}.ssm_out"), &[hidden, rec_v * state]),
            }))
        } else {
            Operator::Attention(Box::new(Attention {
                heads: q_heads,
                kv_heads,
                width: head_width,
                query: QueryProjection::Full(desc(
                    format!("blk.{idx}.attn_q"),
                    &[2 * q_heads * head_width, hidden],
                )),
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::Interleaved {
                    function: GateFunction::Sigmoid,
                },
                query_norm: HeadNorm::Rms(rms(format!("blk.{idx}.attn_q_norm"), head_width)),
                history: vec![HistorySource::visible(HistoryRows::Own(
                    RowProducer::Projected(ProjectedRows {
                        key: desc(
                            format!("blk.{idx}.attn_k"),
                            &[kv_heads * head_width, hidden],
                        ),
                        value: ValueSource::Projected(desc(
                            format!("blk.{idx}.attn_v"),
                            &[kv_heads * head_width, hidden],
                        )),
                        key_norm: HeadNorm::Rms(rms(format!("blk.{idx}.attn_k_norm"), head_width)),
                        value_norm: ValueNorm::None,
                        key_conv: None,
                        value_conv: None,
                        domain: TokenDomain::Token,
                        rounding: RowRounding::None,
                    }),
                ))],
                rotary: Rotary::Interleaved {
                    width: head_width / 2,
                    base: 10_000.0,
                    sections: vec![head_width / 4],
                    axis_pattern: vec![0],
                },
                relative_bias: None,
                scale: 1.0 / (head_width as f64).sqrt(),
                log_scale: None,
                media_rows: MediaRowAttention::Causal,
                sinks: AttentionSinks::None,
                output: OutputProjection::Full(desc(
                    format!("blk.{idx}.attn_output"),
                    &[hidden, q_heads * head_width],
                )),
            }))
        };
        blocks.push(Block {
            transition: None,
            sublayers: vec![
                Sublayer {
                    input: InputNorm::Rms(rms(format!("blk.{idx}.attn_norm"), hidden)),
                    op: mixer,
                    post_conv: None,
                    output: OutputForm::Residual,
                },
                ffn_template.clone(),
            ],
        });
    }
    def.decoder.blocks = blocks;
    def
}

#[test]
fn sharded_state_store_qwen35_4b_and_qwen38_27b_contexts_and_ranks() {
    let catalog = seismic::Devices::discover(&[]).expect("discover devices");
    let devices: Vec<Device> = (0..4)
        .map(|_| {
            crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu)
                .expect("open CPU rank")
        })
        .collect();

    // Model shapes mirroring Qwen3.5-4B (8 full attn + 24 GatedDelta, 4 KV heads,
    // head_dim=256) and Qwen3.8-27B (16 full attn + 48 GatedDelta, 4 KV heads,
    // head_dim=256) across 32K, 64K, and 262K context, both compressed
    // (`AffineK8V4`, where `causal_rows_use_cache() == true` previously doubled
    // `page_rows` past `store_plan.granule`) and `Dense`, across P = 2, 3, 4.
    let model_specs: &[(&str, usize, usize, u64)] =
        &[("qwen3.5-4b", 8, 24, 16), ("qwen3.8-27b", 16, 48, 24)];
    let contexts: &[u64] = &[32_768, 65_536, 262_144];
    let codecs: &[KvCodec] = &[KvCodec::AffineK8V4, KvCodec::Dense];
    let max_rows = 2048u64;

    for &(label, attn_layers, delta_layers, total_q_heads) in model_specs {
        for &context_limit in contexts {
            for &codec in codecs {
                for p in [2usize, 3, 4] {
                    // Partition 4 KV heads across P ranks (asymmetric 2+1+1 for P=3)
                    // and give heterogeneous per-rank KV budgets so cross-rank
                    // history-row + bank-capacity reconciliation is exercised too.
                    let kv_splits: Vec<u64> = match p {
                        2 => vec![2, 2],
                        3 => vec![2, 1, 1],
                        4 => vec![1, 1, 1, 1],
                        _ => unreachable!(),
                    };
                    let mut plans = Vec::with_capacity(p);
                    for (rank, &rank_kv_heads) in kv_splits.iter().enumerate() {
                        let rank_q_heads = ((total_q_heads / 4) * rank_kv_heads).max(rank_kv_heads);
                        let sharded_def = hybrid_gated_delta_attention_def(
                            attn_layers,
                            delta_layers,
                            rank_kv_heads,
                            rank_q_heads,
                            256,
                            context_limit,
                        );
                        let manifest = crate::planning::fixtures::fixture_manifest(&sharded_def);
                        let load = ModelLoadPlan::derive(
                            &manifest,
                            &sharded_def,
                            crate::ComponentSelection {
                                head: false,
                                vision: false,
                            },
                            crate::resident_layout(
                                crate::ExecutionPath::Native,
                                seismic::BackendName::Cpu,
                            ),
                            PlannedMethod::Plain,
                            default_sharded_limits(max_rows),
                        )
                        .expect("derive sharded load plan");
                        // Heterogeneous per-rank KV budgets (8 GiB + rank * 4 GiB).
                        let domain_bytes = (8u64 + (rank as u64) * 4) << 30;
                        let plan = plan_sharded_state_with_method(
                                &sharded_def,
                                &load,
                                PlannedMethod::Plain,
                                codec,
                                max_rows,
                                domain_bytes,
                            )
                            .unwrap_or_else(|e| {
                                panic!(
                                    "{label} ctx={context_limit} {codec:?} P={p} r={rank} plan failed: {e}"
                                )
                            });
                        plans.push(plan);
                    }

                    {
                        let bank_refs: Vec<(usize, &mut StateResourcePlan)> =
                            plans.iter_mut().enumerate().collect();
                        clamp_state_plan_bank_capacities(bank_refs).expect("clamp bank capacities");
                    }
                    {
                        let hist_refs: Vec<(usize, &mut StateResourcePlan)> =
                            plans.iter_mut().enumerate().collect();
                        clamp_state_plan_history_rows(hist_refs).expect("clamp history rows");
                    }

                    let mut rank_bindings = Vec::with_capacity(p);
                    for (rank, plan) in plans.iter().enumerate() {
                        let target_state = plan.target_state();
                        assert_eq!(target_state.context_rows, context_limit as usize);
                        assert_eq!(target_state.max_advance, max_rows as usize);
                        for dom in &target_state.domains {
                            let page_bytes = dom.row_bytes * u64::from(dom.page_rows);
                            assert!(
                                page_bytes <= target_state.granule,
                                "{label} ctx={context_limit} {codec:?} P={p} r={rank}: \
                                     page_bytes {page_bytes} exceeds granule {}",
                                target_state.granule
                            );
                        }
                        let bindings = build_state_store_for_rank(&devices[rank], plan)
                            .unwrap_or_else(|e| {
                                panic!(
                                    "{label} ctx={context_limit} {codec:?} P={p} r={rank} \
                                         StateStore build failed: {e}"
                                )
                            });
                        // Bounded startup KV memory: committed bytes must equal the
                        // exact single-slab startup projection, never 64x granule or
                        // full-context pre-allocation.
                        let expected_committed = target_state
                            .initial_committed_bytes()
                            .expect("initial_committed_bytes");
                        assert_eq!(
                            bindings.committed_bytes(),
                            expected_committed,
                            "{label} ctx={context_limit} {codec:?} P={p} r={rank}: \
                                 startup committed bytes must stay bounded to initial projection"
                        );
                        rank_bindings.push(bindings);
                    }

                    let mesh_store = MeshStateStore::new(rank_bindings).unwrap_or_else(|e| {
                        panic!(
                            "{label} ctx={context_limit} {codec:?} P={p} MeshStateStore failed: {e}"
                        )
                    });
                    let mesh_seq = mesh_store.create().expect("MeshStateStore::create");
                    drop(mesh_seq);
                    drop(mesh_store);
                }
            }
        }
    }
}

#[test]
fn sharded_state_store_1m_context_elastic_growth_bounded_startup_memory() {
    // Mirrors T5 2x RTX 5090 failure (`Qwen4-35B-A3B` at 1M context, P=2):
    // full 1M-context KV exceeds per-rank free VRAM (~11.9 GiB), so eager
    // `64 * granule` or `full_context` Pool::open block sizing OOMs with a
    // ~20.7 GiB single allocation at startup. With single-owner
    // `StateStorePlan::allocate` + native `seismic::block_bytes`, startup
    // commits only one granule per domain and grows elastically on demand.
    let catalog = seismic::Devices::discover(&[]).expect("discover devices");
    let dev0 = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu)
        .expect("open CPU rank 0");
    let dev1 = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu)
        .expect("open CPU rank 1");

    let context_limit = 1_048_576u64;
    let max_rows = 2048u64;
    // 8 full attention layers + 24 GatedDelta layers, 2 KV heads per rank,
    // head_dim=256. At 1M context in Dense BF16, full KV is 16 GiB/rank,
    // exceeding our 8 GiB per-rank `domain_bytes`.
    let sharded_def = hybrid_gated_delta_attention_def(8, 24, 2, 12, 256, context_limit);
    let manifest = crate::planning::fixtures::fixture_manifest(&sharded_def);
    let load = ModelLoadPlan::derive(
        &manifest,
        &sharded_def,
        crate::ComponentSelection {
            head: false,
            vision: false,
        },
        crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cpu),
        PlannedMethod::Plain,
        default_sharded_limits(max_rows),
    )
    .expect("derive 1M-context sharded load plan");

    for codec in [KvCodec::AffineK8V4, KvCodec::Dense] {
        let mut plan_r0 = plan_sharded_state_with_method(
            &sharded_def,
            &load,
            PlannedMethod::Plain,
            codec,
            max_rows,
            8u64 << 30,
        )
        .expect("plan rank 0 1M-context state");
        let mut plan_r1 = plan_sharded_state_with_method(
            &sharded_def,
            &load,
            PlannedMethod::Plain,
            codec,
            max_rows,
            8u64 << 30,
        )
        .expect("plan rank 1 1M-context state");

        clamp_state_plan_bank_capacities(vec![(0, &mut plan_r0), (1, &mut plan_r1)])
            .expect("clamp bank capacities");
        clamp_state_plan_history_rows(vec![(0, &mut plan_r0), (1, &mut plan_r1)])
            .expect("clamp history rows");

        let target = plan_r0.target_state();
        assert_eq!(target.context_rows, context_limit as usize);
        assert_eq!(target.max_advance, max_rows as usize);
        for dom in &target.domains {
            let page_bytes = dom.row_bytes * u64::from(dom.page_rows);
            assert!(
                page_bytes <= target.granule,
                "1M-ctx {codec:?}: page_bytes {page_bytes} exceeds granule {}",
                target.granule
            );
        }
        let full_context_kv_bytes: u64 = target
            .domains
            .iter()
            .map(|d| d.row_bytes.saturating_mul(context_limit))
            .sum();
        let startup_expected = target
            .initial_committed_bytes()
            .expect("initial_committed_bytes");
        assert!(
            startup_expected < full_context_kv_bytes / 16,
            "1M-ctx {codec:?}: startup committed bytes ({startup_expected}) must be a \
                 small elastic fraction of full 1M-ctx KV ({full_context_kv_bytes})"
        );
        assert!(
            startup_expected < target.granule.saturating_mul(4),
            "1M-ctx {codec:?}: startup committed bytes ({startup_expected}) must not \
                 pre-allocate 64x granule ({})",
            target.granule.saturating_mul(64)
        );

        let b0 = build_state_store_for_rank(&dev0, &plan_r0).expect("rank 0 1M store");
        let b1 = build_state_store_for_rank(&dev1, &plan_r1).expect("rank 1 1M store");
        assert_eq!(b0.committed_bytes(), startup_expected);
        assert_eq!(b1.committed_bytes(), startup_expected);

        let mut mesh_store = MeshStateStore::new(vec![b0, b1]).expect("MeshStateStore 1M-context");
        let mut seq = mesh_store.create().expect("MeshStateStore::create 1M-ctx");

        // Exercise elastic on-demand growth across > 1 slab boundary (without
        // eager 20+ GiB pool block allocation).
        let slab_rows = target.domains[0].slab_rows as usize;
        let step_rows = 2048usize;
        let steps = (slab_rows / step_rows) + 2;
        for _ in 0..steps {
            let demands = seq.demands(step_rows);
            mesh_store
                .provision(&demands, 1)
                .expect("elastic provision across slab boundary");
            let adv = mesh_store
                .prepare_advance(seq, step_rows)
                .map_err(|(_, e)| e)
                .expect("prepare_advance");
            seq = match mesh_store.commit_all(adv) {
                Ok(magnitude_state::MeshAdvanceResolution::Committed(next)) => next,
                Ok(magnitude_state::MeshAdvanceResolution::Aborted(_)) => {
                    panic!("unexpected abort")
                }
                Err((_, e)) => panic!("commit_all failed: {e}"),
            };
        }
        assert_eq!(seq.position(), steps * step_rows);
        drop(seq);
    }
}

#[test]
fn sharded_state_store_preserves_shared_window_and_drafter_head_domains() {
    use magnitude_family_contracts::{
        HistoryRows, HistorySource, Operator, SublayerIndex, TokenDomain,
    };
    let catalog = seismic::Devices::discover(&[]).expect("discover devices");
    let dev0 = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu)
        .expect("open CPU rank 0");
    let dev1 = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu)
        .expect("open CPU rank 1");

    // Build a 3-layer hybrid decoder with Token (block 0), Window(4096) (block 1),
    // and Shared(block 0) (block 2) at 64K context + MTP drafter head on rank 0.
    let mut base = crate::planning::fixtures::fixture_definition();
    base.decoder.context_limit = 65_536;
    let b0 = base.decoder.blocks[0].clone();
    let mut b1 = b0.clone();
    if let Operator::Attention(attn) = &mut b1.sublayers[0].op {
        if let HistoryRows::Own(magnitude_family_contracts::RowProducer::Projected(p)) =
            &mut attn.history[0].rows
        {
            p.domain = TokenDomain::Window { tokens: 4096 };
        }
    }
    let mut b2 = b0.clone();
    if let Operator::Attention(attn) = &mut b2.sublayers[0].op {
        attn.history = vec![HistorySource::visible(HistoryRows::Shared {
            source: SublayerIndex {
                block: 0,
                sublayer: 0,
            },
            part: 0,
        })];
    }
    base.decoder.blocks = vec![b0, b1, b2];

    let max_rows = 1024u64;
    for codec in [KvCodec::AffineK8V4, KvCodec::Dense] {
        let def_r0 = crate::planning::fixtures::with_mtp_head(base.clone());
        let def_r1 = base.clone();
        let man_r0 = crate::planning::fixtures::fixture_manifest(&def_r0);
        let man_r1 = crate::planning::fixtures::fixture_manifest(&def_r1);

        let method_r0 = PlannedMethod::Mtp {
            greedy_proposals: 2,
            sampled_proposals: 2,
            widths: crate::DraftWidths::Adaptive,
        };
        let load_r0 = ModelLoadPlan::derive(
            &man_r0,
            &def_r0,
            crate::ComponentSelection {
                head: true,
                vision: false,
            },
            crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cpu),
            method_r0,
            default_sharded_limits_for_method(max_rows, method_r0),
        )
        .expect("derive rank 0 MTP load plan");
        let load_r1 = ModelLoadPlan::derive(
            &man_r1,
            &def_r1,
            crate::ComponentSelection {
                head: false,
                vision: false,
            },
            crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cpu),
            PlannedMethod::Plain,
            default_sharded_limits(max_rows),
        )
        .expect("derive rank 1 Plain load plan");

        let mut plan_r0 =
            plan_sharded_state_with_method(&def_r0, &load_r0, method_r0, codec, max_rows, 2 << 30)
                .expect("plan rank 0 state with MTP head");
        let mut plan_r1 = plan_sharded_state_with_method(
            &def_r1,
            &load_r1,
            PlannedMethod::Plain,
            codec,
            max_rows,
            4 << 30,
        )
        .expect("plan rank 1 state");

        // Verify Shared domain retains 0 logical rows while Token and Window are stored.
        assert!(
            plan_r0.target_state().history.iter().any(|h| matches!(
                h.layout,
                magnitude_state::HistoryDomainLayout::Shared { .. }
            ) && h.logical_rows == 0),
            "Shared domain must remain at 0 logical_rows"
        );

        clamp_state_plan_bank_capacities(vec![(0, &mut plan_r0), (1, &mut plan_r1)])
            .expect("clamp bank capacities");
        clamp_state_plan_history_rows(vec![(0, &mut plan_r0), (1, &mut plan_r1)])
            .expect("clamp history rows");

        // Target stores across both ranks (Token + Window + Shared).
        let b0 = build_state_store_for_rank(&dev0, &plan_r0).expect("rank 0 target store");
        let b1 = build_state_store_for_rank(&dev1, &plan_r1).expect("rank 1 target store");
        let mesh_store =
            MeshStateStore::new(vec![b0, b1]).expect("MeshStateStore with Shared+Window+MTP");
        let _seq = mesh_store.create().expect("create mesh seq");

        // Rank 0 drafter head store (`LayerRef::Head(_)` always carries
        // `prepared_appended_rows == max_advance`).
        let head_plan = plan_r0.head_state().expect("rank 0 head_state present");
        for dom in &head_plan.domains {
            assert!(
                dom.row_bytes * u64::from(dom.page_rows) <= head_plan.granule,
                "head page_bytes must not exceed head granule"
            );
        }
        let head_bindings =
            build_state_store_from_plan(&dev0, head_plan).expect("rank 0 drafter head StateStore");
        let _head_seq = head_bindings.create().expect("create drafter head seq");
    }
}

/// Regression test (BUG-058): hybrid GatedDelta + DFlash2/MTP across P>=2
/// ranks must plan non-rank-0 target state with the mesh's speculative
/// `PlannedMethod` so every rank sizes `ConvWindow` and `DeltaTape` with
/// identical `tape_rows = method.draft_rows()` (while keeping `head_state`
/// rank-0 only), and `validate_recurrent_tape_symmetry` rejects any
/// rank-0 vs rank-1 tape mismatch at load time.
#[test]
fn sharded_recurrent_ranks_require_matching_speculative_tape_rows() {
    let base = crate::planning::fixtures::glm_slice_fixture_definition();
    let def_r0 = crate::planning::fixtures::with_mtp_head(base.clone());
    let def_r1 = base;
    let man_r0 = crate::planning::fixtures::fixture_manifest(&def_r0);
    let man_r1 = crate::planning::fixtures::fixture_manifest(&def_r1);

    let max_rows = 256u64;
    let method = PlannedMethod::Mtp {
        greedy_proposals: 15,
        sampled_proposals: 15,
        widths: crate::DraftWidths::Adaptive,
    };
    let load_r0 = ModelLoadPlan::derive(
        &man_r0,
        &def_r0,
        crate::ComponentSelection {
            head: true,
            vision: false,
        },
        crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cpu),
        method,
        default_sharded_limits_for_method(max_rows, method),
    )
    .expect("rank 0 speculative load plan");
    let load_r1 = ModelLoadPlan::derive(
        &man_r1,
        &def_r1,
        crate::ComponentSelection {
            head: false,
            vision: false,
        },
        crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cpu),
        PlannedMethod::Plain,
        default_sharded_limits(max_rows),
    )
    .expect("rank 1 plain load plan");

    let plan_r0 = plan_sharded_state_with_method(
        &def_r0,
        &load_r0,
        method,
        KvCodec::Dense,
        max_rows,
        2 << 30,
    )
    .expect("rank 0 state plan");
    assert!(plan_r0.head_state().is_some());

    // Buggy rank 1 plan using `Plain` allocates tape_rows=1 instead of 15.
    let buggy_r1 = plan_sharded_state_with_method(
        &def_r1,
        &load_r1,
        PlannedMethod::Plain,
        KvCodec::Dense,
        max_rows,
        2 << 30,
    )
    .expect("buggy rank 1 state plan");
    let err = validate_recurrent_tape_symmetry(
        &plan_r0.target_state().recurrent_components,
        1,
        &buggy_r1.target_state().recurrent_components,
    )
    .expect_err("mismatched rank 1 tape_rows must be rejected");
    assert!(
        err.contains("tape/window rows"),
        "unexpected error for mismatched recurrent tape: {err}"
    );

    // Fixed rank 1 plan passes the mesh's `method` while `load_r1.head` is
    // `None`: target recurrent tape matches rank 0 (15 rows) and rank 1
    // allocates no drafter `head_state`.
    let fixed_r1 = plan_sharded_state_with_method(
        &def_r1,
        &load_r1,
        method,
        KvCodec::Dense,
        max_rows,
        2 << 30,
    )
    .expect("fixed rank 1 state plan");
    assert!(
        fixed_r1.head_state().is_none(),
        "non-rank-0 rank must not allocate drafter head_state"
    );
    validate_recurrent_tape_symmetry(
        &plan_r0.target_state().recurrent_components,
        1,
        &fixed_r1.target_state().recurrent_components,
    )
    .expect("matching speculative recurrent tape across ranks must pass");
}

#[test]
fn sharded_mesh_feature_gate_admits_qwen4exp_and_glm5next_qsa_rejects_picked_pooled() {
    use crate::planning::fixtures::{qwen4exp_fixture_definition, sinkhorn_fixture_definition_of};
    use magnitude_family_contracts::{
        Candidates, ExitSite, HeadNorm, HeadWeights, HistoryReads, HistoryRows, HistorySource,
        Indexer, IndexerInput, IndexerKeys, IndexerQuery, LayerNorm, Operator, Pool, PoolNorm,
        PooledRows, RmsNorm, RowProducer, RowRounding, Selection, SinkhornInput, WeightDescriptor,
    };

    let w = |name: &str, shape: &[u64]| WeightDescriptor {
        name: name.into(),
        shape: shape.to_vec(),
        transforms: Vec::new(),
    };

    // 1. Base Qwen4Exp (`HyperConnections(LowRankGated)` + `GatedDelta` + `NGramInput`): admitted.
    let mut qwen = qwen4exp_fixture_definition();
    assert_eq!(sharded_mesh_unsupported_feature(&qwen), None);

    // 2. Qwen4Exp + Source-0 QSA (`Selection::Own(Indexer { keys: IndexerKeys::Pooled(_) })`): admitted.
    let hidden = qwen.decoder.hidden;
    let qsa = HistoryReads::Selected(Selection::Own(Box::new(Indexer {
        heads: 2,
        width: 64,
        query: IndexerQuery {
            input: IndexerInput::Hidden,
            projection: w("blk.1.indexer.q_proj", &[128, hidden]),
            norm: HeadNorm::Rms(RmsNorm {
                weight: w("blk.1.indexer.q_norm", &[64]),
                epsilon: 1e-6,
            }),
            rounding: RowRounding::None,
        },
        keys: IndexerKeys::Pooled(PooledRows {
            rate: 4,
            projection: w("blk.1.indexer.k_proj", &[64, hidden]),
            pool: Pool::Mean,
            norm: PoolNorm::Pooled(RmsNorm {
                weight: w("blk.1.indexer.k_norm", &[64]),
                epsilon: 1e-6,
            }),
            rounding: RowRounding::None,
        }),
        head_weights: HeadWeights::Uniform,
        scale: 0.125,
        top: 2,
        candidates: Candidates::All,
    })));
    if let Operator::Attention(attn) = &mut qwen.decoder.blocks[1].sublayers[0].op {
        attn.history[0].reads = qsa;
    }
    assert_eq!(sharded_mesh_unsupported_feature(&qwen), None);

    // 3. GLM-5-Next-shaped Sinkhorn (`ExitSite::Mean`) + Source-0 SoftmaxGated QSA: admitted.
    let mut glm = sinkhorn_fixture_definition_of(1, SinkhornInput::OwnSite, ExitSite::Mean);
    let glm_hidden = glm.decoder.hidden;
    if let Operator::Attention(attn) = &mut glm.decoder.blocks[0].sublayers[0].op {
        attn.history[0].reads = HistoryReads::Selected(Selection::Own(Box::new(Indexer {
            heads: 2,
            width: 64,
            query: IndexerQuery {
                input: IndexerInput::Hidden,
                projection: w("blk.0.indexer.q_proj", &[128, glm_hidden]),
                norm: HeadNorm::None,
                rounding: RowRounding::None,
            },
            keys: IndexerKeys::Pooled(PooledRows {
                rate: 4,
                projection: w("blk.0.indexer.k_proj", &[64, glm_hidden]),
                pool: Pool::SoftmaxGated {
                    gate: w("blk.0.indexer.gate", &[64, glm_hidden]),
                    position: Some(w("blk.0.indexer.ape", &[4, 64])),
                },
                norm: PoolNorm::Token {
                    norm: LayerNorm {
                        weight: w("blk.0.indexer.k_norm", &[64]),
                        epsilon: 1e-6,
                    },
                    bias: w("blk.0.indexer.k_norm_bias", &[64]),
                },
                rounding: RowRounding::None,
            }),
            head_weights: HeadWeights::Projected(w("blk.0.indexer.weights", &[2, glm_hidden])),
            scale: 0.125,
            top: 2,
            candidates: Candidates::All,
        })));
    }
    assert_eq!(sharded_mesh_unsupported_feature(&glm), None);

    // 4. Source-1 pooled-row attention (`HistoryRows::Own(RowProducer::Pooled(_))`): rejected as PickedPooledAttention.
    let mut picked = qwen.clone();
    if let Operator::Attention(attn) = &mut picked.decoder.blocks[1].sublayers[0].op {
        attn.history.push(HistorySource::visible(HistoryRows::Own(
            RowProducer::Pooled(PooledRows {
                rate: 4,
                projection: w("blk.1.pooled_k", &[64, hidden]),
                pool: Pool::Mean,
                norm: PoolNorm::Pooled(RmsNorm {
                    weight: w("blk.1.pooled_k_norm", &[64]),
                    epsilon: 1e-6,
                }),
                rounding: RowRounding::None,
            }),
        )));
    }
    assert_eq!(
        sharded_mesh_unsupported_feature(&picked),
        Some("PickedPooledAttention")
    );

    // 5. Reused source-0 selection (`Selection::Reuse`): rejected as PickedPooledAttention.
    let mut reused = qwen.clone();
    if let Operator::Attention(attn) = &mut reused.decoder.blocks[1].sublayers[0].op {
        attn.history[0].reads = HistoryReads::Selected(Selection::Reuse {
            source: magnitude_family_contracts::SublayerIndex {
                block: 0,
                sublayer: 0,
            },
            part: 0,
        });
    }
    assert_eq!(
        sharded_mesh_unsupported_feature(&reused),
        Some("PickedPooledAttention")
    );
}

#[test]
fn sharded_mesh_unsupported_feature_gates_multistream_sublayer_draft_taps() {
    use crate::planning::fixtures::{
        qwen4exp_fixture_definition, separate_draft_fixture, sinkhorn_fixture_definition_of,
    };
    use magnitude_family_contracts::{ExitSite, SinkhornInput, SublayerIndex, TapPoint};

    let (single_stream_base, _) = separate_draft_fixture(false);
    let exit_only_draft = single_stream_base
        .draft
        .clone()
        .expect("separate_draft_fixture includes draft");
    let mut sublayer_draft = exit_only_draft.clone();
    sublayer_draft.taps = vec![
        TapPoint::Sublayer(SublayerIndex {
            block: 0,
            sublayer: 0,
        }),
        TapPoint::Exit,
    ];

    // Multi-stream LowRankGated (Qwen4): plain and Exit-only draft remain eligible;
    // sublayer-tap draft (DFlash2) collapses to P = 1.
    let mut qwen = qwen4exp_fixture_definition();
    assert_eq!(sharded_mesh_unsupported_feature(&qwen), None);

    qwen.draft = Some(exit_only_draft.clone());
    assert_eq!(sharded_mesh_unsupported_feature(&qwen), None);

    qwen.draft = Some(sublayer_draft.clone());
    assert_eq!(
        sharded_mesh_unsupported_feature(&qwen),
        Some("MultiStreamSublayerDraftTaps")
    );

    // Multi-stream Sinkhorn: Exit-only draft remains eligible; sublayer-tap draft collapses to P = 1.
    let mut sinkhorn = sinkhorn_fixture_definition_of(1, SinkhornInput::OwnSite, ExitSite::Mean);
    sinkhorn.draft = Some(exit_only_draft);
    assert_eq!(sharded_mesh_unsupported_feature(&sinkhorn), None);

    sinkhorn.draft = Some(sublayer_draft.clone());
    assert_eq!(
        sharded_mesh_unsupported_feature(&sinkhorn),
        Some("MultiStreamSublayerDraftTaps")
    );

    // Single-stream decoder with sublayer-tap draft remains eligible for P >= 2.
    let mut single = single_stream_base;
    single.draft = Some(sublayer_draft);
    assert_eq!(sharded_mesh_unsupported_feature(&single), None);
}

#[test]
fn sinkhorn_exit_mean_collapses_streams_on_one_rank() {
    let device = open_cpu();
    let charges = Charges::tally(&device);
    let kernel = device
        .prepare_kernel::<entries::stream_collapse::Entry>(&entries::stream_collapse::Spec {
            has_pre: false,
            precision: PrecisionContract::default(),
        })
        .unwrap();
    let hidden = f32_tensor(&charges, &[2, 4, 3], (0..24).map(|i| i as f32));
    let mut result = Tensor::zeros(&charges, Element::f32(), &[2, 3]).unwrap();
    kernel
        .dispatch_in_place(&entries::stream_collapse::Args {
            hidden: &hidden,
            pre: None,
            result: &mut result,
        })
        .unwrap();
    assert_eq!(f32_values(&result), [4.5, 5.5, 6.5, 16.5, 17.5, 18.5]);
}

#[test]
fn qwen4exp_lowrank_hc_gated_delta_qsa_cpu_p2_parity() {
    use crate::domain::fixtures::loaded::{
        Banked, LoadRequest, Machine, fixture_valued, limits, load_read,
    };
    use crate::memory::ClaimDemand;
    use crate::memory::ledger::{CommittedKind, DeviceLedgers, LoadShape};
    use crate::planning::fixtures::{qwen4exp_fixture_definition_of, stored_table_manifest};
    use crate::{
        AttestedPrograms, ComponentSelection, DeviceReader, ExecutionPath, ExecutionPlanner,
        ExecutorDomain, LoadPools, MachineReading, Operation, Outcome, PhysicalDecision,
        PlannedMethod, RequestId, ReservedResources, ResidencyStore, ResourceDomainId,
        ResourcePlanner, TokenId, TuningContext, UnreportedTuning, WorkKind,
    };
    use magnitude_artifacts::gguf::Encoding;
    use magnitude_cost_model::{ExpertPlacement, IndexRange, RecurrentPlacement};
    use magnitude_family_contracts::{
        Block, Candidates, ExitNorm, ExitSite, Head, HeadBlock, HeadChain, HeadComponent,
        HeadHistory, HeadInput, HeadNorm, HeadReadout, HeadWeights, HistoryReads,
        HyperConnectionExit, HyperConnectionInput, HyperConnectionMixing, HyperConnectionWeights,
        Indexer, IndexerInput, IndexerKeys, IndexerQuery, InputNorm, LowRankGatedSite, Operator,
        OutputForm, OutputProjection, Pool, PoolNorm, PooledRows, PreparedModelInput,
        QueryProjection, ResidualForm, RmsNorm, RowRounding, Selection, Sublayer,
        VocabularyProjection, WeightDescriptor,
    };
    use seismic::{BackendName, Charges, Grid};
    use std::rc::Rc;
    use std::sync::Arc;

    let w = |name: &str, shape: &[u64]| WeightDescriptor {
        name: name.into(),
        shape: shape.to_vec(),
        transforms: Vec::new(),
    };
    let rms = |name: &str, width: u64| RmsNorm {
        weight: w(name, &[width]),
        epsilon: 1e-6,
    };

    // Build a miniature Qwen4Exp model covering EVERY issue #453 feature:
    // - HyperConnections(LowRankGated) (4 streams, low rank 64)
    // - Block 0: Sharded GatedDelta (key_heads=2, value_heads=8, width=128)
    //            + ExpertOwned RoutedFfn (32 experts, selected=2, SharedExpert)
    //            + NGramInput (with NGramConvolution)
    // - Block 1: Sharded Attention (heads=4, kv_heads=2, width=64) with Source-0 QSA
    //            (rate=4, top=2 -> scored=false when complete<=2, scored=true when >2)
    //            + ExpertOwned RoutedFfn (32 experts, selected=2, SharedExpert)
    // - Exit: LowRankGated exit collapse
    // - Head: Embedded MTP Head with `residual_conditioning() == true` (`HeadChain::Residual`)
    let mut definition = qwen4exp_fixture_definition_of(1, 4);
    definition.decoder.context_limit = 128;
    let hidden = definition.decoder.hidden;
    let vocab = definition.decoder.vocabulary;
    let (streams, rank_dim) = match &definition.decoder.residual {
        ResidualForm::HyperConnections(hc) => match hc.mixing {
            HyperConnectionMixing::LowRankGated { rank } => (hc.streams, rank),
            _ => panic!("expected LowRankGated"),
        },
        _ => panic!("expected HyperConnections"),
    };
    let wide = streams * hidden;

    // Upgrade Block 0 GatedDelta to key_heads=2, value_heads=8 so P=2 shards 1/4 per rank.
    if let Operator::GatedDelta(delta) = &mut definition.decoder.blocks[0].sublayers[0].op {
        let state = delta.width;
        delta.key_heads = 2;
        delta.value_heads = 8;
        let channels = (2 * delta.key_heads + delta.value_heads) * state;
        delta.query_key_value = w("blk.0.attn_qkv", &[channels, hidden]);
        delta.beta = w("blk.0.ssm_beta", &[delta.value_heads, hidden]);
        delta.convolution = w("blk.0.ssm_conv1d", &[channels, delta.convolution_width]);
        delta.decay = magnitude_family_contracts::RecurrentDecay::PerHead {
            alpha: w("blk.0.ssm_alpha", &[delta.value_heads, hidden]),
            time_bias: w("blk.0.ssm_dt", &[delta.value_heads]),
            decay: w("blk.0.ssm_a", &[delta.value_heads]),
        };
        delta.output_gate.projection = magnitude_family_contracts::GateProjection::Full(w(
            "blk.0.attn_gate",
            &[delta.value_heads * state, hidden],
        ));
        delta.output = w("blk.0.ssm_out", &[hidden, delta.value_heads * state]);
    }

    // Upgrade Block 1 Attention to heads=4, kv_heads=2 + attach Source-0 QSA (rate=4, top=2).
    if let Operator::Attention(attn) = &mut definition.decoder.blocks[1].sublayers[0].op {
        let width = attn.width;
        attn.heads = 4;
        attn.kv_heads = 2;
        attn.query = QueryProjection::Full(w("blk.1.qg", &[2 * 4 * width, hidden]));
        attn.output = OutputProjection::Full(w("blk.1.o", &[hidden, 4 * width]));
        if let magnitude_family_contracts::HistoryRows::Own(
            magnitude_family_contracts::RowProducer::Projected(proj),
        ) = &mut attn.history[0].rows
        {
            proj.key = w("blk.1.k", &[2 * width, hidden]);
            proj.value = magnitude_family_contracts::ValueSource::Projected(w(
                "blk.1.v",
                &[2 * width, hidden],
            ));
        }
        attn.history[0].reads = HistoryReads::Selected(Selection::Own(Box::new(Indexer {
            heads: 2,
            width,
            query: IndexerQuery {
                input: IndexerInput::Hidden,
                projection: w("blk.1.indexer.q_proj", &[2 * width, hidden]),
                norm: HeadNorm::Rms(rms("blk.1.indexer.q_norm", width)),
                rounding: RowRounding::None,
            },
            keys: IndexerKeys::Pooled(PooledRows {
                rate: 4,
                projection: w("blk.1.indexer.k_proj", &[width, hidden]),
                pool: Pool::Mean,
                norm: PoolNorm::Pooled(rms("blk.1.indexer.k_norm", width)),
                rounding: RowRounding::None,
            }),
            head_weights: HeadWeights::Uniform,
            scale: 1.0 / (width as f64).sqrt(),
            top: 2,
            candidates: Candidates::All,
        })));
    }

    // Attach a Qwen4Exp MTP Head with `residual_conditioning() == true`.
    let make_hc_site = |prefix: &str, inject: bool| LowRankGatedSite {
        norm: rms(&format!("{prefix}_norm"), wide),
        down: w(&format!("{prefix}_down"), &[rank_dim, wide]),
        up: w(&format!("{prefix}_up"), &[wide, rank_dim]),
        inject: inject.then(|| w(&format!("{prefix}_inject"), &[streams, wide])),
    };
    let head_attn = definition.decoder.blocks[1].sublayers[0].op.clone();
    let head_ffn = definition.decoder.blocks[1].sublayers[1].op.clone();
    definition.head = Some(Head {
        blocks: vec![HeadBlock {
            residual: definition.decoder.residual.clone(),
            input: HeadInput::Combine {
                embedding_norm: rms("blk.2.nextn.enorm", hidden),
                hidden_norm: rms("blk.2.nextn.hnorm", wide),
                combine: w("blk.2.nextn.eh_proj", &[hidden, 2 * hidden]),
            },
            blocks: vec![Block {
                transition: None,
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::HyperConnectionMix(HyperConnectionInput {
                            site: HyperConnectionWeights::LowRankGated(make_hc_site(
                                "blk.2.hc_attn",
                                true,
                            )),
                            norm: None,
                        }),
                        op: head_attn,
                        post_conv: None,
                        output: OutputForm::Scatter,
                    },
                    Sublayer {
                        input: InputNorm::HyperConnectionMix(HyperConnectionInput {
                            site: HyperConnectionWeights::LowRankGated(make_hc_site(
                                "blk.2.hc_ffn",
                                true,
                            )),
                            norm: None,
                        }),
                        op: head_ffn,
                        post_conv: None,
                        output: OutputForm::Scatter,
                    },
                ],
            }],
            output_norm: ExitNorm::HyperConnectionHead(HyperConnectionExit {
                site: ExitSite::Own(make_hc_site("blk.2.nextn.hc_head", false)),
                norm: None,
            }),
            readout: HeadReadout::full(VocabularyProjection::Target),
            chain: HeadChain::Residual,
        }],
        history: HeadHistory::Own,
        component: HeadComponent::Target,
    });
    assert!(
        definition
            .head
            .as_ref()
            .expect("head")
            .residual_conditioning(),
        "Qwen4Exp MTP head must use residual_conditioning"
    );
    definition
        .validate()
        .expect("Qwen4Exp QSA + MTP definition validates");
    assert_eq!(sharded_mesh_unsupported_feature(&definition), None);

    let (directory, definition, package) = fixture_valued(
        "qwen4exp-hc-qsa-p2-parity",
        definition,
        stored_table_manifest,
        &|_| None,
    );
    let _cleanup = CleanupDir(directory);

    let catalog = seismic::Devices::discover(&[]).expect("discover devices");
    let release = crate::platform::ReleaseRate::of_machine(None);
    let selected_dev = crate::platform::select_device(
        &catalog,
        ExecutionPath::Native,
        crate::platform::DeviceRequest::Backend(BackendName::Cpu),
        &release,
    )
    .expect("select CPU device");

    let argmax = |logits: &[f32]| -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i as u32)
            .unwrap()
    };
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        assert_eq!(a.len(), b.len(), "slice length mismatch");
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    let run_p1_step = |domain: &mut ExecutorDomain,
                       mut bindings: crate::StateBindings,
                       req: RequestId,
                       kind: WorkKind,
                       tokens: &[u32],
                       position: usize,
                       want_features: bool|
     -> (Vec<f32>, Option<Vec<f32>>, crate::StateBindings) {
        let demand = if want_features {
            crate::batching::Demand::LOGITS | crate::batching::Demand::FEATURES
        } else {
            crate::batching::Demand::LOGITS
        };
        let op = Operation::Forward {
            request: req,
            kind,
            tokens: tokens.iter().map(|&t| TokenId(t)).collect(),
            position,
            conditioning: None,
            demand,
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
        let logits = rows
            .last()
            .expect("at least one row")
            .logits
            .as_ref()
            .expect("row logits")
            .read_to_host()
            .expect("read P=1 logits");
        let features = if want_features {
            // Every RowResult in a forward shares the same multi-row FeatureRef tensor.
            Some(
                rows.first()
                    .expect("at least one row")
                    .features
                    .as_ref()
                    .expect("row features")
                    .read_to_host()
                    .expect("read P=1 features"),
            )
        } else {
            None
        };
        (logits, features, bindings)
    };

    // --- 1. Build P = 1 reference domain (CPU, with MTP head active so residual_conditioning captures [M, S*H]) ---
    let (mut p1_domain, mut p1_bindings, _, _) = load_read(&LoadRequest {
        catalog: &catalog,
        definition: &definition,
        package: &package,
        backend: BackendName::Cpu,
        limits: limits(16, false, 1, 16),
        banked: Banked::Resident,
        method: PlannedMethod::Mtp {
            greedy_proposals: 1,
            sampled_proposals: 1,
            widths: crate::DraftWidths::Adaptive,
        },
        codec: KvCodec::Dense,
        machine: Machine::Still,
        pass: None,
    });

    // --- 2. Build P = 2 ShardedMeshExecutor (CPU, sharded GatedDelta + sharded QSA Attention + ExpertOwned MoE) ---
    let dev0 =
        crate::test_support::open_backend(&catalog, BackendName::Cpu).expect("open CPU rank 0");
    let dev1 =
        crate::test_support::open_backend(&catalog, BackendName::Cpu).expect("open CPU rank 1");
    let devices = vec![dev0, dev1];
    let device_group = DeviceGroup::from_devices(devices.clone()).expect("two distinct CPU ranks");

    let mut placement = test_placement_for_definition(
        &definition,
        ExpertPlacement::FeatureSplit {
            ranges: vec![IndexRange::new(0, 32), IndexRange::new(32, 64)],
            shared_ranges: vec![IndexRange::new(0, 32), IndexRange::new(32, 64)],
        },
        false,
    );
    placement.recurrent_mixers = RecurrentPlacement::Sharded {
        ranges: vec![
            (IndexRange::new(0, 2), IndexRange::new(0, 4)),
            (IndexRange::new(0, 2), IndexRange::new(4, 8)),
        ],
    };
    placement.sublayers.attention.q_head_ranges =
        vec![IndexRange::new(0, 2), IndexRange::new(2, 4)];
    placement.sublayers.attention.kv_head_ranges =
        vec![IndexRange::new(0, 1), IndexRange::new(1, 2)];
    placement.sublayers.attention.kv_replicated = false;
    placement.sublayers.vocab.ranges = vec![
        IndexRange::new(0, vocab / 2),
        IndexRange::new(vocab / 2, vocab),
    ];

    let mut shard_plan =
        MeshShardPlan::from_definition_with_k_align(&definition, &placement, 32, 32, 32)
            .expect("MeshShardPlan");

    let target_artifact = package.target();
    let resolve_encoding =
        |w: &crate::WeightPlan| -> Result<(Encoding, Option<Grid>), crate::PlanError> {
            let info = target_artifact
                .tensor(&w.descriptor.name)
                .map_err(|e| crate::PlanError::ResourcePlanning(e.to_string()))?;
            Ok((info.encoding, None))
        };
    let pkg_manifest = package.manifest();
    let max_rows = definition.decoder.context_limit;

    let mut staged = Vec::with_capacity(2);
    for (rank, device) in devices.iter().enumerate() {
        let sharded_def =
            shard_model_definition(&definition, &shard_plan, rank).expect("shard_model_definition");
        let base_draft = ExecutionPlanner::prepare(
            &selected_dev,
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
        let state_plan = plan_sharded_state(
            &sharded_def,
            &sharded_load,
            KvCodec::Dense,
            max_rows,
            1u64 << 30,
        )
        .expect("plan_sharded_state");
        let sharded_load_for_prepare = sharded_load
            .clone()
            .with_target_readout_vocabulary(readout_vocab.vocab_len);
        let draft = base_draft
            .with_sharded_load(&sharded_def, sharded_load_for_prepare)
            .expect("with_sharded_load");
        let charges = Charges::tally(&device);
        let (draft, attested) = AttestedPrograms::prepare_draft(
            draft,
            &charges,
            TuningContext {
                definition: &sharded_def,
                weights: package.as_ref(),
                observer: &UnreportedTuning,
                cache: None,
                numerical_profile: &numerical_profile,
            },
        )
        .expect("prepare_draft");
        let resources = ResourcePlanner::plan_sharded(state_plan.clone()).expect("plan_sharded");
        let execution_plan = draft.admit(resources).expect("admit");
        let attested_rc = Rc::new(attested);
        let reader = DeviceReader::open(
            Rc::new(MachineReading::new(Rc::new(
                seismic::Devices::discover(&[]).expect("discover"),
            ))),
            Rc::new(device.clone()),
        )
        .expect("DeviceReader");
        let (ledgers, reading) = reader.read_opened(DeviceLedgers::open_in_rank(
            &ledgers_scope,
            &device,
            Arc::new(LoadShape::of(&execution_plan)),
            rank as u32,
        ));
        let _owner = ledgers.changes().own();
        let pools =
            LoadPools::open_at(&device, &ledgers, Some(&reading), &execution_plan).expect("pools");
        let domain_id =
            ResourceDomainId::new(format!("qwen4exp-qsa-rank-{rank}")).expect("domain_id");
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
        let weight_demand = execution_plan.load().weight_demands().expect("demands")[0];
        let mut weights = ledgers
            .changes()
            .back(|claiming| {
                ledgers.claim_at(
                    &claiming,
                    &reading,
                    &device,
                    CommittedKind::Component,
                    weight_demand,
                )
            })
            .expect("claim weights");
        let mut store = ResidencyStore::for_component(
            Rc::new(device.clone()),
            Rc::clone(&attested_rc),
            execution_plan,
            domain_id,
            ledgers.changes().clone(),
            pools,
        )
        .expect("ResidencyStore::for_component");
        let owned_experts = shard_plan.ranks[rank]
            .expert
            .as_ref()
            .and_then(|e| e.physical_owned_experts().map(|r| r.len()));
        let resident = weights
            .allocate(&device, |weight_charges| {
                store.load_target_without_bank_for_owned_experts(
                    weight_charges,
                    &sharded_def,
                    package.as_ref(),
                    &host_tables,
                    Box::new(|_, _| {}),
                    owned_experts,
                )
            })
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

    let mut mesh = crate::mesh::tests::load_calibrated_mesh(
        device_group,
        shard_plan,
        rank_inits,
        max_rows as usize,
    )
    .expect("ShardedMeshExecutor::load Qwen4Exp QSA");
    assert!(
        mesh.ranks.iter().all(|r| r.has_selection),
        "all ranks must record has_selection == true for Source-0 QSA"
    );

    // --- Sequence A: Prefill 6 (scored=false, capture_features=true) -> Decode pos 6..=12 (crosses scored=false -> scored=true!) ---
    let req_a = RequestId(1);
    p1_domain
        .install_input(req_a, PreparedModelInput::continuation_only())
        .expect("P=1 install input A");
    p1_domain
        .open_served(&mut p1_bindings, req_a, None)
        .expect("P=1 open served A");
    let seq_a = mesh.create_sequence().expect("P=2 create_sequence A");

    let prefill_6: Vec<u32> = (0..6)
        .map(|i| ((i * 11 + 5) % vocab as usize) as u32)
        .collect();
    let prefill_6_i32: Vec<i32> = prefill_6.iter().map(|&t| t as i32).collect();
    let (p1_prefill6_logits, p1_prefill6_feats, mut p1_bindings) = run_p1_step(
        &mut p1_domain,
        p1_bindings,
        req_a,
        WorkKind::Prefill,
        &prefill_6,
        0,
        true,
    );
    let (adv_a, p2_prefill6_out) = mesh
        .step_verify(seq_a, &prefill_6_i32, None, 6, 0, true, true)
        .unwrap_or_else(|(_, e)| panic!("P=2 prefill 6 with capture_features failed: {e}"));
    let mut seq_a = mesh.commit_verify(adv_a, 6).expect("P=2 commit prefill 6");

    let p2_prefill6_logits = p2_prefill6_out
        .full_logits
        .as_ref()
        .expect("prefill 6 full logits")
        .last()
        .expect("last row logits");
    let diff_prefill6 = max_diff(&p1_prefill6_logits, p2_prefill6_logits);
    assert_eq!(
        *p2_prefill6_out.argmax_tokens.last().expect("argmax"),
        argmax(&p1_prefill6_logits),
        "prefill 6 (scored=false) argmax mismatch"
    );
    assert!(
        diff_prefill6 < 1e-4,
        "prefill 6 (scored=false) logits max_diff={diff_prefill6:.6e} >= 1e-4"
    );

    // Verify pre-collapse [6, S*H] F32 MTP conditioning features parity!
    let p2_feats = p2_prefill6_out
        .features
        .expect("captured_features for residual_conditioning");
    assert_eq!(p2_feats.rows(), 6);
    assert_eq!(
        p2_feats.row_bytes(),
        wide as usize * 4,
        "pre-collapse features must have width S * H * sizeof(f32)"
    );
    let p2_feats_f32: Vec<f32> = p2_feats
        .bytes()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let p1_feats_f32 = p1_prefill6_feats.expect("P=1 features");
    let diff_feats = max_diff(&p1_feats_f32, &p2_feats_f32);
    assert!(
        diff_feats < 1e-4,
        "pre-collapse [6, S*H] features max_diff={diff_feats:.6e} >= 1e-4"
    );
    assert_rank_dispatch(&mesh, 6);

    // Decode tokens at pos 6..=12: at pos 6..=11 complete blocks <= 2 (scored=false);
    // at pos 12 complete blocks == 3 > top(2) -> scored=true!
    let mut next_tok = argmax(&p1_prefill6_logits);
    for pos in 6..=13 {
        let (p1_logits, _, b_next) = run_p1_step(
            &mut p1_domain,
            p1_bindings,
            req_a,
            WorkKind::Decode,
            &[next_tok],
            pos,
            false,
        );
        p1_bindings = b_next;
        if pos == 8 {
            // Reload while one rank has lost its class. Both newly published
            // generations must agree on state and produce the same next token.
            let class = RowClass::Decode { segments: 1 };
            let ids = mesh.ranks.iter().map(|r| {
                r.program().active_generation_id(class, Demand::LOGITS)
            }).collect::<Vec<_>>();
            assert!(ids.iter().all(Option::is_some));
            assert!(mesh.evict_rank_graphs(1, 1));
            let receipt = mesh.hot_reload_row_class(class, Demand::LOGITS)
                .expect("reload cached and cold rank together");
            assert_eq!(receipt.primary.superseded_generation(), ids[0]);
            assert_eq!(receipt.dependents.len(), 1);
            assert_eq!(receipt.dependents[0].superseded_generation(), None);
            assert!(receipt.is_superseded_retired());
            for (rank, previous) in mesh.ranks.iter().zip(ids) {
                let current = rank.program().active_generation_id(class, Demand::LOGITS);
                assert!(current.is_some() && current != previous);
            }
        }
        if pos == 7 {
            // One missing row plan must be rebuilt in lockstep with a cached peer.
            assert!(mesh.evict_rank_graphs(1, 1));
            assert!(mesh.ranks[0].program().has_row_count(1));
            assert!(!mesh.ranks[1].program().has_row_count(1));
            // A refusal before issue must not advance KV, recurrence or NGram state.
            let request = seq_a.request_id();
            let history = seq_a.committed_tokens().to_vec();
            mesh.fail_next_launch_rank(0);
            seq_a = match mesh.step_tokens_recoverable(seq_a, &[next_tok as i32], true) {
                Err((seq, _)) => seq,
                Ok(_) => panic!("expected refusal before issue"),
            };
            assert!(!mesh.is_quarantined());
            assert_eq!(seq_a.position(), pos);
            assert_eq!(seq_a.request_id(), request);
            assert_eq!(seq_a.committed_tokens(), history);
        }
        if pos == 9 {
            mesh.fail_next_after_output_lease(1);
            seq_a = match mesh.step_tokens_recoverable(seq_a, &[next_tok as i32], true) {
                Err((seq, message)) => {
                    assert!(message.contains("after output lease acquisition on rank 1"), "{message}");
                    seq
                }
                Ok(_) => panic!("expected output lease refusal"),
            };
            assert!(!mesh.is_quarantined());
            assert_eq!(seq_a.position(), pos);
        }
        let (next_seq, p2_out) = mesh
            .step_tokens(seq_a, &[next_tok as i32], true)
            .unwrap_or_else(|e| panic!("P=2 decode at pos {pos} failed: {e}"));
        seq_a = next_seq;
        let settled = mesh.ranks[0].worker.generations.settled;
        assert!(settled > 0);
        assert!(mesh.ranks.iter().all(|r| r.worker.generations.issued == settled
            && r.worker.generations.settled == settled));
        let p2_logits = p2_out.full_logits.expect("decode full logits");
        let d = max_diff(&p1_logits, &p2_logits);
        assert_eq!(
            p2_out.argmax_token,
            argmax(&p1_logits),
            "decode pos {pos} argmax mismatch"
        );
        assert!(d < 1e-4, "decode pos {pos} logits max_diff={d:.6e} >= 1e-4");
        next_tok = argmax(&p1_logits);
    }
    assert_rank_dispatch(&mesh, 1);

    // --- Sequence B: Fresh prefill 12 tokens (3 complete blocks > top=2 -> scored=true during prefill!) + 2 decodes ---
    let req_b = RequestId(2);
    p1_domain
        .install_input(req_b, PreparedModelInput::continuation_only())
        .expect("P=1 install input B");
    p1_domain
        .open_served(&mut p1_bindings, req_b, None)
        .expect("P=1 open served B");
    let seq_b = mesh.create_sequence().expect("P=2 create_sequence B");

    let prefill_12: Vec<u32> = (0..12)
        .map(|i| ((i * 13 + 7) % vocab as usize) as u32)
        .collect();
    let prefill_12_i32: Vec<i32> = prefill_12.iter().map(|&t| t as i32).collect();
    let (p1_prefill12_logits, _, mut p1_bindings) = run_p1_step(
        &mut p1_domain,
        p1_bindings,
        req_b,
        WorkKind::Prefill,
        &prefill_12,
        0,
        false,
    );
    let (mut seq_b, p2_prefill12_out) = mesh
        .step_tokens(seq_b, &prefill_12_i32, true)
        .expect("P=2 prefill 12 (scored=true)");
    let p2_prefill12_logits = p2_prefill12_out.full_logits.expect("prefill 12 logits");
    let d12 = max_diff(&p1_prefill12_logits, &p2_prefill12_logits);
    assert_eq!(
        p2_prefill12_out.argmax_token,
        argmax(&p1_prefill12_logits),
        "prefill 12 (scored=true) argmax mismatch"
    );
    assert!(
        d12 < 1e-4,
        "prefill 12 (scored=true) logits max_diff={d12:.6e} >= 1e-4"
    );
    assert_rank_dispatch(&mesh, 12);

    let mut next_tok_b = argmax(&p1_prefill12_logits);
    for pos in 12..14 {
        let (p1_logits, _, b_next) = run_p1_step(
            &mut p1_domain,
            p1_bindings,
            req_b,
            WorkKind::Decode,
            &[next_tok_b],
            pos,
            false,
        );
        p1_bindings = b_next;
        let (next_seq, p2_out) = mesh
            .step_tokens(seq_b, &[next_tok_b as i32], true)
            .unwrap_or_else(|e| panic!("P=2 seq B decode at pos {pos} failed: {e}"));
        seq_b = next_seq;
        let p2_logits = p2_out.full_logits.expect("seq B decode logits");
        let d = max_diff(&p1_logits, &p2_logits);
        assert_eq!(
            p2_out.argmax_token,
            argmax(&p1_logits),
            "seq B decode pos {pos} argmax mismatch"
        );
        assert!(
            d < 1e-4,
            "seq B decode pos {pos} logits max_diff={d:.6e} >= 1e-4"
        );
        next_tok_b = argmax(&p1_logits);
    }

    // A rank with unknown completion invalidates all future launches on the mesh.
    let pos = seq_b.position();
    mesh.fail_next_launch_rank_uncertain(1);
    let seq_b = match mesh.step_tokens_recoverable(seq_b, &[next_tok_b as i32], true) {
        Err((seq, _)) => seq,
        Ok(_) => panic!("expected uncertain rank failure"),
    };
    assert!(mesh.is_quarantined());
    assert_eq!(seq_b.position(), pos);
    assert!(mesh.step_tokens(seq_a, &[next_tok as i32], true).is_err());
    drop(seq_b);
}

#[test]
fn extract_refused_allocation_bytes_and_reclaim_need_parse_driver_refusals() {
    let tail_err = "mesh tail relocation provision: the driver refused an allocation of 209715200 bytes: the device has 35323904 of its 25296044032 bytes free";
    assert_eq!(
        extract_refused_allocation_bytes(tail_err),
        Some(209_715_200)
    );
    assert_eq!(
        streamed_reclaim_need_for_error(tail_err),
        Some(209_715_200 + (64 << 20))
    );

    let split_err = "allocate grouped split buffer: the driver refused an allocation of 20971520 bytes: the device has 1769472 of its 25296044032 bytes free";
    assert_eq!(
        extract_refused_allocation_bytes(split_err),
        Some(20_971_520)
    );
    assert_eq!(streamed_reclaim_need_for_error(split_err), Some(128 << 20));

    let output_slot_err = "allocate output slot: the driver refused an allocation of 14680064 bytes: the device has 12713984 of its 12450922496 bytes free";
    assert_eq!(
        extract_refused_allocation_bytes(output_slot_err),
        Some(14_680_064)
    );
    assert_eq!(
        streamed_reclaim_need_for_error(output_slot_err),
        Some(128 << 20)
    );

    let drafter_err = "provision sharded drafter head state: the driver refused an allocation of 25165824 bytes: the device has 10616832 of its 12450922496 bytes free";
    assert_eq!(
        extract_refused_allocation_bytes(drafter_err),
        Some(25_165_824)
    );
    assert_eq!(
        streamed_reclaim_need_for_error(drafter_err),
        Some(128 << 20)
    );

    let cap_err = "sharded drafter bind failed: allocation requires 335544320 bytes; 67108864 bytes available";
    assert_eq!(extract_refused_allocation_bytes(cap_err), Some(335_544_320));
    assert_eq!(
        streamed_reclaim_need_for_error(cap_err),
        Some(335_544_320 + (64 << 20))
    );

    assert_eq!(
        streamed_reclaim_need_for_error(
            "provision sharded drafter head state: allocation failed: out of space"
        ),
        Some(256 << 20)
    );

    // Escalation doubles reclaim step across consecutive retries up to 4x.
    assert_eq!(
        escalated_vram_reclaim_need(output_slot_err, 256 << 20, 0),
        Some(256 << 20)
    );
    assert_eq!(
        escalated_vram_reclaim_need(output_slot_err, 256 << 20, 1),
        Some(512 << 20)
    );
    assert_eq!(
        escalated_vram_reclaim_need(output_slot_err, 256 << 20, 2),
        Some(1024 << 20)
    );
    assert_eq!(
        escalated_vram_reclaim_need(output_slot_err, 256 << 20, 5),
        Some(1024 << 20)
    );
    assert_eq!(
        escalated_vram_reclaim_need("unrelated error", 256 << 20, 0),
        None
    );

    assert_eq!(extract_refused_allocation_bytes("unrelated error"), None);
    assert_eq!(streamed_reclaim_need_for_error("unrelated error"), None);
}

#[test]
fn decode_rank_logits_into_matches_global_reduction_and_rejects_nonfinite() {
    let r0 = [1.5f32, -0.0, 0.0, 3.25];
    let r1 = [3.25f32, -2.0, 3.25, 0.5];
    let raw0: Vec<u8> = r0.iter().flat_map(|v| v.to_le_bytes()).collect();
    let raw1: Vec<u8> = r1.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut full = vec![0.0f32; 8];
    let (v0, i0) = decode_rank_logits_into(0, 0, 4, &raw0, &mut full).unwrap();
    let (v1, i1) = decode_rank_logits_into(1, 4, 4, &raw1, &mut full).unwrap();
    assert_eq!(full, [1.5, -0.0, 0.0, 3.25, 3.25, -2.0, 3.25, 0.5]);
    assert_eq!((v0, i0), (3.25, 3));
    assert_eq!((v1, i1), (3.25, 0));
    // Tie-break prefers lower global token index (3 < 4).
    let best = reduce_shard_argmax(&[(0, 0, v0, i0), (1, 4, v1, i1)]).unwrap();
    assert_eq!(best, 3);

    // Non-finite NaN or +inf is rejected.
    let bad: Vec<u8> = [0.0f32, f32::NAN, 1.0, 2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert!(decode_rank_logits_into(0, 0, 4, &bad, &mut full).is_err());
}

#[test]
fn group_link_curve_resolution_delegates_to_pairwise_links_and_fails_closed() {
    use seismic::group::{GroupLinkCurveBound, GroupLinkResolveError, PairwiseLinks};

    let cpu = open_cpu();

    // P == 1: LocalSingleRank / Ok(None) with zero link traffic.
    let single = DeviceGroup::single(cpu.clone());
    let empty = PairwiseLinks::empty();
    assert_eq!(
        resolve_group_link_curve_bound(&single, &empty),
        GroupLinkCurveBound::LocalSingleRank
    );
    assert_eq!(
        resolve_group_link_curve(&single, &empty).expect("P == 1 resolves locally"),
        None
    );

    // P == 2 with uncalibrated PairwiseLinks: never fabricates hardcoded constants.
    let multi = DeviceGroup::from_devices(vec![cpu.clone(), cpu])
        .expect("open P=2 host-staged CPU DeviceGroup");
    let bound = resolve_group_link_curve_bound(&multi, &empty);
    assert!(
        bound.is_uncalibrated(),
        "P == 2 without measured PairwiseLinks must be Uncalibrated, got {bound:?}"
    );
    assert!(bound.calibrated_curve().is_none());
    assert!(bound.require_calibrated().is_err());
    assert!(matches!(
        resolve_group_link_curve(&multi, &empty),
        Err(GroupLinkResolveError::DuplicateRank(_) | GroupLinkResolveError::Uncalibrated { .. })
    ));
}

#[test]
fn rank_max_matches_host_greedy_score_and_local_index() {
    let device = open_cpu();
    let charges = Charges::tally(&device);
    let values = [
        [-1.5, 4.25, 4.25, 0.0],
        [-2.0, -0.0, 0.0, -1.0],
        [f32::NEG_INFINITY, -2.5, -0.125, -0.25],
        [1.0, 5.0, f32::NAN, 0.0],
        [f32::NEG_INFINITY; 4],
        [-3.5, 0.0, 0.0, f32::INFINITY],
    ];
    let rows = values.len() as u64;
    let logits = f32_tensor(&charges, &[rows, 4], values.into_iter().flatten());
    let mut maxima = Tensor::zeros(&charges, Element::u32(), &[rows, 2]).unwrap();
    device
        .prepare_kernel::<entries::rank_max::Entry>(&crate::operators::compiled::rank_max_spec())
        .unwrap()
        .dispatch_in_place(&entries::rank_max::Args {
            logits: &logits,
            maxima: &mut maxima,
        })
        .unwrap();
    let bytes = maxima.read_to_host().unwrap();
    assert_eq!(bytes.len(), values.len() * 8);
    for (row, pair) in values.iter().zip(bytes.chunks_exact(8)) {
        let raw = row.iter().copied().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        let (score, local) = local_argmax_f32(&raw);
        assert_eq!(pair[..4], score.to_le_bytes(), "score for {row:?}");
        assert_eq!(pair[4..], local.to_le_bytes(), "index for {row:?}");
    }
}

#[test]
fn plan_streamed_chunks_preserves_bidirectional_overlays_and_rejects_oversized() {
    let dummy_bytes = [0u8; 32];
    let overlay = |start: usize, end: usize| ConditioningOverlay {
        row_start: start,
        row_end: end,
        f32_bytes: &dummy_bytes,
    };

    // Overlay [6, 12) must not be split by max_chunk = 8 -> cuts at [0..6, 6..14, 14..20].
    let overlays = [overlay(6, 12)];
    let chunks = plan_streamed_chunks(20, 8, Some(&overlays)).expect("overlay fits chunk");
    assert_eq!(chunks, vec![0..6, 6..14, 14..20]);

    // Overlapping overlays [4, 9) and [8, 12) form atomic span [4, 12) of len 8 -> fits max_chunk = 8.
    let overlapping = [overlay(4, 9), overlay(8, 12)];
    let chunks = plan_streamed_chunks(16, 8, Some(&overlapping)).expect("merged union fits chunk");
    assert_eq!(chunks, vec![0..4, 4..12, 12..16]);

    // Single overlay exceeding max_chunk = 8 must fail closed instead of splitting.
    let too_large = [overlay(2, 11)];
    let err = plan_streamed_chunks(20, 8, Some(&too_large))
        .expect_err("oversized bidirectional overlay must fail closed");
    assert!(err.contains("bidirectional conditioning overlay"), "got: {err}");
}

#[test]
fn admit_selection_decouples_feature_rows_from_out_rows() {
    use crate::programs::decoder::{AdmittedSelectionPlan, RowClass};
    use magnitude_batching::Demand;

    let def = crate::planning::fixtures::fixture_definition();
    let load = ModelLoadPlan::derive(
        &crate::planning::fixtures::fixture_manifest(&def),
        &def,
        crate::ComponentSelection {
            head: false,
            vision: false,
        },
        crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cpu),
        PlannedMethod::Plain,
        default_sharded_limits(64),
    )
    .expect("fixture plan");
    let program = load.program_plan(&def, KvCodec::Dense).expect("program plan");
    let admitted = AdmittedSelectionPlan::admit_with_masks(
        &def.decoder,
        program.target(),
        RowClass::Verify { rows: 4, segments: 1 },
        Demand::LOGITS | Demand::FEATURES,
        &[3],
        &[0, 1, 2, 3],
        &[],
        &[],
        &[],
        &[],
        &[],
        0,
        0,
    )
    .expect("decoupled out_rows and feature_rows must admit");
    assert_eq!(admitted.out_rows_count, 1);
    assert_eq!(admitted.feature_rows_count, 4);
}
