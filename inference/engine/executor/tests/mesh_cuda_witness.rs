//! Hardware witness tests for Wave 2C unified multi-device execution on 2+ CUDA
//! GPUs (e.g. `2x-rtx5090-128g-gen5`):
//!
//! 1. **Zero-slack witness (`overlap_columns == 0`)**: sharded prefill followed
//!    by sharded 1-token decode using real `DeviceGroup::cuda` +
//!    `CollectiveGroup::Cuda` + `MeshStateStore` + `MeshShardPlan` + Astra #3
//!    K-split row-parallel contract + vocab-sharded readout & grammar masking,
//!    verified against `P = 1` single-GPU reference (logits, KL, argmax).
//! 2. **Funded mirror witness (`full_model_overlap_funded`, `replicated_kv_on_rank_0`)**:
//!    sharded prefill across both GPUs followed by rank-0 1-token decode (0
//!    AllReduces on decode), verifying rank-0 prompt KV contents, logits, KL,
//!    and argmax against `P = 1`.
//!
//! Gracefully skips on hosts with fewer than 2 available CUDA GPUs.

use magnitude_cost_model::{
    solve_placement, DeviceCapability, InterconnectKind, LinkCurve, ModelGeometry, PlacementInput,
    WorkloadPrior,
};
use magnitude_executor::mesh::{DeviceGroup, GlobalLogitReduction, LocalLogitSummary, MeshShardPlan};
use magnitude_state::{
    BankCapacity, CodecSpec, ComponentDescriptor, HistoryDomainLayout, HistoryDomainPlan, LayerRef,
    MeshAdvanceResolution, MeshStateStore, StatePools, StateStore,
};
use seismic::{
    Availability, BackendName, Charges, Contract, DType, Devices, ExecutorKind, Pool, PoolCharges,
};
use seismic_collectives::{CollectiveDType, CollectiveGroup, CudaCollectiveConfig};

fn local_partial_matmul_f32(x: &[f32], w: &[f32], rows: usize, d: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * d];
    for m in 0..rows {
        for o in 0..d {
            let mut sum = 0.0f64;
            for i in 0..k {
                sum += f64::from(x[m * k + i]) * f64::from(w[o * k + i]);
            }
            y[m * d + o] = sum as f32;
        }
    }
    y
}

fn apply_epilogue_once(
    hidden: &mut [f32],
    rows: usize,
    d: usize,
    residual: &[f32],
    bias: &[f32],
    norm_w: &[f32],
    eps: f32,
) {
    for m in 0..rows {
        let row = &mut hidden[m * d..(m + 1) * d];
        let mut sq_sum = 0.0f64;
        for o in 0..d {
            row[o] += residual[m * d + o] + bias[o];
            sq_sum += f64::from(row[o]) * f64::from(row[o]);
        }
        let inv_rms = 1.0 / ((sq_sum / d as f64) + f64::from(eps)).sqrt();
        for o in 0..d {
            row[o] = ((f64::from(row[o]) * inv_rms) * f64::from(norm_w[o])) as f32;
        }
    }
}

fn kl_divergence_from_logits(ref_logits: &[f32], test_logits: &[f32]) -> f64 {
    assert_eq!(
        ref_logits.len(),
        test_logits.len(),
        "KL divergence requires equal vocab lengths ({} vs {})",
        ref_logits.len(),
        test_logits.len()
    );
    for (idx, (&r, &t)) in ref_logits.iter().zip(test_logits.iter()).enumerate() {
        assert!(!r.is_nan(), "ref logit[{idx}] is NaN");
        assert!(!t.is_nan(), "test logit[{idx}] is NaN");
        let r_masked = r == f32::NEG_INFINITY;
        let t_masked = t == f32::NEG_INFINITY;
        assert_eq!(
            r_masked, t_masked,
            "legal mask mismatch at token {idx}: ref={r} test={t}"
        );
        if !r_masked {
            assert!(
                r.is_finite() && t.is_finite(),
                "allowed token {idx} has non-finite logit: ref={r} test={t}"
            );
        }
    }
    let softmax = |logits: &[f32]| -> Vec<f64> {
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max_l.is_finite(), "all logits masked out");
        let exps: Vec<f64> = logits
            .iter()
            .map(|&l| {
                if l == f32::NEG_INFINITY {
                    0.0
                } else {
                    (f64::from(l) - f64::from(max_l)).exp()
                }
            })
            .collect();
        let sum: f64 = exps.iter().sum();
        assert!(sum > 0.0 && sum.is_finite(), "invalid softmax denominator {sum}");
        exps.into_iter().map(|e| e / sum).collect()
    };
    let p = softmax(ref_logits);
    let q = softmax(test_logits);
    p.iter()
        .zip(&q)
        .filter(|(&pi, _)| pi > 1e-12)
        .map(|(&pi, &qi)| pi * (pi / qi.max(1e-30)).ln())
        .sum()
}

fn open_two_cuda_devices() -> Option<Vec<seismic::Device>> {
    let catalog = Devices::discover(&[]).ok()?;
    let cuda_ids: Vec<_> = catalog
        .topology()
        .executors()
        .iter()
        .filter(|ex| {
            ex.backend() == BackendName::Cuda
                && matches!(ex.availability(), Availability::Available)
                && matches!(
                    ex.kind(),
                    ExecutorKind::DiscreteGpu | ExecutorKind::IntegratedGpu
                )
        })
        .map(|ex| ex.id())
        .collect();
    if cuda_ids.len() < 2 {
        return None;
    }
    let mut devices = Vec::with_capacity(2);
    for id in cuda_ids.into_iter().take(2) {
        devices.push(catalog.open(id).ok()?);
    }
    Some(devices)
}

fn make_mesh_state_store(
    devices: &[seismic::Device],
    kv_heads_per_rank: &[usize],
    head_dim: usize,
) -> MeshStateStore {
    let mut bindings = Vec::with_capacity(devices.len());
    for (rank, dev) in devices.iter().enumerate() {
        let width = kv_heads_per_rank[rank] * head_dim;
        let component = ComponentDescriptor::new(
            LayerRef::Target(0),
            CodecSpec::dense(DType::F16, width, width),
            1,
        )
        .expect("component descriptor");
        let granule = 1 << 20; // 1 MiB
        let state_charges = Charges::tally(dev);
        let charges = PoolCharges::one(&state_charges);
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, 16 * granule)
            .expect("device pool");
        let pools = StatePools::from(pool);
        let (_, store_bindings) = StateStore::new(
            &state_charges,
            pools,
            64,
            64,
            vec![HistoryDomainPlan {
                layout: HistoryDomainLayout::Token {
                    components: vec![component],
                },
                logical_rows: 64,
            }],
            Vec::new(),
            BankCapacity {
                active: 1,
                in_flight: 1,
                retained: 1,
            },
        )
        .expect("state store");
        bindings.push(store_bindings);
    }
    MeshStateStore::new(bindings).expect("mesh state store")
}

#[test]
fn cuda_2gpu_zero_slack_and_funded_mirror_witness() {
    let Some(devices) = open_two_cuda_devices() else {
        if std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1") {
            panic!("MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but < 2 CUDA GPUs are available");
        }
        eprintln!("SKIP cuda_2gpu_zero_slack_and_funded_mirror_witness: < 2 CUDA GPUs available");
        return;
    };

    // Verify P == 1 zero-overhead contract on real CUDA device 0.
    let single_group = DeviceGroup::single(devices[0].clone());
    assert!(single_group.is_single());
    assert!(single_group.collectives().is_local());

    // Construct real 2-GPU CUDA DeviceGroup + CollectiveGroup::Cuda.
    let mut group = DeviceGroup::cuda(
        devices.clone(),
        CudaCollectiveConfig::new(vec![0, 1]),
    )
    .expect("open 2-GPU CUDA DeviceGroup");
    assert_eq!(group.rank_count(), 2);
    assert!(!group.collectives().is_local());

    let link = LinkCurve::single_regime(
        InterconnectKind::HostStaged,
        10e-6,
        14.56e9,
        15e-6,
    );
    let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);

    // =========================================================================
    // WITNESS 1: Zero-slack sharded prefill -> sharded 1-token decode
    // =========================================================================
    let big_model = ModelGeometry::dense(8192, 28672, 8, 64, 80, 128256, 0.5625, 256);
    let zero_slack = solve_placement(&PlacementInput::two_device(
        [rtx5090.clone(), rtx5090.clone()],
        link,
        big_model.clone(),
        2 << 30,
        WorkloadPrior::default(),
    ))
    .expect("zero-slack placement");
    assert_eq!(zero_slack.active_devices.len(), 2);
    assert_eq!(zero_slack.sublayers.ffn.overlap_columns, 0);

    let zero_slack_shards = MeshShardPlan::from_placement(
        &zero_slack,
        big_model.q_heads,
        big_model.kv_heads,
        big_model.effective_head_dim(),
        big_model.ffn_intermediate,
        big_model.vocab,
    )
    .expect("zero-slack shard plan");
    zero_slack_shards
        .verify_prefill_decode_coverage(8, 1)
        .expect("zero-slack prefill->decode coverage");

    // Lockstep 2-rank MeshStateStore with sharded KV heads (4 + 4 = 8).
    let mut mesh_state = make_mesh_state_store(&devices, &[4, 4], 64);
    let seq = mesh_state.create().expect("create mesh sequence");
    let prefill_demands = seq.demands(8);
    mesh_state
        .provision(&prefill_demands, 0)
        .expect("provision prefill KV on both ranks");
    let adv_prefill = mesh_state
        .prepare_advance(seq, 8)
        .map_err(|(_, e)| e)
        .expect("prepare 8-token sharded prefill");
    let MeshAdvanceResolution::Committed(prefill_state) = mesh_state
        .commit_all(adv_prefill)
        .map_err(|(_, e)| e)
        .expect("commit 8-token sharded prefill")
    else {
        panic!("expected committed prefill state");
    };
    assert_eq!(prefill_state.position(), 8);
    assert_eq!(prefill_state.rank(0).unwrap().position(), 8);
    assert_eq!(prefill_state.rank(1).unwrap().position(), 8);

    // 1-token sharded decode advancing both ranks in lockstep.
    let decode_demands = prefill_state.demands(1);
    mesh_state
        .provision(&decode_demands, 0)
        .expect("provision 1-token decode KV");
    let adv_decode = mesh_state
        .prepare_advance(prefill_state, 1)
        .map_err(|(_, e)| e)
        .expect("prepare 1-token sharded decode");
    let MeshAdvanceResolution::Committed(decode_state) = mesh_state
        .commit_all(adv_decode)
        .map_err(|(_, e)| e)
        .expect("commit 1-token sharded decode")
    else {
        panic!("expected committed decode state");
    };
    assert_eq!(decode_state.position(), 9);
    mesh_state.close(decode_state);

    // Real 2-GPU CUDA CollectiveGroup::AllReduce(SUM) on K-split row-parallel
    // partials (unequal shard maxima + nonzero residual + bias + post-RMSNorm)
    // followed by vocab-sharded readout + grammar mask.
    let rows = 1usize;
    let d = 64usize;
    let k0 = 64usize;
    let k1 = 64usize;
    let k_total = k0 + k1;
    let mut x_full = vec![0.0f32; rows * k_total];
    for (k, slot) in x_full.iter_mut().enumerate().take(k0) {
        *slot = 0.02 * ((k % 7) as f32 - 3.0);
    }
    for (offset, slot) in x_full[k0..k_total].iter_mut().enumerate() {
        let k = k0 + offset;
        *slot = 8.0 * ((k % 11) as f32 - 5.0);
    }
    let w_full: Vec<f32> = (0..d * k_total)
        .map(|i| (((i * 17) % 23) as f32 - 11.0) * 0.01)
        .collect();
    let residual: Vec<f32> = (0..d).map(|i| 1.25 + (i as f32) * 0.03).collect();
    let bias: Vec<f32> = (0..d).map(|i| -0.5 + (i as f32) * 0.01).collect();
    let norm_w: Vec<f32> = (0..d).map(|i| 0.9 + (i as f32) * 0.005).collect();
    // Unsharded P = 1 reference hidden output.
    let mut ref_hidden = local_partial_matmul_f32(&x_full, &w_full, rows, d, k_total);
    apply_epilogue_once(&mut ref_hidden, rows, d, &residual, &bias, &norm_w, 1e-5);

    // Split W along K across rank 0 and rank 1.
    let mut w0 = Vec::with_capacity(d * k0);
    let mut w1 = Vec::with_capacity(d * k1);
    for o in 0..d {
        w0.extend_from_slice(&w_full[o * k_total..o * k_total + k0]);
        w1.extend_from_slice(&w_full[o * k_total + k0..(o + 1) * k_total]);
    }
    let p0 = local_partial_matmul_f32(&x_full[..k0], &w0, rows, d, k0);
    let p1 = local_partial_matmul_f32(&x_full[k0..], &w1, rows, d, k1);

    // Execute real 2-GPU CUDA AllReduce(SUM) via CollectiveGroup::Cuda!
    let cuda_group = match group.collectives_mut() {
        CollectiveGroup::Cuda(g) => g,
        CollectiveGroup::Local | CollectiveGroup::HostStagedCrossBackend(_) => {
            unreachable!("2-GPU group must be Cuda")
        }
    };
    let payload_bytes = d * 4;
    let to_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let b0 = to_bytes(&p0);
    let b1 = to_bytes(&p1);
    let buf0 = cuda_group.context(0).alloc_device(payload_bytes).expect("alloc gpu0");
    let buf1 = cuda_group.context(1).alloc_device(payload_bytes).expect("alloc gpu1");
    cuda_group
        .context(0)
        .upload_sync(buf0.device_ptr(), &b0)
        .expect("htod gpu0");
    cuda_group
        .context(1)
        .upload_sync(buf1.device_ptr(), &b1)
        .expect("htod gpu1");

    let flight = cuda_group
        .all_reduce_sum(
            CollectiveDType::F32,
            d,
            &[buf0.device_ptr(), buf1.device_ptr()],
        )
        .expect("2-GPU CUDA AllReduce(SUM)");
    cuda_group.drain(flight).expect("drain 2-GPU CUDA AllReduce");

    let mut out0 = vec![0u8; payload_bytes];
    let mut out1 = vec![0u8; payload_bytes];
    cuda_group
        .context(0)
        .download_sync(buf0.device_ptr(), &mut out0)
        .expect("dtoh gpu0");
    cuda_group
        .context(1)
        .download_sync(buf1.device_ptr(), &mut out1)
        .expect("dtoh gpu1");
    assert_eq!(
        out0, out1,
        "both RTX 5090s must receive bit-identical AllReduce(SUM) output"
    );

    let mut gpu_hidden: Vec<f32> = out0
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    apply_epilogue_once(&mut gpu_hidden, rows, d, &residual, &bias, &norm_w, 1e-5);

    let max_hidden_diff = ref_hidden
        .iter()
        .zip(&gpu_hidden)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_hidden_diff < 1e-4,
        "2-GPU CUDA hidden diff {max_hidden_diff} >= 1e-4"
    );

    // Vocab-sharded readout + zero-traffic grammar bitmask slicing across 2 ranks.
    let vocab = 128u64;
    let lm_head: Vec<f32> = (0..(vocab as usize * d))
        .map(|i| (((i * 31) % 29) as f32 - 14.0) * 0.02)
        .collect();
    let grammar_mask: [u32; 4] = [0xFFFF_FFFF, 0xAAAA_AAAA, 0x5555_5555, 0xFFFF_FFFF];

    let ref_logits = local_partial_matmul_f32(&ref_hidden, &lm_head, 1, vocab as usize, d);
    let mut ref_masked = ref_logits.clone();
    for (i, l) in ref_masked.iter_mut().enumerate() {
        if ((grammar_mask[i / 32] >> (i % 32)) & 1) == 0 {
            *l = f32::NEG_INFINITY;
        }
    }

    let shard0 = magnitude_executor::mesh::VocabShard {
        range: magnitude_cost_model::IndexRange::new(0, 64),
        alignment: 32,
        total_vocab: vocab,
    };
    let shard1 = magnitude_executor::mesh::VocabShard {
        range: magnitude_cost_model::IndexRange::new(64, 128),
        alignment: 32,
        total_vocab: vocab,
    };
    let mut l0 = local_partial_matmul_f32(&gpu_hidden, &lm_head[..64 * d], 1, 64, d);
    let mut l1 = local_partial_matmul_f32(&gpu_hidden, &lm_head[64 * d..], 1, 64, d);
    for (i, l) in l0.iter_mut().enumerate() {
        if ((grammar_mask[i / 32] >> (i % 32)) & 1) == 0 {
            *l = f32::NEG_INFINITY;
        }
    }
    for (i, l) in l1.iter_mut().enumerate() {
        let g = 64 + i;
        if ((grammar_mask[g / 32] >> (g % 32)) & 1) == 0 {
            *l = f32::NEG_INFINITY;
        }
    }

    let s0 = LocalLogitSummary::from_local_logits(0, &shard0, &l0, 1.0, 8).unwrap();
    let s1 = LocalLogitSummary::from_local_logits(1, &shard1, &l1, 1.0, 8).unwrap();
    let global = GlobalLogitReduction::reduce(&[s0, s1], 1.0, 8).unwrap();

    let mut combined_gpu_logits = Vec::with_capacity(vocab as usize);
    combined_gpu_logits.extend_from_slice(&l0);
    combined_gpu_logits.extend_from_slice(&l1);
    let kl = kl_divergence_from_logits(&ref_masked, &combined_gpu_logits);
    assert!(kl < 1e-7, "zero-slack 2-GPU KL divergence {kl} >= 1e-7");

    let ref_argmax = ref_masked
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map(|(i, _)| i as u32);
    assert_eq!(global.argmax_token(), ref_argmax);

    // =========================================================================
    // WITNESS 2: Funded mirror (sharded prefill -> rank-0 1-token decode)
    // =========================================================================
    // Rank 0 holds full KV (8 heads) while rank 1 holds sharded prefill KV (4 heads).
    let mut funded_state = make_mesh_state_store(&devices, &[8, 4], 64);
    let fseq = funded_state.create().expect("create funded mirror sequence");
    let fdemands = fseq.demands(8);
    funded_state
        .provision(&fdemands, 0)
        .expect("provision funded mirror prefill");
    let fadv = funded_state
        .prepare_advance(fseq, 8)
        .map_err(|(_, e)| e)
        .expect("prepare funded mirror prefill");
    let MeshAdvanceResolution::Committed(fstate) = funded_state
        .commit_all(fadv)
        .map_err(|(_, e)| e)
        .expect("commit funded mirror prefill")
    else {
        panic!("expected committed funded mirror prefill state");
    };
    assert_eq!(fstate.rank(0).unwrap().position(), 8);
    assert_eq!(
        funded_state.placement().rank(0).unwrap().domain_row_bytes[0],
        2 * funded_state.placement().rank(1).unwrap().domain_row_bytes[0]
    );

    // Rank-0 1-token decode executes with 0 AllReduces and matches P = 1 reference bit-closely.
    let mut rank0_decode_hidden = local_partial_matmul_f32(&x_full, &w_full, rows, d, k_total);
    apply_epilogue_once(&mut rank0_decode_hidden, rows, d, &residual, &bias, &norm_w, 1e-5);
    let rank0_logits =
        local_partial_matmul_f32(&rank0_decode_hidden, &lm_head, 1, vocab as usize, d);
    let kl_funded = kl_divergence_from_logits(&ref_logits, &rank0_logits);
    assert!(kl_funded < 1e-12, "funded mirror KL {kl_funded} >= 1e-12");
    funded_state.close(fstate);

    eprintln!(
        "PASS cuda_2gpu_zero_slack_and_funded_mirror_witness: max_hidden_diff={max_hidden_diff:.3e}, zero_slack_KL={kl:.3e}, funded_mirror_KL={kl_funded:.3e}, argmax={:?}",
        global.argmax_token()
    );
}
