#![allow(clippy::large_stack_frames, clippy::disallowed_methods)]

//! End-to-end real GGUF multi-GPU hardware proof (`P = 1` vs `P = 2` symmetric
//! `[GPU0, GPU1]` and asymmetric `34/66` reversed `[GPU1, GPU0]`).
//!
//! Exercises the real GGUF loader → sliced `ModelLoadPlan` → per-rank
//! `ResidencyStore` (`1/P` VRAM per GPU) → `MeshStateStore` → sealed per-sublayer
//! Seismic native graphs → live `CollectiveGroup::all_reduce_add_residual_on_streams`
//! (ZERO host sync per layer) → vocab-sharded `Readout` → `GlobalLogitReduction`.
//!
//! Run on a dual-GPU CUDA host (e.g. `2x-rtx5090-128g-gen5`):
//! ```text
//! MAGNITUDE_REQUIRE_MULTI_GPU=1 MAGNITUDE_GGUF_PATH=/path/to/model.gguf \
//!   cargo test --release -p magnitude-engine --test mesh_gguf_e2e -- --nocapture
//! ```

use magnitude_chat::SpecialTokens;
use magnitude_cost_model::{
    solve_placement, DeviceCapability, IndexRange, InterconnectKind, LinkCurve, ModelGeometry,
    PlacementInput, PlacementPlan, RowClassDispatch, WorkloadPrior,
};
use magnitude_engine::{
    build_native_domain,
    composition::EngineConfiguration,
    load_sharded_mesh_executor,
    options::{ModelMethod, ModelPolicy, PackageOptions, ProjectorSelection},
};
use magnitude_executor::{
    platform::{DeviceRequest, ReleaseRate},
    Demand, ExecutionPath, LayerRouterCapture, MeshStepTiming, Operation, Outcome,
    PhysicalDecision, RankRouterCapture, RequestId, ReservedResources, RouterForceMask,
    RouterProbeConfig, Sampling, SelectSpec, Selected, Shaping, TokenId, UnpreparedUnits,
    WorkKind,
};
use magnitude_family_contracts::{InputLayout, Operator, PreparedModelInput, TokenPlan};
use magnitude_scheduler::ServiceLimits;
use magnitude_state::KvCodec;
use seismic::{Availability, BackendName, Devices, ExecutorKind};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn strict_kl_divergence(ref_logits: &[f32], test_logits: &[f32]) -> f64 {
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
    let log_softmax = |logits: &[f32]| -> Vec<f64> {
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max_l.is_finite(), "all logits masked out");
        let max_l_f64 = f64::from(max_l);
        let sum_exp: f64 = logits
            .iter()
            .map(|&l| {
                if l == f32::NEG_INFINITY {
                    0.0
                } else {
                    (f64::from(l) - max_l_f64).exp()
                }
            })
            .sum();
        assert!(
            sum_exp > 0.0 && sum_exp.is_finite(),
            "invalid softmax denominator {sum_exp}"
        );
        let log_sum_exp_shift = sum_exp.ln();
        logits
            .iter()
            .map(|&l| {
                if l == f32::NEG_INFINITY {
                    f64::NEG_INFINITY
                } else {
                    (f64::from(l) - max_l_f64) - log_sum_exp_shift
                }
            })
            .collect()
    };
    let log_p = log_softmax(ref_logits);
    let log_q = log_softmax(test_logits);
    let kl: f64 = log_p
        .iter()
        .zip(&log_q)
        .filter_map(|(&lp, &lq)| {
            if lp == f64::NEG_INFINITY {
                return None;
            }
            let pi = lp.exp();
            if pi == 0.0 {
                None
            } else {
                Some(pi * (lp - lq))
            }
        })
        .sum();
    kl.max(0.0)
}

#[test]
fn strict_kl_divergence_exact_log_softmax_without_tail_clipping() {
    // Deep tail divergence must not be clipped by probability floors:
    // P = softmax([0.0, ln(1e-5)]), Q = softmax([0.0, -200.0]) -> KL ≈ 0.00187485.
    let kl = strict_kl_divergence(&[0.0, (1e-5_f32).ln()], &[0.0, -200.0]);
    let expected = 0.00187485_f64;
    assert!(
        (kl - expected).abs() < 1e-5,
        "expected exact tail KL ~{expected}, got {kl}"
    );

    // Identical distributions (including masked -inf tokens) produce exact 0.0.
    assert_eq!(
        strict_kl_divergence(
            &[1.5, -2.0, f32::NEG_INFINITY, 0.25],
            &[1.5, -2.0, f32::NEG_INFINITY, 0.25],
        ),
        0.0
    );

    // Large uniform shift must not lose `ln(sum_exp)` precision when subtracting
    // `max_l` before `sum_exp.ln()` (`[0, -1]` vs `[1e30, 1e30]` -> KL ≈ 0.11094).
    let kl_shifted = strict_kl_divergence(&[0.0, -1.0], &[1e30, 1e30]);
    let expected_shifted = 0.11094_f64;
    assert!(
        (kl_shifted - expected_shifted).abs() < 1e-4,
        "expected shifted KL ~{expected_shifted}, got {kl_shifted}"
    );
}

fn argmax_token(logits: &[f32]) -> u32 {
    assert!(!logits.is_empty(), "non-empty logits");
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = u32::MAX;
    for (idx, &v) in logits.iter().enumerate() {
        assert!(
            !v.is_nan() && v != f32::INFINITY,
            "reference logit[{idx}] is non-finite ({v})"
        );
        if v.is_finite() && (best_idx == u32::MAX || v > best_val) {
            best_val = v;
            best_idx = idx as u32;
        }
    }
    assert!(best_idx != u32::MAX, "all reference logits are masked (-inf)");
    best_idx
}

fn open_cuda_devices(reversed: bool) -> Option<Vec<seismic::Device>> {
    let catalog = Devices::discover(&[])
        .unwrap_or_else(|e| panic!("failed to discover devices: {e}"));
    let mut cuda_ids: Vec<_> = catalog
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
    cuda_ids.truncate(2);
    if reversed {
        cuda_ids.reverse();
    }
    let mut devices = Vec::with_capacity(2);
    for id in cuda_ids {
        devices.push(
            catalog
                .open(id)
                .unwrap_or_else(|e| panic!("failed to open discovered CUDA GPU {id:?}: {e}")),
        );
    }
    Some(devices)
}

fn build_custom_placement(
    base: &PlacementPlan,
    q_heads: u64,
    kv_heads: u64,
    ffn_intermediate: u64,
    vocab: u64,
    rank0_fraction: f64,
) -> PlacementPlan {
    let (q0, kv_ranges, kv_replicated) = if kv_heads <= 1 {
        let q0 = ((q_heads as f64 * rank0_fraction).round() as u64).clamp(1, q_heads - 1);
        (
            q0,
            vec![IndexRange::new(0, kv_heads), IndexRange::new(0, kv_heads)],
            true,
        )
    } else {
        let gqa = (q_heads / kv_heads).max(1);
        let kv0 = ((kv_heads as f64 * rank0_fraction).round() as u64).clamp(1, kv_heads - 1);
        (
            kv0 * gqa,
            vec![IndexRange::new(0, kv0), IndexRange::new(kv0, kv_heads)],
            false,
        )
    };

    let ffn_align = 256u64;
    let ffn0 = (((ffn_intermediate as f64 * rank0_fraction) / ffn_align as f64).round() as u64
        * ffn_align)
        .clamp(ffn_align, ffn_intermediate - ffn_align);

    let v_align = 32u64;
    let v0 = (((vocab as f64 * rank0_fraction) / v_align as f64).round() as u64 * v_align)
        .clamp(v_align, vocab - v_align);

    let r0_ffn = IndexRange::new(0, ffn0);
    let r1_ffn = IndexRange::new(ffn0, ffn_intermediate);
    let mut dispatches = Vec::new();
    for rows in [1u64, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
        dispatches.push(RowClassDispatch {
            rows,
            cuts: vec![ffn0],
            ranges: vec![r0_ffn, r1_ffn],
        });
    }

    let mut plan = base.clone();
    plan.active_devices = vec![0, 1];
    plan.decode_active_devices = vec![0, 1];
    plan.prefill_active_devices = vec![0, 1];
    plan.full_model_overlap_funded = false;
    let template_res = plan.sublayers.ffn.residency[0];
    let mut r0_res = template_res;
    r0_res.exclusive = r0_ffn;
    r0_res.resident = r0_ffn;
    r0_res.overlap_bytes = 0;
    let mut r1_res = template_res;
    r1_res.exclusive = r1_ffn;
    r1_res.resident = r1_ffn;
    r1_res.overlap_bytes = 0;
    plan.sublayers.ffn.residency = vec![r0_res, r1_res];
    plan.sublayers.ffn.overlap_columns = 0;
    plan.sublayers.ffn.overlap_fraction = 0.0;
    plan.sublayers.ffn.overlap_vram_bytes = 0;
    plan.sublayers.ffn.dispatch_by_row_class = dispatches;
    plan.sublayers.attention.q_head_ranges = vec![IndexRange::new(0, q0), IndexRange::new(q0, q_heads)];
    plan.sublayers.attention.kv_head_ranges = kv_ranges;
    plan.sublayers.attention.kv_replicated = kv_replicated;
    plan.sublayers.vocab.ranges = vec![IndexRange::new(0, v0), IndexRange::new(v0, vocab)];
    plan.sublayers.vocab.alignment = 32;
    let fallback_kv = plan
        .device_kv_bytes
        .first()
        .copied()
        .filter(|&b| b > 0)
        .unwrap_or(1 << 30);
    if plan.device_kv_bytes.len() != 2 {
        plan.device_kv_bytes.resize(2, fallback_kv);
    }
    for kv in &mut plan.device_kv_bytes {
        if *kv == 0 {
            *kv = fallback_kv;
        }
    }
    plan
}

fn resolve_gguf_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("MAGNITUDE_GGUF_PATH") {
        return Some(PathBuf::from(p));
    }
    let artifacts = std::env::var_os("MAGNITUDE_ARTIFACTS")?;
    let raw = std::fs::read(&artifacts).ok()?;
    let acq: serde_json::Value = serde_json::from_slice(&raw).ok()?;
    acq["target"].as_str().map(PathBuf::from)
}

fn resolve_test_kernel_cache(
    weight_bound: Option<magnitude_executor::WeightBound>,
) -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("MAGNITUDE_TEST_KERNEL_CACHE") {
        Some(PathBuf::from(dir))
    } else if weight_bound.is_some() {
        let dir = std::env::temp_dir().join("magnitude-mesh-e2e-kcache");
        std::fs::create_dir_all(&dir).expect("create shared test kernel cache");
        Some(dir)
    } else {
        None
    }
}

fn settle_mesh_load_measurements(
    manifest: &magnitude_engine::options::ExecutionManifest,
    devices: &[seismic::Device],
    label: &str,
) {
    if manifest.kernel_cache.is_none() {
        return;
    }
    eprintln!("[{label}] settling load measurements for all mesh ranks...");
    let t_settle = Instant::now();
    for (r_idx, dev) in devices.iter().enumerate() {
        let mut m = manifest.clone();
        m.device = DeviceRequest::Selector(dev.info().selector());
        magnitude_engine::composition::settle_load_measurements(&m).unwrap_or_else(|e| {
            panic!("[{label}] settle load measurements for rank {r_idx}: {e}")
        });
    }
    eprintln!(
        "[{label}] settled load measurements in {:.2}s",
        t_settle.elapsed().as_secs_f64()
    );
}

#[test]
fn real_gguf_2gpu_symmetric_and_asymmetric_reversed_e2e() {
    let require_multi_gpu = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    let Some(gguf_path) = resolve_gguf_path() else {
        if require_multi_gpu {
            panic!(
                "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but neither MAGNITUDE_GGUF_PATH nor MAGNITUDE_ARTIFACTS is set"
            );
        }
        eprintln!(
            "SKIP real_gguf_2gpu_symmetric_and_asymmetric_reversed_e2e: MAGNITUDE_GGUF_PATH/MAGNITUDE_ARTIFACTS unset"
        );
        return;
    };
    let Some(sym_devices) = open_cuda_devices(false) else {
        if require_multi_gpu {
            panic!("MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but < 2 CUDA GPUs are available");
        }
        eprintln!("SKIP real_gguf_2gpu_symmetric_and_asymmetric_reversed_e2e: < 2 CUDA GPUs available");
        return;
    };

    let limits = ServiceLimits {
        prefill: magnitude_scheduler::PrefillAllowance::Explicit(128),
        decode_tokens: 16,
        decode_share: 0.5,
        locality_seconds: 1.0,
        conversations: std::num::NonZeroUsize::MIN,
    };
    let weight_bound = std::env::var("MAGNITUDE_WEIGHT_BOUND_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|mib| magnitude_executor::WeightBound::Room(mib << 20));
    let resolved = EngineConfiguration {
        package: PackageOptions::single(gguf_path.clone(), ProjectorSelection::Disabled, None),
        model: ModelPolicy {
            draft_policy: None,
            method: ModelMethod::Plain,
            mtp_proposals: None,
            kv_codec: Some(KvCodec::Dense),
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound,
            record_routes: false,
        },
        context_tokens: Some(512),
        image_cells: None,
        service: limits,
        path: ExecutionPath::Native,
        device: DeviceRequest::Automatic,
        kernel_cache: resolve_test_kernel_cache(weight_bound),
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .expect("resolve GGUF manifest");

    settle_mesh_load_measurements(&resolved.manifest, &sym_devices, "Wave2D");

    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
            .expect("open GGUF package"),
    );
    let tokenizer = resolved.host.shared_tokenizer();
    let def = &resolved.manifest.definition;
    let decoder = &def.decoder;
    let (q_heads, kv_heads, head_dim) = decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            Operator::Attention(a) => Some((a.heads, a.kv_heads, a.width)),
            _ => None,
        })
        .expect("model must have Attention sublayer");
    let ffn_intermediate = decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            Operator::DenseFfn(d) => Some(d.intermediate),
            _ => None,
        })
        .expect("model must have DenseFfn sublayer");
    let vocab = decoder.vocabulary;
    let hidden = decoder.hidden;
    let layers = decoder.blocks.len() as u64;

    // Build a realistic 64-token prompt.
    let prompt_text = "In distributed GPU inference, tensor parallelism partitions attention heads and feed-forward columns across multiple devices so that each device holds only a fraction of the model weights and key-value cache, synchronizing partial activations via deterministic all-reduce after every row-parallel projection.";
    let mut prompt_tokens: Vec<i32> = tokenizer
        .encode(prompt_text, SpecialTokens::Literal)
        .expect("tokenize prompt")
        .into_iter()
        .map(|t| t.0 as i32)
        .collect();
    while prompt_tokens.len() < 64 {
        let extra = prompt_tokens.clone();
        prompt_tokens.extend(extra);
    }
    prompt_tokens.truncate(64);
    let decode_steps = 16usize;

    eprintln!(
        "\n=== WAVE 2D REAL GGUF E2E: {} (L={layers}, D={hidden}, H_q={q_heads}, H_kv={kv_heads}, N_ff={ffn_intermediate}, V={vocab}) ===",
        gguf_path.display()
    );

    // =========================================================================
    // 1. P = 1 SINGLE-GPU REFERENCE (untouched production ExecutorDomain)
    // =========================================================================
    let (p1_weight_bytes, p1_prefill_logits, p1_decode_logits, p1_tokens, p1_prefill_tps, p1_decode_tps) = {
        let (mut domain, mut bindings, plan) =
            build_native_domain(&resolved.manifest, Arc::clone(&package))
                .expect("build P=1 native domain");
        let weight_bytes: u64 = plan.bytes().target_weights;

        let req_id = RequestId(1);
        let token_ids: Vec<TokenId> = prompt_tokens.iter().map(|&t| TokenId(t as u32)).collect();
        let prepared = PreparedModelInput::from_text_coordinates(
            TokenPlan::new(
                token_ids.clone(),
                InputLayout::new(token_ids.len(), vec![]).expect("input layout"),
            )
            .expect("token plan"),
            (0..token_ids.len()).map(|row| [row as i32; 3]).collect(),
        )
        .expect("prepared input");
        domain
            .install_input(req_id, prepared)
            .expect("install P=1 input");
        domain
            .open_served(&mut bindings, req_id, None)
            .expect("open P=1 request");

        let extract_logits = |outcome: &Outcome| -> Vec<f32> {
            match outcome {
                Outcome::Forward { rows, .. } => rows
                    .last()
                    .and_then(|r| r.logits.as_ref())
                    .expect("P=1 logits present")
                    .read_to_host()
                    .expect("read P=1 logits"),
                other => panic!("unexpected P=1 outcome: {other:?}"),
            }
        };

        let extract_selected = |outcome: &Outcome| -> u32 {
            match outcome {
                Outcome::Forward { rows, .. } => match rows.last().and_then(|r| r.selected) {
                    Some(Selected::Token(tok)) => tok.0,
                    other => panic!("expected Selected::Token, got {other:?}"),
                },
                other => panic!("unexpected P=1 outcome: {other:?}"),
            }
        };

        // Pass 1 (KL reference): prefill + 16 decode steps with full logits.
        let op = Operation::Forward {
            request: req_id,
            position: 0,
            tokens: token_ids.clone(),
            kind: WorkKind::Prefill,
            conditioning: None,
            demand: Demand::SELECT | Demand::LOGITS,
            select: vec![SelectSpec {
                sampling: Sampling::Greedy,
                seed: 0,
                position: token_ids.len() - 1,
                domain: 0,
                mask: None,
                shaping: Shaping::default(),
                history: None,
            }],
            committed: token_ids.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let ReservedResources::Target(res) = domain
            .reserve(&mut bindings, std::slice::from_ref(&op))
            .expect("reserve P=1 prefill")
            .into_resources()
        else {
            panic!("expected target reservation");
        };
        let flight = domain
            .submit_target(bindings, std::slice::from_ref(&op), res)
            .unwrap_or_else(|e| panic!("submit P=1 prefill failed: {:?}", e.error()));
        let (mut done, b_back) = domain.finish_target(flight).expect("finish P=1 prefill");
        bindings = b_back;

        let pending = done.pop().expect("P=1 prefill outcome");
        let prefill_logits = extract_logits(pending.outcome());
        let mut cur_tok = argmax_token(&prefill_logits);
        let mut generated = vec![cur_tok];
        let mut decode_logits_all = Vec::with_capacity(decode_steps);
        domain
            .reconcile(pending, PhysicalDecision::rows(prompt_tokens.len()))
            .expect("reconcile P=1 prefill");

        for step in 0..decode_steps {
            let pos = prompt_tokens.len() + step;
            let op = Operation::Forward {
                request: req_id,
                position: pos,
                tokens: vec![TokenId(cur_tok)],
                kind: WorkKind::Decode,
                conditioning: None,
                demand: Demand::SELECT | Demand::LOGITS,
                select: vec![SelectSpec {
                    sampling: Sampling::Greedy,
                    seed: 0,
                    position: 0,
                    domain: 0,
                    mask: None,
                    shaping: Shaping::default(),
                    history: None,
                }],
                committed: 1,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&op))
                .expect("reserve P=1 decode")
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&op), res)
                .unwrap_or_else(|e| panic!("submit P=1 decode failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).expect("finish P=1 decode");
            bindings = b_back;
            let pending = done.pop().expect("P=1 decode outcome");
            let logits = extract_logits(pending.outcome());
            cur_tok = argmax_token(&logits);
            generated.push(cur_tok);
            decode_logits_all.push(logits);
            domain
                .reconcile(pending, PhysicalDecision::rows(1))
                .expect("reconcile P=1 decode");
        }
        domain.close(req_id).unwrap();

        // Pass 2 (apples-to-apples steady-state timing): Demand::SELECT ONLY
        // (device-sampled readout, zero full-logit DtoH — matching P=2!).
        let bench_req_id = RequestId(2);
        let bench_prepared = PreparedModelInput::from_text_coordinates(
            TokenPlan::new(
                token_ids.clone(),
                InputLayout::new(token_ids.len(), vec![]).expect("input layout"),
            )
            .expect("token plan"),
            (0..token_ids.len()).map(|row| [row as i32; 3]).collect(),
        )
        .expect("prepared input");
        domain
            .install_input(bench_req_id, bench_prepared)
            .expect("install P=1 bench input");
        domain
            .open_served(&mut bindings, bench_req_id, None)
            .expect("open P=1 bench request");

        let t0 = Instant::now();
        let prefill_op = Operation::Forward {
            request: bench_req_id,
            position: 0,
            tokens: token_ids.clone(),
            kind: WorkKind::Prefill,
            conditioning: None,
            demand: Demand::SELECT,
            select: vec![SelectSpec {
                sampling: Sampling::Greedy,
                seed: 0,
                position: token_ids.len() - 1,
                domain: 0,
                mask: None,
                shaping: Shaping::default(),
                history: None,
            }],
            committed: token_ids.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let ReservedResources::Target(res) = domain
            .reserve(&mut bindings, std::slice::from_ref(&prefill_op))
            .expect("reserve P=1 bench prefill")
            .into_resources()
        else {
            panic!("expected target reservation");
        };
        let flight = domain
            .submit_target(bindings, std::slice::from_ref(&prefill_op), res)
            .unwrap_or_else(|e| panic!("submit P=1 bench prefill failed: {:?}", e.error()));
        let (mut done, b_back) = domain.finish_target(flight).expect("finish P=1 bench prefill");
        bindings = b_back;
        let pending = done.pop().expect("P=1 bench prefill outcome");
        let mut bench_tok = extract_selected(pending.outcome());
        domain
            .reconcile(pending, PhysicalDecision::rows(prompt_tokens.len()))
            .expect("reconcile P=1 bench prefill");
        let prefill_tps = prompt_tokens.len() as f64 / t0.elapsed().as_secs_f64();

        let bench_decode_steps = 32usize;
        let warmup_steps = 2usize;
        let mut decode_timed_start = Instant::now();
        for step in 0..(warmup_steps + bench_decode_steps) {
            if step == warmup_steps {
                decode_timed_start = Instant::now();
            }
            let pos = prompt_tokens.len() + step;
            let op = Operation::Forward {
                request: bench_req_id,
                position: pos,
                tokens: vec![TokenId(bench_tok)],
                kind: WorkKind::Decode,
                conditioning: None,
                demand: Demand::SELECT,
                select: vec![SelectSpec {
                    sampling: Sampling::Greedy,
                    seed: 0,
                    position: 0,
                    domain: 0,
                    mask: None,
                    shaping: Shaping::default(),
                    history: None,
                }],
                committed: 1,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&op))
                .expect("reserve P=1 bench decode")
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&op), res)
                .unwrap_or_else(|e| panic!("submit P=1 bench decode failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).expect("finish P=1 bench decode");
            bindings = b_back;
            let pending = done.pop().expect("P=1 bench decode outcome");
            bench_tok = extract_selected(pending.outcome());
            domain
                .reconcile(pending, PhysicalDecision::rows(1))
                .expect("reconcile P=1 bench decode");
        }
        let decode_ms = decode_timed_start.elapsed().as_secs_f64() * 1e3 / bench_decode_steps as f64;
        let decode_tps = 1000.0 / decode_ms;
        domain.close(bench_req_id).unwrap();

        eprintln!(
            "[P=1 SELECT] weight_VRAM={:.2} GiB | prefill={:.1} tok/s | decode={:.1} tok/s ({:.3} ms/step) | first_8_tokens={:?}",
            weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            prefill_tps,
            decode_tps,
            decode_ms,
            &generated[..generated.len().min(8)]
        );
        (
            weight_bytes,
            prefill_logits,
            decode_logits_all,
            generated,
            prefill_tps,
            decode_tps,
        )
    };

    // =========================================================================
    // 2. P = 2 SYMMETRIC (50/50) ON [GPU0, GPU1]
    // =========================================================================
    {
        let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
        let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
        let geom = ModelGeometry::dense(
            hidden,
            ffn_intermediate,
            kv_heads,
            q_heads,
            layers,
            vocab,
            0.5625,
            head_dim,
        );
        let solved = solve_placement(&PlacementInput::two_device(
            [rtx5090.clone(), rtx5090],
            link,
            geom,
            2 << 30,
            WorkloadPrior::default(),
        ))
        .expect("solve symmetric 2-GPU placement");
        // Force active 2-GPU zero-slack 50/50 split for this test even for smaller models.
        let sym_placement = if solved.active_devices.len() < 2
            || solved.decode_active_devices.len() < 2
            || solved.full_model_overlap_funded
            || solved.sublayers.ffn.overlap_columns > 0
        {
            build_custom_placement(&solved, q_heads, kv_heads, ffn_intermediate, vocab, 0.5)
        } else {
            solved.clone()
        };

        let mut exec = load_sharded_mesh_executor(
            &resolved.manifest,
            Arc::clone(&package),
            &sym_placement,
            sym_devices,
            UnpreparedUnits::ServeDefaults,
            512,
        )
        .expect("load P=2 symmetric ShardedMeshExecutor");

        let summaries = exec.rank_summaries();
        for &(rank, ord, bytes, v_start, v_len) in &summaries {
            let rp = &exec.shard_plan().ranks[rank];
            eprintln!(
                "[P=2 sym] rank={rank} cuda_ordinal={ord:?} weight_VRAM={:.2} GiB | Q={:?} KV={:?} FFN={:?} Vocab=[{}..{})",
                bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                rp.attention.q_heads,
                rp.attention.kv_heads,
                rp.ffn.resident,
                v_start,
                v_start + v_len,
            );
            assert!(
                bytes < (p1_weight_bytes * 80) / 100,
                "rank {rank} VRAM ({bytes}) did not drop proportionally vs P=1 ({p1_weight_bytes})"
            );
        }

        // Prefill + 16 decode steps (check strict KL + token match on every step).
        // Record step-0 instantiation wall time separately from warmed sampled wall.
        eprintln!(
            "[P=2 sym] whole_step_graph={}",
            exec.uses_whole_step_graph()
        );
        let seq = exec.create_sequence().expect("create P=2 sym seq");
        let t_pf_inst = Instant::now();
        let (mut seq, prefill_out) = exec
            .step_tokens(seq, &prompt_tokens, true)
            .expect("P=2 sym prefill");
        let pf_inst_ms = t_pf_inst.elapsed().as_secs_f64() * 1e3;
        let kl_prefill = strict_kl_divergence(
            &p1_prefill_logits,
            prefill_out.full_logits.as_ref().expect("full logits"),
        );
        assert!(
            kl_prefill < 1e-3,
            "P=2 sym prefill KL {kl_prefill:.3e} >= 1e-3"
        );
        assert_eq!(
            prefill_out.argmax_token, p1_tokens[0],
            "P=2 sym prefill argmax mismatch"
        );

        let mut max_kl = kl_prefill;
        let mut p2_tokens = vec![prefill_out.argmax_token];
        let mut cur_tok = prefill_out.argmax_token;
        let mut dec_inst_ms = 0.0f64;
        for step in 0..decode_steps {
            let t_step = Instant::now();
            let (next_seq, out) = exec
                .step_tokens(seq, &[cur_tok as i32], true)
                .expect("P=2 sym decode");
            if step == 0 {
                dec_inst_ms = t_step.elapsed().as_secs_f64() * 1e3;
            }
            seq = next_seq;
            let kl = strict_kl_divergence(
                &p1_decode_logits[step],
                out.full_logits.as_ref().expect("full logits"),
            );
            max_kl = max_kl.max(kl);
            assert!(kl < 1e-3, "P=2 sym decode step {step} KL {kl:.3e} >= 1e-3");
            cur_tok = out.argmax_token;
            p2_tokens.push(cur_tok);
        }
        exec.release_sequence(seq).expect("release sym seq");
        eprintln!(
            "[P=2 sym instantiation] prefill_step0={pf_inst_ms:.2}ms | decode_step0={dec_inst_ms:.2}ms"
        );

        // Warm the SELECT (`collect_full_logits = false`) prefill graph once
        // so its instantiation time is recorded separately from warmed prefill wall.
        let warm_pf_seq = exec.create_sequence().expect("create warm prefill seq");
        let t_pf_sel_inst = Instant::now();
        let (warm_pf_seq, _) = exec
            .step_tokens(warm_pf_seq, &prompt_tokens, false)
            .expect("warm SELECT prefill");
        let pf_sel_inst_ms = t_pf_sel_inst.elapsed().as_secs_f64() * 1e3;
        exec.release_sequence(warm_pf_seq)
            .expect("release warm prefill seq");

        // Benchmark steady-state P=2 prefill & decode tok/s with device-side
        // argmax (collect_full_logits = false, matching P=1 Demand::SELECT!).
        let bench_seq = exec.create_sequence().expect("create bench seq");
        let t_prefill = Instant::now();
        let (mut bench_seq, prefill_bench_out) = exec
            .step_tokens(bench_seq, &prompt_tokens, false)
            .expect("bench prefill");
        let p2_prefill_tps = prompt_tokens.len() as f64 / t_prefill.elapsed().as_secs_f64();
        let pt = prefill_bench_out.timing;
        eprintln!(
            "[P=2 sym prefill 4-row] inst={pf_sel_inst_ms:.2}ms | warmed wall={:.3}ms | host_enqueue={:.3}ms + device_drain={:.3}ms + readout={:.3}ms + other_host={:.3}ms (sum={:.3}ms)",
            pt.wall_ms,
            pt.host_enqueue_ms,
            pt.device_drain_ms,
            pt.readout_ms,
            pt.other_host_ms,
            pt.host_enqueue_ms + pt.device_drain_ms + pt.readout_ms + pt.other_host_ms,
        );
        let mut tok = prefill_bench_out.argmax_token;
        let mut fast_tokens = vec![tok];
        let warmup_steps = 2usize;
        let bench_decode_steps = 32usize;
        let mut dec_sel_inst_ms = 0.0f64;
        let mut t_decode = Instant::now();
        let mut accum = MeshStepTiming::default();
        let mut ws_before = Vec::new();
        let mut rep_before = Vec::new();
        for step in 0..(warmup_steps + bench_decode_steps) {
            if step == warmup_steps {
                t_decode = Instant::now();
                ws_before = exec.rank_whole_step_graph_counts();
                rep_before = exec.rank_graph_replays();
            }
            let t_s = Instant::now();
            let (next_seq, out) = exec
                .step_tokens(bench_seq, &[tok as i32], false)
                .expect("bench decode");
            if step == 0 {
                dec_sel_inst_ms = t_s.elapsed().as_secs_f64() * 1e3;
            }
            bench_seq = next_seq;
            tok = out.argmax_token;
            if fast_tokens.len() < p1_tokens.len() {
                fast_tokens.push(tok);
            }
            if step >= warmup_steps {
                accum.host_enqueue_ms += out.timing.host_enqueue_ms;
                accum.host_upload_ms += out.timing.host_upload_ms;
                accum.host_queue_ms += out.timing.host_queue_ms;
                accum.host_submit_ms += out.timing.host_submit_ms;
                accum.device_drain_ms += out.timing.device_drain_ms;
                accum.readout_ms += out.timing.readout_ms;
                accum.other_host_ms += out.timing.other_host_ms;
                accum.wall_ms += out.timing.wall_ms;
            }
        }
        let ws_after = exec.rank_whole_step_graph_counts();
        let rep_after = exec.rank_graph_replays();
        let ws_delta: Vec<(u64, u64)> = ws_after
            .iter()
            .zip(&ws_before)
            .map(|(&(r1, f1), &(r0, f0))| (r1 - r0, f1 - f0))
            .collect();
        let rep_delta: Vec<(u64, u64)> = rep_after
            .iter()
            .zip(&rep_before)
            .map(|(&(r1, u1), &(r0, u0))| (r1 - r0, u1 - u0))
            .collect();
        let p2_decode_ms = t_decode.elapsed().as_secs_f64() * 1e3 / bench_decode_steps as f64;
        let p2_decode_tps = 1000.0 / p2_decode_ms;
        let n = bench_decode_steps as f64;
        eprintln!(
            "[P=2 sym decode 4-row avg/{bench_decode_steps}] inst={dec_sel_inst_ms:.2}ms | warmed wall={:.3}ms | host_enqueue={:.3}ms (upload={:.3}ms + queue={:.3}ms + submit={:.3}ms) + device_drain={:.3}ms + readout={:.3}ms + other_host={:.3}ms (sum={:.3}ms) | per_rank(replayed,fallback)={ws_delta:?} | per_rank(recorded,updated)={rep_delta:?}",
            accum.wall_ms / n,
            accum.host_enqueue_ms / n,
            accum.host_upload_ms / n,
            accum.host_queue_ms / n,
            accum.host_submit_ms / n,
            accum.device_drain_ms / n,
            accum.readout_ms / n,
            accum.other_host_ms / n,
            (accum.host_enqueue_ms + accum.device_drain_ms + accum.readout_ms + accum.other_host_ms) / n,
        );
        assert_eq!(
            fast_tokens, p1_tokens,
            "P=2 device-side argmax tokens diverged from P=1"
        );
        exec.release_sequence(bench_seq).expect("release bench seq");

        // Astra `m8899v` / `md4npg` second-rank launch-refusal discriminator:
        // warm both ranks, inject a `NotSubmitted` launch refusal on rank 1,
        // verify clean error + no hang + KV/recurrent state unadvanced, then
        // retry the SAME live sequence with a DIFFERENT token and compare full
        // logits + subsequent decode tokens against a fresh control sequence.
        if exec.uses_whole_step_graph() {
            let ref_seq = exec.create_sequence().expect("create refusal seq");
            let (ref_seq, ref_pf) = exec
                .step_tokens(ref_seq, &prompt_tokens, false)
                .expect("refusal seq prefill");
            let (ref_seq, ref_d0) = exec
                .step_tokens(ref_seq, &[ref_pf.argmax_token as i32], false)
                .expect("refusal seq decode 0");
            let pos_before = ref_seq.position();

            let ctrl_seq = exec.create_sequence().expect("create control seq");
            let (ctrl_seq, ctrl_pf) = exec
                .step_tokens(ctrl_seq, &prompt_tokens, false)
                .expect("control seq prefill");
            let (mut ctrl_seq, ctrl_d0) = exec
                .step_tokens(ctrl_seq, &[ctrl_pf.argmax_token as i32], false)
                .expect("control seq decode 0");
            assert_eq!(ref_d0.argmax_token, ctrl_d0.argmax_token);

            // Inject rank-1 `NotSubmitted` refusal THROUGH `RankLaunchPool`:
            // rank 0 launches on the coordinator thread and parks on
            // `start_gate`, then aborts cleanly when rank 1 refuses on its
            // worker thread, AND rank 1's already-submitted async control
            // upload is explicitly drained before returning (Astra `m6x5d8` / `memnvn`).
            let drained_before_refusal = exec.drained_control_upload_count();
            exec.fail_next_launch_rank(1);
            let Err((mut ref_seq, err)) =
                exec.step_tokens_recoverable(ref_seq, &[ref_d0.argmax_token as i32], true)
            else {
                panic!("simulated rank-1 launch refusal must return Err");
            };
            assert!(
                err.contains("launch refusal on rank 1"),
                "unexpected refusal error: {err}"
            );
            assert!(
                exec.drained_control_upload_count() > drained_before_refusal,
                "rank 1's already-submitted async control upload must be drained on NotSubmitted refusal"
            );
            assert_eq!(
                ref_seq.position(),
                pos_before,
                "KV position must not advance on aborted rank-1 launch"
            );

            // Inject rank-0 `NotSubmitted` refusal THROUGH `RankLaunchPool`
            // while rank 1 launches on its worker thread (`memnvn` Fix #3):
            // must impersonate ONLY rank 0, drain rank 1's launched graph and
            // rank 0's already-submitted async control upload, and recover
            // cleanly WITHOUT quarantining the slot!
            let drained_before_r0_refusal = exec.drained_control_upload_count();
            exec.fail_next_launch_rank(0);
            let Err((ref_seq_after_r0, err_r0)) =
                exec.step_tokens_recoverable(ref_seq, &[ref_d0.argmax_token as i32], true)
            else {
                panic!("simulated rank-0 launch refusal must return Err");
            };
            ref_seq = ref_seq_after_r0;
            assert!(
                err_r0.contains("launch refusal on rank 0"),
                "unexpected rank-0 refusal error: {err_r0}"
            );
            assert!(
                exec.drained_control_upload_count() > drained_before_r0_refusal,
                "rank 0's already-submitted async control upload must be drained on rank-0 NotSubmitted refusal"
            );
            assert_eq!(
                ref_seq.position(),
                pos_before,
                "KV position must not advance on aborted rank-0 launch"
            );

            // Astra `m6x5d8` Blocker #1: force failure AFTER an actual H2D copy
            // has been submitted (2nd H2D copy on rank 0, then rank 1's upload
            // after rank 0's H2D copies submitted), verify clean stream drain
            // and safe slot + `control_stage` reuse with exact parity.
            let drained_before_h2d = exec.drained_control_upload_count();
            exec.fail_next_control_upload(0, 1);
            let Err((ref_seq_back, h2d_err0)) =
                exec.step_tokens_recoverable(ref_seq, &[ref_d0.argmax_token as i32], false)
            else {
                panic!("injected 2nd H2D copy failure on rank 0 must return Err");
            };
            ref_seq = ref_seq_back;
            assert!(
                h2d_err0.contains("injected async control upload failure on rank 0 write 1"),
                "unexpected H2D failure error: {h2d_err0}"
            );
            assert!(
                exec.drained_control_upload_count() > drained_before_h2d,
                "rank 0's already-submitted 1st H2D copy must be drained on 2nd H2D failure"
            );

            let drained_before_r1 = exec.drained_control_upload_count();
            exec.fail_next_control_upload(1, 0);
            let Err((ref_seq_back, h2d_err1)) =
                exec.step_tokens_recoverable(ref_seq, &[ref_d0.argmax_token as i32], false)
            else {
                panic!("injected rank-1 control upload failure must return Err");
            };
            ref_seq = ref_seq_back;
            assert!(
                h2d_err1.contains("injected async control upload failure on rank 1 write 0"),
                "unexpected rank-1 H2D failure error: {h2d_err1}"
            );
            assert!(
                exec.drained_control_upload_count() > drained_before_r1,
                "rank 0's already-submitted H2D copies must be drained when rank 1 upload fails"
            );

            // Astra `m5jxnn` #2: inject failure right after `entry.outputs.take()`
            // consumes the output bank without restoring it. The single
            // post-quiescence discard-on-failure owner must discard the broken
            // bank so the subsequent same-shape retry rebuilds cleanly and
            // matches `ctrl_step` logits (never panicking on `outputs == None`).
            exec.fail_next_after_outputs_take(0);
            let Err((ref_seq_back, take_err)) =
                exec.step_tokens_recoverable(ref_seq, &[ref_d0.argmax_token as i32], true)
            else {
                panic!("injected failure after entry.outputs.take() must return Err");
            };
            ref_seq = ref_seq_back;
            assert!(
                take_err.contains("after entry.outputs.take() on rank 0"),
                "unexpected outputs-take failure error: {take_err}"
            );
            assert_eq!(
                ref_seq.position(),
                pos_before,
                "KV position must not advance on outputs-take failure"
            );

            // Retry the SAME live sequence with a DIFFERENT token and compare
            // full logits + 2 subsequent decode steps against the fresh control.
            let alt_tok = ((ref_d0.argmax_token as u64 + 1) % vocab) as i32;
            let (next_ref, ref_retry) = exec
                .step_tokens(ref_seq, &[alt_tok], true)
                .expect("retry after rank-1 refusal must succeed (safe slot reuse)");
            ref_seq = next_ref;
            let (next_ctrl, ctrl_step) = exec
                .step_tokens(ctrl_seq, &[alt_tok], true)
                .expect("control step with alt token");
            ctrl_seq = next_ctrl;
            let retry_kl = strict_kl_divergence(
                ctrl_step.full_logits.as_ref().expect("ctrl logits"),
                ref_retry.full_logits.as_ref().expect("retry logits"),
            );
            assert!(
                retry_kl < 1e-5,
                "retried sequence logits diverged from fresh control: KL={retry_kl:.3e}"
            );
            assert_eq!(
                ref_retry.argmax_token, ctrl_step.argmax_token,
                "retried sequence argmax diverged from fresh control"
            );
            let mut r_tok = ref_retry.argmax_token;
            let mut c_tok = ctrl_step.argmax_token;
            for follow in 0..2 {
                let (nr, ro) = exec
                    .step_tokens(ref_seq, &[r_tok as i32], false)
                    .expect("retried follow-up decode");
                let (nc, co) = exec
                    .step_tokens(ctrl_seq, &[c_tok as i32], false)
                    .expect("control follow-up decode");
                ref_seq = nr;
                ctrl_seq = nc;
                r_tok = ro.argmax_token;
                c_tok = co.argmax_token;
                assert_eq!(
                    r_tok, c_tok,
                    "follow-up step {follow} after refusal diverged from control"
                );
            }
            exec.release_sequence(ref_seq).expect("release refusal seq");
            exec.release_sequence(ctrl_seq).expect("release control seq");
            eprintln!(
                "[P=2 sym second-rank refusal discriminator] PASS: rank-1 NotSubmitted -> clean abort + same-seq different-token retry KL={retry_kl:.3e} + 2/2 follow-up parity"
            );
        }

        // Astra `mfspbs`/`mzhbdk` discriminator: after both ranks are warmed on
        // `rows = 1`, evict rank 0's `rows = 1` graphs (asserting an entry was
        // genuinely removed) to force a single-rank replay miss + synchronous
        // CUDA graph re-instantiation mid-step, then decode and verify exact
        // token parity with P=1 (hang-bounding is enforced by the mrig/harness
        // hard timeout).
        assert!(
            exec.evict_rank_graphs(0, 1),
            "rank 0 rows=1 graphs must be cached before eviction"
        );
        let miss_seq = exec.create_sequence().expect("create replay-miss seq");
        let (mut miss_seq, miss_pf) = exec
            .step_tokens(miss_seq, &prompt_tokens, false)
            .expect("replay-miss prefill");
        let mut miss_tok = miss_pf.argmax_token;
        let mut miss_tokens = vec![miss_tok];
        let t_miss = Instant::now();
        for _ in 0..4 {
            let (next_seq, out) = exec
                .step_tokens(miss_seq, &[miss_tok as i32], false)
                .expect("replay-miss decode must not deadlock");
            miss_seq = next_seq;
            miss_tok = out.argmax_token;
            miss_tokens.push(miss_tok);
        }
        let miss_elapsed = t_miss.elapsed();
        assert_eq!(
            miss_tokens,
            p1_tokens[..miss_tokens.len()],
            "one-rank replay miss decode tokens diverged from P=1"
        );
        exec.release_sequence(miss_seq).expect("release replay-miss seq");
        eprintln!(
            "[P=2 sym replay-miss discriminator] PASS: rank-0 rows=1 evicted -> 4 decode steps completed in {:.1}ms with 5/5 token parity",
            miss_elapsed.as_secs_f64() * 1e3
        );

        // Astra `m6x5d8` Blocker #2: refuse private `WholeStepGraphHold` while
        // unrelated device graph budget still exists, and verify whole-step
        // graph recording is NOT authorized (clean direct fallback, 0 new
        // whole-step graph replays, exact P=1 parity).
        if exec.uses_whole_step_graph() {
            exec.drop_whole_step_holds(1);
            let budgets = exec.rank_graph_budgets();
            assert!(
                budgets.iter().all(|b| b.graphs > 0 && b.launches > 0),
                "unrelated device graph budget must exist when testing private GraphHold refusal: {budgets:?}"
            );
            let fb_seq = exec.create_sequence().expect("create hold-refusal seq");
            let (fb_seq, fb_pf) = exec
                .step_tokens(fb_seq, &prompt_tokens, false)
                .expect("hold-refusal prefill");
            let counts_before = exec.rank_whole_step_graph_counts();
            let (fb_seq, fb_d0) = exec
                .step_tokens(fb_seq, &[fb_pf.argmax_token as i32], false)
                .expect("hold-refusal decode 0 must fall back cleanly");
            assert_eq!(
                fb_d0.argmax_token, p1_tokens[1],
                "direct fallback without private GraphHold diverged from P=1"
            );
            let counts_after = exec.rank_whole_step_graph_counts();
            for r in 0..counts_after.len() {
                assert_eq!(
                    counts_after[r].0, counts_before[r].0,
                    "rank {r} recorded/replayed a whole-step graph despite refused private GraphHold!"
                );
                assert!(
                    counts_after[r].1 > counts_before[r].1,
                    "rank {r} must increment whole-step direct_fallback when private GraphHold is absent"
                );
            }
            exec.release_sequence(fb_seq).expect("release hold-refusal seq");
            // Rebuild rows=1 graphs on both ranks so fresh private GraphHolds
            // and CompiledWholeStep descriptors are present for the next test.
            exec.evict_rank_graphs(0, 1);
            exec.evict_rank_graphs(1, 1);
            let rewarm_seq = exec.create_sequence().expect("create rewarm seq");
            let (rewarm_seq, rw_pf) = exec
                .step_tokens(rewarm_seq, &prompt_tokens, false)
                .expect("rewarm prefill");
            let (rewarm_seq, _) = exec
                .step_tokens(rewarm_seq, &[rw_pf.argmax_token as i32], false)
                .expect("rewarm decode 0");
            exec.release_sequence(rewarm_seq).expect("release rewarm seq");
            eprintln!(
                "[P=2 sym private-GraphHold discriminator] PASS: refused private hold with live unrelated device budget -> 0 whole-step replays, direct fallback exact parity"
            );
        }

        // Wave 8 Leap 2: measure `LossyBf16` wire compression `max_KL` on real Qwen3.5-4B.
        if exec.uses_whole_step_graph() {
            exec.set_collective_wire_precision(
                seismic_collectives::CollectiveWirePrecision::LossyBf16,
            );
            let bf_seq = exec.create_sequence().expect("create bf16 KL seq");
            let (mut bf_seq, bf_pf) = exec
                .step_tokens(bf_seq, &prompt_tokens, true)
                .expect("bf16 prefill");
            let mut bf16_max_kl = strict_kl_divergence(
                &p1_prefill_logits,
                bf_pf.full_logits.as_ref().unwrap(),
            );
            let mut bf_tok = bf_pf.argmax_token;
            for step in 0..p1_decode_logits.len() {
                let (next_seq, out) = exec
                    .step_tokens(bf_seq, &[bf_tok as i32], true)
                    .expect("bf16 decode");
                bf_seq = next_seq;
                let kl = strict_kl_divergence(
                    &p1_decode_logits[step],
                    out.full_logits.as_ref().unwrap(),
                );
                bf16_max_kl = bf16_max_kl.max(kl);
                bf_tok = out.argmax_token;
            }
            exec.release_sequence(bf_seq).expect("release bf16 KL seq");
            exec.set_collective_wire_precision(
                seismic_collectives::CollectiveWirePrecision::ExactF32,
            );
            eprintln!(
                "[P=2 sym LossyBf16 wire] Qwen3.5-4B max_KL(M=64+16dec, full_logits)={bf16_max_kl:.3e} (vs ExactF32 {max_kl:.3e})"
            );
        }

        // Astra `m6x5d8` Blocker #1C + Blocker #2B quarantine ownership (at end
        // of symmetric block right before `exec` drops): force failure AFTER an
        // actual H2D copy has submitted (rank 0 write 1) AND fail the subsequent
        // control-upload stream drain -> verify permanent quarantine
        // (`SlotQuarantined` on reuse), `GraphHold` stays held in the device
        // ledger, and `control_stage` + destination buffers are retained cleanly
        // across `Drop`.
        if exec.uses_whole_step_graph() {
            let budget_before_quarantine = exec.rank_graph_budgets();
            let cd_seq = exec.create_sequence().expect("create control-drain-fail seq");
            exec.fail_next_control_upload(0, 1);
            exec.fail_next_control_drain();
            let Err((cd_seq, cd_err)) =
                exec.step_tokens_recoverable(cd_seq, &[p1_tokens[0] as i32], false)
            else {
                panic!("injected H2D failure + drain failure must return Err");
            };
            assert!(
                cd_err.contains("injected async control upload failure"),
                "unexpected control upload failure error: {cd_err}"
            );
            let budget_after_quarantine = exec.rank_graph_budgets();
            assert_eq!(
                budget_after_quarantine, budget_before_quarantine,
                "quarantined whole-step GraphHold must remain held in the device ledger"
            );
            let Err((cd_seq, reuse_err)) =
                exec.step_tokens_recoverable(cd_seq, &[p1_tokens[0] as i32], false)
            else {
                panic!("control-drain-quarantined slot must refuse reuse");
            };
            assert!(
                reuse_err.contains("permanently quarantined"),
                "expected SlotQuarantined after control drain failure, got: {reuse_err}"
            );
            exec.release_sequence(cd_seq).expect("release control-drain-fail seq");
            eprintln!(
                "[P=2 sym control-upload drain-failure + GraphHold quarantine discriminator] PASS: H2D submit + drain failure -> GraphHold retained, permanent SlotQuarantined + clean Drop"
            );
        }

        let exact_matches = p1_tokens
            .iter()
            .zip(&p2_tokens)
            .filter(|(a, b)| a == b)
            .count();
        eprintln!(
            "[P=2 sym] max_KL(M=64+16dec, full_logits)={max_kl:.3e} | token_match={exact_matches}/{} | prefill={p2_prefill_tps:.1} tok/s ({:.2}x vs P=1 {p1_prefill_tps:.1}) | decode={p2_decode_tps:.1} tok/s ({:.2}x vs P=1 {p1_decode_tps:.1})",
            p1_tokens.len(),
            p2_prefill_tps / p1_prefill_tps,
            p2_decode_tps / p1_decode_tps,
        );
        assert_eq!(p2_tokens, p1_tokens, "P=2 sym greedy tokens diverged from P=1");
    }

    // =========================================================================
    // 3. P = 2 ASYMMETRIC (34/66) REVERSED ORDINALS [GPU1, GPU0] (Astra #1!)
    // =========================================================================
    {
        eprintln!("[P=2 asym] P=2 sym dropped cleanly; loading asymmetric reversed [GPU1, GPU0]...");
        let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
        let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
        let geom = ModelGeometry::dense(
            hidden,
            ffn_intermediate,
            kv_heads,
            q_heads,
            layers,
            vocab,
            0.5625,
            head_dim,
        );
        let base_plan = solve_placement(&PlacementInput::two_device(
            [rtx5090.clone(), rtx5090],
            link,
            geom,
            2 << 30,
            WorkloadPrior::default(),
        ))
        .expect("solve base placement");
        let rev_devices = open_cuda_devices(true).expect("open reversed [GPU1, GPU0]");
        let asym_placement =
            build_custom_placement(&base_plan, q_heads, kv_heads, ffn_intermediate, vocab, 0.34);

        let mut exec = load_sharded_mesh_executor(
            &resolved.manifest,
            Arc::clone(&package),
            &asym_placement,
            rev_devices,
            UnpreparedUnits::ServeDefaults,
            512,
        )
        .expect("load P=2 asymmetric reversed ShardedMeshExecutor");

        let summaries = exec.rank_summaries();
        assert_eq!(summaries[0].1, Some(1), "rank 0 must bind to CUDA ordinal 1");
        assert_eq!(summaries[1].1, Some(0), "rank 1 must bind to CUDA ordinal 0");
        assert!(
            summaries[0].2 < summaries[1].2,
            "asymmetric 34/66 split must put fewer weight bytes on rank 0 ({}) than rank 1 ({})",
            summaries[0].2,
            summaries[1].2
        );
        for &(rank, ord, bytes, v_start, v_len) in &summaries {
            let rp = &exec.shard_plan().ranks[rank];
            eprintln!(
                "[P=2 asym 34/66 reversed] rank={rank} cuda_ordinal={ord:?} weight_VRAM={:.2} GiB | Q={:?} KV={:?} FFN={:?} Vocab=[{}..{})",
                bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                rp.attention.q_heads,
                rp.attention.kv_heads,
                rp.ffn.resident,
                v_start,
                v_start + v_len,
            );
        }

        let seq = exec.create_sequence().expect("create asym seq");
        let (mut seq, prefill_out) = exec
            .step_tokens(seq, &prompt_tokens, true)
            .expect("P=2 asym prefill");
        let kl_prefill = strict_kl_divergence(
            &p1_prefill_logits,
            prefill_out.full_logits.as_ref().expect("full logits"),
        );
        assert!(
            kl_prefill < 1e-3,
            "P=2 asym prefill KL {kl_prefill:.3e} >= 1e-3"
        );
        assert_eq!(
            prefill_out.argmax_token, p1_tokens[0],
            "P=2 asym prefill argmax mismatch"
        );

        let mut max_kl = kl_prefill;
        let mut cur_tok = prefill_out.argmax_token;
        let mut asym_tokens = vec![cur_tok];
        for step in 0..4 {
            let (next_seq, out) = exec
                .step_tokens(seq, &[cur_tok as i32], true)
                .expect("P=2 asym decode");
            seq = next_seq;
            let kl = strict_kl_divergence(
                &p1_decode_logits[step],
                out.full_logits.as_ref().expect("full logits"),
            );
            max_kl = max_kl.max(kl);
            assert!(kl < 1e-3, "P=2 asym decode step {step} KL {kl:.3e} >= 1e-3");
            cur_tok = out.argmax_token;
            asym_tokens.push(cur_tok);
        }
        exec.release_sequence(seq).expect("release asym seq");

        // Astra `m45eb7` Blocker #3 + `m6x5d8` Blocker #2B quarantine ownership
        // (at the very end of the last executor in this test): inject a REAL
        // post-launch event-record failure on rank 0's compiled whole-step graph
        // AFTER `cuGraphLaunch` parks GPU 0 on `start_gate == 1`. Verify:
        // 1. Worker returns immediately (< 5s, NO deadlock on `DirectBatch::end`).
        // 2. Coordinator classifies `Unfenced` -> `Uncertain` and permanently
        //    quarantines (`SlotQuarantined` on subsequent step).
        // 3. Quarantined `GraphHold` stays held in `rank_graph_budgets()`.
        if exec.uses_whole_step_graph() {
            let budget_before_quarantine = exec.rank_graph_budgets();
            assert!(
                exec.fail_next_compiled_event_record(1, 0),
                "rank 0 rows=1 CompiledWholeStep must be cached before arming post-launch event-record failure"
            );
            let q_seq = exec.create_sequence().expect("create post-launch-event-fail seq");
            let (q_seq, q_pf) = exec
                .step_tokens(q_seq, &prompt_tokens, false)
                .expect("post-launch-event-fail prefill");
            let t_q = Instant::now();
            // Use `collect_full_logits = true` to match the cached `rows=1`
            // `CompiledWholeStep` key armed above (cache hit -> parallel launch).
            let Err((q_seq, q_err)) =
                exec.step_tokens_recoverable(q_seq, &[q_pf.argmax_token as i32], true)
            else {
                panic!("injected post-launch event-record failure must return Err");
            };
            let q_elapsed = t_q.elapsed();
            assert!(
                q_elapsed.as_secs_f64() < 5.0,
                "post-launch event-record failure deadlocked/stalled for {:.2}s",
                q_elapsed.as_secs_f64()
            );
            assert!(
                q_err.contains("injected post-launch event record failure"),
                "unexpected post-launch event-record error: {q_err}"
            );
            let budget_after_quarantine = exec.rank_graph_budgets();
            assert_eq!(
                budget_after_quarantine, budget_before_quarantine,
                "quarantined whole-step GraphHold must remain held in the device ledger"
            );
            let Err((q_seq, reuse_err)) =
                exec.step_tokens_recoverable(q_seq, &[q_pf.argmax_token as i32], false)
            else {
                panic!("quarantined whole-step slot must refuse reuse");
            };
            assert!(
                reuse_err.contains("permanently quarantined"),
                "expected SlotQuarantined on reuse, got: {reuse_err}"
            );
            exec.release_sequence(q_seq).expect("release post-launch-event-fail seq");
            // GPU 0/1 streams are intentionally parked on `start_gate == 1`
            // until process exit (Uncertain quarantine never releases `start_gate`);
            // retain `exec` until OS process teardown rather than synchronizing
            // the parked streams during Drop.
            std::mem::forget(exec);
            eprintln!(
                "[P=2 asym post-launch event-record + GraphHold quarantine discriminator] PASS: returned in {:.1}ms (no deadlock), GraphHold retained, permanent SlotQuarantined",
                q_elapsed.as_secs_f64() * 1e3
            );
        }

        assert_eq!(
            asym_tokens,
            p1_tokens[..asym_tokens.len()],
            "P=2 asym 34/66 reversed greedy tokens diverged from P=1"
        );
        eprintln!(
            "[P=2 asym 34/66 reversed] PASS: max_KL={max_kl:.3e} | matched {}/{} tokens with reversed [GPU1, GPU0]",
            asym_tokens.len(),
            asym_tokens.len(),
        );
    }
}

/// Write a valid GGUF v3 synthetic Llama-18.45B Q4_K model (`L=48, D=5120,
/// H_q=40, H_kv=8, N_ff=20480, V=32768`, 18.12B projection / 18.45B total
/// params, `9.67 GiB` stored Q4_K) to `path` for bandwidth-bound `P = 1` vs
/// `P = 2` hardware proof through the exact production GGUF loader.
fn write_synthetic_llama_q4k_gguf(
    path: &std::path::Path,
    layers: u64,
    hidden: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    ffn_inter: u64,
    vocab: u64,
) -> std::io::Result<()> {
    use std::io::{BufWriter, Write};

    let mut hdr: Vec<u8> = Vec::with_capacity(4 << 20);
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        push_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes()); // GGUF_TYPE_FLOAT32
        buf.extend_from_slice(&v.to_le_bytes());
    };

    // Tensor descriptors: (name, shape [outer, inner] or [len], is_q4k, nbytes)
    let q4k_bytes = |rows: u64, cols: u64| -> u64 {
        assert_eq!(cols % 256, 0, "Q4_K inner dim must be multiple of 256");
        rows * (cols / 256) * 144
    };
    let mut tensors: Vec<(String, Vec<u64>, bool, u64)> = Vec::new();
    tensors.push((
        "token_embd.weight".into(),
        vec![vocab, hidden],
        true,
        q4k_bytes(vocab, hidden),
    ));
    tensors.push(("output_norm.weight".into(), vec![hidden], false, hidden * 4));
    tensors.push((
        "output.weight".into(),
        vec![vocab, hidden],
        true,
        q4k_bytes(vocab, hidden),
    ));
    let q_rows = q_heads * head_dim;
    let kv_rows = kv_heads * head_dim;
    for l in 0..layers {
        tensors.push((format!("blk.{l}.attn_norm.weight"), vec![hidden], false, hidden * 4));
        tensors.push((
            format!("blk.{l}.attn_q.weight"),
            vec![q_rows, hidden],
            true,
            q4k_bytes(q_rows, hidden),
        ));
        tensors.push((
            format!("blk.{l}.attn_k.weight"),
            vec![kv_rows, hidden],
            true,
            q4k_bytes(kv_rows, hidden),
        ));
        tensors.push((
            format!("blk.{l}.attn_v.weight"),
            vec![kv_rows, hidden],
            true,
            q4k_bytes(kv_rows, hidden),
        ));
        tensors.push((
            format!("blk.{l}.attn_output.weight"),
            vec![hidden, q_rows],
            true,
            q4k_bytes(hidden, q_rows),
        ));
        tensors.push((format!("blk.{l}.ffn_norm.weight"), vec![hidden], false, hidden * 4));
        tensors.push((
            format!("blk.{l}.ffn_gate.weight"),
            vec![ffn_inter, hidden],
            true,
            q4k_bytes(ffn_inter, hidden),
        ));
        tensors.push((
            format!("blk.{l}.ffn_up.weight"),
            vec![ffn_inter, hidden],
            true,
            q4k_bytes(ffn_inter, hidden),
        ));
        tensors.push((
            format!("blk.{l}.ffn_down.weight"),
            vec![hidden, ffn_inter],
            true,
            q4k_bytes(hidden, ffn_inter),
        ));
    }

    let kv_count = 20u64;
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&kv_count.to_le_bytes());

    push_kv_str(&mut hdr, "general.architecture", "llama");
    push_kv_u32(&mut hdr, "llama.block_count", layers as u32);
    push_kv_u32(&mut hdr, "llama.embedding_length", hidden as u32);
    push_kv_u32(&mut hdr, "llama.feed_forward_length", ffn_inter as u32);
    push_kv_u32(&mut hdr, "llama.attention.head_count", q_heads as u32);
    push_kv_u32(&mut hdr, "llama.attention.head_count_kv", kv_heads as u32);
    push_kv_u32(&mut hdr, "llama.attention.key_length", head_dim as u32);
    push_kv_u32(&mut hdr, "llama.attention.value_length", head_dim as u32);
    push_kv_u32(&mut hdr, "llama.context_length", 2048);
    push_kv_u32(&mut hdr, "llama.vocab_size", vocab as u32);
    push_kv_u32(&mut hdr, "llama.rope.dimension_count", head_dim as u32);
    push_kv_f32(&mut hdr, "llama.rope.freq_base", 500_000.0);
    push_kv_f32(&mut hdr, "llama.attention.layer_norm_rms_epsilon", 1e-5);

    // GPT-2 byte-level BPE requires all 256 byte tokens in the vocabulary.
    let mut alphabet: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut codes: Vec<u32> = alphabet.iter().map(|&b| u32::from(b)).collect();
    let mut next_code = 256u32;
    for b in 0..=255u8 {
        if !alphabet.contains(&b) {
            alphabet.push(b);
            codes.push(next_code);
            next_code += 1;
        }
    }
    let mut byte_pieces = vec![String::new(); 256];
    for (b, code) in alphabet.into_iter().zip(codes) {
        byte_pieces[b as usize] = char::from_u32(code).unwrap().to_string();
    }

    push_kv_str(&mut hdr, "tokenizer.ggml.model", "gpt2");
    push_kv_str(&mut hdr, "tokenizer.ggml.pre", "qwen35");
    push_str(&mut hdr, "tokenizer.ggml.tokens");
    hdr.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    hdr.extend_from_slice(&8u32.to_le_bytes()); // STRING
    hdr.extend_from_slice(&vocab.to_le_bytes());
    for i in 0..vocab {
        if (i as usize) < 256 {
            push_str(&mut hdr, &byte_pieces[i as usize]);
        } else if i + 1 == vocab {
            push_str(&mut hdr, "<|eos|>");
        } else {
            let s = format!("t{i}");
            push_str(&mut hdr, &s);
        }
    }
    push_str(&mut hdr, "tokenizer.ggml.token_type");
    hdr.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    hdr.extend_from_slice(&5u32.to_le_bytes()); // INT32
    hdr.extend_from_slice(&vocab.to_le_bytes());
    for i in 0..vocab {
        let ty: i32 = if i + 1 == vocab { 3 } else { 1 };
        hdr.extend_from_slice(&ty.to_le_bytes());
    }
    push_str(&mut hdr, "tokenizer.ggml.merges");
    hdr.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    hdr.extend_from_slice(&8u32.to_le_bytes()); // STRING
    hdr.extend_from_slice(&0u64.to_le_bytes());
    push_kv_u32(&mut hdr, "tokenizer.ggml.eos_token_id", (vocab - 1) as u32);
    push_kv_str(
        &mut hdr,
        "tokenizer.chat_template",
        "{{ messages[0].content }}",
    );

    let q4k_type = magnitude_artifacts::gguf::Encoding::Q4K.ggml_id();
    let f32_type = magnitude_artifacts::gguf::Encoding::F32.ggml_id();
    let mut offset = 0u64;
    for (name, shape, is_q4k, nbytes) in &tensors {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &dim in shape.iter().rev() {
            hdr.extend_from_slice(&dim.to_le_bytes());
        }
        hdr.extend_from_slice(&(if *is_q4k { q4k_type } else { f32_type }).to_le_bytes());
        hdr.extend_from_slice(&offset.to_le_bytes());
        offset = (offset + *nbytes).div_ceil(32) * 32;
    }
    let aligned_hdr = hdr.len().div_ceil(32) * 32;
    hdr.resize(aligned_hdr, 0);

    let file = std::fs::File::create(path)?;
    let mut w = BufWriter::with_capacity(8 << 20, file);
    w.write_all(&hdr)?;

    // Reusable 1024-block (147,456-byte) deterministic Q4_K pattern with small
    // well-conditioned f16 scale d = 2^-9 (~0.00195, bits 0x1800) and dmin = 0.
    let pattern_blocks = 1024usize;
    let mut q4k_pattern = vec![0u8; pattern_blocks * 144];
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    for blk in 0..pattern_blocks {
        let base = blk * 144;
        // d = 0x1800 (~0.00195 in FP16), dmin = 0x0000
        q4k_pattern[base] = 0x00;
        q4k_pattern[base + 1] = 0x18;
        q4k_pattern[base + 2] = 0x00;
        q4k_pattern[base + 3] = 0x00;
        for b in 4..16 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            q4k_pattern[base + b] = ((rng >> 56) as u8 & 0x03).max(1);
        }
        for b in 16..144 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            q4k_pattern[base + b] = (rng >> 56) as u8;
        }
    }
    let ones_f32: Vec<u8> = (0..hidden).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let pad_zeros = [0u8; 32];

    for (_, _, is_q4k, nbytes) in &tensors {
        let mut remaining = *nbytes as usize;
        if !*is_q4k {
            assert_eq!(remaining, ones_f32.len());
            w.write_all(&ones_f32)?;
        } else {
            while remaining > 0 {
                let chunk = remaining.min(q4k_pattern.len());
                w.write_all(&q4k_pattern[..chunk])?;
                remaining -= chunk;
            }
        }
        let rem = (*nbytes % 32) as usize;
        if rem != 0 {
            w.write_all(&pad_zeros[..32 - rem])?;
        }
    }
    w.flush()?;
    Ok(())
}

#[test]
fn synthetic_llama_18b_2gpu_bandwidth_speedup_e2e() {
    if std::env::var("MAGNITUDE_RUN_18B_BENCH").as_deref() != Ok("1")
        && std::env::var("MAGNITUDE_RUN_32B_BENCH").as_deref() != Ok("1")
    {
        eprintln!("SKIP synthetic_llama_18b_2gpu_bandwidth_speedup_e2e: MAGNITUDE_RUN_18B_BENCH!=1");
        return;
    }
    let require_multi_gpu = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    let Some(sym_devices) = open_cuda_devices(false) else {
        if require_multi_gpu {
            panic!("MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but < 2 CUDA GPUs are available");
        }
        return;
    };

    let layers = 48u64;
    let hidden = 5120u64;
    let q_heads = 40u64;
    let kv_heads = 8u64;
    let head_dim = 128u64;
    let ffn_intermediate = 20480u64;
    let vocab = 32768u64;

    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-llama32b-q4k-bench-{}.gguf",
        std::process::id()
    ));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(gguf_path.clone());

    let t_gen = Instant::now();
    write_synthetic_llama_q4k_gguf(
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        ffn_intermediate,
        vocab,
    )
    .expect("generate Llama-32B-scale Q4_K GGUF");
    let file_gb = std::fs::metadata(&gguf_path).unwrap().len() as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "\n=== WAVE 4 BANDWIDTH-BOUND SYNTHETIC 18.45B LLAMA Q4_K PROOF ({file_gb:.2} GiB generated in {:.2}s; L={layers}, D={hidden}, H_q={q_heads}, H_kv={kv_heads}, N_ff={ffn_intermediate}, V={vocab}) ===",
        t_gen.elapsed().as_secs_f64()
    );

    let limits = ServiceLimits {
        prefill: magnitude_scheduler::PrefillAllowance::Explicit(512),
        decode_tokens: 16,
        decode_share: 0.5,
        locality_seconds: 1.0,
        conversations: std::num::NonZeroUsize::MIN,
    };
    let weight_bound = std::env::var("MAGNITUDE_WEIGHT_BOUND_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|mib| magnitude_executor::WeightBound::Room(mib << 20));
    let resolved = EngineConfiguration {
        package: PackageOptions::single(gguf_path.clone(), ProjectorSelection::Disabled, None),
        model: ModelPolicy {
            draft_policy: None,
            method: ModelMethod::Plain,
            mtp_proposals: None,
            kv_codec: Some(KvCodec::Dense),
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound,
            record_routes: false,
        },
        context_tokens: Some(1024),
        image_cells: None,
        service: limits,
        path: ExecutionPath::Native,
        device: DeviceRequest::Automatic,
        kernel_cache: resolve_test_kernel_cache(weight_bound),
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .expect("resolve 32B GGUF manifest");

    settle_mesh_load_measurements(&resolved.manifest, &sym_devices, "32B");

    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
            .expect("open 32B GGUF package"),
    );

    let prompt_tokens: Vec<i32> = (0..64).map(|i| (i * 17 + 5) % (vocab as i32 - 1)).collect();
    let prompt_tokens_512: Vec<i32> = (0..512).map(|i| (i * 17 + 5) % (vocab as i32 - 1)).collect();
    let kl_decode_steps = 4usize;
    let bench_decode_steps = 16usize;
    let warmup_steps = 2usize;

    // 1. P = 1 SINGLE-GPU BASELINE
    let (p1_weight_bytes, p1_prefill_logits, p1_prefill512_logits, p1_decode_logits, p1_tokens, p1_prefill_tps, p1_prefill512_tps, p1_prefill512_ms, p1_decode_tps, p1_decode_ms) = {
        let (mut domain, mut bindings, plan) =
            build_native_domain(&resolved.manifest, Arc::clone(&package))
                .expect("build P=1 32B native domain");
        let weight_bytes: u64 = plan.bytes().target_weights;
        let token_ids: Vec<TokenId> = prompt_tokens.iter().map(|&t| TokenId(t as u32)).collect();

        let extract_logits = |outcome: &Outcome| -> Vec<f32> {
            match outcome {
                Outcome::Forward { rows, .. } => rows
                    .last()
                    .and_then(|r| r.logits.as_ref())
                    .expect("P=1 logits")
                    .read_to_host()
                    .expect("read P=1 logits"),
                other => panic!("unexpected P=1 outcome: {other:?}"),
            }
        };
        let extract_selected = |outcome: &Outcome| -> u32 {
            match outcome {
                Outcome::Forward { rows, .. } => match rows.last().and_then(|r| r.selected) {
                    Some(Selected::Token(tok)) => tok.0,
                    other => panic!("expected Selected::Token, got {other:?}"),
                },
                other => panic!("unexpected P=1 outcome: {other:?}"),
            }
        };

        // Pass 1: KL reference
        let req1 = RequestId(10);
        let prep1 = PreparedModelInput::from_text_coordinates(
            TokenPlan::new(
                token_ids.clone(),
                InputLayout::new(token_ids.len(), vec![]).unwrap(),
            )
            .unwrap(),
            (0..token_ids.len()).map(|r| [r as i32; 3]).collect(),
        )
        .unwrap();
        domain.install_input(req1, prep1).unwrap();
        domain.open_served(&mut bindings, req1, None).unwrap();

        let prefill_op = Operation::Forward {
            request: req1,
            position: 0,
            tokens: token_ids.clone(),
            kind: WorkKind::Prefill,
            conditioning: None,
            demand: Demand::SELECT | Demand::LOGITS,
            select: vec![SelectSpec {
                sampling: Sampling::Greedy,
                seed: 0,
                position: token_ids.len() - 1,
                domain: 0,
                mask: None,
                shaping: Shaping::default(),
                history: None,
            }],
            committed: token_ids.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let ReservedResources::Target(res) = domain
            .reserve(&mut bindings, std::slice::from_ref(&prefill_op))
            .unwrap()
            .into_resources()
        else {
            panic!("expected target reservation");
        };
        let flight = domain
            .submit_target(bindings, std::slice::from_ref(&prefill_op), res)
            .unwrap_or_else(|e| panic!("submit 32B P=1 prefill failed: {:?}", e.error()));
        let (mut done, b_back) = domain.finish_target(flight).unwrap();
        bindings = b_back;
        let pending = done.pop().unwrap();
        let prefill_logits = extract_logits(pending.outcome());
        let mut cur_tok = argmax_token(&prefill_logits);
        let mut generated = vec![cur_tok];
        let mut decode_logits_all = Vec::with_capacity(kl_decode_steps);
        domain
            .reconcile(pending, PhysicalDecision::rows(prompt_tokens.len()))
            .unwrap();

        for step in 0..kl_decode_steps {
            let op = Operation::Forward {
                request: req1,
                position: prompt_tokens.len() + step,
                tokens: vec![TokenId(cur_tok)],
                kind: WorkKind::Decode,
                conditioning: None,
                demand: Demand::SELECT | Demand::LOGITS,
                select: vec![SelectSpec {
                    sampling: Sampling::Greedy,
                    seed: 0,
                    position: 0,
                    domain: 0,
                    mask: None,
                    shaping: Shaping::default(),
                    history: None,
                }],
                committed: 1,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&op))
                .unwrap()
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&op), res)
                .unwrap_or_else(|e| panic!("submit 32B P=1 decode failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).unwrap();
            bindings = b_back;
            let pending = done.pop().unwrap();
            let logits = extract_logits(pending.outcome());
            cur_tok = argmax_token(&logits);
            generated.push(cur_tok);
            decode_logits_all.push(logits);
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        }
        domain.close(req1).unwrap();

        // Pass 2: Timed Demand::SELECT benchmark
        let req2 = RequestId(11);
        let prep2 = PreparedModelInput::from_text_coordinates(
            TokenPlan::new(
                token_ids.clone(),
                InputLayout::new(token_ids.len(), vec![]).unwrap(),
            )
            .unwrap(),
            (0..token_ids.len()).map(|r| [r as i32; 3]).collect(),
        )
        .unwrap();
        domain.install_input(req2, prep2).unwrap();
        domain.open_served(&mut bindings, req2, None).unwrap();

        let t_pf = Instant::now();
        let pf_op = Operation::Forward {
            request: req2,
            position: 0,
            tokens: token_ids.clone(),
            kind: WorkKind::Prefill,
            conditioning: None,
            demand: Demand::SELECT,
            select: vec![SelectSpec {
                sampling: Sampling::Greedy,
                seed: 0,
                position: token_ids.len() - 1,
                domain: 0,
                mask: None,
                shaping: Shaping::default(),
                history: None,
            }],
            committed: token_ids.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let ReservedResources::Target(res) = domain
            .reserve(&mut bindings, std::slice::from_ref(&pf_op))
            .unwrap()
            .into_resources()
        else {
            panic!("expected target reservation");
        };
        let flight = domain
            .submit_target(bindings, std::slice::from_ref(&pf_op), res)
            .unwrap_or_else(|e| panic!("submit 32B P=1 bench prefill failed: {:?}", e.error()));
        let (mut done, b_back) = domain.finish_target(flight).unwrap();
        bindings = b_back;
        let pending = done.pop().unwrap();
        let mut bench_tok = extract_selected(pending.outcome());
        domain
            .reconcile(pending, PhysicalDecision::rows(prompt_tokens.len()))
            .unwrap();
        let prefill_tps = prompt_tokens.len() as f64 / t_pf.elapsed().as_secs_f64();

        let mut t_dec = Instant::now();
        for step in 0..(warmup_steps + bench_decode_steps) {
            if step == warmup_steps {
                t_dec = Instant::now();
            }
            let op = Operation::Forward {
                request: req2,
                position: prompt_tokens.len() + step,
                tokens: vec![TokenId(bench_tok)],
                kind: WorkKind::Decode,
                conditioning: None,
                demand: Demand::SELECT,
                select: vec![SelectSpec {
                    sampling: Sampling::Greedy,
                    seed: 0,
                    position: 0,
                    domain: 0,
                    mask: None,
                    shaping: Shaping::default(),
                    history: None,
                }],
                committed: 1,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&op))
                .unwrap()
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&op), res)
                .unwrap_or_else(|e| panic!("submit 32B P=1 decode failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).unwrap();
            bindings = b_back;
            let pending = done.pop().unwrap();
            bench_tok = extract_selected(pending.outcome());
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3 / bench_decode_steps as f64;
        let dec_tps = 1000.0 / dec_ms;
        domain.close(req2).unwrap();

        // Pass 3: M = 512 realistic prefill benchmark (warm once, then time).
        let token_ids_512: Vec<TokenId> = prompt_tokens_512
            .iter()
            .map(|&t| TokenId(t as u32))
            .collect();
        let mut pf512_ms = 0.0f64;
        let mut pf512_logits: Vec<f32> = Vec::new();
        for pass in 0..2usize {
            let req512 = RequestId(20 + pass as u64);
            let prep512 = PreparedModelInput::from_text_coordinates(
                TokenPlan::new(
                    token_ids_512.clone(),
                    InputLayout::new(token_ids_512.len(), vec![]).unwrap(),
                )
                .unwrap(),
                (0..token_ids_512.len()).map(|r| [r as i32; 3]).collect(),
            )
            .unwrap();
            domain.install_input(req512, prep512).unwrap();
            domain.open_served(&mut bindings, req512, None).unwrap();
            let t_pf512 = Instant::now();
            let pf512_op = Operation::Forward {
                request: req512,
                position: 0,
                tokens: token_ids_512.clone(),
                kind: WorkKind::Prefill,
                conditioning: None,
                demand: if pass == 0 { Demand::LOGITS } else { Demand::SELECT },
                select: if pass == 0 {
                    Vec::new()
                } else {
                    vec![SelectSpec {
                        sampling: Sampling::Greedy,
                        seed: 0,
                        position: token_ids_512.len() - 1,
                        domain: 0,
                        mask: None,
                        shaping: Shaping::default(),
                        history: None,
                    }]
                },
                committed: token_ids_512.len(),
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&pf512_op))
                .unwrap()
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&pf512_op), res)
                .unwrap_or_else(|e| panic!("submit 32B P=1 M=512 prefill failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).unwrap();
            bindings = b_back;
            let pending = done.pop().unwrap();
            if pass == 0 {
                pf512_logits = extract_logits(pending.outcome());
            }
            domain
                .reconcile(pending, PhysicalDecision::rows(token_ids_512.len()))
                .unwrap();
            let elapsed_ms = t_pf512.elapsed().as_secs_f64() * 1e3;
            domain.close(req512).unwrap();
            if pass == 1 {
                pf512_ms = elapsed_ms;
            }
        }
        let prefill512_tps = token_ids_512.len() as f64 / (pf512_ms / 1e3);

        eprintln!(
            "[18.45B P=1 SELECT] weight_VRAM={:.2} GiB | prefill(M=64)={prefill_tps:.1} tok/s | prefill(M=512)={prefill512_tps:.1} tok/s ({pf512_ms:.2} ms) | decode={dec_tps:.1} tok/s ({dec_ms:.3} ms/step)",
            weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        (
            weight_bytes,
            prefill_logits,
            pf512_logits,
            decode_logits_all,
            generated,
            prefill_tps,
            prefill512_tps,
            pf512_ms,
            dec_tps,
            dec_ms,
        )
    };

    // 2. P = 2 SYMMETRIC (50/50) ON [GPU0, GPU1]
    {
        let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
        let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
        let geom = ModelGeometry::dense(
            hidden,
            ffn_intermediate,
            kv_heads,
            q_heads,
            layers,
            vocab,
            0.5625,
            head_dim,
        );
        let solved = solve_placement(&PlacementInput::two_device(
            [rtx5090.clone(), rtx5090],
            link,
            geom,
            2 << 30,
            WorkloadPrior::default(),
        ))
        .expect("solve 32B 2-GPU placement");
        let mut sym_placement =
            build_custom_placement(&solved, q_heads, kv_heads, ffn_intermediate, vocab, 0.5);
        if std::env::var_os("MAGNITUDE_TEST_SHARD_RECURRENT").is_some() {
            if let Some(delta) = resolved
                .manifest
                .definition
                .decoder
                .blocks
                .iter()
                .flat_map(|b| b.sublayers.iter())
                .find_map(|s| match &s.op {
                    magnitude_family_contracts::Operator::GatedDelta(d) => Some(d),
                    _ => None,
                })
            {
                let tiled = matches!(
                    delta.head_mapping,
                    magnitude_family_contracts::RecurrentHeadMapping::Tiled
                );
                if let Some(ranges) = magnitude_cost_model::partition_recurrent_heads(
                    delta.key_heads,
                    delta.value_heads,
                    delta.width,
                    tiled,
                    &[1, 1],
                    magnitude_executor::mesh::UNIVERSAL_K_ALIGN,
                ) {
                    sym_placement.recurrent_mixers =
                        magnitude_cost_model::RecurrentPlacement::Sharded { ranges };
                }
            }
        }

        if std::env::var_os("MAGNITUDE_TEST_TUNE_SHARDED").is_some() {
            let (searched, stored) = magnitude_engine::search_sharded_mesh(
                &resolved.manifest,
                &package,
                &sym_placement,
                sym_devices.clone(),
            )
            .expect("search 18.45B P=2 sharded mesh kernels");
            eprintln!("[18.45B P=2 search_sharded_mesh] searched={searched} stored={stored}");
        }

        let mut exec = load_sharded_mesh_executor(
            &resolved.manifest,
            Arc::clone(&package),
            &sym_placement,
            sym_devices,
            UnpreparedUnits::ServeDefaults,
            1024,
        )
        .expect("load 32B P=2 ShardedMeshExecutor");

        for &(rank, ord, bytes, v_start, v_len) in &exec.rank_summaries() {
            eprintln!(
                "[18.45B P=2 sym] rank={rank} cuda_ordinal={ord:?} weight_VRAM={:.2} GiB | Vocab=[{}..{})",
                bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                v_start,
                v_start + v_len,
            );
            assert!(
                bytes < (p1_weight_bytes * 60) / 100,
                "18.45B rank {rank} VRAM ({bytes}) did not drop to ~50% vs P=1 ({p1_weight_bytes})"
            );
        }

        eprintln!(
            "[18.45B P=2 sym] whole_step_graph={}",
            exec.uses_whole_step_graph()
        );

        for (label, wire_precision) in [
            ("ExactF32", seismic_collectives::CollectiveWirePrecision::ExactF32),
            ("LossyBf16", seismic_collectives::CollectiveWirePrecision::LossyBf16),
        ] {
            exec.set_collective_wire_precision(wire_precision);

            // KL check on M=64 prefill + decode
            let seq = exec.create_sequence().unwrap();
            let (mut seq, pf_out) = exec.step_tokens(seq, &prompt_tokens, true).unwrap();
            let mut max_kl = strict_kl_divergence(
                &p1_prefill_logits,
                pf_out.full_logits.as_ref().unwrap(),
            );
            let mut cur_tok = pf_out.argmax_token;
            let mut p2_tokens = vec![cur_tok];
            for step in 0..kl_decode_steps {
                let (next_seq, out) = exec.step_tokens(seq, &[cur_tok as i32], true).unwrap();
                seq = next_seq;
                let kl = strict_kl_divergence(
                    &p1_decode_logits[step],
                    out.full_logits.as_ref().unwrap(),
                );
                max_kl = max_kl.max(kl);
                cur_tok = out.argmax_token;
                p2_tokens.push(cur_tok);
            }
            exec.release_sequence(seq).unwrap();
            if wire_precision == seismic_collectives::CollectiveWirePrecision::ExactF32 {
                assert!(max_kl < 1e-3, "32B ExactF32 KL {max_kl:.3e} >= 1e-3");
                assert_eq!(p2_tokens, p1_tokens, "32B P=2 ExactF32 greedy tokens diverged from P=1");
            }

            // Warm SELECT M=64 prefill once, then time
            let warm_pf_seq = exec.create_sequence().unwrap();
            let t_pf_inst = Instant::now();
            let (warm_pf_seq, _) = exec.step_tokens(warm_pf_seq, &prompt_tokens, false).unwrap();
            let pf_inst_ms = t_pf_inst.elapsed().as_secs_f64() * 1e3;
            exec.release_sequence(warm_pf_seq).unwrap();

            let bseq = exec.create_sequence().unwrap();
            let t_pf = Instant::now();
            let (mut bseq, pf_bench) = exec.step_tokens(bseq, &prompt_tokens, false).unwrap();
            let p2_prefill_tps = prompt_tokens.len() as f64 / t_pf.elapsed().as_secs_f64();
            let pt = pf_bench.timing;
            eprintln!(
                "[18.45B P=2 {label} prefill(M=64) 4-row] inst={pf_inst_ms:.2}ms | warmed wall={:.3}ms | first_launch_to_last_done={:.3}ms | host_enqueue={:.3}ms + device_drain={:.3}ms + readout={:.3}ms + other_host={:.3}ms",
                pt.wall_ms, pt.first_launch_to_last_done_ms, pt.host_enqueue_ms, pt.device_drain_ms, pt.readout_ms, pt.other_host_ms,
            );

            // Timed M=1 decode
            let mut tok = pf_bench.argmax_token;
            let mut dec_inst_ms = 0.0f64;
            let mut t_dec = Instant::now();
            let mut accum = MeshStepTiming::default();
            let mut ws_before = Vec::new();
            let mut rep_before = Vec::new();
            for step in 0..(warmup_steps + bench_decode_steps) {
                if step == warmup_steps {
                    t_dec = Instant::now();
                    ws_before = exec.rank_whole_step_graph_counts();
                    rep_before = exec.rank_graph_replays();
                }
                let t_s = Instant::now();
                let (next_seq, out) = exec.step_tokens(bseq, &[tok as i32], false).unwrap();
                if step == 0 {
                    dec_inst_ms = t_s.elapsed().as_secs_f64() * 1e3;
                }
                bseq = next_seq;
                tok = out.argmax_token;
                if step >= warmup_steps {
                    accum.host_enqueue_ms += out.timing.host_enqueue_ms;
                    accum.host_upload_ms += out.timing.host_upload_ms;
                    accum.host_queue_ms += out.timing.host_queue_ms;
                    accum.host_submit_ms += out.timing.host_submit_ms;
                    accum.device_drain_ms += out.timing.device_drain_ms;
                    accum.first_launch_to_last_done_ms += out.timing.first_launch_to_last_done_ms;
                    accum.readout_ms += out.timing.readout_ms;
                    accum.other_host_ms += out.timing.other_host_ms;
                    accum.wall_ms += out.timing.wall_ms;
                }
            }
            let ws_after = exec.rank_whole_step_graph_counts();
            let rep_after = exec.rank_graph_replays();
            let ws_delta: Vec<(u64, u64)> = ws_after
                .iter()
                .zip(&ws_before)
                .map(|(&(r1, f1), &(r0, f0))| (r1 - r0, f1 - f0))
                .collect();
            let rep_delta: Vec<(u64, u64)> = rep_after
                .iter()
                .zip(&rep_before)
                .map(|(&(r1, u1), &(r0, u0))| (r1 - r0, u1 - u0))
                .collect();
            let p2_dec_ms = t_dec.elapsed().as_secs_f64() * 1e3 / bench_decode_steps as f64;
            let p2_dec_tps = 1000.0 / p2_dec_ms;
            let n = bench_decode_steps as f64;
            exec.release_sequence(bseq).unwrap();

            // Realistic M=512 prefill (warm once with full logits for parity, then time)
            let warm512 = exec.create_sequence().unwrap();
            let t_pf512_inst = Instant::now();
            let (warm512, warm512_out) = exec.step_tokens(warm512, &prompt_tokens_512, true).unwrap();
            let pf512_inst_ms = t_pf512_inst.elapsed().as_secs_f64() * 1e3;
            let kl512 = strict_kl_divergence(
                &p1_prefill512_logits,
                warm512_out.full_logits.as_ref().unwrap(),
            );
            let tok512_match = warm512_out.argmax_token == argmax_token(&p1_prefill512_logits);
            exec.release_sequence(warm512).unwrap();
            let pf512_kl_limit = match wire_precision {
                seismic_collectives::CollectiveWirePrecision::ExactF32 => 1e-3,
                seismic_collectives::CollectiveWirePrecision::LossyBf16 => 5e-2,
            };
            assert!(
                kl512.is_finite() && kl512 < pf512_kl_limit,
                "18.45B P=2 {label} M=512 prefill KL {kl512:.3e} >= {pf512_kl_limit:.3e} (tok_match={tok512_match})"
            );
            assert!(
                tok512_match,
                "18.45B P=2 {label} M=512 prefill greedy token mismatch (KL={kl512:.3e})"
            );

            let seq512 = exec.create_sequence().unwrap();
            let t_pf512 = Instant::now();
            let (seq512, pf512_out) = exec.step_tokens(seq512, &prompt_tokens_512, false).unwrap();
            let p2_pf512_ms = t_pf512.elapsed().as_secs_f64() * 1e3;
            let p2_pf512_tps = prompt_tokens_512.len() as f64 / (p2_pf512_ms / 1e3);
            let p5 = pf512_out.timing;
            exec.release_sequence(seq512).unwrap();

            eprintln!(
                "[18.45B P=2 {label} prefill(M=512) 4-row] inst={pf512_inst_ms:.2}ms | KL={kl512:.3e} tok_match={tok512_match} | warmed wall={:.3}ms | first_launch_to_last_done={:.3}ms | host_enqueue={:.3}ms + device_drain={:.3}ms + readout={:.3}ms + other_host={:.3}ms",
                p5.wall_ms, p5.first_launch_to_last_done_ms, p5.host_enqueue_ms, p5.device_drain_ms, p5.readout_ms, p5.other_host_ms,
            );
            eprintln!(
                "[18.45B P=2 {label} decode 4-row avg/{bench_decode_steps}] inst={dec_inst_ms:.2}ms | warmed wall={:.3}ms | first_launch_to_last_done={:.3}ms | host_enqueue={:.3}ms (upload={:.3}ms + queue={:.3}ms + submit={:.3}ms) + device_drain={:.3}ms + readout={:.3}ms + other_host={:.3}ms | per_rank(replayed,fallback)={ws_delta:?} | per_rank(recorded,updated)={rep_delta:?}",
                accum.wall_ms / n,
                accum.first_launch_to_last_done_ms / n,
                accum.host_enqueue_ms / n,
                accum.host_upload_ms / n,
                accum.host_queue_ms / n,
                accum.host_submit_ms / n,
                accum.device_drain_ms / n,
                accum.readout_ms / n,
                accum.other_host_ms / n,
            );
            eprintln!(
                "[18.45B P=2 {label} SUMMARY] max_KL(M=64+8dec, full_logits)={max_kl:.3e} | prefill(M=64)={p2_prefill_tps:.1} tok/s ({:.2}x vs P=1 {p1_prefill_tps:.1}) | prefill(M=512)={p2_pf512_tps:.1} tok/s ({:.2}x vs P=1 {p1_prefill512_tps:.1}, {p1_prefill512_ms:.2}ms -> {p2_pf512_ms:.2}ms) | decode={p2_dec_tps:.1} tok/s ({:.2}x vs P=1 {p1_decode_tps:.1}, {p1_decode_ms:.2}ms -> {p2_dec_ms:.2}ms)",
                p2_prefill_tps / p1_prefill_tps,
                p2_pf512_tps / p1_prefill512_tps,
                p2_dec_tps / p1_decode_tps,
            );
        }
    }
}

/// Blocker #7 (`m8mah3`): Interleaved multi-sequence isolation on ONE
/// `ShardedMeshExecutor` (both decode `M = 1` and multi-chunk prefill `M > 1`).
///
/// Two distinct prompts (Sequence A and Sequence B, different lengths > 16 rows
/// so KV pages interleave/fragment across sequences) run concurrently on the
/// same `ShardedMeshExecutor`. Each sequence's full logits (`max_KL < 1e-4`)
/// and greedy tokens must match its isolated single-sequence reference.
#[test]
fn real_gguf_2gpu_interleaved_multi_sequence_isolation() {
    let require_multi_gpu = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    let Some(gguf_path) = resolve_gguf_path() else {
        if require_multi_gpu {
            panic!(
                "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but neither MAGNITUDE_GGUF_PATH nor MAGNITUDE_ARTIFACTS is set"
            );
        }
        eprintln!(
            "SKIP real_gguf_2gpu_interleaved_multi_sequence_isolation: MAGNITUDE_GGUF_PATH/MAGNITUDE_ARTIFACTS unset"
        );
        return;
    };
    let Some(devices) = open_cuda_devices(false) else {
        if require_multi_gpu {
            panic!("MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but < 2 CUDA GPUs are available");
        }
        eprintln!("SKIP real_gguf_2gpu_interleaved_multi_sequence_isolation: < 2 CUDA GPUs available");
        return;
    };

    let limits = ServiceLimits {
        prefill: magnitude_scheduler::PrefillAllowance::Explicit(128),
        decode_tokens: 16,
        decode_share: 0.5,
        locality_seconds: 1.0,
        conversations: std::num::NonZeroUsize::new(2).unwrap(),
    };
    let resolved = EngineConfiguration {
        package: PackageOptions::single(gguf_path, ProjectorSelection::Disabled, None),
        model: ModelPolicy {
            draft_policy: None,
            method: ModelMethod::Plain,
            mtp_proposals: None,
            kv_codec: Some(KvCodec::Dense),
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound: None,
            record_routes: false,
        },
        context_tokens: Some(512),
        image_cells: None,
        service: limits,
        path: ExecutionPath::Native,
        device: DeviceRequest::Automatic,
        kernel_cache: resolve_test_kernel_cache(None),
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .expect("resolve GGUF manifest");

    settle_mesh_load_measurements(&resolved.manifest, &devices, "InterleavedSeq");

    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
            .expect("open GGUF package"),
    );
    let decoder = &resolved.manifest.definition.decoder;
    let hidden = decoder.hidden;
    let vocab = decoder.vocabulary;
    let layers = decoder.blocks.len() as u64;
    let (q_heads, kv_heads, head_dim) = decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            Operator::Attention(a) => Some((a.heads, a.kv_heads, a.width)),
            _ => None,
        })
        .expect("model has attention layers");
    let ffn_intermediate = decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            Operator::DenseFfn(d) => Some(d.intermediate),
            _ => None,
        })
        .expect("model has dense FFN");

    let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
    let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
    let geom = ModelGeometry::dense(
        hidden,
        ffn_intermediate,
        kv_heads,
        q_heads,
        layers,
        vocab,
        0.5625,
        head_dim,
    );
    let solved = solve_placement(&PlacementInput::two_device(
        [rtx5090.clone(), rtx5090],
        link,
        geom,
        2 << 30,
        WorkloadPrior::default(),
    ))
    .expect("solve 2-GPU placement");
    let sym_placement =
        build_custom_placement(&solved, q_heads, kv_heads, ffn_intermediate, vocab, 0.5);

    let mut exec = load_sharded_mesh_executor(
        &resolved.manifest,
        Arc::clone(&package),
        &sym_placement,
        devices,
        UnpreparedUnits::ServeDefaults,
        512,
    )
    .expect("load P=2 ShardedMeshExecutor");

    // Two distinct prompts with different lengths (> 16 tokens each so KV page
    // allocations interleave and fragment across physical pages).
    let prompt_a: Vec<i32> = vec![
        9707, 11, 1265, 358, 1492, 499, 3432, 30, 358, 1097, 264, 15592, 18328, 13, 358, 646,
        1492, 499, 448, 1690,
    ]; // 20 tokens
    let prompt_b: Vec<i32> = vec![
        791, 4062, 1495, 323, 279, 829, 315, 279, 1584, 374, 220, 19, 17, 13, 1115, 374, 264,
        1296, 315, 220, 17, 15,
    ]; // 22 tokens
    let decode_steps = 8usize;

    let run_isolated = |exec: &mut magnitude_executor::ShardedMeshExecutor,
                        prompt: &[i32]|
     -> (Vec<f32>, Vec<Vec<f32>>, Vec<u32>) {
        let seq = exec.create_sequence().unwrap();
        let (mut seq, pf_out) = exec.step_tokens(seq, prompt, true).unwrap();
        let pf_logits = pf_out.full_logits.unwrap();
        let mut cur_tok = pf_out.argmax_token;
        let mut tokens = vec![cur_tok];
        let mut dec_logits = Vec::with_capacity(decode_steps);
        for _ in 0..decode_steps {
            let (next_seq, out) = exec.step_tokens(seq, &[cur_tok as i32], true).unwrap();
            seq = next_seq;
            cur_tok = out.argmax_token;
            tokens.push(cur_tok);
            dec_logits.push(out.full_logits.unwrap());
        }
        exec.release_sequence(seq).unwrap();
        (pf_logits, dec_logits, tokens)
    };

    // 1. Pass 1: Single-chunk prefill + interleaved decode (M = 20, M = 22, M = 1).
    let (ref_a_pf, ref_a_dec, ref_a_toks) = run_isolated(&mut exec, &prompt_a);
    let (ref_b_pf, ref_b_dec, ref_b_toks) = run_isolated(&mut exec, &prompt_b);

    let seq_a = exec.create_sequence().unwrap();
    let seq_b = exec.create_sequence().unwrap();
    let (mut seq_a, pf_a_out) = exec.step_tokens(seq_a, &prompt_a, true).unwrap();
    let (mut seq_b, pf_b_out) = exec.step_tokens(seq_b, &prompt_b, true).unwrap();

    let kl_a_pf = strict_kl_divergence(&ref_a_pf, pf_a_out.full_logits.as_ref().unwrap());
    let kl_b_pf = strict_kl_divergence(&ref_b_pf, pf_b_out.full_logits.as_ref().unwrap());
    let mut max_kl_a = kl_a_pf;
    let mut max_kl_b = kl_b_pf;
    assert!(
        kl_a_pf < 1e-4,
        "interleaved Seq A prefill KL {kl_a_pf:.3e} >= 1e-4"
    );
    assert!(
        kl_b_pf < 1e-4,
        "interleaved Seq B prefill KL {kl_b_pf:.3e} >= 1e-4"
    );

    let mut tok_a = pf_a_out.argmax_token;
    let mut tok_b = pf_b_out.argmax_token;
    let mut int_a_toks = vec![tok_a];
    let mut int_b_toks = vec![tok_b];

    for step in 0..decode_steps {
        let (next_a, out_a) = exec.step_tokens(seq_a, &[tok_a as i32], true).unwrap();
        seq_a = next_a;
        let kl_a = strict_kl_divergence(&ref_a_dec[step], out_a.full_logits.as_ref().unwrap());
        max_kl_a = max_kl_a.max(kl_a);
        assert!(
            kl_a < 1e-4,
            "interleaved Seq A decode step {step} KL {kl_a:.3e} >= 1e-4"
        );
        tok_a = out_a.argmax_token;
        int_a_toks.push(tok_a);

        let (next_b, out_b) = exec.step_tokens(seq_b, &[tok_b as i32], true).unwrap();
        seq_b = next_b;
        let kl_b = strict_kl_divergence(&ref_b_dec[step], out_b.full_logits.as_ref().unwrap());
        max_kl_b = max_kl_b.max(kl_b);
        assert!(
            kl_b < 1e-4,
            "interleaved Seq B decode step {step} KL {kl_b:.3e} >= 1e-4"
        );
        tok_b = out_b.argmax_token;
        int_b_toks.push(tok_b);
    }

    exec.release_sequence(seq_a).unwrap();
    exec.release_sequence(seq_b).unwrap();

    assert_eq!(int_a_toks, ref_a_toks, "interleaved Seq A tokens diverged");
    assert_eq!(int_b_toks, ref_b_toks, "interleaved Seq B tokens diverged");
    assert_ne!(ref_a_toks, ref_b_toks, "Seq A and Seq B should produce distinct outputs");

    // 2. Pass 2: Interleaved 2-chunk prefill (M > 1 with non-zero physical
    //    visible_ranges and fragmented pages) + decode against matched 2-chunk
    //    isolated references.
    let run_isolated_2chunk = |exec: &mut magnitude_executor::ShardedMeshExecutor,
                               prompt: &[i32],
                               split: usize|
     -> (Vec<f32>, Vec<Vec<f32>>, Vec<u32>) {
        let seq = exec.create_sequence().unwrap();
        let (seq, _) = exec.step_tokens(seq, &prompt[..split], false).unwrap();
        let (mut seq, pf_out) = exec.step_tokens(seq, &prompt[split..], true).unwrap();
        let pf_logits = pf_out.full_logits.unwrap();
        let mut cur_tok = pf_out.argmax_token;
        let mut tokens = vec![cur_tok];
        let mut dec_logits = Vec::with_capacity(4);
        for _ in 0..4 {
            let (next_seq, out) = exec.step_tokens(seq, &[cur_tok as i32], true).unwrap();
            seq = next_seq;
            cur_tok = out.argmax_token;
            tokens.push(cur_tok);
            dec_logits.push(out.full_logits.unwrap());
        }
        exec.release_sequence(seq).unwrap();
        (pf_logits, dec_logits, tokens)
    };

    let (ref2_a_pf, ref2_a_dec, ref2_a_toks) = run_isolated_2chunk(&mut exec, &prompt_a, 10);
    let (ref2_b_pf, ref2_b_dec, ref2_b_toks) = run_isolated_2chunk(&mut exec, &prompt_b, 11);

    let seq_a2 = exec.create_sequence().unwrap();
    let seq_b2 = exec.create_sequence().unwrap();
    let (seq_a2, _) = exec.step_tokens(seq_a2, &prompt_a[..10], false).unwrap();
    let (seq_b2, _) = exec.step_tokens(seq_b2, &prompt_b[..11], false).unwrap();
    let (mut seq_a2, pf2_a_out) = exec.step_tokens(seq_a2, &prompt_a[10..], true).unwrap();
    let (mut seq_b2, pf2_b_out) = exec.step_tokens(seq_b2, &prompt_b[11..], true).unwrap();

    let kl2_a_pf = strict_kl_divergence(&ref2_a_pf, pf2_a_out.full_logits.as_ref().unwrap());
    let kl2_b_pf = strict_kl_divergence(&ref2_b_pf, pf2_b_out.full_logits.as_ref().unwrap());
    max_kl_a = max_kl_a.max(kl2_a_pf);
    max_kl_b = max_kl_b.max(kl2_b_pf);
    assert!(
        kl2_a_pf < 1e-4,
        "interleaved 2-chunk Seq A prefill KL {kl2_a_pf:.3e} >= 1e-4"
    );
    assert!(
        kl2_b_pf < 1e-4,
        "interleaved 2-chunk Seq B prefill KL {kl2_b_pf:.3e} >= 1e-4"
    );
    let mut tok2_a = pf2_a_out.argmax_token;
    let mut tok2_b = pf2_b_out.argmax_token;
    let mut int2_a_toks = vec![tok2_a];
    let mut int2_b_toks = vec![tok2_b];
    for step in 0..4 {
        let (next_a, out_a) = exec.step_tokens(seq_a2, &[tok2_a as i32], true).unwrap();
        seq_a2 = next_a;
        let kl_a = strict_kl_divergence(&ref2_a_dec[step], out_a.full_logits.as_ref().unwrap());
        max_kl_a = max_kl_a.max(kl_a);
        assert!(kl_a < 1e-4, "2-chunk Seq A decode step {step} KL {kl_a:.3e} >= 1e-4");
        tok2_a = out_a.argmax_token;
        int2_a_toks.push(tok2_a);

        let (next_b, out_b) = exec.step_tokens(seq_b2, &[tok2_b as i32], true).unwrap();
        seq_b2 = next_b;
        let kl_b = strict_kl_divergence(&ref2_b_dec[step], out_b.full_logits.as_ref().unwrap());
        max_kl_b = max_kl_b.max(kl_b);
        assert!(kl_b < 1e-4, "2-chunk Seq B decode step {step} KL {kl_b:.3e} >= 1e-4");
        tok2_b = out_b.argmax_token;
        int2_b_toks.push(tok2_b);
    }
    exec.release_sequence(seq_a2).unwrap();
    exec.release_sequence(seq_b2).unwrap();
    assert_eq!(int2_a_toks, ref2_a_toks, "2-chunk interleaved Seq A tokens diverged");
    assert_eq!(int2_b_toks, ref2_b_toks, "2-chunk interleaved Seq B tokens diverged");

    // 4. Finding #9: Variable prompt lengths > MAX_RETAINED_ROW_CLASSES must
    //    stay strictly bounded on every rank via LRU eviction while keeping
    //    exact parity.
    for len in [2usize, 3, 5, 7, 9, 11] {
        let s = exec.create_sequence().unwrap();
        let prompt: Vec<i32> = (0..len).map(|i| 100 + i as i32).collect();
        let (s, _) = exec.step_tokens(s, &prompt, false).unwrap();
        let (s, _) = exec.step_tokens(s, &[42], false).unwrap();
        exec.release_sequence(s).unwrap();
        for (r_idx, &count) in exec.retained_row_class_counts().iter().enumerate() {
            assert!(
                count <= magnitude_executor::mesh::MAX_RETAINED_ROW_CLASSES,
                "rank {r_idx} retained {count} row classes > MAX_RETAINED_ROW_CLASSES ({})",
                magnitude_executor::mesh::MAX_RETAINED_ROW_CLASSES
            );
        }
    }

    // 5. Finding #6: Under forced direct fallback, a failure AFTER `start_gate`
    //    enqueue and BEFORE a later barrier must surface `Uncertain` immediately
    //    and quarantine cleanly without opening `start_gate` or deadlocking!
    let seq_q0 = exec.create_sequence().unwrap();
    let (seq_q0, _) = exec.step_tokens(seq_q0, &[10, 20, 30, 40], false).unwrap();
    exec.release_sequence(seq_q0).unwrap();
    exec.drop_whole_step_holds(4);
    exec.fail_next_direct_after_external_ops(1, 1);
    let seq_q = exec.create_sequence().unwrap();
    let res = exec.step_tokens_recoverable(seq_q, &[10, 20, 30, 40], false);
    assert!(
        res.is_err(),
        "direct-fallback partial enqueue after start_gate must fail cleanly and never open start_gate"
    );
    if let Err((seq_back, err)) = res {
        eprintln!("[Finding #6 direct-fallback partial enqueue quarantine PASS] err={err}");
        exec.release_sequence(seq_back).unwrap();
    }

    eprintln!(
        "[m8mah3 INTERLEAVED ISOLATION PASS] Seq A max_KL={max_kl_a:.3e} ({}+{} tokens exact) | Seq B max_KL={max_kl_b:.3e} ({}+{} tokens exact) | bounded row classes={:?}",
        int_a_toks.len(),
        int2_a_toks.len(),
        int_b_toks.len(),
        int2_b_toks.len(),
        exec.retained_row_class_counts(),
    );
}

/// Blocker #5 (`m45eb7`): Ordinary `load_mesh_domain` (with actual measured
/// topology / `LinkCurve` and non-zero requested KV capacity from `manifest.service`,
/// NO hand-built `PlacementPlan`) + ordinary `worker::run_worker` / `EngineClient`
/// serving entry on 2× RTX 5090.
#[test]
fn real_gguf_2gpu_load_mesh_domain_measured_topology_and_worker_serving() {
    use magnitude_engine::{
        composition::ReadyEngine,
        load_mesh_domain,
        options::DeviceSelection,
        worker::{
            connect_worker, run_worker, transport::channel_pair, RequestEvent, RequestOptions,
        },
        LoadAttempt, MeshRuntime,
    };
    use magnitude_generation::{EndOfGeneration, FinishReason, MethodChoice, Options};
    use magnitude_scheduler::prefix_cache::PrefixRetention;
    use std::collections::BTreeMap;

    let require_multi_gpu = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    let Some(gguf_path) = resolve_gguf_path() else {
        if require_multi_gpu {
            panic!(
                "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but neither MAGNITUDE_GGUF_PATH nor MAGNITUDE_ARTIFACTS is set"
            );
        }
        eprintln!(
            "SKIP real_gguf_2gpu_load_mesh_domain_measured_topology_and_worker_serving: MAGNITUDE_GGUF_PATH/MAGNITUDE_ARTIFACTS unset"
        );
        return;
    };
    if open_cuda_devices(false).is_none() {
        if require_multi_gpu {
            panic!("MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but < 2 CUDA GPUs are available");
        }
        eprintln!(
            "SKIP real_gguf_2gpu_load_mesh_domain_measured_topology_and_worker_serving: < 2 CUDA GPUs available"
        );
        return;
    }

    let limits = ServiceLimits {
        prefill: magnitude_scheduler::PrefillAllowance::Explicit(128),
        decode_tokens: 16,
        decode_share: 0.5,
        locality_seconds: 1.0,
        conversations: std::num::NonZeroUsize::new(2).unwrap(),
    };
    let mut resolved = EngineConfiguration {
        package: PackageOptions::single(gguf_path.clone(), ProjectorSelection::Disabled, None),
        model: ModelPolicy {
            draft_policy: None,
            method: ModelMethod::Plain,
            mtp_proposals: None,
            kv_codec: Some(KvCodec::Dense),
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound: None,
            record_routes: false,
        },
        context_tokens: Some(512),
        image_cells: None,
        service: limits,
        path: ExecutionPath::Native,
        device: DeviceRequest::Automatic,
        kernel_cache: std::env::var_os("MAGNITUDE_TEST_KERNEL_CACHE").map(PathBuf::from),
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .expect("resolve AutoMesh GGUF manifest");
    resolved.manifest = resolved
        .manifest
        .with_device_selection(DeviceSelection::AutoMesh {
            backend: Some(BackendName::Cuda),
        });

    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
            .expect("open GGUF package"),
    );

    // 1. Load directly via `load_mesh_domain` with empty `group_links` so it
    //    discovers topology, measures real LinkCurves, computes non-zero KV
    //    budget from manifest.service, and solves placement from real device rates!
    let LoadAttempt::Loaded(mesh_loaded) = load_mesh_domain(
        &resolved.manifest,
        Arc::clone(&package),
        UnpreparedUnits::ServeDefaults,
        BTreeMap::new(),
    )
    .expect("load_mesh_domain succeeds") else {
        panic!("load_mesh_domain unexpectedly returned Unprepared with ServeDefaults");
    };
    let mesh_loaded = *mesh_loaded;

    assert!(
        mesh_loaded.target_kv_budget_bytes > 0,
        "load_mesh_domain must derive non-zero requested KV capacity from manifest.service"
    );
    assert!(
        !mesh_loaded.measured_group_links.is_empty(),
        "load_mesh_domain must measure real group LinkCurves on 2+ CUDA GPUs"
    );
    // Finding #5: never alias an unmeasured reverse order `[1, 0]` as measured.
    assert!(
        !mesh_loaded.measured_group_links.contains_key(&vec![1usize, 0usize]),
        "measured_group_links must NOT alias unmeasured reverse order [1, 0]"
    );
    // Finding #10: single admitted history capacity is positive and <= context_limit.
    assert!(
        mesh_loaded.admitted_history_rows >= 1
            && mesh_loaded.admitted_history_rows
                <= resolved.manifest.definition.decoder.context_limit as usize,
        "admitted_history_rows ({}) must be in 1..=context_limit ({})",
        mesh_loaded.admitted_history_rows,
        resolved.manifest.definition.decoder.context_limit
    );
    for (ranks, curve) in &mesh_loaded.measured_group_links {
        assert!(
            curve.decode_regime.bandwidth_bytes_per_sec.is_finite()
                && curve.decode_regime.bandwidth_bytes_per_sec > 0.0
                && curve.prefill_regime.bandwidth_bytes_per_sec.is_finite()
                && curve.prefill_regime.bandwidth_bytes_per_sec > 0.0,
            "measured LinkCurve for {ranks:?} has invalid bandwidth: {curve:?}"
        );
        eprintln!(
            "[m45eb7 measured LinkCurve] ranks={ranks:?} interconnect={:?} decode_t0={:.2}us prefill_bw={:.2}GB/s",
            curve.interconnect,
            curve.decode_regime.latency_seconds * 1e6,
            curve.prefill_regime.bandwidth_bytes_per_sec / 1e9,
        );
    }
    eprintln!(
        "[m45eb7 load_mesh_domain] active_devices={:?} target_kv_budget={:.2} MiB runtime={}",
        mesh_loaded.placement.active_devices,
        mesh_loaded.target_kv_budget_bytes as f64 / (1024.0 * 1024.0),
        match &mesh_loaded.runtime {
            MeshRuntime::Single { .. } => "Single",
            MeshRuntime::Sharded(_) => "Sharded",
        }
    );

    let prompt_tokens: Vec<i32> = vec![9707, 11, 1265, 358, 1492, 499, 3432, 30];
    let expected_tokens: Vec<TokenId> = match mesh_loaded.runtime {
        MeshRuntime::Sharded(mut exec) => {
            let seq = exec.create_sequence().unwrap();
            let (mut seq, pf) = exec.step_tokens(seq, &prompt_tokens, false).unwrap();
            let mut cur = pf.argmax_token;
            let mut out = vec![TokenId(cur)];
            for _ in 0..5 {
                let (next_seq, step) = exec.step_tokens(seq, &[cur as i32], false).unwrap();
                seq = next_seq;
                cur = step.argmax_token;
                out.push(TokenId(cur));
            }
            exec.release_sequence(seq).unwrap();
            out
        }
        MeshRuntime::Single {
            mut domain,
            bindings: boxed_bindings,
            ..
        } => {
            let mut bindings = *boxed_bindings;
            let prompt_u32: Vec<TokenId> =
                prompt_tokens.iter().map(|&t| TokenId(t as u32)).collect();
            let req = RequestId(1);
            let prepared = PreparedModelInput::from_text_coordinates(
                TokenPlan::new(
                    prompt_u32.clone(),
                    InputLayout::new(prompt_u32.len(), vec![]).expect("input layout"),
                )
                .expect("token plan"),
                (0..prompt_u32.len()).map(|row| [row as i32; 3]).collect(),
            )
            .expect("prepared input");
            domain.install_input(req, prepared).unwrap();
            domain.open_served(&mut bindings, req, None).unwrap();
            let extract_selected = |outcome: &Outcome| -> TokenId {
                match outcome {
                    Outcome::Forward { rows, .. } => match rows.last().and_then(|r| r.selected) {
                        Some(Selected::Token(tok)) => tok,
                        other => panic!("expected Selected::Token, got {other:?}"),
                    },
                    other => panic!("unexpected outcome {other:?}"),
                }
            };
            let mut out = Vec::new();
            let pf_op = Operation::Forward {
                request: req,
                position: 0,
                tokens: prompt_u32,
                kind: WorkKind::Prefill,
                conditioning: None,
                demand: Demand::SELECT,
                select: vec![SelectSpec {
                    sampling: Sampling::Greedy,
                    seed: 0,
                    position: prompt_tokens.len() - 1,
                    domain: 0,
                    mask: None,
                    history: None,
                    shaping: Shaping::default(),
                }],
                committed: prompt_tokens.len(),
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&pf_op))
                .unwrap()
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&pf_op), res)
                .unwrap_or_else(|e| panic!("submit prefill failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).unwrap();
            bindings = b_back;
            let pending = done.pop().unwrap();
            let mut cur = extract_selected(pending.outcome());
            domain
                .reconcile(pending, PhysicalDecision::rows(prompt_tokens.len()))
                .unwrap();
            out.push(cur);
            for step in 0..5 {
                let pos = prompt_tokens.len() + step;
                let op = Operation::Forward {
                    request: req,
                    position: pos,
                    tokens: vec![cur],
                    kind: WorkKind::Decode,
                    conditioning: None,
                    demand: Demand::SELECT,
                    select: vec![SelectSpec {
                        sampling: Sampling::Greedy,
                        seed: 0,
                        position: pos,
                        domain: 0,
                        mask: None,
                        history: None,
                        shaping: Shaping::default(),
                    }],
                    committed: 1,
                    prime: None,
                    front: Vec::new(),
                    chain: None,
                };
                let ReservedResources::Target(res) = domain
                    .reserve(&mut bindings, std::slice::from_ref(&op))
                    .unwrap()
                    .into_resources()
                else {
                    panic!("expected target reservation");
                };
                let flight = domain
                    .submit_target(bindings, std::slice::from_ref(&op), res)
                    .unwrap_or_else(|e| panic!("submit decode failed: {:?}", e.error()));
                let (mut done, b_back) = domain.finish_target(flight).unwrap();
                bindings = b_back;
                let pending = done.pop().unwrap();
                cur = extract_selected(pending.outcome());
                domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
                out.push(cur);
            }
            domain.close(req).unwrap();
            out
        }
    };

    // 2. Exercise ordinary serving entry (`worker::run_worker` + `connect_worker`
    //    + `ReadyEngine`) with `DeviceSelection::AutoMesh`!
    let (host_transport, worker_transport) = channel_pair();
    let worker_manifest = resolved.manifest.clone();
    let worker_handle = std::thread::spawn(move || {
        run_worker(worker_manifest, UnpreparedUnits::ServeDefaults, worker_transport)
    });
    let LoadAttempt::Loaded(connection) =
        connect_worker(host_transport, None, |_| {}).expect("connect_worker succeeds")
    else {
        panic!("connect_worker unexpectedly returned Unprepared");
    };
    let definition = resolved.manifest.definition.clone();
    let engine = ReadyEngine::new(resolved.host, *connection).expect("ReadyEngine::new");
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let worker_tokens = rt.block_on(async {
        let prompt_u32: Vec<TokenId> = prompt_tokens.iter().map(|&t| TokenId(t as u32)).collect();
        let input = PreparedModelInput::from_text_coordinates(
            TokenPlan::new(
                prompt_u32.clone(),
                InputLayout::new(prompt_u32.len(), vec![]).expect("input layout"),
            )
            .expect("token plan"),
            (0..prompt_u32.len()).map(|row| [row as i32; 3]).collect(),
        )
        .expect("prepared input");
        let options = Options {
            max_tokens: 6,
            output_capacity: 16,
            context_limit: 512,
            vocabulary: usize::try_from(definition.decoder.vocabulary).unwrap(),
            stop_tokens: engine.host().tokenizer().stop_tokens().clone(),
            suppressed_tokens: engine.host().tokenizer().suppressed_tokens().clone(),
            sampling: Sampling::Greedy,
            shaping: Shaping {
                temperature: 0.0,
                ..Shaping::default()
            },
            seed: 0,
            forced_quantum: 0,
            method: MethodChoice::Plain,
            end_of_generation: EndOfGeneration::Suppress,
            reasoning_budget: None,
        };
        let mut req = engine
            .client()
            .admit(RequestOptions {
                input: input.clone(),
                options: options.clone(),
                constraint: None,
                retention: PrefixRetention::Transient,
                output_capacity: 1,
            })
            .await
            .expect("worker admit (capacity-1) succeeds");
        // Finding #1: capacity-1 slow-consumer delivery must deliver every
        // token in order with ZERO drops and must not complete early.
        let mut received = Vec::new();
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            match req.receive().await {
                Some(RequestEvent::Output(batch)) => {
                    received.extend(batch.into_iter().map(|t| t.token));
                }
                Some(RequestEvent::Completed { finish, usage, .. }) => {
                    assert_eq!(finish, FinishReason::Length);
                    assert_eq!(usage.completion_tokens, received.len());
                    break;
                }
                Some(RequestEvent::Failed(err)) => panic!("worker request failed: {err}"),
                None => panic!("worker request stream ended without terminal event"),
            }
        }

        // Finding #1: Observe must return real store allocations.
        let obs = engine.client().observe().await.expect("observe succeeds");
        assert!(
            !obs.stores.is_empty(),
            "Observe on live worker must report real store allocations"
        );

        // Finding #1: Seeded Categorical sampling must be deterministic for
        // the same seed across repeated requests.
        let cat_opts = Options {
            sampling: Sampling::Categorical,
            shaping: Shaping {
                temperature: 1.0,
                ..Shaping::default()
            },
            seed: 0x1234_5678_9ABC_DEF0,
            ..options.clone()
        };
        let mut cat_runs = Vec::new();
        for _ in 0..2 {
            let mut creq = engine
                .client()
                .admit(RequestOptions {
                    input: input.clone(),
                    options: cat_opts.clone(),
                    constraint: None,
                    retention: PrefixRetention::Transient,
                    output_capacity: 4,
                })
                .await
                .expect("categorical admit succeeds");
            let mut toks = Vec::new();
            loop {
                match creq.receive().await {
                    Some(RequestEvent::Output(batch)) => {
                        toks.extend(batch.into_iter().map(|t| t.token));
                    }
                    Some(RequestEvent::Completed { finish, .. }) => {
                        assert_eq!(finish, FinishReason::Length);
                        break;
                    }
                    Some(RequestEvent::Failed(err)) => panic!("categorical request failed: {err}"),
                    None => panic!("categorical stream ended without terminal event"),
                }
            }
            cat_runs.push(toks);
        }
        assert_eq!(
            cat_runs[0], cat_runs[1],
            "seeded Categorical sampling must be deterministic for the same seed"
        );

        // Astra `mky7jz`: default ordinary chat (`cache_prompt = true` ->
        // `PrefixRetention::Retain`) MUST be admitted transiently without
        // falsely claiming cached prefix reuse (`cached_tokens == 0`).
        let mut retain_req = engine
            .client()
            .admit(RequestOptions {
                input: input.clone(),
                options: options.clone(),
                constraint: None,
                retention: PrefixRetention::Retain {
                    cache_points: vec![2],
                    user_branch: None,
                    partition: None,
                },
                output_capacity: 1,
            })
            .await
            .expect("default ordinary chat PrefixRetention::Retain must be admitted transiently");
        let mut retain_tokens = Vec::new();
        loop {
            match retain_req.receive().await {
                Some(RequestEvent::Output(batch)) => {
                    retain_tokens.extend(batch.into_iter().map(|t| t.token));
                }
                Some(RequestEvent::Completed { finish, usage, .. }) => {
                    assert_eq!(finish, FinishReason::Length);
                    assert_eq!(
                        usage.cached_tokens, 0,
                        "transiently admitted Retain request must truthfully report cached_tokens == 0"
                    );
                    break;
                }
                Some(RequestEvent::Failed(err)) => {
                    panic!("default chat Retain request failed: {err}")
                }
                None => panic!("default chat Retain stream ended without terminal event"),
            }
        }
        assert_eq!(
            retain_tokens, received,
            "transiently admitted Retain request must match greedy tokens"
        );

        // Audit #1: capacity-1 cancellation + retirement must retire cleanly
        // so a follow-up request succeeds without leaking pending entries.
        {
            let mut cancel_req = engine
                .client()
                .admit(RequestOptions {
                    input: input.clone(),
                    options: options.clone(),
                    constraint: None,
                    retention: PrefixRetention::Transient,
                    output_capacity: 1,
                })
                .await
                .expect("cancel test admit succeeds");
            let first = cancel_req.receive().await;
            assert!(
                matches!(first, Some(RequestEvent::Output(_))),
                "expected first token before cancel, got {first:?}"
            );
            drop(cancel_req);
        }
        // Follow-up request after cancel must complete cleanly.
        let mut after_cancel = engine
            .client()
            .admit(RequestOptions {
                input: input.clone(),
                options: options.clone(),
                constraint: None,
                retention: PrefixRetention::Transient,
                output_capacity: 1,
            })
            .await
            .expect("post-cancel admit succeeds");
        let mut after_tokens = Vec::new();
        loop {
            match after_cancel.receive().await {
                Some(RequestEvent::Output(batch)) => {
                    after_tokens.extend(batch.into_iter().map(|t| t.token));
                }
                Some(RequestEvent::Completed { finish, .. }) => {
                    assert_eq!(finish, FinishReason::Length);
                    break;
                }
                Some(RequestEvent::Failed(err)) => panic!("post-cancel request failed: {err}"),
                None => panic!("post-cancel stream ended without Completed"),
            }
        }
        assert_eq!(after_tokens, received, "post-cancel request tokens diverged");

        // Astra `md8hvv` + `mxw75k`: non-linear [i32; 3] M-RoPE coordinates
        // must be honored directly by ShardedMeshExecutor and measurably
        // change outputs relative to a linearized-coordinate control!
        let nonlinear_coords: Vec<[i32; 3]> = (0..prompt_u32.len())
            .map(|r| [(r * 3) as i32, (r * 5 + 1) as i32, (r * 7 + 2) as i32])
            .collect();
        let nl_input = PreparedModelInput::from_text_coordinates(
            TokenPlan::new(
                prompt_u32.clone(),
                InputLayout::new(prompt_u32.len(), vec![]).expect("nl layout"),
            )
            .expect("nl token plan"),
            nonlinear_coords.clone(),
        )
        .expect("nl prepared input");
        let mut nl_req = engine
            .client()
            .admit(RequestOptions {
                input: nl_input,
                options: Options {
                    max_tokens: 4,
                    ..options
                },
                constraint: None,
                retention: PrefixRetention::Transient,
                output_capacity: 4,
            })
            .await
            .expect("non-linear coordinate admit succeeds");
        let mut nl_tokens = Vec::new();
        loop {
            match nl_req.receive().await {
                Some(RequestEvent::Output(batch)) => {
                    nl_tokens.extend(batch.into_iter().map(|t| t.token));
                }
                Some(RequestEvent::Completed { finish, .. }) => {
                    assert_eq!(finish, FinishReason::Length);
                    break;
                }
                Some(RequestEvent::Failed(err)) => panic!("non-linear request failed: {err}"),
                None => panic!("non-linear stream ended without Completed"),
            }
        }
        (received, nl_tokens, nonlinear_coords)
    });
    let (worker_tokens, nl_worker_tokens, nonlinear_coords) = worker_tokens;
    engine.client().shutdown().expect("worker shutdown");
    let exit = worker_handle.join().expect("worker thread joined");
    assert_eq!(
        exit,
        magnitude_engine::worker::WorkerExit::Shutdown,
        "worker exited unexpectedly: {exit:?}"
    );
    assert_eq!(
        worker_tokens, expected_tokens,
        "ordinary worker serving tokens diverged from load_mesh_domain reference"
    );

    // Compare non-linear [i32; 3] M-RoPE coordinate worker output against P=1
    // reference logits + linearized-coordinate control (Astra `mxw75k`):
    // 1. Verify linearized control measurably changes P=1 reference logits.
    // 2. Record top-two logit margin on P=1 non-linear prefill logits.
    // 3. Verify worker's non-linear prefill token matches P=1 argmax under
    //    identical non-linear coordinates.
    let (p1_nl_prefill_tok, p1_nl_margin, kl_linear_vs_nl) = {
        let (mut domain, mut bindings, _plan) =
            build_native_domain(&resolved.manifest, Arc::clone(&package)).expect("P=1 nl domain");
        let token_ids: Vec<TokenId> = prompt_tokens.iter().map(|&t| TokenId(t as u32)).collect();
        let linear_coords: Vec<[i32; 3]> = (0..token_ids.len()).map(|r| [r as i32; 3]).collect();
        let mut logit_runs: Vec<Vec<f32>> = Vec::with_capacity(2);
        for (req_id, coords) in [(RequestId(98), linear_coords), (RequestId(99), nonlinear_coords)] {
            let prep = PreparedModelInput::from_text_coordinates(
                TokenPlan::new(
                    token_ids.clone(),
                    InputLayout::new(token_ids.len(), vec![]).unwrap(),
                )
                .unwrap(),
                coords,
            )
            .unwrap();
            domain.install_input(req_id, prep).unwrap();
            domain.open_served(&mut bindings, req_id, None).unwrap();
            let pf_op = Operation::Forward {
                request: req_id,
                position: 0,
                tokens: token_ids.clone(),
                kind: WorkKind::Prefill,
                conditioning: None,
                demand: Demand::SELECT | Demand::LOGITS,
                select: vec![SelectSpec {
                    sampling: Sampling::Greedy,
                    seed: 0,
                    position: token_ids.len() - 1,
                    domain: 0,
                    mask: None,
                    shaping: Shaping::default(),
                    history: None,
                }],
                committed: token_ids.len(),
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&pf_op))
                .unwrap()
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&pf_op), res)
                .unwrap_or_else(|e| panic!("P=1 prefill failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).unwrap();
            bindings = b_back;
            let pending = done.pop().unwrap();
            let logits = match pending.outcome() {
                Outcome::Forward { rows, .. } => rows
                    .last()
                    .and_then(|r| r.logits.as_ref())
                    .expect("P=1 logits")
                    .read_to_host()
                    .expect("read P=1 logits"),
                other => panic!("unexpected outcome: {other:?}"),
            };
            domain
                .reconcile(pending, PhysicalDecision::rows(token_ids.len()))
                .unwrap();
            domain.close(req_id).unwrap();
            logit_runs.push(logits);
        }
        let p1_nl_logits = logit_runs.pop().unwrap();
        let p1_linear_logits = logit_runs.pop().unwrap();
        let kl_ctrl = strict_kl_divergence(&p1_linear_logits, &p1_nl_logits);
        let mut best = f32::NEG_INFINITY;
        let mut second = f32::NEG_INFINITY;
        let mut best_tok = 0u32;
        for (i, &v) in p1_nl_logits.iter().enumerate() {
            if v > best {
                second = best;
                best = v;
                best_tok = i as u32;
            } else if v > second {
                second = v;
            }
        }
        (TokenId(best_tok), best - second, kl_ctrl)
    };
    assert!(
        kl_linear_vs_nl > 1e-4,
        "linearized-coordinate control did not measurably change P=1 reference logits (KL={kl_linear_vs_nl:.3e})"
    );
    assert_eq!(
        nl_worker_tokens[0], p1_nl_prefill_tok,
        "non-linear [i32; 3] coordinate P=2 worker prefill token diverged from P=1 (margin={p1_nl_margin:.4}, KL(linear,nl)={kl_linear_vs_nl:.3e})"
    );
    eprintln!(
        "[m45eb7 ORDINARY WORKER SERVING PASS] {} tokens matched load_mesh_domain | non-linear [i32;3] M-RoPE prefill token={:?} matched P=1 (top2_margin={p1_nl_margin:.4}, KL_linear_vs_nl={kl_linear_vs_nl:.3e})",
        worker_tokens.len(),
        nl_worker_tokens[0],
    );
}

fn verify_streamed_bank_ep_invariants(
    label: &str,
    exec: &magnitude_executor::ShardedMeshExecutor,
    require_misses: bool,
) {
    let rank_costs = exec.rank_bank_costs();
    assert_eq!(
        rank_costs.len(),
        2,
        "{label}: expected P=2 rank_bank_costs entries"
    );
    let last_issued = exec.mesh_bank_last_issued_gen();
    let settled = exec.mesh_bank_settled_gen();
    let mut total_misses = 0u64;
    let mut total_hosted = 0u64;
    let mut total_requests = 0u64;
    for (r_idx, cost_opt) in rank_costs.iter().enumerate() {
        let cost = cost_opt.as_ref().unwrap_or_else(|| {
            panic!("{label}: rank {r_idx} missing streamed ExpertBank costs")
        });
        let r_misses: u64 = cost.layers.iter().map(|l| l.misses).sum();
        let r_hosted: u64 = cost.layers.iter().map(|l| l.hosted).sum();
        assert!(
            cost.slots > 0,
            "{label}: expected positive Tier-0 slots on rank {r_idx}"
        );
        assert!(
            !cost.layers.is_empty(),
            "{label}: expected non-empty streamed layers telemetry on rank {r_idx}"
        );
        total_misses += r_misses;
        total_hosted += r_hosted;
        total_requests += cost.reads.requests;
        eprintln!(
            "[{label} rank {r_idx} ExpertBank] slots={} layers={} misses={r_misses} hosted={r_hosted} reads.requests={}",
            cost.slots,
            cost.layers.len(),
            cost.reads.requests,
        );
    }
    eprintln!(
        "[{label} MeshExpertBank gens] last_issued={last_issued} settled={settled} total_misses={total_misses} total_hosted={total_hosted} total_requests={total_requests}"
    );
    assert!(
        settled >= last_issued,
        "{label}: expected mesh_bank_settled_gen() ({settled}) >= last_issued ({last_issued})"
    );
    if require_misses {
        assert!(total_misses > 0, "{label}: expected Tier-0 misses > 0");
        assert!(
            total_requests > 0 || total_hosted > 0,
            "{label}: expected misses served via file reads or host tier"
        );
        assert!(
            last_issued > 0,
            "{label}: expected mesh_bank_last_issued_gen() > 0"
        );
    }

    let shard_ranks = &exec.shard_plan().ranks;
    assert_eq!(shard_ranks.len(), 2, "{label}: expected 2 ranks in ShardPlan");
    let mut prev_end = 0u64;
    for (r_idx, rank_plan) in shard_ranks.iter().enumerate() {
        let exp = rank_plan
            .expert
            .as_ref()
            .unwrap_or_else(|| panic!("{label}: rank {r_idx} missing ExpertShard"));
        assert!(
            exp.streamed_bank,
            "{label}: rank {r_idx} ExpertShard.streamed_bank must be true"
        );
        assert!(
            exp.is_sharded(),
            "{label}: rank {r_idx} ExpertShard.sharded must be true"
        );
        let owned = exp.owned_experts.unwrap_or_else(|| {
            panic!("{label}: rank {r_idx} missing POLICY_OWN_* owned_experts range")
        });
        assert!(
            owned.len() > 0,
            "{label}: rank {r_idx} owned_experts range must be non-empty"
        );
        assert_eq!(
            owned.start, prev_end,
            "{label}: rank {r_idx} owned_experts {owned:?} not disjoint/contiguous after {prev_end}"
        );
        prev_end = owned.end;
        if exp.total_shared_intermediate.is_some() {
            assert_eq!(
                exp.owns_shared,
                exp.latent_width.is_some() || r_idx == 0,
                "{label}: rank {r_idx} owns_shared invariant mismatch"
            );
            assert_eq!(
                exp.shared_intermediate.is_some(),
                r_idx == 0,
                "{label}: rank {r_idx} shared_intermediate invariant mismatch"
            );
        }
        if r_idx + 1 == shard_ranks.len() {
            assert_eq!(
                prev_end, exp.total_experts,
                "{label}: owned_experts union [0..{prev_end}) != total_experts {}",
                exp.total_experts
            );
        }
    }
}

/// Wave 9B Milestone 1: Real Resident MoE (`Qwen3.6-35B-A3B Q2` / `Qwen Flash 2-bit`)
/// `P = 1` vs `P = 2` end-to-end proof on 2x RTX 5090.
///
/// Validates:
/// - Real ~50% per-rank VRAM sharding across GPU 0 and GPU 1 (`ExpertGate`,
///   `ExpertUp`, `ExpertDown`, `SharedGate`, `SharedUp`, `SharedDown`, Attention, Output).
/// - Exact 17-token greedy parity (prefill + 16 decode steps) and `max_KL < 1e-3`.
/// - Whole-step `DirectGraph` decode (`M = 1`) and `M = 512` prefill throughput.
#[test]
fn real_moe_2gpu_p1_vs_p2_e2e() {
    let require_multi_gpu = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    let Some(gguf_path) = resolve_gguf_path() else {
        if require_multi_gpu {
            panic!(
                "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but neither MAGNITUDE_GGUF_PATH nor MAGNITUDE_ARTIFACTS is set"
            );
        }
        eprintln!("SKIP real_moe_2gpu_p1_vs_p2_e2e: MAGNITUDE_GGUF_PATH/MAGNITUDE_ARTIFACTS unset");
        return;
    };
    run_moe_2gpu_p1_vs_p2(&gguf_path);
}

fn run_moe_2gpu_p1_vs_p2(gguf_path: &std::path::Path) {
    let require_multi_gpu = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    let Some(sym_devices) = open_cuda_devices(false) else {
        if require_multi_gpu {
            panic!("MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but < 2 CUDA GPUs are available");
        }
        eprintln!("SKIP real_moe_2gpu_p1_vs_p2_e2e: < 2 CUDA GPUs available");
        return;
    };

    let limits = ServiceLimits {
        prefill: magnitude_scheduler::PrefillAllowance::Explicit(1024),
        decode_tokens: 16,
        decode_share: 0.5,
        locality_seconds: 1.0,
        conversations: std::num::NonZeroUsize::MIN,
    };
    let weight_bound = std::env::var("MAGNITUDE_WEIGHT_BOUND_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|mib| magnitude_executor::WeightBound::Room(mib << 20));
    let resolved = EngineConfiguration {
        package: PackageOptions::single(
            gguf_path.to_path_buf(),
            ProjectorSelection::Disabled,
            None,
        ),
        model: ModelPolicy {
            draft_policy: None,
            method: ModelMethod::Plain,
            mtp_proposals: None,
            kv_codec: Some(KvCodec::Dense),
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound,
            record_routes: false,
        },
        context_tokens: Some(2048),
        image_cells: None,
        service: limits,
        path: ExecutionPath::Native,
        device: DeviceRequest::Automatic,
        kernel_cache: resolve_test_kernel_cache(weight_bound),
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .expect("resolve MoE GGUF manifest");

    settle_mesh_load_measurements(&resolved.manifest, &sym_devices, "MoE");

    let decoder = &resolved.manifest.definition.decoder;
    let hidden = decoder.hidden;
    let vocab = decoder.vocabulary;
    let layers = decoder.blocks.len() as u64;
    let (q_heads, kv_heads, head_dim) = decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            magnitude_family_contracts::Operator::Attention(a) => {
                Some((a.heads, a.kv_heads, a.width))
            }
            _ => None,
        })
        .expect("MoE model has Attention sublayer");
    let (expert_count, expert_selected, expert_inter, shared_inter) = decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            magnitude_family_contracts::Operator::RoutedFfn(r) => Some((
                r.experts,
                r.selected,
                r.intermediate,
                r.shared.as_ref().map(|sh| sh.intermediate),
            )),
            _ => None,
        })
        .expect("MoE model has RoutedFfn sublayer");
    let ffn_intermediate = decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            magnitude_family_contracts::Operator::DenseFfn(d) => Some(d.intermediate),
            _ => None,
        })
        .unwrap_or(hidden.saturating_mul(4));

    eprintln!(
        "\n=== WAVE 9B RESIDENT MoE P=1 vs P=2 PROOF (family={:?}, L={layers}, D={hidden}, H_q={q_heads}, H_kv={kv_heads}, head_dim={head_dim}, E={expert_count}, K={expert_selected}, F={expert_inter}, S={shared_inter:?}, V={vocab}) ===",
        resolved.manifest.definition.family
    );

    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
            .expect("open MoE GGUF package"),
    );

    let prompt_tokens: Vec<i32> = (0..64)
        .map(|i| ((i * 17 + 100) % (vocab as i32 - 10)) + 1)
        .collect();
    let prompt_tokens_512: Vec<i32> = (0..512)
        .map(|i| ((i * 17 + 100) % (vocab as i32 - 10)) + 1)
        .collect();
    let prompt_tokens_1024: Vec<i32> = (0..1024)
        .map(|i| ((i * 17 + 100) % (vocab as i32 - 10)) + 1)
        .collect();
    let kl_decode_steps = 16usize;
    let warmup_steps = 2usize;
    let bench_decode_steps = 16usize;

    // 1. P = 1 SINGLE-GPU BASELINE
    let (
        p1_weight_bytes,
        p1_prefill_logits,
        p1_prefill512_logits,
        p1_prefill1024_logits,
        p1_decode_logits,
        p1_tokens,
        p1_prefill512_tps,
        p1_prefill512_ms,
        p1_prefill1024_tps,
        p1_prefill1024_ms,
        p1_decode_tps,
        p1_decode_ms,
    ) = {
        let (mut domain, mut bindings, plan) =
            build_native_domain(&resolved.manifest, Arc::clone(&package))
                .expect("build P=1 MoE native domain");
        let weight_bytes: u64 = plan.bytes().target_weights;
        let token_ids: Vec<TokenId> = prompt_tokens.iter().map(|&t| TokenId(t as u32)).collect();

        let extract_logits = |outcome: &Outcome| -> Vec<f32> {
            match outcome {
                Outcome::Forward { rows, .. } => rows
                    .last()
                    .and_then(|r| r.logits.as_ref())
                    .expect("P=1 logits")
                    .read_to_host()
                    .expect("read P=1 logits"),
                other => panic!("unexpected P=1 outcome: {other:?}"),
            }
        };
        let extract_selected = |outcome: &Outcome| -> u32 {
            match outcome {
                Outcome::Forward { rows, .. } => match rows.last().and_then(|r| r.selected) {
                    Some(Selected::Token(tok)) => tok.0,
                    other => panic!("expected Selected::Token, got {other:?}"),
                },
                other => panic!("unexpected P=1 outcome: {other:?}"),
            }
        };

        // Pass 1: KL + 16-step greedy token reference
        let req1 = RequestId(100);
        let prep1 = PreparedModelInput::from_text_coordinates(
            TokenPlan::new(
                token_ids.clone(),
                InputLayout::new(token_ids.len(), vec![]).unwrap(),
            )
            .unwrap(),
            (0..token_ids.len()).map(|r| [r as i32; 3]).collect(),
        )
        .unwrap();
        domain.install_input(req1, prep1).unwrap();
        domain.open_served(&mut bindings, req1, None).unwrap();

        let prefill_op = Operation::Forward {
            request: req1,
            position: 0,
            tokens: token_ids.clone(),
            kind: WorkKind::Prefill,
            conditioning: None,
            demand: Demand::SELECT | Demand::LOGITS,
            select: vec![SelectSpec {
                sampling: Sampling::Greedy,
                seed: 0,
                position: token_ids.len() - 1,
                domain: 0,
                mask: None,
                shaping: Shaping::default(),
                history: None,
            }],
            committed: token_ids.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let ReservedResources::Target(res) = domain
            .reserve(&mut bindings, std::slice::from_ref(&prefill_op))
            .unwrap()
            .into_resources()
        else {
            panic!("expected target reservation");
        };
        let flight = domain
            .submit_target(bindings, std::slice::from_ref(&prefill_op), res)
            .unwrap_or_else(|e| panic!("submit MoE P=1 prefill failed: {:?}", e.error()));
        let (mut done, b_back) = domain.finish_target(flight).unwrap();
        bindings = b_back;
        let pending = done.pop().unwrap();
        let prefill_logits = extract_logits(pending.outcome());
        let mut cur_tok = argmax_token(&prefill_logits);
        let mut generated = vec![cur_tok];
        let mut decode_logits_all = Vec::with_capacity(kl_decode_steps);
        domain
            .reconcile(pending, PhysicalDecision::rows(prompt_tokens.len()))
            .unwrap();

        for step in 0..kl_decode_steps {
            let op = Operation::Forward {
                request: req1,
                position: prompt_tokens.len() + step,
                tokens: vec![TokenId(cur_tok)],
                kind: WorkKind::Decode,
                conditioning: None,
                demand: Demand::SELECT | Demand::LOGITS,
                select: vec![SelectSpec {
                    sampling: Sampling::Greedy,
                    seed: 0,
                    position: 0,
                    domain: 0,
                    mask: None,
                    shaping: Shaping::default(),
                    history: None,
                }],
                committed: 1,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&op))
                .unwrap()
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&op), res)
                .unwrap_or_else(|e| panic!("submit MoE P=1 KL decode failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).unwrap();
            bindings = b_back;
            let pending = done.pop().unwrap();
            let logits = extract_logits(pending.outcome());
            cur_tok = argmax_token(&logits);
            generated.push(cur_tok);
            decode_logits_all.push(logits);
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        }
        domain.close(req1).unwrap();

        // Pass 2: Timed M=1 decode (SELECT-only, warmed)
        let (dec_ms, dec_tps, pf512_ms, prefill512_tps, pf512_logits, pf1024_ms, prefill1024_tps, pf1024_logits) = {
        let req2 = RequestId(101);
        let prep2 = PreparedModelInput::from_text_coordinates(
            TokenPlan::new(
                token_ids.clone(),
                InputLayout::new(token_ids.len(), vec![]).unwrap(),
            )
            .unwrap(),
            (0..token_ids.len()).map(|r| [r as i32; 3]).collect(),
        )
        .unwrap();
        domain.install_input(req2, prep2).unwrap();
        domain.open_served(&mut bindings, req2, None).unwrap();
        let pf_sel_op = Operation::Forward {
            request: req2,
            position: 0,
            tokens: token_ids.clone(),
            kind: WorkKind::Prefill,
            conditioning: None,
            demand: Demand::SELECT,
            select: vec![SelectSpec {
                sampling: Sampling::Greedy,
                seed: 0,
                position: token_ids.len() - 1,
                domain: 0,
                mask: None,
                shaping: Shaping::default(),
                history: None,
            }],
            committed: token_ids.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let ReservedResources::Target(res) = domain
            .reserve(&mut bindings, std::slice::from_ref(&pf_sel_op))
            .unwrap()
            .into_resources()
        else {
            panic!("expected target reservation");
        };
        let flight = domain
            .submit_target(bindings, std::slice::from_ref(&pf_sel_op), res)
            .unwrap_or_else(|e| panic!("submit MoE P=1 select prefill failed: {:?}", e.error()));
        let (mut done, b_back) = domain.finish_target(flight).unwrap();
        bindings = b_back;
        let pending = done.pop().unwrap();
        let mut bench_tok = extract_selected(pending.outcome());
        domain
            .reconcile(pending, PhysicalDecision::rows(prompt_tokens.len()))
            .unwrap();

        let mut t_dec = Instant::now();
        for step in 0..(warmup_steps + bench_decode_steps) {
            if step == warmup_steps {
                t_dec = Instant::now();
            }
            let op = Operation::Forward {
                request: req2,
                position: prompt_tokens.len() + step,
                tokens: vec![TokenId(bench_tok)],
                kind: WorkKind::Decode,
                conditioning: None,
                demand: Demand::SELECT,
                select: vec![SelectSpec {
                    sampling: Sampling::Greedy,
                    seed: 0,
                    position: 0,
                    domain: 0,
                    mask: None,
                    shaping: Shaping::default(),
                    history: None,
                }],
                committed: 1,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&op))
                .unwrap()
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&op), res)
                .unwrap_or_else(|e| panic!("submit MoE P=1 timed decode failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).unwrap();
            bindings = b_back;
            let pending = done.pop().unwrap();
            bench_tok = extract_selected(pending.outcome());
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3 / bench_decode_steps as f64;
        let dec_tps = 1000.0 / dec_ms;
        domain.close(req2).unwrap();

        // Pass 3: Timed M=512 prefill (warm once with LOGITS for KL, then time SELECT)
        let token_ids_512: Vec<TokenId> = prompt_tokens_512
            .iter()
            .map(|&t| TokenId(t as u32))
            .collect();
        let mut pf512_ms = 0.0f64;
        let mut pf512_logits = Vec::new();
        for pass in 0..2usize {
            let req512 = RequestId(110 + pass as u64);
            let prep512 = PreparedModelInput::from_text_coordinates(
                TokenPlan::new(
                    token_ids_512.clone(),
                    InputLayout::new(token_ids_512.len(), vec![]).unwrap(),
                )
                .unwrap(),
                (0..token_ids_512.len()).map(|r| [r as i32; 3]).collect(),
            )
            .unwrap();
            domain.install_input(req512, prep512).unwrap();
            domain.open_served(&mut bindings, req512, None).unwrap();
            let t_pf512 = Instant::now();
            let pf512_op = Operation::Forward {
                request: req512,
                position: 0,
                tokens: token_ids_512.clone(),
                kind: WorkKind::Prefill,
                conditioning: None,
                demand: if pass == 0 { Demand::LOGITS } else { Demand::SELECT },
                select: if pass == 0 {
                    Vec::new()
                } else {
                    vec![SelectSpec {
                        sampling: Sampling::Greedy,
                        seed: 0,
                        position: token_ids_512.len() - 1,
                        domain: 0,
                        mask: None,
                        shaping: Shaping::default(),
                        history: None,
                    }]
                },
                committed: token_ids_512.len(),
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&pf512_op))
                .unwrap()
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&pf512_op), res)
                .unwrap_or_else(|e| panic!("submit MoE P=1 M=512 prefill failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).unwrap();
            bindings = b_back;
            let pending = done.pop().unwrap();
            if pass == 0 {
                pf512_logits = extract_logits(pending.outcome());
            }
            domain
                .reconcile(pending, PhysicalDecision::rows(token_ids_512.len()))
                .unwrap();
            let elapsed_ms = t_pf512.elapsed().as_secs_f64() * 1e3;
            domain.close(req512).unwrap();
            if pass == 1 {
                pf512_ms = elapsed_ms;
            }
        }
        let prefill512_tps = token_ids_512.len() as f64 / (pf512_ms / 1e3);

        // Pass 4: Timed M=1024 prefill (warm once, then time)
        let token_ids_1024: Vec<TokenId> = prompt_tokens_1024
            .iter()
            .map(|&t| TokenId(t as u32))
            .collect();
        let mut pf1024_ms = 0.0f64;
        let mut pf1024_logits: Vec<f32> = Vec::new();
        for pass in 0..2usize {
            let req1024 = RequestId(120 + pass as u64);
            let prep1024 = PreparedModelInput::from_text_coordinates(
                TokenPlan::new(
                    token_ids_1024.clone(),
                    InputLayout::new(token_ids_1024.len(), vec![]).unwrap(),
                )
                .unwrap(),
                (0..token_ids_1024.len()).map(|r| [r as i32; 3]).collect(),
            )
            .unwrap();
            domain.install_input(req1024, prep1024).unwrap();
            domain.open_served(&mut bindings, req1024, None).unwrap();
            let t_pf1024 = Instant::now();
            let pf1024_op = Operation::Forward {
                request: req1024,
                position: 0,
                tokens: token_ids_1024.clone(),
                kind: WorkKind::Prefill,
                conditioning: None,
                demand: if pass == 0 { Demand::LOGITS } else { Demand::SELECT },
                select: if pass == 0 {
                    Vec::new()
                } else {
                    vec![SelectSpec {
                        sampling: Sampling::Greedy,
                        seed: 0,
                        position: token_ids_1024.len() - 1,
                        domain: 0,
                        mask: None,
                        shaping: Shaping::default(),
                        history: None,
                    }]
                },
                committed: token_ids_1024.len(),
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&pf1024_op))
                .unwrap()
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&pf1024_op), res)
                .unwrap_or_else(|e| panic!("submit MoE P=1 M=1024 prefill failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).unwrap();
            bindings = b_back;
            let pending = done.pop().unwrap();
            if pass == 0 {
                pf1024_logits = extract_logits(pending.outcome());
            }
            domain
                .reconcile(pending, PhysicalDecision::rows(token_ids_1024.len()))
                .unwrap();
            let elapsed_ms = t_pf1024.elapsed().as_secs_f64() * 1e3;
            domain.close(req1024).unwrap();
            if pass == 1 {
                pf1024_ms = elapsed_ms;
            }
        }
        let prefill1024_tps = token_ids_1024.len() as f64 / (pf1024_ms / 1e3);
        (dec_ms, dec_tps, pf512_ms, prefill512_tps, pf512_logits, pf1024_ms, prefill1024_tps, pf1024_logits)
        };

        eprintln!(
            "[MoE P=1] weight_VRAM={:.2} GiB | prefill(M=512)={prefill512_tps:.1} tok/s ({pf512_ms:.2} ms) | prefill(M=1024)={prefill1024_tps:.1} tok/s ({pf1024_ms:.2} ms) | decode(M=1)={dec_tps:.1} tok/s ({dec_ms:.3} ms/tok)",
            weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        (
            weight_bytes,
            prefill_logits,
            pf512_logits,
            pf1024_logits,
            decode_logits_all,
            generated,
            prefill512_tps,
            pf512_ms,
            prefill1024_tps,
            pf1024_ms,
            dec_tps,
            dec_ms,
        )
    };

    // 2. P = 2 SYMMETRIC (50/50) MoE ON [GPU0, GPU1]
    {
        let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
        let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
        let mut geom = magnitude_engine::planning::model_geometry_from_manifest(
            &resolved.manifest.definition,
            &resolved.manifest.package,
        );
        let force_expert_owned =
            std::env::var("MAGNITUDE_FORCE_EXPERT_OWNED").as_deref() == Ok("1");
        let streamed_moe = weight_bound.is_some() && !force_expert_owned;
        if streamed_moe {
            if let Some(moe) = geom.moe.as_mut() {
                moe.streamed_experts = true;
            }
        }
        let solved = solve_placement(&PlacementInput::two_device(
            [rtx5090.clone(), rtx5090],
            link,
            geom,
            2 << 30,
            WorkloadPrior::default(),
        ))
        .expect("solve MoE 2-GPU placement");
        eprintln!(
            "[MoE P=2 solver] active_devices={:?} full_model_overlap_funded={} expert_placement={:?}",
            solved.active_devices, solved.full_model_overlap_funded, solved.expert_placement,
        );
        let mut sym_placement =
            build_custom_placement(&solved, q_heads, kv_heads, ffn_intermediate, vocab, 0.5);
        // When the solver chose P=1 (or full-resident replication) on 32 GiB
        // GPUs in resident mode (or when explicitly requested via
        // `MAGNITUDE_FORCE_EXPERT_OWNED=1`), force an explicit P=2 `ExpertOwned`
        // parity arm for 2-GPU proof. In streamed MoE mode
        // (`weight_bound.is_some()`), keep the solver's streamed
        // `MeshExpertBank` placement (`FeatureSplit` / `Replicated`) since
        // `ExpertOwned` is resident-only.
        let forced_expert_owned =
            !streamed_moe && !sym_placement.expert_placement.is_expert_owned();
        if forced_expert_owned {
            let expert_ranges = magnitude_cost_model::partition_experts(expert_count, &[1, 1])
                .expect("partition_experts for P=2 ExpertOwned");
            let shared_owner = shared_inter.is_some().then_some(0);
            sym_placement.expert_placement =
                magnitude_cost_model::ExpertPlacement::ExpertOwned {
                    expert_ranges,
                    shared_owner,
                };
        }
        eprintln!(
            "[MoE P=2 arm] weight_bound={weight_bound:?} streamed_moe={streamed_moe} forced_expert_owned={forced_expert_owned} expert_placement={:?}",
            sym_placement.expert_placement,
        );
        if std::env::var_os("MAGNITUDE_TEST_SHARD_RECURRENT").is_some() {
            if let Some(delta) = resolved
                .manifest
                .definition
                .decoder
                .blocks
                .iter()
                .flat_map(|b| b.sublayers.iter())
                .find_map(|s| match &s.op {
                    magnitude_family_contracts::Operator::GatedDelta(d) => Some(d),
                    _ => None,
                })
            {
                let tiled = matches!(
                    delta.head_mapping,
                    magnitude_family_contracts::RecurrentHeadMapping::Tiled
                );
                if let Some(ranges) = magnitude_cost_model::partition_recurrent_heads(
                    delta.key_heads,
                    delta.value_heads,
                    delta.width,
                    tiled,
                    &[1, 1],
                    magnitude_executor::mesh::UNIVERSAL_K_ALIGN,
                ) {
                    sym_placement.recurrent_mixers =
                        magnitude_cost_model::RecurrentPlacement::Sharded { ranges };
                }
            }
        }

        if std::env::var_os("MAGNITUDE_TEST_TUNE_SHARDED").is_some() {
            let (searched, stored) = magnitude_engine::search_sharded_mesh(
                &resolved.manifest,
                &package,
                &sym_placement,
                sym_devices.clone(),
            )
            .expect("search MoE P=2 sharded mesh kernels");
            eprintln!("[MoE P=2 search_sharded_mesh] searched={searched} stored={stored}");
        }

        let mut exec = load_sharded_mesh_executor(
            &resolved.manifest,
            Arc::clone(&package),
            &sym_placement,
            sym_devices,
            UnpreparedUnits::ServeDefaults,
            2048,
        )
        .expect("load MoE P=2 ShardedMeshExecutor");

        // Verify actual per-rank ExpertOwned ranges match sym_placement.
        if let magnitude_cost_model::ExpertPlacement::ExpertOwned {
            ref expert_ranges,
            shared_owner,
        } = sym_placement.expert_placement
        {
            assert_eq!(exec.shard_plan().ranks.len(), expert_ranges.len());
            for (r_idx, (rank_plan, &expected_range)) in exec
                .shard_plan()
                .ranks
                .iter()
                .zip(expert_ranges.iter())
                .enumerate()
            {
                let exp = rank_plan
                    .expert
                    .as_ref()
                    .expect("MoE rank plan must have ExpertShard");
                assert_eq!(
                    exp.owned_experts,
                    Some(expected_range),
                    "rank {r_idx} owned_experts mismatch"
                );
                assert_eq!(
                    exp.owns_shared,
                    exp.latent_width.is_some() || shared_owner == Some(r_idx),
                    "rank {r_idx} owns_shared mismatch"
                );
            }
        }

        for &(rank, ord, bytes, v_start, v_len) in &exec.rank_summaries() {
            eprintln!(
                "[MoE P=2 sym] rank={rank} cuda_ordinal={ord:?} weight_VRAM={:.2} GiB ({:.1}% of P=1) | Vocab=[{}..{})",
                bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                100.0 * bytes as f64 / p1_weight_bytes as f64,
                v_start,
                v_start + v_len,
            );
            if weight_bound.is_none() {
                assert!(
                    bytes < (p1_weight_bytes * 65) / 100,
                    "MoE rank {rank} VRAM ({bytes}) did not drop to ~50% vs P=1 ({p1_weight_bytes})"
                );
            }
        }
        eprintln!(
            "[MoE P=2 sym] whole_step_graph={}",
            exec.uses_whole_step_graph()
        );

        exec.set_collective_wire_precision(seismic_collectives::CollectiveWirePrecision::ExactF32);

        // KL + 17-token greedy match check (M=64 prefill + 16 decode steps)
        let top3_summary = |logits: &[f32]| -> Vec<(usize, f32)> {
            let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            indexed.truncate(3);
            indexed
        };
        let seq = exec.create_sequence().unwrap();
        let (mut seq, pf_out) = exec.step_tokens(seq, &prompt_tokens, true).unwrap();
        let pf_kl = strict_kl_divergence(
            &p1_prefill_logits,
            pf_out.full_logits.as_ref().unwrap(),
        );
        let mut max_kl = pf_kl;
        let mut decode_kls = Vec::with_capacity(kl_decode_steps);
        let mut cur_tok = pf_out.argmax_token;
        let mut p2_tokens = vec![cur_tok];
        let mut logged_first_divergence = false;
        if cur_tok != p1_tokens[0] {
            logged_first_divergence = true;
            let p1_top = top3_summary(&p1_prefill_logits);
            let p2_l = pf_out.full_logits.as_ref().unwrap();
            let p2_top = top3_summary(p2_l);
            eprintln!(
                "[MoE FIRST DIVERGENCE at prefill] P1_tok={} P2_tok={} | P1_top3={p1_top:?} (margin={:.4e}) | P2_top3={p2_top:?} (margin={:.4e})",
                p1_tokens[0],
                cur_tok,
                p1_top[0].1 - p1_top[1].1,
                p2_top[0].1 - p2_top[1].1,
            );
        }
        for step in 0..kl_decode_steps {
            let tf_input = p1_tokens[step];
            let (next_seq, out) = exec.step_tokens(seq, &[tf_input as i32], true).unwrap();
            seq = next_seq;
            let p2_l = out.full_logits.as_ref().unwrap();
            let kl = strict_kl_divergence(&p1_decode_logits[step], p2_l);
            decode_kls.push(kl);
            max_kl = max_kl.max(kl);
            cur_tok = out.argmax_token;
            p2_tokens.push(cur_tok);
            if !logged_first_divergence && cur_tok != p1_tokens[step + 1] {
                logged_first_divergence = true;
                let p1_l = &p1_decode_logits[step];
                let p1_top = top3_summary(p1_l);
                let p2_top = top3_summary(p2_l);
                let t1 = p1_top[0].0;
                let t2 = p2_top[0].0;
                eprintln!(
                    "[MoE FIRST DIVERGENCE teacher-forced decode step={step} (tok_idx={})] P1_tok={t1} P2_tok={t2} KL={kl:.3e} | P1_top3={p1_top:?} (margin={:.4e}) | P2_top3={p2_top:?} (margin={:.4e}) | P1[t1]={:.6} P1[t2]={:.6} (diff={:.4e}) | P2[t1]={:.6} P2[t2]={:.6} (diff={:.4e})",
                    step + 1,
                    p1_top[0].1 - p1_top[1].1,
                    p2_top[0].1 - p2_top[1].1,
                    p1_l[t1],
                    p1_l[t2],
                    p1_l[t1] - p1_l[t2],
                    p2_l[t1],
                    p2_l[t2],
                    p2_l[t1] - p2_l[t2],
                );
            }
        }
        exec.release_sequence(seq).unwrap();
        eprintln!(
            "[MoE P=2 sym KL (teacher-forced)] prefill_KL={pf_kl:.3e} | max_KL={max_kl:.3e} | tf_top1_matched={}/{} | first_5={:?} | decode_kls={:?}",
            p2_tokens.iter().zip(&p1_tokens).filter(|(a, b)| a == b).count(),
            p1_tokens.len(),
            &p2_tokens[..p2_tokens.len().min(5)],
            decode_kls.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>(),
        );

        // Timed M=1 decode (SELECT-only, warmed)
        let bseq = exec.create_sequence().unwrap();
        let (mut bseq, pf_bench) = exec.step_tokens(bseq, &prompt_tokens, false).unwrap();
        let mut tok = pf_bench.argmax_token;
        let mut t_dec = Instant::now();
        let mut accum = MeshStepTiming::default();
        let mut ws_before = Vec::new();
        let mut rep_before = Vec::new();
        for step in 0..(warmup_steps + bench_decode_steps) {
            if step == warmup_steps {
                t_dec = Instant::now();
                ws_before = exec.rank_whole_step_graph_counts();
                rep_before = exec.rank_graph_replays();
            }
            let (next_seq, out) = exec.step_tokens(bseq, &[tok as i32], false).unwrap();
            bseq = next_seq;
            tok = out.argmax_token;
            if step >= warmup_steps {
                accum.host_enqueue_ms += out.timing.host_enqueue_ms;
                accum.host_upload_ms += out.timing.host_upload_ms;
                accum.host_queue_ms += out.timing.host_queue_ms;
                accum.host_submit_ms += out.timing.host_submit_ms;
                accum.device_drain_ms += out.timing.device_drain_ms;
                accum.first_launch_to_last_done_ms += out.timing.first_launch_to_last_done_ms;
                accum.readout_ms += out.timing.readout_ms;
                accum.other_host_ms += out.timing.other_host_ms;
                accum.wall_ms += out.timing.wall_ms;
            }
        }
        let ws_after = exec.rank_whole_step_graph_counts();
        let rep_after = exec.rank_graph_replays();
        let ws_delta: Vec<(u64, u64)> = ws_after
            .iter()
            .zip(&ws_before)
            .map(|(&(r1, f1), &(r0, f0))| (r1 - r0, f1 - f0))
            .collect();
        let rep_delta: Vec<(u64, u64)> = rep_after
            .iter()
            .zip(&rep_before)
            .map(|(&(r1, u1), &(r0, u0))| (r1 - r0, u1 - u0))
            .collect();
        let p2_dec_ms = t_dec.elapsed().as_secs_f64() * 1e3 / bench_decode_steps as f64;
        let p2_dec_tps = 1000.0 / p2_dec_ms;
        let n = bench_decode_steps as f64;
        exec.release_sequence(bseq).unwrap();

        // Timed M=512 and M=1024 Copy-Engine prefill: matched Unsplit (1xM) vs 2xM/2
        // for both ExactF32 and LossyBf16.
        const EXACT_F32_KL_GATE: f64 = 1e-3;
        const LOSSY_BF16_KL_GATE: f64 = 2.5e-1;
        let mut prefill_gate_results: Vec<(String, f64, f64, bool)> = Vec::new();
        for (sched_label, sched) in [
            ("1xM", magnitude_executor::CopyEnginePrefillSchedule::Unsplit),
            ("2xM/2", magnitude_executor::CopyEnginePrefillSchedule::TwoMicrobatch),
        ] {
            exec.set_copy_engine_prefill_schedule(sched);
            for (prec_label, prec) in [
                ("ExactF32", seismic_collectives::CollectiveWirePrecision::ExactF32),
                ("LossyBf16", seismic_collectives::CollectiveWirePrecision::LossyBf16),
            ] {
                exec.set_collective_wire_precision(prec);
                let pf_kl_limit = match prec {
                    seismic_collectives::CollectiveWirePrecision::ExactF32 => EXACT_F32_KL_GATE,
                    seismic_collectives::CollectiveWirePrecision::LossyBf16 => LOSSY_BF16_KL_GATE,
                };

                // Warm M=512 with full logits to check prefill KL vs P=1
                let warm512 = exec.create_sequence().unwrap();
                let (warm512, warm512_out) =
                    exec.step_tokens(warm512, &prompt_tokens_512, true).unwrap();
                let kl512 = strict_kl_divergence(
                    &p1_prefill512_logits,
                    warm512_out.full_logits.as_ref().unwrap(),
                );
                let tok512_match = warm512_out.argmax_token == argmax_token(&p1_prefill512_logits);
                exec.release_sequence(warm512).unwrap();
                let pass512 = kl512.is_finite() && kl512 < pf_kl_limit;
                let realized512 = exec.last_realized_prefill_schedule();
                prefill_gate_results.push((
                    format!("M=512 (requested={sched_label} realized={realized512}, {prec_label})"),
                    kl512,
                    pf_kl_limit,
                    tok512_match,
                ));

                let bench512 = exec.create_sequence().unwrap();
                let t_pf512 = Instant::now();
                let (bench512, pf512_out) =
                    exec.step_tokens(bench512, &prompt_tokens_512, false).unwrap();
                let p2_pf512_ms = t_pf512.elapsed().as_secs_f64() * 1e3;
                let p2_pf512_tps = prompt_tokens_512.len() as f64 / (p2_pf512_ms / 1e3);
                exec.release_sequence(bench512).unwrap();
                let realized512_bench = exec.last_realized_prefill_schedule();
                eprintln!(
                    "[MoE P=2 sym prefill(M=512, requested={sched_label} realized={realized512_bench}, {prec_label})] {p2_pf512_tps:.1} tok/s ({p2_pf512_ms:.2} ms; {:.2}x vs P=1 {p1_prefill512_tps:.1} tok/s / {p1_prefill512_ms:.2} ms) | KL={kl512:.3e} gate={pf_kl_limit:.1e} ({}) tok_match={tok512_match} | upload={:.2}ms submit={:.2}ms drain={:.2}ms readout={:.2}ms other={:.2}ms wall={:.2}ms",
                    p2_pf512_tps / p1_prefill512_tps,
                    if pass512 { "PASS" } else { "FAIL" },
                    pf512_out.timing.host_upload_ms,
                    pf512_out.timing.host_submit_ms,
                    pf512_out.timing.device_drain_ms,
                    pf512_out.timing.readout_ms,
                    pf512_out.timing.other_host_ms,
                    pf512_out.timing.wall_ms,
                );

                let warm1024 = exec.create_sequence().unwrap();
                let (warm1024, warm1024_out) =
                    exec.step_tokens(warm1024, &prompt_tokens_1024, true).unwrap();
                let kl1024 = strict_kl_divergence(
                    &p1_prefill1024_logits,
                    warm1024_out.full_logits.as_ref().unwrap(),
                );
                let tok1024_match =
                    warm1024_out.argmax_token == argmax_token(&p1_prefill1024_logits);
                exec.release_sequence(warm1024).unwrap();
                let pass1024 = kl1024.is_finite() && kl1024 < pf_kl_limit;
                let realized1024 = exec.last_realized_prefill_schedule();
                prefill_gate_results.push((
                    format!("M=1024 (requested={sched_label} realized={realized1024}, {prec_label})"),
                    kl1024,
                    pf_kl_limit,
                    tok1024_match,
                ));

                let bench1024 = exec.create_sequence().unwrap();
                let t_pf1024 = Instant::now();
                let (bench1024, pf1024_out) =
                    exec.step_tokens(bench1024, &prompt_tokens_1024, false).unwrap();
                let p2_pf1024_ms = t_pf1024.elapsed().as_secs_f64() * 1e3;
                let p2_pf1024_tps = prompt_tokens_1024.len() as f64 / (p2_pf1024_ms / 1e3);
                exec.release_sequence(bench1024).unwrap();
                let realized1024_bench = exec.last_realized_prefill_schedule();
                eprintln!(
                    "[MoE P=2 sym prefill(M=1024, requested={sched_label} realized={realized1024_bench}, {prec_label})] {p2_pf1024_tps:.1} tok/s ({p2_pf1024_ms:.2} ms; {:.2}x vs P=1 {p1_prefill1024_tps:.1} tok/s / {p1_prefill1024_ms:.2} ms) | KL={kl1024:.3e} gate={pf_kl_limit:.1e} ({}) tok_match={tok1024_match} | upload={:.2}ms submit={:.2}ms drain={:.2}ms readout={:.2}ms other={:.2}ms wall={:.2}ms",
                    p2_pf1024_tps / p1_prefill1024_tps,
                    if pass1024 { "PASS" } else { "FAIL" },
                    pf1024_out.timing.host_upload_ms,
                    pf1024_out.timing.host_submit_ms,
                    pf1024_out.timing.device_drain_ms,
                    pf1024_out.timing.readout_ms,
                    pf1024_out.timing.other_host_ms,
                    pf1024_out.timing.wall_ms,
                );
            }
        }
        exec.set_copy_engine_prefill_schedule(magnitude_executor::CopyEnginePrefillSchedule::Auto);
        exec.set_collective_wire_precision(seismic_collectives::CollectiveWirePrecision::ExactF32);

        eprintln!(
            "[MoE P=2 sym decode(M=1)] {p2_dec_tps:.1} tok/s ({p2_dec_ms:.3} ms/tok; {:.2}x vs P=1 {p1_decode_tps:.1} tok/s / {p1_decode_ms:.3} ms) | wall={:.3}ms | queue={:.3}ms | submit={:.3}ms | drain={:.3}ms | readout={:.3}ms | other={:.3}ms | ws_delta={ws_delta:?} | rep_delta={rep_delta:?}",
            p2_dec_tps / p1_decode_tps,
            accum.wall_ms / n,
            accum.host_queue_ms / n,
            accum.host_submit_ms / n,
            accum.device_drain_ms / n,
            accum.readout_ms / n,
            accum.other_host_ms / n,
        );
        if let Ok(out) = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=index,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                eprintln!("[MoE P=2 measured GPU VRAM (MiB)] {}", s.trim().replace('\n', " | "));
            }
        }
        if exec.rank_bank_costs().iter().any(|c| c.is_some()) {
            verify_streamed_bank_ep_invariants("MoE P=2", &exec, false);
        }

        let dec_max_kl = decode_kls.iter().copied().fold(0.0f64, f64::max);
        let tf_matched = p2_tokens.iter().zip(&p1_tokens).filter(|(a, b)| a == b).count();
        eprintln!(
            "\n[MoE P=2 KL GATE REPORT (ExactF32 gate={EXACT_F32_KL_GATE:.1e}, LossyBf16 gate={LOSSY_BF16_KL_GATE:.1e})]"
        );
        let pf64_pass = pf_kl.is_finite() && pf_kl < EXACT_F32_KL_GATE;
        let dec_pass = dec_max_kl.is_finite() && dec_max_kl < EXACT_F32_KL_GATE;
        eprintln!(
            "  {:30} | KL={pf_kl:.3e} vs {EXACT_F32_KL_GATE:.1e} -> {} (tok_match={})",
            "PF64 (ExactF32)",
            if pf64_pass { "PASS" } else { "FAIL" },
            p2_tokens[0] == p1_tokens[0],
        );
        eprintln!(
            "  {:30} | max_KL={dec_max_kl:.3e} vs {EXACT_F32_KL_GATE:.1e} -> {} (tf_top1_matched={tf_matched}/{}, steps={:?})",
            "decode_0..15 (ExactF32)",
            if dec_pass { "PASS" } else { "FAIL" },
            p1_tokens.len(),
            decode_kls.iter().map(|v| format!("{v:.3e}")).collect::<Vec<_>>(),
        );
        let mut failed_gates: Vec<String> = Vec::new();
        if !pf64_pass {
            failed_gates.push(format!("PF64 ExactF32 KL={pf_kl:.3e} >= {EXACT_F32_KL_GATE:.1e}"));
        }
        if !dec_pass {
            failed_gates.push(format!(
                "decode_0..15 ExactF32 max_KL={dec_max_kl:.3e} >= {EXACT_F32_KL_GATE:.1e}"
            ));
        }
        for (gate_label, kl, limit, tok_match) in &prefill_gate_results {
            let pass = kl.is_finite() && *kl < *limit;
            eprintln!(
                "  {gate_label:30} | KL={kl:.3e} vs {limit:.1e} -> {} (tok_match={tok_match})",
                if pass { "PASS" } else { "FAIL" },
            );
            if !pass {
                failed_gates.push(format!(
                    "{gate_label} KL={kl:.3e} >= {limit:.1e} (tok_match={tok_match})"
                ));
            }
        }
        assert!(
            failed_gates.is_empty(),
            "MoE P=2 KL gate(s) failed (ExactF32 gate={EXACT_F32_KL_GATE:.1e}, max_KL={max_kl:.3e}): {}",
            failed_gates.join("; "),
        );
        assert_eq!(
            p2_tokens, p1_tokens,
            "MoE P=2 ExactF32 greedy tokens diverged from P=1"
        );
    }
}

struct MoeStepTrace {
    pf64_logits: Vec<f32>,
    decode_logits: Vec<Vec<f32>>,
    tokens: Vec<u32>,
    pf64_captures: Vec<LayerRouterCapture>,
    decode_captures: Vec<Vec<LayerRouterCapture>>,
}

fn slice_max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn row_pre_ffn_max_diff(
    a: &RankRouterCapture,
    b: &RankRouterCapture,
    row: usize,
    hidden: usize,
) -> f32 {
    let start = row * hidden;
    let end = start + hidden;
    if a.pre_ffn_residual.len() >= end && b.pre_ffn_residual.len() >= end {
        slice_max_abs_diff(&a.pre_ffn_residual[start..end], &b.pre_ffn_residual[start..end])
    } else {
        f32::NAN
    }
}

fn sorted_ids(ids: &[i32]) -> Vec<i32> {
    let mut s = ids.to_vec();
    s.sort_unstable();
    s
}

fn format_boundary_list(routes: &[i32], weights: &[f32], ref_set: Option<&[i32]>) -> String {
    let items: Vec<String> = routes
        .iter()
        .zip(weights.iter())
        .enumerate()
        .map(|(slot, (&id, &w))| {
            let marker = match ref_set {
                Some(rs) if !rs.contains(&id) => "*",
                _ => "",
            };
            if slot == 0 {
                format!("[s0:e{id}{marker}={w:.6}]")
            } else {
                format!("e{id}{marker}={w:.6}")
            }
        })
        .collect();
    let gap = if weights.len() >= 2 {
        format!("{:.3e}", weights[1] - weights[0])
    } else {
        "n/a".to_string()
    };
    format!("{} (gap01={gap})", items.join(", "))
}

fn captures_to_routes_map(
    captures: &[LayerRouterCapture],
) -> std::collections::BTreeMap<usize, Vec<i32>> {
    captures
        .iter()
        .filter_map(|c| c.ranks.first().map(|r| (c.layer_index, r.routes.clone())))
        .collect()
}

fn captures_to_weights_map(
    captures: &[LayerRouterCapture],
) -> std::collections::BTreeMap<usize, Vec<f32>> {
    captures
        .iter()
        .filter_map(|c| c.ranks.first().map(|r| (c.layer_index, r.weights.clone())))
        .collect()
}

fn try_run_p2_pf64_and_decode(
    exec: &mut magnitude_executor::ShardedMeshExecutor,
    prompt_tokens: &[i32],
    p1_tokens: &[u32],
    pf64_probe: Option<RouterProbeConfig>,
    mut decode_probe_for_step: impl FnMut(usize) -> Option<RouterProbeConfig>,
) -> Result<MoeStepTrace, String> {
    let decode_steps = p1_tokens.len().saturating_sub(1);
    exec.set_router_probe(pf64_probe);
    let seq = exec
        .create_sequence()
        .map_err(|e| format!("create_sequence: {e}"))?;
    let (mut seq, pf_out) = exec
        .step_tokens(seq, prompt_tokens, true)
        .map_err(|e| format!("PF64: {e}"))?;
    let pf64_logits = pf_out
        .full_logits
        .ok_or_else(|| "PF64 missing full_logits".to_string())?;
    let mut tokens = Vec::with_capacity(1 + decode_steps);
    tokens.push(pf_out.argmax_token);
    let pf64_captures = exec.take_router_captures();

    let mut decode_logits = Vec::with_capacity(decode_steps);
    let mut decode_captures = Vec::with_capacity(decode_steps);
    for step in 0..decode_steps {
        exec.set_router_probe(decode_probe_for_step(step));
        let (next_seq, out) = exec
            .step_tokens(seq, &[p1_tokens[step] as i32], true)
            .map_err(|e| format!("decode step {step}: {e}"))?;
        seq = next_seq;
        let logits = out
            .full_logits
            .ok_or_else(|| format!("decode step {step} missing full_logits"))?;
        tokens.push(out.argmax_token);
        decode_logits.push(logits);
        decode_captures.push(exec.take_router_captures());
    }
    exec.release_sequence(seq)
        .map_err(|e| format!("release_sequence: {e}"))?;
    Ok(MoeStepTrace {
        pf64_logits,
        decode_logits,
        tokens,
        pf64_captures,
        decode_captures,
    })
}

fn try_run_p2_pf64_only(
    exec: &mut magnitude_executor::ShardedMeshExecutor,
    prompt_tokens: &[i32],
    probe: Option<RouterProbeConfig>,
) -> Result<(Vec<f32>, u32, Vec<LayerRouterCapture>), String> {
    exec.set_router_probe(probe);
    let seq = exec
        .create_sequence()
        .map_err(|e| format!("create_sequence: {e}"))?;
    let (seq, pf_out) = exec
        .step_tokens(seq, prompt_tokens, true)
        .map_err(|e| format!("PF64: {e}"))?;
    let logits = pf_out
        .full_logits
        .ok_or_else(|| "PF64 missing full_logits".to_string())?;
    let tok = pf_out.argmax_token;
    let captures = exec.take_router_captures();
    exec.release_sequence(seq)
        .map_err(|e| format!("release_sequence: {e}"))?;
    Ok((logits, tok, captures))
}

#[derive(Clone, Debug)]
struct FirstDivergingLoc {
    layer_index: usize,
    row: usize,
    row_diff_r0_p1: f32,
    row_diff_r1_p1: f32,
    row_diff_r0_r1: f32,
}

#[derive(Clone, Debug)]
struct StepRouterReport {
    r0_ordered_flips: usize,
    r0_set_flips: usize,
    r1_ordered_flips: usize,
    r1_set_flips: usize,
    r0_vs_r1_ordered_diffs: usize,
    r0_vs_r1_set_diffs: usize,
    max_pre_ffn_diff_r0_p1: f32,
    max_pre_ffn_diff_r1_p1: f32,
    max_pre_ffn_diff_r0_r1: f32,
    first_div: Option<FirstDivergingLoc>,
}

fn inspect_step_captures(
    step_label: &str,
    arm_label: &str,
    canonical: &[LayerRouterCapture],
    test: &[LayerRouterCapture],
    print_details: bool,
) -> StepRouterReport {
    let test_by_layer: std::collections::BTreeMap<usize, &LayerRouterCapture> =
        test.iter().map(|c| (c.layer_index, c)).collect();
    let mut report = StepRouterReport {
        r0_ordered_flips: 0,
        r0_set_flips: 0,
        r1_ordered_flips: 0,
        r1_set_flips: 0,
        r0_vs_r1_ordered_diffs: 0,
        r0_vs_r1_set_diffs: 0,
        max_pre_ffn_diff_r0_p1: 0.0,
        max_pre_ffn_diff_r1_p1: 0.0,
        max_pre_ffn_diff_r0_r1: 0.0,
        first_div: None,
    };

    for canon_layer in canonical {
        let Some(&test_layer) = test_by_layer.get(&canon_layer.layer_index) else {
            continue;
        };
        let layer_idx = canon_layer.layer_index;
        let rows = canon_layer.rows;
        let hidden = canon_layer.hidden;
        let k = canon_layer.selected;
        assert_eq!(test_layer.rows, rows, "layer {layer_idx} rows mismatch");
        assert_eq!(test_layer.selected, k, "layer {layer_idx} selected K mismatch");
        let p1_r0 = &canon_layer.ranks[0];
        let t_r0 = &test_layer.ranks[0];
        let t_r1_opt = test_layer.ranks.get(1);

        let layer_diff_r0_p1 = slice_max_abs_diff(&p1_r0.pre_ffn_residual, &t_r0.pre_ffn_residual);
        let layer_diff_r1_p1 = t_r1_opt
            .map(|r1| slice_max_abs_diff(&p1_r0.pre_ffn_residual, &r1.pre_ffn_residual))
            .unwrap_or(0.0);
        let layer_diff_r0_r1 = t_r1_opt
            .map(|r1| slice_max_abs_diff(&t_r0.pre_ffn_residual, &r1.pre_ffn_residual))
            .unwrap_or(0.0);
        report.max_pre_ffn_diff_r0_p1 = report.max_pre_ffn_diff_r0_p1.max(layer_diff_r0_p1);
        report.max_pre_ffn_diff_r1_p1 = report.max_pre_ffn_diff_r1_p1.max(layer_diff_r1_p1);
        report.max_pre_ffn_diff_r0_r1 = report.max_pre_ffn_diff_r0_r1.max(layer_diff_r0_r1);

        let mut layer_r0_ord = 0usize;
        let mut layer_r0_set = 0usize;
        let mut layer_r1_ord = 0usize;
        let mut layer_r1_set = 0usize;
        let mut layer_r01_ord = 0usize;
        let mut layer_r01_set = 0usize;
        let was_first_found_before = report.first_div.is_some();

        for row in 0..rows {
            let s = row * k;
            let e = s + k;
            let p1_ids = &p1_r0.routes[s..e];
            let p1_w = &p1_r0.weights[s..e];
            let r0_ids = &t_r0.routes[s..e];
            let r0_w = &t_r0.weights[s..e];
            let p1_sorted = sorted_ids(p1_ids);
            let r0_sorted = sorted_ids(r0_ids);

            let r0_ord_flip = r0_ids != p1_ids;
            let r0_set_flip = r0_sorted != p1_sorted;
            if r0_ord_flip {
                layer_r0_ord += 1;
            }
            if r0_set_flip {
                layer_r0_set += 1;
            }

            let (r1_ord_flip, r1_set_flip, r01_ord_diff, r01_set_diff) = match t_r1_opt {
                Some(t_r1) => {
                    let r1_ids = &t_r1.routes[s..e];
                    let r1_sorted = sorted_ids(r1_ids);
                    (
                        r1_ids != p1_ids,
                        r1_sorted != p1_sorted,
                        r0_ids != r1_ids,
                        r0_sorted != r1_sorted,
                    )
                }
                None => (false, false, false, false),
            };
            if r1_ord_flip {
                layer_r1_ord += 1;
            }
            if r1_set_flip {
                layer_r1_set += 1;
            }
            if r01_ord_diff {
                layer_r01_ord += 1;
            }
            if r01_set_diff {
                layer_r01_set += 1;
            }

            if report.first_div.is_none() && (r0_ord_flip || r1_ord_flip || r01_ord_diff) {
                let row_diff_r0_p1 = row_pre_ffn_max_diff(p1_r0, t_r0, row, hidden);
                let row_diff_r1_p1 = t_r1_opt
                    .map(|r1| row_pre_ffn_max_diff(p1_r0, r1, row, hidden))
                    .unwrap_or(0.0);
                let row_diff_r0_r1 = t_r1_opt
                    .map(|r1| row_pre_ffn_max_diff(t_r0, r1, row, hidden))
                    .unwrap_or(0.0);
                report.first_div = Some(FirstDivergingLoc {
                    layer_index: layer_idx,
                    row,
                    row_diff_r0_p1,
                    row_diff_r1_p1,
                    row_diff_r0_r1,
                });
                if print_details {
                    let cause = if row_diff_r0_p1 == 0.0 && row_diff_r1_p1 == 0.0 {
                        "IDENTICAL_INPUT"
                    } else {
                        "UPSTREAM_RESIDUAL_DRIFT"
                    };
                    let r1_str = match t_r1_opt {
                        Some(t_r1) => format_boundary_list(
                            &t_r1.routes[s..e],
                            &t_r1.weights[s..e],
                            Some(p1_ids),
                        ),
                        None => "<no rank 1>".to_string(),
                    };
                    let r1_eq_p1_ord = t_r1_opt.is_some_and(|r1| &r1.routes[s..e] == p1_ids);
                    let r1_eq_p1_set =
                        t_r1_opt.is_some_and(|r1| sorted_ids(&r1.routes[s..e]) == p1_sorted);
                    let r0_eq_r1_ord = !r01_ord_diff;
                    let r0_eq_r1_set = !r01_set_diff;
                    eprintln!(
                        "  [{arm_label}] {step_label} FIRST DIVERGING (layer={layer_idx}, row={row}/{rows}): cause={cause} | row_pre_ffn_diff(R0-P1={row_diff_r0_p1:.3e}, R1-P1={row_diff_r1_p1:.3e}, R0-R1={row_diff_r0_r1:.3e}) | R0==R1(ord={r0_eq_r1_ord}, set={r0_eq_r1_set}) | R0_set==P1_set({}) R1_set==P1_set({r1_eq_p1_set}) R1_ord==P1_ord({r1_eq_p1_ord})",
                        !r0_set_flip,
                    );
                    eprintln!(
                        "    P1(Arm0): {}",
                        format_boundary_list(p1_ids, p1_w, None),
                    );
                    eprintln!(
                        "    P2_Rank0: {}",
                        format_boundary_list(r0_ids, r0_w, Some(p1_ids)),
                    );
                    eprintln!("    P2_Rank1: {r1_str}");
                }
            }
        }

        if print_details && (!was_first_found_before || layer_r0_set > 0 || layer_r1_set > 0) {
            eprintln!(
                "    [{step_label} L{layer_idx:02}] pre_ffn_max_diff(R0-P1={layer_diff_r0_p1:.3e}, R1-P1={layer_diff_r1_p1:.3e}, R0-R1={layer_diff_r0_r1:.3e}) | flips_ord(R0={layer_r0_ord}/{rows}, R1={layer_r1_ord}/{rows}) | flips_set(R0={layer_r0_set}/{rows}, R1={layer_r1_set}/{rows}) | R0!=R1(ord={layer_r01_ord}/{rows}, set={layer_r01_set}/{rows})"
            );
        }

        report.r0_ordered_flips += layer_r0_ord;
        report.r0_set_flips += layer_r0_set;
        report.r1_ordered_flips += layer_r1_ord;
        report.r1_set_flips += layer_r1_set;
        report.r0_vs_r1_ordered_diffs += layer_r01_ord;
        report.r0_vs_r1_set_diffs += layer_r01_set;
    }

    report
}

fn inspect_frozen_input_layer(
    step_label: &str,
    arm_label: &str,
    canon_layer: &LayerRouterCapture,
    test_captures: &[LayerRouterCapture],
    target_row: usize,
) {
    let layer_idx = canon_layer.layer_index;
    let Some(test_layer) = test_captures.iter().find(|c| c.layer_index == layer_idx) else {
        eprintln!("  [{arm_label}] FROZEN INPUT {step_label} L{layer_idx}: missing capture");
        return;
    };
    let rows = canon_layer.rows;
    let k = canon_layer.selected;
    let p1_r0 = &canon_layer.ranks[0];
    let t_r0 = &test_layer.ranks[0];
    let t_r1_opt = test_layer.ranks.get(1);

    let diff_r0 = slice_max_abs_diff(&p1_r0.pre_ffn_residual, &t_r0.pre_ffn_residual);
    let diff_r1 = t_r1_opt
        .map(|r1| slice_max_abs_diff(&p1_r0.pre_ffn_residual, &r1.pre_ffn_residual))
        .unwrap_or(0.0);

    let mut r0_ord_flips = 0usize;
    let mut r0_set_flips = 0usize;
    let mut r1_ord_flips = 0usize;
    let mut r1_set_flips = 0usize;
    let mut r01_ord_diffs = 0usize;
    let mut r01_set_diffs = 0usize;
    for row in 0..rows {
        let s = row * k;
        let e = s + k;
        let p1_ids = &p1_r0.routes[s..e];
        let p1_sorted = sorted_ids(p1_ids);
        let r0_ids = &t_r0.routes[s..e];
        let r0_sorted = sorted_ids(r0_ids);
        if r0_ids != p1_ids {
            r0_ord_flips += 1;
        }
        if r0_sorted != p1_sorted {
            r0_set_flips += 1;
        }
        if let Some(r1) = t_r1_opt {
            let r1_ids = &r1.routes[s..e];
            let r1_sorted = sorted_ids(r1_ids);
            if r1_ids != p1_ids {
                r1_ord_flips += 1;
            }
            if r1_sorted != p1_sorted {
                r1_set_flips += 1;
            }
            if r0_ids != r1_ids {
                r01_ord_diffs += 1;
            }
            if r0_sorted != r1_sorted {
                r01_set_diffs += 1;
            }
        }
    }

    let s = target_row * k;
    let e = s + k;
    let p1_ids = &p1_r0.routes[s..e];
    let p1_w = &p1_r0.weights[s..e];
    let r0_ids = &t_r0.routes[s..e];
    let r0_w = &t_r0.weights[s..e];
    let r1_str = match t_r1_opt {
        Some(r1) => format_boundary_list(&r1.routes[s..e], &r1.weights[s..e], Some(p1_ids)),
        None => "<no rank 1>".to_string(),
    };
    eprintln!(
        "  [{arm_label}] FROZEN INPUT {step_label} L{layer_idx} (override pre_ffn_max_diff: R0={diff_r0:.3e}, R1={diff_r1:.3e}) | all_rows_flips ord(R0={r0_ord_flips}/{rows}, R1={r1_ord_flips}/{rows}) set(R0={r0_set_flips}/{rows}, R1={r1_set_flips}/{rows}) | R0!=R1 ord={r01_ord_diffs} set={r01_set_diffs}"
    );
    eprintln!("    target row={target_row} P1(Arm0): {}", format_boundary_list(p1_ids, p1_w, None));
    eprintln!("    target row={target_row} P2_Rank0: {}", format_boundary_list(r0_ids, r0_w, Some(p1_ids)));
    eprintln!("    target row={target_row} P2_Rank1: {r1_str}");
}

/// Fast opt-in diagnostic E2E test isolating `P = 2` MoE ExactF32 KL on
/// `PF64` + `decode_0..15` across four controlled placement arms against `NativeP1`:
///
/// - **Arm 0 (`ReplicatedExperts + ReplicatedAttention + ReplicatedRecurrent`)**:
///   Canonical P=1 math on both ranks of `ShardedMeshExecutor`, used both to verify
///   zero replicated drift vs `NativeP1` and as the canonical router capture oracle.
/// - **Arm 1 (`ReplicatedExperts + ShardedAttention`)**:
///   `full_model_overlap_funded = false`, `ExpertPlacement::Replicated`,
///   50/50 sharded `q_heads`/`kv_heads`, 50/50 `vocab`.
/// - **Arm 2 (`ExpertOwned + ReplicatedAttention`)**:
///   `full_model_overlap_funded = false`, `ExpertPlacement::ExpertOwned`,
///   replicated `q_heads = [0..H_q, 0..H_q]`, `kv_heads = [0..H_kv, 0..H_kv]`,
///   `kv_replicated = true` (`attention_sharded == false` on both ranks),
///   50/50 `vocab`.
/// - **Arm 3 (`ExpertOwned + ShardedAttention`)**:
///   `full_model_overlap_funded = false`, `ExpertPlacement::ExpertOwned`,
///   50/50 sharded Attention, 50/50 `vocab`.
///
/// Captures per-layer pre-FFN `F32` residuals, top-K `routes`, and `weights`,
/// inspects the first diverging `(layer, row)` under both natural and frozen
/// bit-identical inputs, and measures before-vs-after KL when forcing `P = 1`
/// canonical routes (and scores) across `PF64` and `decode_0..15`.
#[test]
fn real_moe_2gpu_kl_isolation_e2e() {
    let require_multi_gpu = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    let Some(gguf_path) = resolve_gguf_path() else {
        if require_multi_gpu {
            panic!(
                "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but neither MAGNITUDE_GGUF_PATH nor MAGNITUDE_ARTIFACTS is set"
            );
        }
        eprintln!("SKIP real_moe_2gpu_kl_isolation_e2e: MAGNITUDE_GGUF_PATH/MAGNITUDE_ARTIFACTS unset");
        return;
    };
    let Some(sym_devices) = open_cuda_devices(false) else {
        if require_multi_gpu {
            panic!("MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but < 2 CUDA GPUs are available");
        }
        eprintln!("SKIP real_moe_2gpu_kl_isolation_e2e: < 2 CUDA GPUs available");
        return;
    };

    let limits = ServiceLimits {
        prefill: magnitude_scheduler::PrefillAllowance::Explicit(128),
        decode_tokens: 16,
        decode_share: 0.5,
        locality_seconds: 1.0,
        conversations: std::num::NonZeroUsize::MIN,
    };
    let weight_bound = std::env::var("MAGNITUDE_WEIGHT_BOUND_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|mib| magnitude_executor::WeightBound::Room(mib << 20));
    let resolved = EngineConfiguration {
        package: PackageOptions::single(gguf_path.clone(), ProjectorSelection::Disabled, None),
        model: ModelPolicy {
            draft_policy: None,
            method: ModelMethod::Plain,
            mtp_proposals: None,
            kv_codec: Some(KvCodec::Dense),
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound,
            record_routes: false,
        },
        context_tokens: Some(512),
        image_cells: None,
        service: limits,
        path: ExecutionPath::Native,
        device: DeviceRequest::Automatic,
        kernel_cache: resolve_test_kernel_cache(weight_bound),
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .expect("resolve MoE GGUF manifest");

    settle_mesh_load_measurements(&resolved.manifest, &sym_devices, "MoE KL isolation");

    let decoder = &resolved.manifest.definition.decoder;
    let hidden = decoder.hidden;
    let vocab = decoder.vocabulary;
    let layers = decoder.blocks.len() as u64;
    let (q_heads, kv_heads, head_dim) = decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            Operator::Attention(a) => Some((a.heads, a.kv_heads, a.width)),
            _ => None,
        })
        .expect("MoE model has Attention sublayer");
    let (expert_count, expert_selected, expert_inter, shared_inter) = decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            Operator::RoutedFfn(r) => Some((
                r.experts,
                r.selected,
                r.intermediate,
                r.shared.as_ref().map(|sh| sh.intermediate),
            )),
            _ => None,
        })
        .expect("MoE model has RoutedFfn sublayer");
    let ffn_intermediate = decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            Operator::DenseFfn(d) => Some(d.intermediate),
            _ => None,
        })
        .unwrap_or(hidden.saturating_mul(4));

    eprintln!(
        "\n=== MoE 2-GPU KL + ROUTER DIVERGENCE ISOLATION (family={:?}, L={layers}, D={hidden}, H_q={q_heads}, H_kv={kv_heads}, head_dim={head_dim}, E={expert_count}, K={expert_selected}, F={expert_inter}, S={shared_inter:?}, V={vocab}) ===",
        resolved.manifest.definition.family
    );

    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
            .expect("open MoE GGUF package"),
    );

    let prompt_tokens: Vec<i32> = (0..64)
        .map(|i| ((i * 17 + 100) % (vocab as i32 - 10)) + 1)
        .collect();
    let kl_decode_steps = 16usize;

    // 1. NativeP1 reference: PF64 + decode_0..15 logits + p1_tokens[0..=16]
    let (p1_weight_bytes, p1_pf64_logits, p1_decode_logits, p1_tokens) = {
        let t_p1 = Instant::now();
        let (mut domain, mut bindings, plan) =
            build_native_domain(&resolved.manifest, Arc::clone(&package))
                .expect("build P=1 MoE native domain");
        let weight_bytes: u64 = plan.bytes().target_weights;
        let token_ids: Vec<TokenId> = prompt_tokens.iter().map(|&t| TokenId(t as u32)).collect();

        let extract_logits = |outcome: &Outcome| -> Vec<f32> {
            match outcome {
                Outcome::Forward { rows, .. } => rows
                    .last()
                    .and_then(|r| r.logits.as_ref())
                    .expect("P=1 logits")
                    .read_to_host()
                    .expect("read P=1 logits"),
                other => panic!("unexpected P=1 outcome: {other:?}"),
            }
        };

        let req = RequestId(200);
        let prep = PreparedModelInput::from_text_coordinates(
            TokenPlan::new(
                token_ids.clone(),
                InputLayout::new(token_ids.len(), vec![]).unwrap(),
            )
            .unwrap(),
            (0..token_ids.len()).map(|r| [r as i32; 3]).collect(),
        )
        .unwrap();
        domain.install_input(req, prep).unwrap();
        domain.open_served(&mut bindings, req, None).unwrap();

        let pf64_op = Operation::Forward {
            request: req,
            position: 0,
            tokens: token_ids.clone(),
            kind: WorkKind::Prefill,
            conditioning: None,
            demand: Demand::SELECT | Demand::LOGITS,
            select: vec![SelectSpec {
                sampling: Sampling::Greedy,
                seed: 0,
                position: token_ids.len() - 1,
                domain: 0,
                mask: None,
                shaping: Shaping::default(),
                history: None,
            }],
            committed: token_ids.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let ReservedResources::Target(res) = domain
            .reserve(&mut bindings, std::slice::from_ref(&pf64_op))
            .unwrap()
            .into_resources()
        else {
            panic!("expected target reservation");
        };
        let flight = domain
            .submit_target(bindings, std::slice::from_ref(&pf64_op), res)
            .unwrap_or_else(|e| panic!("submit NativeP1 PF64 failed: {:?}", e.error()));
        let (mut done, b_back) = domain.finish_target(flight).unwrap();
        bindings = b_back;
        let pending = done.pop().unwrap();
        let pf64_logits = extract_logits(pending.outcome());
        let mut cur_tok = argmax_token(&pf64_logits);
        let mut p1_tokens = Vec::with_capacity(1 + kl_decode_steps);
        p1_tokens.push(cur_tok);
        domain
            .reconcile(pending, PhysicalDecision::rows(prompt_tokens.len()))
            .unwrap();

        let mut decode_logits_all = Vec::with_capacity(kl_decode_steps);
        for step in 0..kl_decode_steps {
            let dec_op = Operation::Forward {
                request: req,
                position: prompt_tokens.len() + step,
                tokens: vec![TokenId(cur_tok)],
                kind: WorkKind::Decode,
                conditioning: None,
                demand: Demand::SELECT | Demand::LOGITS,
                select: vec![SelectSpec {
                    sampling: Sampling::Greedy,
                    seed: 0,
                    position: 0,
                    domain: 0,
                    mask: None,
                    shaping: Shaping::default(),
                    history: None,
                }],
                committed: 1,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&dec_op))
                .unwrap()
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&dec_op), res)
                .unwrap_or_else(|e| panic!("submit NativeP1 decode step {step} failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).unwrap();
            bindings = b_back;
            let pending = done.pop().unwrap();
            let dec_logits = extract_logits(pending.outcome());
            cur_tok = argmax_token(&dec_logits);
            p1_tokens.push(cur_tok);
            decode_logits_all.push(dec_logits);
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        }
        domain.close(req).unwrap();

        eprintln!(
            "[NativeP1] weight_VRAM={:.2} GiB | p1_tok0={} | first_5={:?} | elapsed={:.2}s",
            weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            p1_tokens[0],
            &p1_tokens[..p1_tokens.len().min(5)],
            t_p1.elapsed().as_secs_f64(),
        );
        (weight_bytes, pf64_logits, decode_logits_all, p1_tokens)
    };

    // Base placement template for P = 2 ExactF32 control arms.
    let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
    let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
    let geom = magnitude_engine::planning::model_geometry_from_manifest(
        &resolved.manifest.definition,
        &resolved.manifest.package,
    );
    let solved = solve_placement(&PlacementInput::two_device(
        [rtx5090.clone(), rtx5090],
        link,
        geom,
        2 << 30,
        WorkloadPrior::default(),
    ))
    .expect("solve MoE 2-GPU base placement");

    let expert_ranges = magnitude_cost_model::partition_experts(expert_count, &[1, 1])
        .expect("partition_experts for P=2 ExpertOwned");
    let shared_owner = shared_inter.is_some().then_some(0);

    // Arm 0: canonical replicated baseline (ReplicatedExperts + ReplicatedAttention + ReplicatedRecurrent)
    let mut arm0_placement =
        build_custom_placement(&solved, q_heads, kv_heads, ffn_intermediate, vocab, 0.5);
    arm0_placement.full_model_overlap_funded = false;
    arm0_placement.expert_placement = magnitude_cost_model::ExpertPlacement::Replicated;
    arm0_placement.sublayers.attention.q_head_ranges =
        vec![IndexRange::new(0, q_heads), IndexRange::new(0, q_heads)];
    arm0_placement.sublayers.attention.kv_head_ranges =
        vec![IndexRange::new(0, kv_heads), IndexRange::new(0, kv_heads)];
    arm0_placement.sublayers.attention.kv_replicated = true;
    arm0_placement.recurrent_mixers = magnitude_cost_model::RecurrentPlacement::Replicated;

    // 2. Capture canonical P=1 routing oracle from Arm 0 (then drop before Arms 1..=3).
    let (arm0_pf64_captures, arm0_decode_captures, arm0_summary) = {
        let label = "Arm0(CanonicalReplicatedAll)";
        let t_arm = Instant::now();
        let mut exec = load_sharded_mesh_executor(
            &resolved.manifest,
            Arc::clone(&package),
            &arm0_placement,
            sym_devices.clone(),
            UnpreparedUnits::ServeDefaults,
            512,
        )
        .unwrap_or_else(|e| panic!("[{label}] load_sharded_mesh_executor failed: {e}"));
        exec.set_collective_wire_precision(seismic_collectives::CollectiveWirePrecision::ExactF32);
        let capture_probe = RouterProbeConfig {
            capture: true,
            ..Default::default()
        };
        let trace = try_run_p2_pf64_and_decode(
            &mut exec,
            &prompt_tokens,
            &p1_tokens,
            Some(capture_probe.clone()),
            |_| Some(capture_probe.clone()),
        )
        .unwrap_or_else(|e| panic!("[{label}] capture run failed: {e}"));
        exec.set_router_probe(None);

        let pf_kl = strict_kl_divergence(&p1_pf64_logits, &trace.pf64_logits);
        let dec_kls: Vec<f64> = trace
            .decode_logits
            .iter()
            .zip(&p1_decode_logits)
            .map(|(tl, p1)| strict_kl_divergence(p1, tl))
            .collect();
        let dec_max_kl = dec_kls.iter().copied().fold(0.0f64, f64::max);
        let tf_match = trace
            .tokens
            .iter()
            .zip(&p1_tokens)
            .filter(|(a, b)| a == b)
            .count();

        let r01_pf64 = inspect_step_captures(
            "PF64(Arm0 R0 vs R1)",
            label,
            &trace.pf64_captures,
            &trace.pf64_captures,
            false,
        );
        let (arm0_dec_r01_diffs, arm0_dec_r01_res_diff) = trace.decode_captures.iter().enumerate().fold(
            (0usize, 0.0f32),
            |(diffs, max_d), (s, caps)| {
                let r = inspect_step_captures(&format!("DEC{s}(Arm0 R0 vs R1)"), label, caps, caps, false);
                (diffs + r.r0_vs_r1_ordered_diffs, max_d.max(r.max_pre_ffn_diff_r0_r1))
            },
        );
        eprintln!(
            "\n--- [{label}] vs NativeP1: PF64_KL={pf_kl:.3e} | decode_0..15 max_KL={dec_max_kl:.3e} | tf_top1={tf_match}/{} | Arm0 R0!=R1 pf64(ord={}, diff={:.3e}) dec(ord={arm0_dec_r01_diffs}, diff={arm0_dec_r01_res_diff:.3e}) | layers_captured={} | elapsed={:.2}s ---",
            p1_tokens.len(),
            r01_pf64.r0_vs_r1_ordered_diffs,
            r01_pf64.max_pre_ffn_diff_r0_r1,
            trace.pf64_captures.len(),
            t_arm.elapsed().as_secs_f64(),
        );
        let summary = (label, pf_kl, dec_max_kl, tf_match);
        (trace.pf64_captures, trace.decode_captures, summary)
    };

    // Arm 1: ReplicatedExperts + ShardedAttention
    let mut arm1_placement =
        build_custom_placement(&solved, q_heads, kv_heads, ffn_intermediate, vocab, 0.5);
    arm1_placement.full_model_overlap_funded = false;
    arm1_placement.expert_placement = magnitude_cost_model::ExpertPlacement::Replicated;

    // Arm 2: ExpertOwned + ReplicatedAttention
    let mut arm2_placement =
        build_custom_placement(&solved, q_heads, kv_heads, ffn_intermediate, vocab, 0.5);
    arm2_placement.full_model_overlap_funded = false;
    arm2_placement.expert_placement = magnitude_cost_model::ExpertPlacement::ExpertOwned {
        expert_ranges: expert_ranges.clone(),
        shared_owner,
    };
    arm2_placement.sublayers.attention.q_head_ranges =
        vec![IndexRange::new(0, q_heads), IndexRange::new(0, q_heads)];
    arm2_placement.sublayers.attention.kv_head_ranges =
        vec![IndexRange::new(0, kv_heads), IndexRange::new(0, kv_heads)];
    arm2_placement.sublayers.attention.kv_replicated = true;

    // Arm 3: ExpertOwned + ShardedAttention
    let mut arm3_placement =
        build_custom_placement(&solved, q_heads, kv_heads, ffn_intermediate, vocab, 0.5);
    arm3_placement.full_model_overlap_funded = false;
    arm3_placement.expert_placement = magnitude_cost_model::ExpertPlacement::ExpertOwned {
        expert_ranges,
        shared_owner,
    };

    let arms: [(&str, PlacementPlan); 3] = [
        ("Arm1(ReplicatedExperts+ShardedAttention)", arm1_placement),
        ("Arm2(ExpertOwned+ReplicatedAttention)", arm2_placement),
        ("Arm3(ExpertOwned+ShardedAttention)", arm3_placement),
    ];

    let arm0_pf64_routes = captures_to_routes_map(&arm0_pf64_captures);
    let arm0_pf64_weights = captures_to_weights_map(&arm0_pf64_captures);
    let arm0_dec_routes: Vec<std::collections::BTreeMap<usize, Vec<i32>>> = arm0_decode_captures
        .iter()
        .map(|caps| captures_to_routes_map(caps))
        .collect();
    let arm0_dec_weights: Vec<std::collections::BTreeMap<usize, Vec<f32>>> = arm0_decode_captures
        .iter()
        .map(|caps| captures_to_weights_map(caps))
        .collect();

    struct ArmDiagRow {
        label: &'static str,
        pf_base_kl: f64,
        pf_single_row_kl: Option<f64>,
        pf_first_layer_kl: Option<f64>,
        pf_all_routes_kl: Option<f64>,
        pf_all_rs_kl: Option<f64>,
        dec_base_max_kl: f64,
        dec_all_routes_max_kl: Option<f64>,
        dec_all_rs_max_kl: Option<f64>,
        tf_base_match: usize,
        tf_all_routes_match: Option<usize>,
        pf_first_div: Option<(usize, usize)>,
        pf_first_div_diffs: Option<(f32, f32, f32)>,
        pf_flips_set: usize,
        dec_first_div: Option<(usize, usize)>,
    }
    let mut diag_rows: Vec<ArmDiagRow> = Vec::with_capacity(arms.len());

    for &(label, ref placement) in &arms {
        let t_arm = Instant::now();
        eprintln!(
            "\n=== [{label}] full_model_overlap_funded={} | expert_placement={:?} | Q={:?} | KV={:?} | kv_repl={} | vocab={:?} ===",
            placement.full_model_overlap_funded,
            placement.expert_placement,
            placement.sublayers.attention.q_head_ranges,
            placement.sublayers.attention.kv_head_ranges,
            placement.sublayers.attention.kv_replicated,
            placement.sublayers.vocab.ranges,
        );

        let mut exec = load_sharded_mesh_executor(
            &resolved.manifest,
            Arc::clone(&package),
            placement,
            sym_devices.clone(),
            UnpreparedUnits::ServeDefaults,
            512,
        )
        .unwrap_or_else(|e| panic!("[{label}] load_sharded_mesh_executor failed: {e}"));

        for &(rank, ord, bytes, v_start, v_len) in &exec.rank_summaries() {
            let rp = &exec.shard_plan().ranks[rank];
            eprintln!(
                "  [{label}] rank={rank} cuda_ordinal={ord:?} weight_VRAM={:.2} GiB ({:.1}% of P=1) | Q={:?} KV={:?} kv_repl={} expert={:?} Vocab=[{}..{})",
                bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                100.0 * bytes as f64 / p1_weight_bytes as f64,
                rp.attention.q_heads,
                rp.attention.kv_heads,
                rp.attention.kv_replicated,
                rp.expert.as_ref().map(|e| (e.owned_experts, e.owns_shared)),
                v_start,
                v_start + v_len,
            );
        }

        exec.set_collective_wire_precision(seismic_collectives::CollectiveWirePrecision::ExactF32);

        // (a) Natural baseline (probe = None)
        let base_trace = try_run_p2_pf64_and_decode(&mut exec, &prompt_tokens, &p1_tokens, None, |_| None)
            .unwrap_or_else(|e| panic!("[{label}] baseline run failed: {e}"));
        let base_pf_kl = strict_kl_divergence(&p1_pf64_logits, &base_trace.pf64_logits);
        let base_pf_diff = slice_max_abs_diff(&p1_pf64_logits, &base_trace.pf64_logits);
        let base_dec_kls: Vec<f64> = base_trace
            .decode_logits
            .iter()
            .zip(&p1_decode_logits)
            .map(|(tl, p1)| strict_kl_divergence(p1, tl))
            .collect();
        let base_dec_max_kl = base_dec_kls.iter().copied().fold(0.0f64, f64::max);
        let base_tf_match = base_trace
            .tokens
            .iter()
            .zip(&p1_tokens)
            .filter(|(a, b)| a == b)
            .count();
        eprintln!(
            "  [{label}] BASELINE(probe=None): PF64_KL={base_pf_kl:.3e} diff={base_pf_diff:.3e} tok={} (P1={}) | dec0_KL={:.3e} | decode_0..15 max_KL={base_dec_max_kl:.3e} | tf_top1={base_tf_match}/{} | dec_kls={:?}",
            base_trace.tokens[0],
            p1_tokens[0],
            base_dec_kls.first().copied().unwrap_or(0.0),
            p1_tokens.len(),
            base_dec_kls.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>(),
        );

        // (b) Natural router capture (capture = true)
        let cap_cfg = RouterProbeConfig {
            capture: true,
            ..Default::default()
        };
        let cap_trace = try_run_p2_pf64_and_decode(
            &mut exec,
            &prompt_tokens,
            &p1_tokens,
            Some(cap_cfg.clone()),
            |_| Some(cap_cfg.clone()),
        )
        .unwrap_or_else(|e| panic!("[{label}] capture run failed: {e}"));
        let cap_pf_kl = strict_kl_divergence(&p1_pf64_logits, &cap_trace.pf64_logits);
        let cap_dec_max_kl = cap_trace
            .decode_logits
            .iter()
            .zip(&p1_decode_logits)
            .map(|(tl, p1)| strict_kl_divergence(p1, tl))
            .fold(0.0f64, f64::max);
        eprintln!(
            "  [{label}] PROBE SANITY(capture=true): PF64_KL={cap_pf_kl:.3e} (base={base_pf_kl:.3e}) | decode max_KL={cap_dec_max_kl:.3e} (base={base_dec_max_kl:.3e})"
        );

        let pf64_rep = inspect_step_captures(
            "PF64",
            label,
            &arm0_pf64_captures,
            &cap_trace.pf64_captures,
            true,
        );
        if pf64_rep.first_div.is_none() {
            eprintln!(
                "  [{label}] PF64: ZERO router differences across all {} layers (max pre_ffn_diff R0-P1={:.3e}, R1-P1={:.3e}, R0-R1={:.3e})",
                arm0_pf64_captures.len(),
                pf64_rep.max_pre_ffn_diff_r0_p1,
                pf64_rep.max_pre_ffn_diff_r1_p1,
                pf64_rep.max_pre_ffn_diff_r0_r1,
            );
        } else {
            eprintln!(
                "  [{label}] PF64 TOTALS: flips_ord(R0={}, R1={}) flips_set(R0={}, R1={}) R0!=R1(ord={}, set={}) max_pre_ffn_diff(R0-P1={:.3e}, R1-P1={:.3e}, R0-R1={:.3e})",
                pf64_rep.r0_ordered_flips,
                pf64_rep.r1_ordered_flips,
                pf64_rep.r0_set_flips,
                pf64_rep.r1_set_flips,
                pf64_rep.r0_vs_r1_ordered_diffs,
                pf64_rep.r0_vs_r1_set_diffs,
                pf64_rep.max_pre_ffn_diff_r0_p1,
                pf64_rep.max_pre_ffn_diff_r1_p1,
                pf64_rep.max_pre_ffn_diff_r0_r1,
            );
        }

        let mut first_dec_div: Option<(usize, FirstDivergingLoc)> = None;
        for step in 0..kl_decode_steps {
            let print_this = first_dec_div.is_none();
            let step_tag = format!("DEC{step}");
            let dec_rep = inspect_step_captures(
                &step_tag,
                label,
                &arm0_decode_captures[step],
                &cap_trace.decode_captures[step],
                false,
            );
            if first_dec_div.is_none() {
                if let Some(div) = &dec_rep.first_div {
                    let _ = inspect_step_captures(
                        &step_tag,
                        label,
                        &arm0_decode_captures[step],
                        &cap_trace.decode_captures[step],
                        print_this,
                    );
                    first_dec_div = Some((step, div.clone()));
                }
            }
            if dec_rep.r0_ordered_flips > 0 || dec_rep.r1_ordered_flips > 0 || dec_rep.r0_vs_r1_ordered_diffs > 0 {
                eprintln!(
                    "    [{label} DEC{step:02}] KL={:.3e} flips_ord(R0={}, R1={}) flips_set(R0={}, R1={}) R0!=R1(ord={}) pre_ffn_diff(R0-P1={:.3e}, R0-R1={:.3e})",
                    base_dec_kls[step],
                    dec_rep.r0_ordered_flips,
                    dec_rep.r1_ordered_flips,
                    dec_rep.r0_set_flips,
                    dec_rep.r1_set_flips,
                    dec_rep.r0_vs_r1_ordered_diffs,
                    dec_rep.max_pre_ffn_diff_r0_p1,
                    dec_rep.max_pre_ffn_diff_r0_r1,
                );
            }
        }
        if first_dec_div.is_none() {
            eprintln!("  [{label}] decode_0..15: ZERO router differences across all steps");
        }

        // (c) Frozen-input check at first diverging PF64 (layer, row) and decode (step, layer)
        if let Some(ref div) = pf64_rep.first_div {
            let canon_l = arm0_pf64_captures
                .iter()
                .find(|c| c.layer_index == div.layer_index)
                .expect("Arm0 PF64 layer present");
            let frozen_cfg = RouterProbeConfig {
                capture: true,
                override_ffn_input: Some((div.layer_index, canon_l.ranks[0].pre_ffn_residual.clone())),
                ..Default::default()
            };
            let (_, _, frozen_caps) =
                try_run_p2_pf64_only(&mut exec, &prompt_tokens, Some(frozen_cfg))
                    .unwrap_or_else(|e| panic!("[{label}] FROZEN INPUT PF64 failed: {e}"));
            inspect_frozen_input_layer("PF64", label, canon_l, &frozen_caps, div.row);
        }
        if let Some((step_div, ref div)) = first_dec_div {
            let canon_l = arm0_decode_captures[step_div]
                .iter()
                .find(|c| c.layer_index == div.layer_index)
                .expect("Arm0 decode layer present");
            let prompt_with_steps: Vec<u32> = p1_tokens[..=(step_div + 1)].to_vec();
            let override_buf = canon_l.ranks[0].pre_ffn_residual.clone();
            let frozen_dec_trace = try_run_p2_pf64_and_decode(
                &mut exec,
                &prompt_tokens,
                &prompt_with_steps,
                Some(RouterProbeConfig {
                    capture: true,
                    ..Default::default()
                }),
                |step| {
                    Some(RouterProbeConfig {
                        capture: true,
                        override_ffn_input: (step == step_div)
                            .then(|| (div.layer_index, override_buf.clone())),
                        ..Default::default()
                    })
                },
            )
            .unwrap_or_else(|e| panic!("[{label}] FROZEN INPUT DEC{step_div} failed: {e}"));
            inspect_frozen_input_layer(
                &format!("DEC{step_div}"),
                label,
                canon_l,
                &frozen_dec_trace.decode_captures[step_div],
                div.row,
            );
        }

        // (d) Canonical Route Freeze KL attribution: before -> after
        let mut pf_single_row_kl = None;
        let mut pf_first_layer_kl = None;
        if let Some(ref div) = pf64_rep.first_div {
            let l_idx = div.layer_index;
            let canon_l = arm0_pf64_captures
                .iter()
                .find(|c| c.layer_index == l_idx)
                .expect("Arm0 layer");
            let nat_l = cap_trace
                .pf64_captures
                .iter()
                .find(|c| c.layer_index == l_idx)
                .expect("Arm natural layer");
            let k = canon_l.selected;
            let mut spliced_routes = nat_l.ranks[0].routes.clone();
            let s = div.row * k;
            let e = s + k;
            spliced_routes[s..e].copy_from_slice(&canon_l.ranks[0].routes[s..e]);
            let single_row_cfg = RouterProbeConfig {
                force_routes_mask: RouterForceMask::Layers(vec![l_idx]),
                forced_routes: std::collections::BTreeMap::from([(l_idx, spliced_routes)]),
                ..Default::default()
            };
            let (logits, tok, _) =
                try_run_p2_pf64_only(&mut exec, &prompt_tokens, Some(single_row_cfg))
                    .unwrap_or_else(|e| panic!("[{label}] FREEZE single row failed: {e}"));
            let kl = strict_kl_divergence(&p1_pf64_logits, &logits);
            pf_single_row_kl = Some(kl);
            eprintln!(
                "  [{label}] FREEZE single (L={l_idx}, row={}) routes: PF64 KL {base_pf_kl:.3e} -> {kl:.3e} (ratio={:.3}) | tok={tok} (P1={})",
                div.row,
                if base_pf_kl > 0.0 { kl / base_pf_kl } else { 0.0 },
                p1_tokens[0],
            );

            let layer_cfg = RouterProbeConfig {
                force_routes_mask: RouterForceMask::Layers(vec![l_idx]),
                forced_routes: std::collections::BTreeMap::from([(
                    l_idx,
                    canon_l.ranks[0].routes.clone(),
                )]),
                ..Default::default()
            };
            let (logits, tok, _) =
                try_run_p2_pf64_only(&mut exec, &prompt_tokens, Some(layer_cfg))
                    .unwrap_or_else(|e| panic!("[{label}] FREEZE single layer failed: {e}"));
            let kl = strict_kl_divergence(&p1_pf64_logits, &logits);
            pf_first_layer_kl = Some(kl);
            eprintln!(
                "  [{label}] FREEZE layer L={l_idx} all-rows routes: PF64 KL {base_pf_kl:.3e} -> {kl:.3e} (ratio={:.3}) | tok={tok} (P1={})",
                if base_pf_kl > 0.0 { kl / base_pf_kl } else { 0.0 },
                p1_tokens[0],
            );
        }

        // All-layers canonical routes freeze (PF64 + decode_0..15)
        let pf64_routes_cfg = RouterProbeConfig {
            force_routes_mask: RouterForceMask::All,
            forced_routes: arm0_pf64_routes.clone(),
            ..Default::default()
        };
        let t_all_routes = try_run_p2_pf64_and_decode(
            &mut exec,
            &prompt_tokens,
            &p1_tokens,
            Some(pf64_routes_cfg),
            |step| {
                Some(RouterProbeConfig {
                    force_routes_mask: RouterForceMask::All,
                    forced_routes: arm0_dec_routes[step].clone(),
                    ..Default::default()
                })
            },
        )
        .unwrap_or_else(|e| panic!("[{label}] FREEZE ALL routes failed: {e}"));
        let (pf_all_routes_kl, dec_all_routes_max_kl, tf_all_routes_match) = {
            let pf_kl = strict_kl_divergence(&p1_pf64_logits, &t_all_routes.pf64_logits);
            let d_kls: Vec<f64> = t_all_routes
                .decode_logits
                .iter()
                .zip(&p1_decode_logits)
                .map(|(tl, p1)| strict_kl_divergence(p1, tl))
                .collect();
            let d_max = d_kls.iter().copied().fold(0.0f64, f64::max);
            let tf_m = t_all_routes
                .tokens
                .iter()
                .zip(&p1_tokens)
                .filter(|(a, b)| a == b)
                .count();
            eprintln!(
                "  [{label}] FREEZE ALL canonical routes: PF64 KL {base_pf_kl:.3e} -> {pf_kl:.3e} | decode max_KL {base_dec_max_kl:.3e} -> {d_max:.3e} | tf_top1 {base_tf_match}/{} -> {tf_m}/{} | dec_kls={:?}",
                p1_tokens.len(),
                p1_tokens.len(),
                d_kls.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>(),
            );
            (Some(pf_kl), Some(d_max), Some(tf_m))
        };

        // All-layers canonical routes + scores freeze (PF64 + decode_0..15)
        let pf64_rs_cfg = RouterProbeConfig {
            force_routes_mask: RouterForceMask::All,
            forced_routes: arm0_pf64_routes.clone(),
            force_scores_mask: RouterForceMask::All,
            forced_scores: arm0_pf64_weights.clone(),
            ..Default::default()
        };
        let t_all_rs = try_run_p2_pf64_and_decode(
            &mut exec,
            &prompt_tokens,
            &p1_tokens,
            Some(pf64_rs_cfg),
            |step| {
                Some(RouterProbeConfig {
                    force_routes_mask: RouterForceMask::All,
                    forced_routes: arm0_dec_routes[step].clone(),
                    force_scores_mask: RouterForceMask::All,
                    forced_scores: arm0_dec_weights[step].clone(),
                    ..Default::default()
                })
            },
        )
        .unwrap_or_else(|e| panic!("[{label}] FREEZE ALL routes+scores failed: {e}"));
        let (pf_all_rs_kl, dec_all_rs_max_kl) = {
            let pf_kl = strict_kl_divergence(&p1_pf64_logits, &t_all_rs.pf64_logits);
            let d_max = t_all_rs
                .decode_logits
                .iter()
                .zip(&p1_decode_logits)
                .map(|(tl, p1)| strict_kl_divergence(p1, tl))
                .fold(0.0f64, f64::max);
            let tf_m = t_all_rs
                .tokens
                .iter()
                .zip(&p1_tokens)
                .filter(|(a, b)| a == b)
                .count();
            eprintln!(
                "  [{label}] FREEZE ALL canonical routes+scores: PF64 KL {base_pf_kl:.3e} -> {pf_kl:.3e} | decode max_KL {base_dec_max_kl:.3e} -> {d_max:.3e} | tf_top1 {base_tf_match}/{} -> {tf_m}/{} | elapsed={:.2}s",
                p1_tokens.len(),
                p1_tokens.len(),
                t_arm.elapsed().as_secs_f64(),
            );
            (Some(pf_kl), Some(d_max))
        };

        exec.set_router_probe(None);
        diag_rows.push(ArmDiagRow {
            label,
            pf_base_kl: base_pf_kl,
            pf_single_row_kl,
            pf_first_layer_kl,
            pf_all_routes_kl,
            pf_all_rs_kl,
            dec_base_max_kl: base_dec_max_kl,
            dec_all_routes_max_kl,
            dec_all_rs_max_kl,
            tf_base_match: base_tf_match,
            tf_all_routes_match,
            pf_first_div: pf64_rep.first_div.as_ref().map(|d| (d.layer_index, d.row)),
            pf_first_div_diffs: pf64_rep
                .first_div
                .map(|d| (d.row_diff_r0_p1, d.row_diff_r1_p1, d.row_diff_r0_r1)),
            pf_flips_set: pf64_rep.r0_set_flips,
            dec_first_div: first_dec_div.map(|(st, d)| (st, d.layer_index)),
        });
    }

    let fmt_opt_kl = |v: Option<f64>| -> String {
        v.map_or_else(|| "n/a".to_string(), |x| format!("{x:.3e}"))
    };
    eprintln!(
        "\n=== MoE 2-GPU KL & CANONICAL ROUTE FREEZE SUMMARY (ExactF32 vs NativeP1, tokens={}) ===",
        p1_tokens.len()
    );
    eprintln!(
        "  {:<42} | PF64={:.3e} | decode_0..15 max_KL={:.3e} | tf_top1={}/{}",
        arm0_summary.0,
        arm0_summary.1,
        arm0_summary.2,
        arm0_summary.3,
        p1_tokens.len(),
    );
    for r in diag_rows {
        let div_diff_str = r.pf_first_div_diffs.map_or_else(
            || "n/a".to_string(),
            |(d0, d1, d01)| format!("({d0:.2e},{d1:.2e},{d01:.2e})"),
        );
        eprintln!(
            "  {:<42} | PF64: base={:.3e} -> 1row={} 1layer={} all_routes={} all_r+s={} (first_div={:?}, row_diff={div_diff_str}, set_flips={}) | decode_0..15: base={:.3e} -> all_routes={} all_r+s={} (first_div={:?}) | tf_top1={}/{}->{:?}",
            r.label,
            r.pf_base_kl,
            fmt_opt_kl(r.pf_single_row_kl),
            fmt_opt_kl(r.pf_first_layer_kl),
            fmt_opt_kl(r.pf_all_routes_kl),
            fmt_opt_kl(r.pf_all_rs_kl),
            r.pf_first_div,
            r.pf_flips_set,
            r.dec_base_max_kl,
            fmt_opt_kl(r.dec_all_routes_max_kl),
            fmt_opt_kl(r.dec_all_rs_max_kl),
            r.dec_first_div,
            r.tf_base_match,
            p1_tokens.len(),
            r.tf_all_routes_match,
        );
    }
}

/// Write a valid `qwen35moe` GGUF v3 file with exact Qwen3.6-35B-A3B geometry
/// (40 layers, 3:1 GatedDelta + Attention, 256 experts, top-8, F=512, S=512)
/// and real 2-bit `Q2_K` (`84 bytes / 256 elems`, `k_align = 256`) expert and
/// projection weights.
#[allow(clippy::too_many_arguments)]
fn write_synthetic_qwen36_moe_q2k_gguf(
    path: &std::path::Path,
    layers: u64,
    hidden: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    experts: u64,
    selected: u64,
    expert_inter: u64,
    shared_inter: u64,
    vocab: u64,
) -> std::io::Result<()> {
    use std::io::{BufWriter, Write};

    assert_eq!(hidden % 256, 0);
    assert_eq!(expert_inter % 256, 0);
    assert_eq!(shared_inter % 256, 0);

    let full_attn_interval = 4u64;
    let conv_kernel = 4u64;
    let ssm_groups = 16u64;
    let ssm_time_step_rank = 32u64;
    let ssm_state_size = 128u64;
    let ssm_inner_size = 4096u64;
    let ssm_qkv_channels = 2 * ssm_groups * ssm_state_size + ssm_inner_size;

    let q2k_bytes = |shape: &[u64]| -> u64 {
        let total_elems: u64 = shape.iter().product();
        assert_eq!(total_elems % 256, 0, "Q2_K tensor shape {shape:?} not multiple of 256");
        (total_elems / 256) * 84
    };
    let f32_bytes = |shape: &[u64]| -> u64 { shape.iter().product::<u64>() * 4 };

    // Tensor kinds: 0 = Q2_K, 1 = F32 ones (norms/biases), 2 = F32 small deterministic (routers/conv/a)
    let mut tensors: Vec<(String, Vec<u64>, u8, u64)> = Vec::new();
    let mut add = |name: String, shape: Vec<u64>, kind: u8| {
        let nbytes = if kind == 0 {
            q2k_bytes(&shape)
        } else {
            f32_bytes(&shape)
        };
        tensors.push((name, shape, kind, nbytes));
    };

    add("token_embd.weight".into(), vec![vocab, hidden], 0);
    add("output_norm.weight".into(), vec![hidden], 1);
    add("output.weight".into(), vec![vocab, hidden], 0);

    for l in 0..layers {
        add(format!("blk.{l}.attn_norm.weight"), vec![hidden], 1);
        add(format!("blk.{l}.post_attention_norm.weight"), vec![hidden], 1);
        if (l + 1) % full_attn_interval == 0 {
            add(
                format!("blk.{l}.attn_q.weight"),
                vec![2 * q_heads * head_dim, hidden],
                0,
            );
            add(
                format!("blk.{l}.attn_k.weight"),
                vec![kv_heads * head_dim, hidden],
                0,
            );
            add(
                format!("blk.{l}.attn_v.weight"),
                vec![kv_heads * head_dim, hidden],
                0,
            );
            add(format!("blk.{l}.attn_q_norm.weight"), vec![head_dim], 1);
            add(format!("blk.{l}.attn_k_norm.weight"), vec![head_dim], 1);
            add(
                format!("blk.{l}.attn_output.weight"),
                vec![hidden, q_heads * head_dim],
                0,
            );
        } else {
            add(
                format!("blk.{l}.attn_qkv.weight"),
                vec![ssm_qkv_channels, hidden],
                0,
            );
            add(
                format!("blk.{l}.attn_gate.weight"),
                vec![ssm_inner_size, hidden],
                0,
            );
            add(
                format!("blk.{l}.ssm_alpha.weight"),
                vec![ssm_time_step_rank, hidden],
                2,
            );
            add(
                format!("blk.{l}.ssm_beta.weight"),
                vec![ssm_time_step_rank, hidden],
                2,
            );
            add(
                format!("blk.{l}.ssm_conv1d.weight"),
                vec![ssm_qkv_channels, conv_kernel],
                2,
            );
            add(format!("blk.{l}.ssm_a"), vec![ssm_time_step_rank], 2);
            add(format!("blk.{l}.ssm_dt.bias"), vec![ssm_time_step_rank], 1);
            add(format!("blk.{l}.ssm_norm.weight"), vec![ssm_state_size], 1);
            add(
                format!("blk.{l}.ssm_out.weight"),
                vec![hidden, ssm_inner_size],
                0,
            );
        }
        // Routed MoE + sigmoid-gated shared expert
        add(format!("blk.{l}.ffn_gate_inp.weight"), vec![experts, hidden], 2);
        add(format!("blk.{l}.ffn_gate_inp_shexp.weight"), vec![hidden], 2);
        add(
            format!("blk.{l}.ffn_gate_exps.weight"),
            vec![experts, expert_inter, hidden],
            0,
        );
        add(
            format!("blk.{l}.ffn_up_exps.weight"),
            vec![experts, expert_inter, hidden],
            0,
        );
        add(
            format!("blk.{l}.ffn_down_exps.weight"),
            vec![experts, hidden, expert_inter],
            0,
        );
        add(
            format!("blk.{l}.ffn_gate_shexp.weight"),
            vec![shared_inter, hidden],
            0,
        );
        add(
            format!("blk.{l}.ffn_up_shexp.weight"),
            vec![shared_inter, hidden],
            0,
        );
        add(
            format!("blk.{l}.ffn_down_shexp.weight"),
            vec![hidden, shared_inter],
            0,
        );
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

    let kv_count = 30u64;
    let mut hdr = Vec::with_capacity(4 << 20);
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&kv_count.to_le_bytes());

    push_kv_str(&mut hdr, "general.architecture", "qwen35moe");
    push_kv_str(&mut hdr, "general.name", "synthetic-qwen36-35b-a3b-q2k");
    push_kv_u32(&mut hdr, "qwen35moe.block_count", layers as u32);
    push_kv_u32(&mut hdr, "qwen35moe.full_attention_interval", full_attn_interval as u32);
    push_kv_u32(&mut hdr, "qwen35moe.embedding_length", hidden as u32);
    push_kv_u32(&mut hdr, "qwen35moe.context_length", 4096);
    push_kv_u32(&mut hdr, "qwen35moe.attention.head_count", q_heads as u32);
    push_kv_u32(&mut hdr, "qwen35moe.attention.head_count_kv", kv_heads as u32);
    push_kv_u32(&mut hdr, "qwen35moe.attention.key_length", head_dim as u32);
    push_kv_u32(&mut hdr, "qwen35moe.attention.value_length", head_dim as u32);
    push_kv_u32(&mut hdr, "qwen35moe.rope.dimension_count", 64);
    push_kv_f32(&mut hdr, "qwen35moe.rope.freq_base", 10_000_000.0);
    push_kv_f32(&mut hdr, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_u32(&mut hdr, "qwen35moe.ssm.conv_kernel", conv_kernel as u32);
    push_kv_u32(&mut hdr, "qwen35moe.ssm.group_count", ssm_groups as u32);
    push_kv_u32(&mut hdr, "qwen35moe.ssm.time_step_rank", ssm_time_step_rank as u32);
    push_kv_u32(&mut hdr, "qwen35moe.ssm.state_size", ssm_state_size as u32);
    push_kv_u32(&mut hdr, "qwen35moe.ssm.inner_size", ssm_inner_size as u32);
    push_kv_u32(&mut hdr, "qwen35moe.expert_count", experts as u32);
    push_kv_u32(&mut hdr, "qwen35moe.expert_used_count", selected as u32);
    push_kv_u32(&mut hdr, "qwen35moe.expert_feed_forward_length", expert_inter as u32);
    push_kv_u32(
        &mut hdr,
        "qwen35moe.expert_shared_feed_forward_length",
        shared_inter as u32,
    );
    // rope.dimension_sections: [11, 11, 10, 0]
    push_str(&mut hdr, "qwen35moe.rope.dimension_sections");
    hdr.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    hdr.extend_from_slice(&4u32.to_le_bytes()); // UINT32
    hdr.extend_from_slice(&4u64.to_le_bytes());
    for s in [11u32, 11, 10, 0] {
        hdr.extend_from_slice(&s.to_le_bytes());
    }

    // Minimal GPT-2 byte-level vocabulary
    let mut alphabet: Vec<u8> = Vec::new();
    for b in 33u8..=126 {
        alphabet.push(b);
    }
    for b in 161u8..=172 {
        alphabet.push(b);
    }
    for b in 174u8..=255 {
        alphabet.push(b);
    }
    let mut codes: Vec<u32> = alphabet.iter().map(|&b| b as u32).collect();
    let mut next_code = 256u32;
    for b in 0u8..=255 {
        if !alphabet.contains(&b) {
            alphabet.push(b);
            codes.push(next_code);
            next_code += 1;
        }
    }
    let mut byte_pieces = vec![String::new(); 256];
    for (b, code) in alphabet.into_iter().zip(codes) {
        byte_pieces[b as usize] = char::from_u32(code).unwrap().to_string();
    }
    push_kv_str(&mut hdr, "tokenizer.ggml.model", "gpt2");
    push_kv_str(&mut hdr, "tokenizer.ggml.pre", "qwen35");
    push_str(&mut hdr, "tokenizer.ggml.tokens");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&vocab.to_le_bytes());
    for i in 0..vocab {
        if (i as usize) < 256 {
            push_str(&mut hdr, &byte_pieces[i as usize]);
        } else if i + 1 == vocab {
            push_str(&mut hdr, "<|eos|>");
        } else {
            push_str(&mut hdr, &format!("t{i}"));
        }
    }
    push_str(&mut hdr, "tokenizer.ggml.token_type");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&5u32.to_le_bytes());
    hdr.extend_from_slice(&vocab.to_le_bytes());
    for i in 0..vocab {
        let ty: i32 = if i + 1 == vocab { 3 } else { 1 };
        hdr.extend_from_slice(&ty.to_le_bytes());
    }
    push_str(&mut hdr, "tokenizer.ggml.merges");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
    push_kv_u32(&mut hdr, "tokenizer.ggml.eos_token_id", (vocab - 1) as u32);
    push_kv_str(&mut hdr, "tokenizer.chat_template", "{{ messages[0].content }}");

    let q2k_type = magnitude_artifacts::gguf::Encoding::Q2K.ggml_id();
    let f32_type = magnitude_artifacts::gguf::Encoding::F32.ggml_id();
    let mut offset = 0u64;
    for (name, shape, kind, nbytes) in &tensors {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &dim in shape.iter().rev() {
            hdr.extend_from_slice(&dim.to_le_bytes());
        }
        hdr.extend_from_slice(&(if *kind == 0 { q2k_type } else { f32_type }).to_le_bytes());
        hdr.extend_from_slice(&offset.to_le_bytes());
        offset = (offset + *nbytes).div_ceil(32) * 32;
    }
    let aligned_hdr = hdr.len().div_ceil(32) * 32;
    hdr.resize(aligned_hdr, 0);

    let file = std::fs::File::create(path)?;
    let mut w = BufWriter::with_capacity(8 << 20, file);
    w.write_all(&hdr)?;

    // Reusable 2048-block (172,032-byte) deterministic Q2_K pattern:
    // Each Q2_K block is 84 bytes: [16B scales][64B qs][2B fp16 d][2B fp16 dmin].
    // Use small well-conditioned d = 0x1800 (~2^-9 = 0.00195), dmin = 0x0000.
    let pattern_blocks = 2048usize;
    let mut q2k_pattern = vec![0u8; pattern_blocks * 84];
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    for blk in 0..pattern_blocks {
        let base = blk * 84;
        for b in 0..16 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            // low 4 bits = scale (1..=3), high 4 bits = min (0)
            q2k_pattern[base + b] = ((rng >> 56) as u8 & 0x03).max(1);
        }
        for b in 16..80 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            q2k_pattern[base + b] = (rng >> 56) as u8;
        }
        // d = 0x1800 (~0.00195), dmin = 0x0000
        q2k_pattern[base + 80] = 0x00;
        q2k_pattern[base + 81] = 0x18;
        q2k_pattern[base + 82] = 0x00;
        q2k_pattern[base + 83] = 0x00;
    }

    // Reusable 64K-element F32 patterns
    let f32_ones: Vec<u8> = (0..16384).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let mut f32_small = Vec::with_capacity(65536 * 4);
    for _ in 0..65536 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = (((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 0.02;
        f32_small.extend_from_slice(&v.to_le_bytes());
    }
    let pad_zeros = [0u8; 32];

    for (_, _, kind, nbytes) in &tensors {
        let mut remaining = *nbytes as usize;
        let src: &[u8] = match kind {
            0 => &q2k_pattern,
            1 => &f32_ones,
            _ => &f32_small,
        };
        while remaining > 0 {
            let chunk = remaining.min(src.len());
            w.write_all(&src[..chunk])?;
            remaining -= chunk;
        }
        let rem = (*nbytes % 32) as usize;
        if rem != 0 {
            w.write_all(&pad_zeros[..32 - rem])?;
        }
    }
    w.flush()?;
    Ok(())
}

/// Wave 9B Milestone 1: Exact Qwen3.6-35B-A3B (`qwen35moe`, 40L, 3:1 GatedDelta +
/// Attention, 256 experts, top-8, F=512, S=512, 2-bit `Q2_K`) `P = 1` vs `P = 2`
/// resident MoE proof on 2x RTX 5090.
#[test]
fn synthetic_qwen36_35b_a3b_q2k_2gpu_e2e() {
    let require_multi_gpu = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    let Some(sym_devices) = open_cuda_devices(false) else {
        if require_multi_gpu {
            panic!("MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but < 2 CUDA GPUs are available");
        }
        eprintln!("SKIP synthetic_qwen36_35b_a3b_q2k_2gpu_e2e: < 2 CUDA GPUs available");
        return;
    };

    let layers = 40u64;
    let hidden = 2048u64;
    let q_heads = 16u64;
    let kv_heads = 2u64;
    let head_dim = 256u64;
    let experts = 256u64;
    let selected = 8u64;
    let expert_inter = 512u64;
    let shared_inter = 512u64;
    let vocab = 32768u64;

    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-qwen36-35b-a3b-q2k-{}.gguf",
        std::process::id()
    ));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(gguf_path.clone());

    let t_gen = Instant::now();
    write_synthetic_qwen36_moe_q2k_gguf(
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        experts,
        selected,
        expert_inter,
        shared_inter,
        vocab,
    )
    .expect("generate Qwen3.6-35B-A3B Q2_K GGUF");
    let file_gb = std::fs::metadata(&gguf_path).unwrap().len() as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "\n=== WAVE 9B QWEN3.6-35B-A3B Q2_K RESIDENT MoE PROOF ({file_gb:.2} GiB generated in {:.2}s; L={layers}, D={hidden}, H_q={q_heads}, H_kv={kv_heads}, head_dim={head_dim}, E={experts}, K={selected}, F={expert_inter}, S={shared_inter}, V={vocab}) ===",
        t_gen.elapsed().as_secs_f64()
    );

    // Reuse the exact same P=1 vs P=2 runner directly without mutating process env.
    drop(sym_devices);
    run_moe_2gpu_p1_vs_p2(&gguf_path);
}

/// Finding 1 GPU proof (`mgrpvc` + `m7d2ht`): Teacher-forced full logits for
/// EVERY row of BOTH halves A (`0..64`) and B (`64..128`) PLUS follow-up decode
/// on a nonzero-position fragmented continuation (`position = 37`, multiple
/// non-contiguous physical KV spans) using the 2-microbatch pipelined prefill
/// path, verified against a 1-token-at-a-time teacher-forced reference.
#[test]
fn pipelined_prefill_fragmented_continuation_all_rows_and_decode_e2e() {
    let require_multi_gpu = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    let Some(devices) = open_cuda_devices(false) else {
        if require_multi_gpu {
            panic!("MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but < 2 CUDA GPUs are available");
        }
        eprintln!("SKIP pipelined_prefill_fragmented_continuation_all_rows_and_decode_e2e: < 2 CUDA GPUs");
        return;
    };

    let layers = 2u64;
    let hidden = 512u64;
    let q_heads = 8u64;
    let kv_heads = 2u64;
    let head_dim = 64u64;
    let ffn_intermediate = 1024u64;
    let vocab = 1024u64;

    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-pipelined-frag-proof-{}.gguf",
        std::process::id()
    ));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(gguf_path.clone());

    write_synthetic_llama_q4k_gguf(
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        ffn_intermediate,
        vocab,
    )
    .expect("generate small Llama Q4_K GGUF");

    let limits = ServiceLimits {
        prefill: magnitude_scheduler::PrefillAllowance::Explicit(128),
        decode_tokens: 16,
        decode_share: 0.5,
        locality_seconds: 1.0,
        conversations: std::num::NonZeroUsize::new(2).unwrap(),
    };
    let weight_bound = std::env::var("MAGNITUDE_WEIGHT_BOUND_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|mib| magnitude_executor::WeightBound::Room(mib << 20));
    let resolved = EngineConfiguration {
        package: PackageOptions::single(gguf_path.clone(), ProjectorSelection::Disabled, None),
        model: ModelPolicy {
            draft_policy: None,
            method: ModelMethod::Plain,
            mtp_proposals: None,
            kv_codec: Some(KvCodec::Dense),
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound,
            record_routes: false,
        },
        context_tokens: Some(512),
        image_cells: None,
        service: limits,
        path: ExecutionPath::Native,
        device: DeviceRequest::Automatic,
        kernel_cache: resolve_test_kernel_cache(weight_bound),
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .expect("resolve small Llama GGUF manifest");

    settle_mesh_load_measurements(&resolved.manifest, &devices, "FragPrefill");

    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
            .expect("open small Llama package"),
    );
    let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
    let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
    let geom = ModelGeometry::dense(
        hidden,
        ffn_intermediate,
        kv_heads,
        q_heads,
        layers,
        vocab,
        0.5625,
        head_dim,
    );
    let solved = solve_placement(&PlacementInput::two_device(
        [rtx5090.clone(), rtx5090],
        link,
        geom,
        2 << 30,
        WorkloadPrior::default(),
    ))
    .expect("solve 2-GPU placement");
    let sym_placement =
        build_custom_placement(&solved, q_heads, kv_heads, ffn_intermediate, vocab, 0.5);

    let mut exec = load_sharded_mesh_executor(
        &resolved.manifest,
        Arc::clone(&package),
        &sym_placement,
        devices,
        UnpreparedUnits::ServeDefaults,
        512,
    )
    .expect("load P=2 ShardedMeshExecutor");

    // Deterministic prefix (37 tokens = 17 + 20) + continuation (128 tokens = 64 A + 64 B).
    let prefix: Vec<i32> = (0..37).map(|i| ((i * 31 + 7) % (vocab as usize)) as i32).collect();
    let other_prompt: Vec<i32> = (0..23)
        .map(|i| ((i * 53 + 11) % (vocab as usize)) as i32)
        .collect();
    let continuation: Vec<i32> = (0..128)
        .map(|i| ((i * 71 + 19) % (vocab as usize)) as i32)
        .collect();

    // 1. Reference: 1-token-at-a-time teacher forcing across the entire prefix
    //    + 128-token continuation + 4 follow-up decode steps.
    let mut ref_seq = exec.create_sequence().unwrap();
    for &tok in &prefix {
        let (next, _) = exec.step_tokens(ref_seq, &[tok], false).unwrap();
        ref_seq = next;
    }
    let mut ref_cont_logits: Vec<Vec<f32>> = Vec::with_capacity(continuation.len());
    let mut ref_last_tok = 0u32;
    for &tok in &continuation {
        let (next, out) = exec.step_tokens(ref_seq, &[tok], true).unwrap();
        ref_seq = next;
        ref_last_tok = out.argmax_token;
        ref_cont_logits.push(out.full_logits.unwrap());
    }
    let mut ref_dec_logits: Vec<Vec<f32>> = Vec::with_capacity(4);
    let mut ref_dec_toks: Vec<u32> = Vec::with_capacity(4);
    let mut cur_tok = ref_last_tok;
    for _ in 0..4 {
        let (next, out) = exec.step_tokens(ref_seq, &[cur_tok as i32], true).unwrap();
        ref_seq = next;
        cur_tok = out.argmax_token;
        ref_dec_toks.push(cur_tok);
        ref_dec_logits.push(out.full_logits.unwrap());
    }
    exec.release_sequence(ref_seq).unwrap();

    // 2. Fragmented nonzero-position continuation via 2-microbatch pipelined
    //    prefill (`M = 128` -> half A = 64, half B = 64) by interleaving a
    //    second sequence between prefix chunks so physical KV pages fragment.
    //    Pass 2a exercises ordinary serving readout (`collect_full_logits=false`)
    //    on the prefix chunks, pipelined prefill, AND follow-up decode.
    {
        let seq_a = exec.create_sequence().unwrap();
        let seq_b = exec.create_sequence().unwrap();
        let (seq_a, _) = exec.step_tokens(seq_a, &prefix[..17], false).unwrap();
        let (seq_b, _) = exec.step_tokens(seq_b, &other_prompt, false).unwrap();
        let (seq_a, _) = exec.step_tokens(seq_a, &prefix[17..], false).unwrap();
        assert_eq!(seq_a.position(), 37);

        let (mut seq_a, pf_out) = exec.step_tokens(seq_a, &continuation, false).unwrap();
        assert_eq!(
            pf_out.argmax_token,
            argmax_token(&ref_cont_logits[127]),
            "serving-mode pipelined prefill last-token argmax mismatch"
        );
        let mut dec_tok = pf_out.argmax_token;
        let mut serving_dec_toks = Vec::with_capacity(4);
        for _ in 0..4 {
            let (next, out) = exec.step_tokens(seq_a, &[dec_tok as i32], false).unwrap();
            seq_a = next;
            dec_tok = out.argmax_token;
            serving_dec_toks.push(dec_tok);
        }
        assert_eq!(
            serving_dec_toks, ref_dec_toks,
            "serving-mode follow-up decode tokens diverged"
        );
        exec.release_sequence(seq_a).unwrap();
        exec.release_sequence(seq_b).unwrap();
    }

    //    Pass 2b exercises `collect_full_logits=true` across EVERY row of BOTH
    //    halves A (0..64) and B (64..128) plus follow-up decode on the exact
    //    same fragmented nonzero-position continuation.
    let seq_a = exec.create_sequence().unwrap();
    let seq_b = exec.create_sequence().unwrap();
    let (seq_a, _) = exec.step_tokens(seq_a, &prefix[..17], false).unwrap();
    let (seq_b, _) = exec.step_tokens(seq_b, &other_prompt, false).unwrap();
    let (seq_a, _) = exec.step_tokens(seq_a, &prefix[17..], false).unwrap();
    assert_eq!(seq_a.position(), 37);

    let (mut seq_a, pipe_all_logits) = match exec.step_tokens_all_row_logits(seq_a, &continuation) {
        Ok(v) => v,
        Err((_, e)) => panic!("pipelined prefill all-row logits failed: {e}"),
    };
    assert_eq!(pipe_all_logits.len(), 128);

    let mut max_kl_half_a = 0.0f64;
    let mut max_kl_half_b = 0.0f64;
    for row in 0..128 {
        let kl = strict_kl_divergence(&ref_cont_logits[row], &pipe_all_logits[row]);
        if row < 64 {
            max_kl_half_a = max_kl_half_a.max(kl);
        } else {
            max_kl_half_b = max_kl_half_b.max(kl);
        }
        assert!(
            kl < 1e-4,
            "pipelined fragmented continuation row {row} (half {}) KL {kl:.3e} >= 1e-4",
            if row < 64 { "A" } else { "B" }
        );
        assert_eq!(
            argmax_token(&pipe_all_logits[row]),
            argmax_token(&ref_cont_logits[row]),
            "pipelined fragmented continuation row {row} argmax mismatch"
        );
    }

    // 3. Follow-up decode (4 steps) reading the KV written by both halves A & B.
    let mut dec_tok = argmax_token(&pipe_all_logits[127]);
    let mut max_kl_dec = 0.0f64;
    let mut pipe_dec_toks = Vec::with_capacity(4);
    for step in 0..4 {
        let (next, out) = exec.step_tokens(seq_a, &[dec_tok as i32], true).unwrap();
        seq_a = next;
        let kl = strict_kl_divergence(&ref_dec_logits[step], out.full_logits.as_ref().unwrap());
        max_kl_dec = max_kl_dec.max(kl);
        assert!(
            kl < 1e-4,
            "pipelined follow-up decode step {step} KL {kl:.3e} >= 1e-4"
        );
        dec_tok = out.argmax_token;
        pipe_dec_toks.push(dec_tok);
    }
    assert_eq!(pipe_dec_toks, ref_dec_toks, "follow-up decode tokens diverged");

    exec.release_sequence(seq_a).unwrap();
    exec.release_sequence(seq_b).unwrap();
    eprintln!(
        "PASS pipelined_prefill_fragmented_continuation_all_rows_and_decode_e2e: \
         pos=37 M=128 (64A+64B) max_kl_A={max_kl_half_a:.3e} max_kl_B={max_kl_half_b:.3e} max_kl_decode={max_kl_dec:.3e}"
    );
}

/// Finding 2 GPU proof (`mgrpvc`): Fault injection on 2-microbatch pipelined
/// prefill covering (a) fenced & unfenced failure after first-rank issue and
/// (b) failure on drain, verifying quarantine retains leases/banks/staging and
/// prevents reuse.
#[test]
fn pipelined_prefill_fault_injection_quarantine_e2e() {
    use magnitude_executor::PipelinedPrefillFault;

    let require_multi_gpu = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    let Some(_) = open_cuda_devices(false) else {
        if require_multi_gpu {
            panic!("MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but < 2 CUDA GPUs are available");
        }
        eprintln!("SKIP pipelined_prefill_fault_injection_quarantine_e2e: < 2 CUDA GPUs");
        return;
    };

    let layers = 2u64;
    let hidden = 512u64;
    let q_heads = 8u64;
    let kv_heads = 2u64;
    let head_dim = 64u64;
    let ffn_intermediate = 1024u64;
    let vocab = 1024u64;

    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-pipelined-fault-proof-{}.gguf",
        std::process::id()
    ));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(gguf_path.clone());

    write_synthetic_llama_q4k_gguf(
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        ffn_intermediate,
        vocab,
    )
    .expect("generate small Llama Q4_K GGUF");

    let build_exec = || {
        let devices = open_cuda_devices(false).expect("2 CUDA GPUs");
        let limits = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(128),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let resolved = EngineConfiguration {
            package: PackageOptions::single(gguf_path.clone(), ProjectorSelection::Disabled, None),
            model: ModelPolicy {
                draft_policy: None,
                method: ModelMethod::Plain,
                mtp_proposals: None,
                kv_codec: Some(KvCodec::Dense),
                lookahead: false,
                exported_logits_rows: 1,
                numerical_profile: None,
                weight_bound: None,
                record_routes: false,
            },
            context_tokens: Some(256),
            image_cells: None,
            service: limits,
            path: ExecutionPath::Native,
            device: DeviceRequest::Automatic,
            kernel_cache: resolve_test_kernel_cache(None),
            release: ReleaseRate::of_machine(None),
        }
        .resolve()
        .expect("resolve manifest");
        settle_mesh_load_measurements(&resolved.manifest, &devices, "FragFault");
        let package = Arc::new(
            magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
                .expect("open package"),
        );
        let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
        let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
        let geom = ModelGeometry::dense(
            hidden,
            ffn_intermediate,
            kv_heads,
            q_heads,
            layers,
            vocab,
            0.5625,
            head_dim,
        );
        let solved = solve_placement(&PlacementInput::two_device(
            [rtx5090.clone(), rtx5090],
            link,
            geom,
            2 << 30,
            WorkloadPrior::default(),
        ))
        .expect("solve placement");
        let mut sym_placement =
            build_custom_placement(&solved, q_heads, kv_heads, ffn_intermediate, vocab, 0.5);
        if std::env::var_os("MAGNITUDE_TEST_SHARD_RECURRENT").is_some() {
            if let Some(delta) = resolved
                .manifest
                .definition
                .decoder
                .blocks
                .iter()
                .flat_map(|b| b.sublayers.iter())
                .find_map(|s| match &s.op {
                    magnitude_family_contracts::Operator::GatedDelta(d) => Some(d),
                    _ => None,
                })
            {
                let tiled = matches!(
                    delta.head_mapping,
                    magnitude_family_contracts::RecurrentHeadMapping::Tiled
                );
                if let Some(ranges) = magnitude_cost_model::partition_recurrent_heads(
                    delta.key_heads,
                    delta.value_heads,
                    delta.width,
                    tiled,
                    &[1, 1],
                    magnitude_executor::mesh::UNIVERSAL_K_ALIGN,
                ) {
                    sym_placement.recurrent_mixers =
                        magnitude_cost_model::RecurrentPlacement::Sharded { ranges };
                }
            }
        }
        load_sharded_mesh_executor(
            &resolved.manifest,
            package,
            &sym_placement,
            devices,
            UnpreparedUnits::ServeDefaults,
            256,
        )
        .expect("load executor")
    };

    let prompt: Vec<i32> = (0..128).map(|i| ((i * 17 + 3) % (vocab as usize)) as i32).collect();

    // (a) Failure after first-rank issue:
    //     1. Fenced (`unfenced: false`): drains rank 0's compute & CE streams
    //        cleanly and allows recovery without quarantine.
    //     2. Unfenced (`unfenced: true`): permanently quarantines executor &
    //        collective staging, retains leases/banks, and refuses reuse.
    {
        let mut exec = build_exec();
        let seq = exec.create_sequence().unwrap();
        exec.inject_pipelined_prefill_fault(PipelinedPrefillFault::AfterFirstRankIssue {
            unfenced: false,
        });
        let (seq_back, err) = match exec.step_tokens_recoverable(seq, &prompt, false) {
            Ok(_) => panic!("fenced after-first-rank-issue fault must return Err"),
            Err(v) => v,
        };
        assert!(err.contains("unfenced=false"), "unexpected err: {err}");
        assert!(!exec.is_quarantined());
        assert!(!exec.is_pipelined_prefill_quarantined());
        // Recovery succeeds cleanly after fenced drain.
        let (seq_ok, _) = exec
            .step_tokens(seq_back, &prompt, false)
            .expect("recovery after fenced drain must succeed");
        exec.release_sequence(seq_ok).unwrap();

        let seq2 = exec.create_sequence().unwrap();
        exec.inject_pipelined_prefill_fault(PipelinedPrefillFault::AfterFirstRankIssue {
            unfenced: true,
        });
        let (seq_back2, err2) = match exec.step_tokens_recoverable(seq2, &prompt, false) {
            Ok(_) => panic!("unfenced after-first-rank-issue fault must return Err"),
            Err(v) => v,
        };
        assert!(err2.contains("unfenced=true"), "unexpected err: {err2}");
        assert!(exec.is_quarantined());
        assert!(exec.is_pipelined_prefill_quarantined());
        let (_, reuse_err) = match exec.step_tokens_recoverable(seq_back2, &prompt, false) {
            Ok(_) => panic!("subsequent step after unfenced quarantine must be refused"),
            Err(v) => v,
        };
        assert!(reuse_err.contains("quarantined"), "unexpected err: {reuse_err}");
    }

    // (b) Failure on drain: permanently quarantines executor & collective
    //     staging, retains leases/banks/staging, and refuses reuse.
    {
        let mut exec = build_exec();
        let seq = exec.create_sequence().unwrap();
        exec.inject_pipelined_prefill_fault(PipelinedPrefillFault::OnDrain);
        let (seq_back, err) = match exec.step_tokens_recoverable(seq, &prompt, false) {
            Ok(_) => panic!("drain failure must return Err"),
            Err(v) => v,
        };
        assert!(err.contains("drain"), "unexpected err: {err}");
        assert!(exec.is_quarantined());
        assert!(exec.is_pipelined_prefill_quarantined());
        let (_, reuse_err) = match exec.step_tokens_recoverable(seq_back, &prompt, false) {
            Ok(_) => panic!("subsequent step after drain quarantine must be refused"),
            Err(v) => v,
        };
        assert!(reuse_err.contains("quarantined"), "unexpected err: {reuse_err}");
    }

    // (c) All-row readout recoverable failure on bank B row 5 after rank 0 issue:
    //     drains rank 0 cleanly, discards dirty banks (`out_row_buf = 5`), and
    //     the very next ordinary same-shape request rebuilds clean banks and
    //     matches clean full logits (selecting the last row, NOT row 5!).
    {
        let mut exec = build_exec();
        let seq_clean = exec.create_sequence().unwrap();
        let (seq_clean, clean_out) = exec.step_tokens(seq_clean, &prompt, true).unwrap();
        let clean_logits = clean_out.full_logits.expect("clean full logits");
        let clean_argmax = clean_out.argmax_token;
        exec.release_sequence(seq_clean).unwrap();

        let seq = exec.create_sequence().unwrap();
        exec.inject_pipelined_prefill_fault(
            PipelinedPrefillFault::AllRowReadoutAfterFirstRankIssue {
                bank_b: true,
                row_idx: 5,
                unfenced: false,
            },
        );
        let (seq_back, err) = match exec.step_tokens_all_row_logits(seq, &prompt) {
            Ok(_) => panic!("recoverable all-row readout fault must return Err"),
            Err(v) => v,
        };
        exec.release_sequence(seq_back).unwrap();
        assert!(err.contains("all-row readout fault"), "unexpected err: {err}");
        assert!(!exec.is_quarantined(), "recoverable all-row readout fault must not quarantine");

        // Next ordinary same-shape request must match clean logits & argmax.
        let seq_retry = exec.create_sequence().unwrap();
        let (seq_retry, retry_out) = exec.step_tokens(seq_retry, &prompt, true).unwrap();
        let retry_logits = retry_out.full_logits.expect("retry full logits");
        let kl = strict_kl_divergence(&clean_logits, &retry_logits);
        assert_eq!(
            retry_out.argmax_token, clean_argmax,
            "ordinary retry after row-5 all-row readout fault selected wrong row"
        );
        assert!(kl < 1e-6, "ordinary retry logits diverged after row-5 fault: KL={kl:.3e}");
        exec.release_sequence(seq_retry).unwrap();
    }

    // (d) All-row readout unfenced failure on bank B row 5 after rank 0 issue:
    //     permanently quarantines executor without hanging or recycling.
    {
        let mut exec = build_exec();
        let seq = exec.create_sequence().unwrap();
        exec.inject_pipelined_prefill_fault(
            PipelinedPrefillFault::AllRowReadoutAfterFirstRankIssue {
                bank_b: true,
                row_idx: 5,
                unfenced: true,
            },
        );
        let (_seq_back, err) = match exec.step_tokens_all_row_logits(seq, &prompt) {
            Ok(_) => panic!("unfenced all-row readout fault must return Err"),
            Err(v) => v,
        };
        assert!(err.contains("all-row readout fault"), "unexpected err: {err}");
        assert!(exec.is_quarantined(), "unfenced all-row readout fault must quarantine");
        assert!(exec.is_pipelined_prefill_quarantined());
    }

    eprintln!("PASS pipelined_prefill_fault_injection_quarantine_e2e");
}

/// Write a valid synthetic `inkling2` GGUF v3 file exercising
/// `ResidualForm::BlockAttention`, `OutputForm::BlockCommit` + `Residual`,
/// `BlockAttentionQueries::{Partial, Single, SplitQkv}`, `attention_rel_bias`,
/// `causal_short_conv`, `GeneralRouted` (`ffn_gate_up_exps` + `exp_probs_b.bias`),
/// and `ExitNorm::BlockAttention`.
#[allow(clippy::too_many_arguments)]
fn write_synthetic_inkling2_gguf(
    path: &std::path::Path,
    layers: u64,
    hidden: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    experts: u64,
    selected: u64,
    expert_inter: u64,
    vocab: u64,
) -> std::io::Result<()> {
    use std::io::{BufWriter, Write};

    assert_eq!(hidden % 256, 0);
    assert_eq!(expert_inter % 256, 0);
    let conv_k = 4u64;
    let d_rel = 16u64;
    let sliding_window = 64u64;
    let rel_extent = 128u64;
    let block_size = 2u64;

    let q4k_bytes = |shape: &[u64]| -> u64 {
        let total: u64 = shape.iter().product();
        assert_eq!(total % 256, 0, "Q4_K shape {shape:?} not multiple of 256");
        (total / 256) * 144
    };
    let f32_bytes = |shape: &[u64]| -> u64 { shape.iter().product::<u64>() * 4 };

    // kind: 0 = Q4_K, 1 = F32 ones, 2 = F32 small deterministic
    let mut tensors: Vec<(String, Vec<u64>, u8, u64)> = Vec::new();
    let mut add = |name: String, shape: Vec<u64>, kind: u8| {
        let nbytes = if kind == 0 { q4k_bytes(&shape) } else { f32_bytes(&shape) };
        tensors.push((name, shape, kind, nbytes));
    };

    add("token_embd.weight".into(), vec![vocab, hidden], 0);
    add("token_embd_norm.weight".into(), vec![hidden], 1);
    add("output.weight".into(), vec![vocab, hidden], 0);
    add("output_norm.weight".into(), vec![hidden], 1);
    add("output_res_query.weight".into(), vec![hidden], 2);

    let is_swa: Vec<bool> = (0..layers).map(|l| l % 2 == 0).collect();
    for l in 0..layers {
        let p = format!("blk.{l}.");
        let swa = is_swa[l as usize];
        let extent = if swa { sliding_window } else { rel_extent };
        if l > 0 {
            if swa {
                add(format!("{p}attn_res_query.weight"), vec![hidden], 2);
            } else {
                add(format!("{p}attn_res_query.weight"), vec![3, hidden], 2);
            }
        }
        if swa {
            add(format!("{p}attn_norm.weight"), vec![hidden], 1);
        } else {
            add(format!("{p}attn_q_inp_norm.weight"), vec![hidden], 1);
            add(format!("{p}attn_k_inp_norm.weight"), vec![hidden], 1);
            add(format!("{p}attn_v_inp_norm.weight"), vec![hidden], 1);
        }
        add(format!("{p}attn_q.weight"), vec![q_heads * head_dim, hidden], 0);
        add(format!("{p}attn_k.weight"), vec![kv_heads * head_dim, hidden], 0);
        add(format!("{p}attn_v.weight"), vec![kv_heads * head_dim, hidden], 0);
        add(format!("{p}attn_output.weight"), vec![hidden, q_heads * head_dim], 0);
        add(format!("{p}attn_gate.weight"), vec![q_heads * head_dim, hidden], 0);
        add(format!("{p}attn_q_clip.weight"), vec![q_heads, head_dim], 1);
        add(format!("{p}attn_sink_proj.weight"), vec![q_heads, hidden], 2);
        add(format!("{p}attn_rel.weight"), vec![q_heads * d_rel, hidden], 2);
        add(format!("{p}attn_rel_bias.weight"), vec![extent, d_rel], 2);
        add(format!("{p}attn_rel_clip.weight"), vec![q_heads, d_rel], 1);
        if !swa {
            add(format!("{p}attn_k_conv_proj.weight"), vec![kv_heads * conv_k, hidden], 2);
            add(format!("{p}attn_v_conv_proj.weight"), vec![kv_heads * conv_k, hidden], 2);
        }
        add(format!("{p}attn_k_conv.weight"), vec![kv_heads * head_dim, conv_k], 2);
        add(format!("{p}attn_v_conv.weight"), vec![kv_heads * head_dim, conv_k], 2);
        add(format!("{p}attn_post_conv.weight"), vec![hidden, conv_k], 2);
        add(format!("{p}ffn_post_conv.weight"), vec![hidden, conv_k], 2);
        add(format!("{p}ffn_res_query.weight"), vec![hidden], 2);
        add(format!("{p}ffn_norm.weight"), vec![hidden], 1);
        add(format!("{p}ffn_gate_inp.weight"), vec![experts, hidden], 2);
        add(format!("{p}exp_probs_b.bias"), vec![experts], 2);
        add(
            format!("{p}ffn_gate_up_exps.weight"),
            vec![experts, 2 * expert_inter, hidden],
            0,
        );
        add(
            format!("{p}ffn_down_exps.weight"),
            vec![experts, hidden, expert_inter],
            0,
        );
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
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&7u32.to_le_bytes()); // BOOL
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            buf.push(u8::from(b));
        }
    };
    let push_kv_str_arr = |buf: &mut Vec<u8>, k: &str, vals: &[String]| {
        push_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            push_str(buf, v);
        }
    };

    let kv_count = 34u64;
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&kv_count.to_le_bytes());

    push_kv_str(&mut hdr, "general.architecture", "inkling2");
    push_kv_str(&mut hdr, "general.name", "synthetic-inkling2-mini-fixture");
    push_kv_u32(&mut hdr, "inkling2.block_count", layers as u32);
    push_kv_u32(&mut hdr, "inkling2.embedding_length", hidden as u32);
    push_kv_u32(&mut hdr, "inkling2.context_length", 1024);
    push_kv_u32(&mut hdr, "inkling2.attention.head_count", q_heads as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.head_count_kv", kv_heads as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.key_length", head_dim as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.value_length", head_dim as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.sliding_window", sliding_window as u32);
    push_kv_bool_arr(&mut hdr, "inkling2.attention.sliding_window_pattern", &is_swa);
    push_kv_f32(&mut hdr, "inkling2.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_f32(&mut hdr, "inkling2.attention.qk_clip", 100.0);
    push_kv_u32(&mut hdr, "inkling2.attn_res.block_size", block_size as u32);
    push_kv_u32(&mut hdr, "inkling2.shortconv.l_cache", conv_k as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.relative_length", d_rel as u32);
    push_kv_u32(&mut hdr, "inkling2.attention.relative_extent", rel_extent as u32);
    push_kv_f32(&mut hdr, "inkling2.attention.relative_clip", 100.0);
    push_kv_u32(&mut hdr, "inkling2.attention.log_scale_floor", 32);
    push_kv_f32(&mut hdr, "inkling2.attention.log_scale_alpha", 0.0);
    push_kv_u32(&mut hdr, "inkling2.vocab_size", vocab as u32);
    push_kv_u32(&mut hdr, "inkling2.vocab_size_unpadded", vocab as u32);
    push_kv_u32(&mut hdr, "inkling2.expert_count", experts as u32);
    push_kv_u32(&mut hdr, "inkling2.expert_used_count", selected as u32);
    push_kv_u32(&mut hdr, "inkling2.expert_feed_forward_length", expert_inter as u32);
    push_kv_f32(&mut hdr, "inkling2.activation.situ_beta", 5.0);
    push_kv_f32(&mut hdr, "inkling2.activation.situ_linear_beta", 5.0);
    let mut alphabet: Vec<u8> = (b'!'..=b'~').chain(0xa1u8..=0xacu8).chain(0xaeu8..=0xffu8).collect();
    let mut codes: Vec<u32> = alphabet.iter().map(|&b| b as u32).collect();
    let mut extra = 0u32;
    for b in 0u8..=255u8 {
        if !alphabet.contains(&b) {
            alphabet.push(b);
            codes.push(256 + extra);
            extra += 1;
        }
    }
    let mut byte_pieces = vec![String::new(); 256];
    for (b, code) in alphabet.into_iter().zip(codes) {
        byte_pieces[b as usize] = char::from_u32(code).unwrap().to_string();
    }
    let tok_strings: Vec<String> = (0..vocab)
        .map(|i| {
            if (i as usize) < 256 {
                byte_pieces[i as usize].clone()
            } else if i + 1 == vocab {
                "<|eos|>".to_string()
            } else {
                format!("t{i}")
            }
        })
        .collect();
    push_kv_str(&mut hdr, "tokenizer.ggml.model", "gpt2");
    push_kv_str(&mut hdr, "tokenizer.ggml.pre", "qwen35");
    push_kv_str_arr(&mut hdr, "tokenizer.ggml.tokens", &tok_strings);
    push_str(&mut hdr, "tokenizer.ggml.token_type");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&5u32.to_le_bytes());
    hdr.extend_from_slice(&vocab.to_le_bytes());
    for i in 0..vocab {
        let ty: i32 = if i + 1 == vocab { 3 } else { 1 };
        hdr.extend_from_slice(&ty.to_le_bytes());
    }
    push_str(&mut hdr, "tokenizer.ggml.merges");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
    push_kv_u32(&mut hdr, "tokenizer.ggml.eos_token_id", (vocab - 1) as u32);
    push_kv_str(&mut hdr, "tokenizer.chat_template", "{{ messages[0].content }}");

    let mut cur_offset = 0u64;
    for (name, shape, kind, nbytes) in &tensors {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &d in shape.iter().rev() {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        let ggml_type: u32 = match *kind {
            0 => 12, // Q4_K
            3 => 30, // BF16
            _ => 0,  // F32
        }; // Q4_K = 12, F32 = 0
        hdr.extend_from_slice(&ggml_type.to_le_bytes());
        hdr.extend_from_slice(&cur_offset.to_le_bytes());
        cur_offset += nbytes.next_multiple_of(32);
    }
    let pad = hdr.len().next_multiple_of(32) - hdr.len();
    hdr.resize(hdr.len() + pad, 0);

    let file = std::fs::File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(&hdr)?;

    let mut q4k_block = [0u8; 144];
    q4k_block[0..2].copy_from_slice(&0x2400u16.to_le_bytes()); // d = 1/64 in f16
    q4k_block[2..4].copy_from_slice(&0x0000u16.to_le_bytes());
    for b in &mut q4k_block[4..16] {
        *b = 0x11;
    }
    for (idx, b) in q4k_block[16..144].iter_mut().enumerate() {
        *b = ((idx * 37 + 13) & 0x77) as u8;
    }

    for (t_idx, (_, shape, kind, nbytes)) in tensors.iter().enumerate() {
        let mut written = 0u64;
        if *kind == 0 {
            let nblocks = nbytes / 144;
            for b in 0..nblocks {
                q4k_block[16] = ((t_idx as u64 + b * 7) & 0x77) as u8;
                w.write_all(&q4k_block)?;
                written += 144;
            }
        } else if *kind == 1 {
            let elems: u64 = shape.iter().product();
            for _ in 0..elems {
                w.write_all(&1.0f32.to_le_bytes())?;
                written += 4;
            }
        } else if *kind == 3 {
            let elems: u64 = shape.iter().product();
            for i in 0..elems {
                let v = (((t_idx as u64 * 31 + i * 17) % 19) as f32 - 9.0) * 0.01;
                let bf16 = (v.to_bits() >> 16) as u16;
                w.write_all(&bf16.to_le_bytes())?;
                written += 2;
            }
        } else {
            let elems: u64 = shape.iter().product();
            for i in 0..elems {
                let v = (((t_idx as u64 * 31 + i * 17) % 19) as f32 - 9.0) * 0.01;
                w.write_all(&v.to_le_bytes())?;
                written += 4;
            }
        }
        let align_pad = (written.next_multiple_of(32) - written) as usize;
        if align_pad > 0 {
            w.write_all(&vec![0u8; align_pad])?;
        }
    }
    w.flush()?;
    Ok(())
}

/// Write a valid synthetic `deepseek41` GGUF v3 file exercising
/// `ResidualForm::HyperConnections` (`S = 4` Sinkhorn streams),
/// `Operator::NGramInput` (Engram on layer 1), MLA (`QueryProjection::LowRank`,
/// `kv_heads = 1`, `OutputProjection::GroupedLowRank`), and `GeneralRouted`
/// (`SqrtSoftplus` + ungated `shared` expert).
#[allow(clippy::too_many_arguments)]
fn write_synthetic_deepseek41_gguf(
    path: &std::path::Path,
    layers: u64,
    hidden: u64,
    q_heads: u64,
    head_dim: u64,
    query_rank: u64,
    groups: u64,
    output_rank: u64,
    experts: u64,
    selected: u64,
    expert_inter: u64,
    streams: u64,
    vocab: u64,
) -> std::io::Result<()> {
    use std::io::{BufWriter, Write};

    assert_eq!(hidden % 256, 0);
    assert_eq!(expert_inter % 256, 0);
    assert_eq!((groups * output_rank) % 256, 0);

    let q4k_bytes = |shape: &[u64]| -> u64 {
        let total: u64 = shape.iter().product();
        assert_eq!(total % 256, 0, "Q4_K shape {shape:?} not multiple of 256");
        (total / 256) * 144
    };
    let f32_bytes = |shape: &[u64]| -> u64 { shape.iter().product::<u64>() * 4 };
    let bf16_bytes = |shape: &[u64]| -> u64 { shape.iter().product::<u64>() * 2 };

    let mut tensors: Vec<(String, Vec<u64>, u8, u64)> = Vec::new();
    let mut add = |name: String, shape: Vec<u64>, kind: u8| {
        let nbytes = match kind {
            0 => q4k_bytes(&shape),
            3 => bf16_bytes(&shape),
            _ => f32_bytes(&shape),
        };
        tensors.push((name, shape, kind, nbytes));
    };

    let engram_width = 256u64;
    let engram_table_rows = 256u64;
    let engram_heads = 2u64; // context=2 (orders 2), heads_per_order=2 -> 2 heads

    add("token_embd.weight".into(), vec![vocab, hidden], 0);
    add("output.weight".into(), vec![vocab, hidden], 0);
    add("output_norm.weight".into(), vec![hidden], 1);
    add("per_layer_token_embd.weight".into(), vec![engram_table_rows, engram_width], 0);

    let mixes = (2 + streams) * streams;
    let wide = streams * hidden;
    let q_rows = q_heads * head_dim;
    let o_cols_per_group = q_rows / groups;
    let o_ranks = groups * output_rank;

    for l in 0..layers {
        let p = format!("blk.{l}.");
        for site in ["attn", "ffn"] {
            add(format!("{p}hc_{site}_fn.weight"), vec![mixes, wide], 2);
            add(format!("{p}hc_{site}_base.weight"), vec![mixes], 2);
            add(format!("{p}hc_{site}_scale.weight"), vec![3], 2);
        }
        add(format!("{p}attn_norm.weight"), vec![hidden], 1);
        add(format!("{p}ffn_norm.weight"), vec![hidden], 1);
        add(format!("{p}attn_q_a.weight"), vec![query_rank, hidden], 0);
        add(format!("{p}attn_q_a_norm.weight"), vec![query_rank], 1);
        add(format!("{p}attn_q_b.weight"), vec![q_rows, query_rank], 0);
        add(format!("{p}attn_kv.weight"), vec![head_dim, hidden], 0);
        add(format!("{p}attn_kv_a_norm.weight"), vec![head_dim], 1);
        add(format!("{p}attn_sinks.weight"), vec![q_heads], 2);
        add(format!("{p}attn_output_a.weight"), vec![o_ranks, o_cols_per_group], 0);
        add(format!("{p}attn_output_b.weight"), vec![hidden, o_ranks], 0);

        add(format!("{p}ffn_gate_inp.weight"), vec![experts, hidden], 2);
        add(format!("{p}exp_probs_b.bias"), vec![experts], 2);
        add(format!("{p}exp_probs_b_vl.bias"), vec![experts], 2);
        add(format!("{p}ffn_gate_exps.weight"), vec![experts, expert_inter, hidden], 0);
        add(format!("{p}ffn_up_exps.weight"), vec![experts, expert_inter, hidden], 0);
        add(format!("{p}ffn_down_exps.weight"), vec![experts, hidden, expert_inter], 0);
        add(format!("{p}ffn_gate_shexp.weight"), vec![expert_inter, hidden], 0);
        add(format!("{p}ffn_up_shexp.weight"), vec![expert_inter, hidden], 0);
        add(format!("{p}ffn_down_shexp.weight"), vec![hidden, expert_inter], 0);
    }
    // Engram on layer 1 (attached as trailing sublayer of block 0).
    add(
        "blk.1.engram_kv.weight".into(),
        vec![(streams + 1) * hidden, engram_heads * engram_width],
        2,
    );
    add("blk.1.engram_gate.weight".into(), vec![streams, hidden], 2);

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
    let push_kv_bool = |buf: &mut Vec<u8>, k: &str, v: bool| {
        push_str(buf, k);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(v));
    };
    let push_kv_u32_arr = |buf: &mut Vec<u8>, k: &str, vals: &[u32]| {
        push_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };
    let push_kv_u64_arr = |buf: &mut Vec<u8>, k: &str, vals: &[u64]| {
        push_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&10u32.to_le_bytes()); // UINT64
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };
    let push_kv_str_arr = |buf: &mut Vec<u8>, k: &str, vals: &[String]| {
        push_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            push_str(buf, v);
        }
    };

    let compress_ratios = vec![0u32; layers as usize];
    let token_map: Vec<u32> = (0..vocab as u32).collect();

    let kv_count = 40u64;
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&kv_count.to_le_bytes());

    push_kv_str(&mut hdr, "general.architecture", "deepseek41");
    push_kv_str(&mut hdr, "general.name", "synthetic-deepseek41-fixture");
    push_kv_u32(&mut hdr, "deepseek41.block_count", layers as u32);
    push_kv_u32(&mut hdr, "deepseek41.embedding_length", hidden as u32);
    push_kv_u32(&mut hdr, "deepseek41.context_length", 1024);
    push_kv_u32(&mut hdr, "deepseek41.attention.head_count", q_heads as u32);
    push_kv_u32(&mut hdr, "deepseek41.attention.head_count_kv", 1);
    push_kv_u32(&mut hdr, "deepseek41.attention.key_length", head_dim as u32);
    push_kv_u32(&mut hdr, "deepseek41.attention.value_length", head_dim as u32);
    push_kv_u32(&mut hdr, "deepseek41.attention.q_lora_rank", query_rank as u32);
    push_kv_u32(&mut hdr, "deepseek41.attention.sliding_window", 128);
    push_kv_u32(&mut hdr, "deepseek41.attention.indexer.head_count", 4);
    push_kv_u32(&mut hdr, "deepseek41.attention.indexer.key_length", 64);
    push_kv_u32(&mut hdr, "deepseek41.attention.indexer.top_k", 16);
    push_kv_u32(&mut hdr, "deepseek41.attention.output_group_count", groups as u32);
    push_kv_u32(&mut hdr, "deepseek41.attention.output_lora_rank", output_rank as u32);
    push_kv_f32(&mut hdr, "deepseek41.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_u32_arr(&mut hdr, "deepseek41.attention.compress_ratios", &compress_ratios);
    push_kv_u32(&mut hdr, "deepseek41.rope.dimension_count", 64);
    push_kv_f32(&mut hdr, "deepseek41.rope.freq_base", 10000.0);
    push_kv_u32(&mut hdr, "deepseek41.expert_count", experts as u32);
    push_kv_u32(&mut hdr, "deepseek41.expert_used_count", selected as u32);
    push_kv_u32(&mut hdr, "deepseek41.expert_feed_forward_length", expert_inter as u32);
    push_kv_u32(&mut hdr, "deepseek41.expert_shared_count", 1);
    push_kv_u32(&mut hdr, "deepseek41.expert_gating_func", 4); // SQRT_SOFTPLUS
    push_kv_bool(&mut hdr, "deepseek41.expert_weights_norm", true);
    push_kv_f32(&mut hdr, "deepseek41.expert_weights_scale", 1.0);
    push_kv_u32(&mut hdr, "deepseek41.hash_layer_count", 0);
    push_kv_f32(&mut hdr, "deepseek41.swiglu_clamp_exp", 0.0);
    push_kv_f32(&mut hdr, "deepseek41.swiglu_clamp_shexp", 0.0);
    push_kv_u32(&mut hdr, "deepseek41.hyper_connection.count", streams as u32);
    push_kv_u32(&mut hdr, "deepseek41.hyper_connection.sinkhorn_iterations", 4);
    push_kv_f32(&mut hdr, "deepseek41.hyper_connection.epsilon", 1e-6);
    push_kv_u32_arr(&mut hdr, "deepseek41.ple.layers", &[1]);
    push_kv_u32(&mut hdr, "deepseek41.embedding_length_per_layer_input", engram_width as u32);
    push_kv_u32(&mut hdr, "deepseek41.ple.ngram_size", 2);
    push_kv_u32(&mut hdr, "deepseek41.ple.heads_per_ngram", 2);
    push_kv_u64_arr(&mut hdr, "deepseek41.ple.layer_multipliers", &[131, 257]);
    push_kv_u64_arr(&mut hdr, "deepseek41.ple.head_vocab_sizes", &[128, 128]);
    push_kv_u64_arr(&mut hdr, "deepseek41.ple.head_offsets", &[0, 128]);
    push_kv_u32_arr(&mut hdr, "deepseek41.engram.token_map", &token_map);
    push_kv_u32(&mut hdr, "deepseek41.engram.pad_token_id", 1);
    let mut alphabet: Vec<u8> = (b'!'..=b'~').chain(0xa1u8..=0xacu8).chain(0xaeu8..=0xffu8).collect();
    let mut codes: Vec<u32> = alphabet.iter().map(|&b| b as u32).collect();
    let mut extra = 0u32;
    for b in 0u8..=255u8 {
        if !alphabet.contains(&b) {
            alphabet.push(b);
            codes.push(256 + extra);
            extra += 1;
        }
    }
    let mut byte_pieces = vec![String::new(); 256];
    for (b, code) in alphabet.into_iter().zip(codes) {
        byte_pieces[b as usize] = char::from_u32(code).unwrap().to_string();
    }
    let tok_strings: Vec<String> = (0..vocab)
        .map(|i| {
            if (i as usize) < 256 {
                byte_pieces[i as usize].clone()
            } else if i + 1 == vocab {
                "<|eos|>".to_string()
            } else {
                format!("t{i}")
            }
        })
        .collect();
    push_kv_str(&mut hdr, "tokenizer.ggml.model", "gpt2");
    push_kv_str(&mut hdr, "tokenizer.ggml.pre", "qwen35");
    push_kv_str_arr(&mut hdr, "tokenizer.ggml.tokens", &tok_strings);
    push_str(&mut hdr, "tokenizer.ggml.token_type");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&5u32.to_le_bytes());
    hdr.extend_from_slice(&vocab.to_le_bytes());
    for i in 0..vocab {
        let ty: i32 = if i + 1 == vocab { 3 } else { 1 };
        hdr.extend_from_slice(&ty.to_le_bytes());
    }
    push_str(&mut hdr, "tokenizer.ggml.merges");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
    push_kv_u32(&mut hdr, "tokenizer.ggml.eos_token_id", (vocab - 1) as u32);
    push_kv_str(&mut hdr, "tokenizer.chat_template", "{{ messages[0].content }}");
    hdr[16..24].copy_from_slice(&49u64.to_le_bytes());

    let mut cur_offset = 0u64;
    for (name, shape, kind, nbytes) in &tensors {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &d in shape.iter().rev() {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        let ggml_type: u32 = match *kind {
            0 => 12, // Q4_K
            3 => 30, // BF16
            _ => 0,  // F32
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

    let mut q4k_block = [0u8; 144];
    q4k_block[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
    q4k_block[2..4].copy_from_slice(&0x0000u16.to_le_bytes());
    for b in &mut q4k_block[4..16] {
        *b = 0x11;
    }
    for (idx, b) in q4k_block[16..144].iter_mut().enumerate() {
        *b = ((idx * 37 + 13) & 0x77) as u8;
    }

    for (t_idx, (_, shape, kind, nbytes)) in tensors.iter().enumerate() {
        let mut written = 0u64;
        if *kind == 0 {
            let nblocks = nbytes / 144;
            for b in 0..nblocks {
                q4k_block[16] = ((t_idx as u64 + b * 7) & 0x77) as u8;
                w.write_all(&q4k_block)?;
                written += 144;
            }
        } else if *kind == 1 {
            let elems: u64 = shape.iter().product();
            for _ in 0..elems {
                w.write_all(&1.0f32.to_le_bytes())?;
                written += 4;
            }
        } else if *kind == 3 {
            let elems: u64 = shape.iter().product();
            for i in 0..elems {
                let v = (((t_idx as u64 * 31 + i * 17) % 19) as f32 - 9.0) * 0.01;
                let bf16 = (v.to_bits() >> 16) as u16;
                w.write_all(&bf16.to_le_bytes())?;
                written += 2;
            }
        } else {
            let elems: u64 = shape.iter().product();
            for i in 0..elems {
                let v = (((t_idx as u64 * 31 + i * 17) % 19) as f32 - 9.0) * 0.01;
                w.write_all(&v.to_le_bytes())?;
                written += 4;
            }
        }
        let align_pad = (written.next_multiple_of(32) - written) as usize;
        if align_pad > 0 {
            w.write_all(&vec![0u8; align_pad])?;
        }
    }
    w.flush()?;
    Ok(())
}

/// Shared P=1 vs P=2 parity + throughput + VRAM harness for synthetic geometry
/// fixtures (`inkling2`, `deepseek41`, `ergo`, and constrained-VRAM streamed
/// `MeshExpertBank` MoE).
#[allow(clippy::too_many_arguments)]
fn run_synthetic_2gpu_parity_and_bench(
    label: &str,
    gguf_path: &std::path::Path,
    layers: u64,
    hidden: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    ffn_intermediate: u64,
    vocab: u64,
    weight_bound: Option<magnitude_executor::WeightBound>,
    require_streamed_misses: bool,
) {
    run_synthetic_2gpu_parity_and_bench_with_experts(
        label,
        gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        ffn_intermediate,
        vocab,
        weight_bound,
        require_streamed_misses,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_synthetic_2gpu_parity_and_bench_with_experts(
    label: &str,
    gguf_path: &std::path::Path,
    layers: u64,
    hidden: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    ffn_intermediate: u64,
    vocab: u64,
    weight_bound: Option<magnitude_executor::WeightBound>,
    require_streamed_misses: bool,
    resident_expert_owned_count: Option<u64>,
) {
    let require_multi_gpu = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    let Some(devices) = open_cuda_devices(false) else {
        if require_multi_gpu {
            panic!("MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but < 2 CUDA GPUs are available");
        }
        eprintln!("SKIP {label}: < 2 CUDA GPUs");
        return;
    };

    let kernel_cache = resolve_test_kernel_cache(weight_bound);

    let limits = ServiceLimits {
        prefill: magnitude_scheduler::PrefillAllowance::Explicit(128),
        decode_tokens: 32,
        decode_share: 0.5,
        locality_seconds: 1.0,
        conversations: std::num::NonZeroUsize::MIN,
    };
    let resolved = EngineConfiguration {
        package: PackageOptions::single(gguf_path.to_path_buf(), ProjectorSelection::Disabled, None),
        model: ModelPolicy {
            draft_policy: None,
            method: ModelMethod::Plain,
            mtp_proposals: None,
            kv_codec: Some(KvCodec::Dense),
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound,
            record_routes: false,
        },
        context_tokens: Some(512),
        image_cells: None,
        service: limits,
        path: ExecutionPath::Native,
        device: DeviceRequest::Automatic,
        kernel_cache,
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .expect("resolve synthetic manifest");

    settle_mesh_load_measurements(&resolved.manifest, &devices, label);

    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
            .expect("open synthetic package"),
    );

    let prompt_tokens: Vec<i32> = (0..64)
        .map(|i| ((i * 19 + 5) % (vocab as usize)) as i32)
        .collect();
    let kl_decode_steps = 16usize;
    let warmup_steps = 4usize;
    let bench_decode_steps = if require_streamed_misses { 32usize } else { 16usize };

    // 1. P = 1 reference on GPU 0 (unconstrained resident reference for exact parity)
    let (p1_weight_bytes, p1_prefill_logits, p1_decode_logits, p1_tokens, p1_pf_tps, p1_dec_tps) = {
        let mut p1_manifest = resolved.manifest.clone();
        p1_manifest.model.weight_bound = None;
        p1_manifest.device = DeviceRequest::Selector(devices[0].info().selector());
        let (mut domain, mut bindings, plan) =
            build_native_domain(&p1_manifest, Arc::clone(&package))
                .expect("build P=1 native domain");
        let p1_weight_bytes: u64 = plan.bytes().target_weights;
        let token_ids: Vec<TokenId> = prompt_tokens.iter().map(|&t| TokenId(t as u32)).collect();

        let extract_logits = |outcome: &Outcome| -> Vec<f32> {
            match outcome {
                Outcome::Forward { rows, .. } => rows
                    .last()
                    .and_then(|r| r.logits.as_ref())
                    .expect("P=1 logits")
                    .read_to_host()
                    .expect("read P=1 logits"),
                other => panic!("unexpected P=1 outcome: {other:?}"),
            }
        };
        let extract_selected = |outcome: &Outcome| -> u32 {
            match outcome {
                Outcome::Forward { rows, .. } => match rows.last().and_then(|r| r.selected) {
                    Some(Selected::Token(tok)) => tok.0,
                    other => panic!("expected Selected::Token, got {other:?}"),
                },
                other => panic!("unexpected P=1 outcome: {other:?}"),
            }
        };

        let req1 = RequestId(200);
        let prep1 = PreparedModelInput::from_text_coordinates(
            TokenPlan::new(
                token_ids.clone(),
                InputLayout::new(token_ids.len(), vec![]).unwrap(),
            )
            .unwrap(),
            (0..token_ids.len()).map(|r| [r as i32; 3]).collect(),
        )
        .unwrap();
        domain.install_input(req1, prep1).unwrap();
        domain.open_served(&mut bindings, req1, None).unwrap();

        let prefill_op = Operation::Forward {
            request: req1,
            position: 0,
            tokens: token_ids.clone(),
            kind: WorkKind::Prefill,
            conditioning: None,
            demand: Demand::SELECT | Demand::LOGITS,
            select: vec![SelectSpec {
                sampling: Sampling::Greedy,
                seed: 0,
                position: token_ids.len() - 1,
                domain: 0,
                mask: None,
                shaping: Shaping::default(),
                history: None,
            }],
            committed: token_ids.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let ReservedResources::Target(res) = domain
            .reserve(&mut bindings, std::slice::from_ref(&prefill_op))
            .unwrap()
            .into_resources()
        else {
            panic!("expected target reservation");
        };
        let flight = domain
            .submit_target(bindings, std::slice::from_ref(&prefill_op), res)
            .unwrap_or_else(|e| panic!("submit P=1 prefill failed: {:?}", e.error()));
        let (mut done, b_back) = domain.finish_target(flight).unwrap();
        bindings = b_back;
        let pending = done.pop().unwrap();
        let p1_prefill_logits = extract_logits(pending.outcome());
        let mut cur_tok = argmax_token(&p1_prefill_logits);
        let mut p1_tokens = vec![cur_tok];
        let mut p1_decode_logits = Vec::with_capacity(kl_decode_steps);
        domain
            .reconcile(pending, PhysicalDecision::rows(prompt_tokens.len()))
            .unwrap();

        for step in 0..kl_decode_steps {
            let op = Operation::Forward {
                request: req1,
                position: prompt_tokens.len() + step,
                tokens: vec![TokenId(cur_tok)],
                kind: WorkKind::Decode,
                conditioning: None,
                demand: Demand::SELECT | Demand::LOGITS,
                select: vec![SelectSpec {
                    sampling: Sampling::Greedy,
                    seed: 0,
                    position: 0,
                    domain: 0,
                    mask: None,
                    shaping: Shaping::default(),
                    history: None,
                }],
                committed: 1,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&op))
                .unwrap()
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&op), res)
                .unwrap_or_else(|e| panic!("submit P=1 KL decode failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).unwrap();
            bindings = b_back;
            let pending = done.pop().unwrap();
            let logits = extract_logits(pending.outcome());
            cur_tok = argmax_token(&logits);
            p1_tokens.push(cur_tok);
            p1_decode_logits.push(logits);
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        }
        domain.close(req1).unwrap();

        // Timed P=1 prefill + decode
        let req2 = RequestId(201);
        let prep2 = PreparedModelInput::from_text_coordinates(
            TokenPlan::new(
                token_ids.clone(),
                InputLayout::new(token_ids.len(), vec![]).unwrap(),
            )
            .unwrap(),
            (0..token_ids.len()).map(|r| [r as i32; 3]).collect(),
        )
        .unwrap();
        domain.install_input(req2, prep2).unwrap();
        domain.open_served(&mut bindings, req2, None).unwrap();
        let pf_sel_op = Operation::Forward {
            request: req2,
            position: 0,
            tokens: token_ids.clone(),
            kind: WorkKind::Prefill,
            conditioning: None,
            demand: Demand::SELECT,
            select: vec![SelectSpec {
                sampling: Sampling::Greedy,
                seed: 0,
                position: token_ids.len() - 1,
                domain: 0,
                mask: None,
                shaping: Shaping::default(),
                history: None,
            }],
            committed: token_ids.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let t_pf = Instant::now();
        let ReservedResources::Target(res) = domain
            .reserve(&mut bindings, std::slice::from_ref(&pf_sel_op))
            .unwrap()
            .into_resources()
        else {
            panic!("expected target reservation");
        };
        let flight = domain
            .submit_target(bindings, std::slice::from_ref(&pf_sel_op), res)
            .unwrap_or_else(|e| panic!("submit P=1 timed prefill failed: {:?}", e.error()));
        let (mut done, b_back) = domain.finish_target(flight).unwrap();
        bindings = b_back;
        let pending = done.pop().unwrap();
        let mut tok = extract_selected(pending.outcome());
        domain
            .reconcile(pending, PhysicalDecision::rows(prompt_tokens.len()))
            .unwrap();
        let p1_pf_tps = prompt_tokens.len() as f64 / t_pf.elapsed().as_secs_f64();

        let mut t_dec = Instant::now();
        for step in 0..(warmup_steps + bench_decode_steps) {
            if step == warmup_steps {
                t_dec = Instant::now();
            }
            let op = Operation::Forward {
                request: req2,
                position: prompt_tokens.len() + step,
                tokens: vec![TokenId(tok)],
                kind: WorkKind::Decode,
                conditioning: None,
                demand: Demand::SELECT,
                select: vec![SelectSpec {
                    sampling: Sampling::Greedy,
                    seed: 0,
                    position: 0,
                    domain: 0,
                    mask: None,
                    shaping: Shaping::default(),
                    history: None,
                }],
                committed: 1,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&op))
                .unwrap()
                .into_resources()
            else {
                panic!("expected target reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&op), res)
                .unwrap_or_else(|e| panic!("submit P=1 timed decode failed: {:?}", e.error()));
            let (mut done, b_back) = domain.finish_target(flight).unwrap();
            bindings = b_back;
            let pending = done.pop().unwrap();
            tok = extract_selected(pending.outcome());
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        }
        let p1_dec_tps = bench_decode_steps as f64 / t_dec.elapsed().as_secs_f64();
        domain.close(req2).unwrap();
        (
            p1_weight_bytes,
            p1_prefill_logits,
            p1_decode_logits,
            p1_tokens,
            p1_pf_tps,
            p1_dec_tps,
        )
    };

    eprintln!("[{label}] P=1 reference complete (prefill={p1_pf_tps:.1} tok/s, decode={p1_dec_tps:.1} tok/s); loading P=2...");

    // 2. P = 2 ShardedMeshExecutor on [GPU0, GPU1]
    let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
    let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
    let geom = ModelGeometry::dense(
        hidden,
        ffn_intermediate,
        kv_heads,
        q_heads,
        layers,
        vocab,
        0.5625,
        head_dim,
    );
    let solved = solve_placement(&PlacementInput::two_device(
        [rtx5090.clone(), rtx5090],
        link,
        geom,
        2 << 30,
        WorkloadPrior::default(),
    ))
    .expect("solve 2-GPU placement");
    let mut sym_placement =
        build_custom_placement(&solved, q_heads, kv_heads, ffn_intermediate, vocab, 0.5);
    if let Some(experts) = resident_expert_owned_count.filter(|_| weight_bound.is_none()) {
        let mid = experts / 2;
        sym_placement.expert_placement = magnitude_cost_model::ExpertPlacement::ExpertOwned {
            expert_ranges: vec![IndexRange::new(0, mid), IndexRange::new(mid, experts)],
            shared_owner: Some(0),
        };
    }

    let mut exec = load_sharded_mesh_executor(
        &resolved.manifest,
        Arc::clone(&package),
        &sym_placement,
        devices,
        UnpreparedUnits::ServeDefaults,
        512,
    )
    .expect("load P=2 ShardedMeshExecutor");
    exec.set_collective_wire_precision(seismic_collectives::CollectiveWirePrecision::ExactF32);

    for &(rank, ord, bytes, v_start, v_len) in &exec.rank_summaries() {
        eprintln!(
            "[{label} P=2] rank={rank} cuda={ord:?} weight_VRAM={:.2} MiB ({:.1}% of P=1 {:.2} MiB) | vocab=[{}..{})",
            bytes as f64 / (1024.0 * 1024.0),
            100.0 * bytes as f64 / p1_weight_bytes.max(1) as f64,
            p1_weight_bytes as f64 / (1024.0 * 1024.0),
            v_start,
            v_start + v_len,
        );
    }

    let seq = exec.create_sequence().unwrap();
    let (mut seq, pf_out) = exec.step_tokens(seq, &prompt_tokens, true).unwrap();
    let mut max_kl = strict_kl_divergence(&p1_prefill_logits, pf_out.full_logits.as_ref().unwrap());
    let mut cur_tok = pf_out.argmax_token;
    let mut p2_tokens = vec![cur_tok];
    for step in 0..kl_decode_steps {
        let (next_seq, out) = exec.step_tokens(seq, &[cur_tok as i32], true).unwrap();
        seq = next_seq;
        let kl = strict_kl_divergence(&p1_decode_logits[step], out.full_logits.as_ref().unwrap());
        max_kl = max_kl.max(kl);
        cur_tok = out.argmax_token;
        p2_tokens.push(cur_tok);
    }
    exec.release_sequence(seq).unwrap();

    // Timed P=2 prefill + decode
    let bseq = exec.create_sequence().unwrap();
    let t_pf = Instant::now();
    let (mut bseq, pf_b) = exec.step_tokens(bseq, &prompt_tokens, false).unwrap();
    let p2_pf_tps = prompt_tokens.len() as f64 / t_pf.elapsed().as_secs_f64();
    let mut tok = pf_b.argmax_token;
    let mut t_dec = Instant::now();
    for step in 0..(warmup_steps + bench_decode_steps) {
        if step == warmup_steps {
            t_dec = Instant::now();
        }
        let (next_seq, out) = exec.step_tokens(bseq, &[tok as i32], false).unwrap();
        bseq = next_seq;
        tok = out.argmax_token;
    }
    let p2_dec_tps = bench_decode_steps as f64 / t_dec.elapsed().as_secs_f64();
    exec.release_sequence(bseq).unwrap();

    if require_streamed_misses {
        // Trigger a second prefill with distinct tokens after the decode loop
        // has wrapped the flight ring so physical `(rank, group, slot_id)` slots
        // and the same reactor's `flight_ring_slot` are both demonstrably reused
        // across completed generations (`t2.completed_gen_at_issue >= t1.flight_gen`).
        let (grouped_before, tail_before) = exec.streamed_route_counts();
        assert!(
            grouped_before >= 2,
            "initial and timed 64-row prefills must take StepRoute::Grouped (got grouped={grouped_before}, tail={tail_before})"
        );
        assert_eq!(
            tail_before, 0,
            "64-row prefills and 1-row decodes must not enter decode-tail chunking (got tail={tail_before})"
        );
        let reuse_prompt: Vec<i32> = (0..64)
            .map(|i| ((i * 31 + 17) % (vocab as usize)) as i32)
            .collect();
        let rseq = exec.create_sequence().unwrap();
        let (rseq, _) = exec.step_tokens(rseq, &reuse_prompt, false).unwrap();
        let (grouped_after_reuse, tail_after_reuse) = exec.streamed_route_counts();
        assert_eq!(
            grouped_after_reuse,
            grouped_before + 1,
            "64-row reuse prefill must execute through StepRoute::Grouped"
        );
        assert_eq!(
            tail_after_reuse, tail_before,
            "64-row reuse prefill must not enter decode-tail chunking"
        );
        // Also exercise a genuine prompt tail with `decode_rows < M <= VERIFY_ROWS`
        // (`M = 16`) on the same 96 MiB forced-miss fixture so StagingPool-bounded
        // chunking (`streamed_decode_chunk_size`) is proven on live hardware.
        let tail_prompt: Vec<i32> = (0..16)
            .map(|i| ((i * 23 + 11) % (vocab as usize)) as i32)
            .collect();
        let (rseq, _) = exec.step_tokens(rseq, &tail_prompt, false).unwrap();
        let (grouped_after_tail, tail_after_tail) = exec.streamed_route_counts();
        assert_eq!(
            grouped_after_tail, grouped_after_reuse,
            "16-row prompt tail must stay on StepRoute::Decode, not StepRoute::Grouped"
        );
        assert_eq!(
            tail_after_tail,
            tail_after_reuse + 1,
            "16-row prompt tail must enter transactional decode-tail chunking"
        );
        exec.release_sequence(rseq).unwrap();
    }

    let matched = p2_tokens.iter().zip(&p1_tokens).filter(|(a, b)| a == b).count();
    eprintln!(
        "[{label} SUMMARY (synthetic geometry fixture)] max_KL={max_kl:.3e} | token_match={matched}/{} | prefill: P=1 {p1_pf_tps:.1} -> P=2 {p2_pf_tps:.1} tok/s | decode: P=1 {p1_dec_tps:.1} -> P=2 {p2_dec_tps:.1} tok/s | whole_step_graph={}",
        p1_tokens.len(),
        exec.uses_whole_step_graph(),
    );

    if require_streamed_misses {
        verify_streamed_bank_ep_invariants(label, &exec, true);
    }

    assert!(max_kl < 1e-3, "{label}: ExactF32 max_KL {max_kl:.3e} >= 1e-3");
    assert_eq!(p2_tokens, p1_tokens, "{label}: P=2 greedy tokens diverged from P=1");

    // 3. All-row teacher-forced 2-microbatch pipelined prefill parity (`M = 128`:
    //    Bank A `0..64` + Bank B `64..128` + 4 follow-up decode steps) vs
    //    1-token-at-a-time teacher-forced reference on the same `P = 2` executor.
    if weight_bound.is_none() {
        let pipe_tokens: Vec<i32> = (0..128)
            .map(|i| ((i * 23 + 7) % (vocab as i32 - 10)) + 1)
            .collect();
        let mut ref_seq = exec.create_sequence().unwrap();
        let mut ref_rows = Vec::with_capacity(pipe_tokens.len());
        let mut ref_last_tok = 0u32;
        for &tok in &pipe_tokens {
            let (next_seq, out) = exec.step_tokens(ref_seq, &[tok], true).unwrap();
            ref_seq = next_seq;
            ref_last_tok = out.argmax_token;
            ref_rows.push(out.full_logits.unwrap());
        }
        let mut ref_dec_logits = Vec::with_capacity(4);
        let mut ref_dec_toks = Vec::with_capacity(4);
        let mut rtok = ref_last_tok;
        for _ in 0..4 {
            let (next_seq, out) = exec.step_tokens(ref_seq, &[rtok as i32], true).unwrap();
            ref_seq = next_seq;
            rtok = out.argmax_token;
            ref_dec_toks.push(rtok);
            ref_dec_logits.push(out.full_logits.unwrap());
        }
        exec.release_sequence(ref_seq).unwrap();

        let pseq = exec.create_sequence().unwrap();
        let (mut pseq, pipe_rows) = exec
            .step_tokens_all_row_logits(pseq, &pipe_tokens)
            .unwrap_or_else(|(_, e)| panic!("{label}: pipelined all-row prefill failed: {e}"));
        assert_eq!(pipe_rows.len(), pipe_tokens.len());
        let mut max_a_kl = 0.0f64;
        let mut max_b_kl = 0.0f64;
        for (i, (got, expected)) in pipe_rows.iter().zip(&ref_rows).enumerate() {
            let kl = strict_kl_divergence(expected, got);
            if i < 64 {
                max_a_kl = max_a_kl.max(kl);
            } else {
                max_b_kl = max_b_kl.max(kl);
            }
            assert_eq!(
                argmax_token(got),
                argmax_token(expected),
                "{label}: pipelined prefill row {i} argmax diverged (KL={kl:.3e})"
            );
        }
        let mut max_dec_kl = 0.0f64;
        let mut ptok = argmax_token(pipe_rows.last().unwrap());
        let mut pipe_dec_toks = Vec::with_capacity(4);
        for step in 0..4 {
            let (next_seq, out) = exec.step_tokens(pseq, &[ptok as i32], true).unwrap();
            pseq = next_seq;
            let kl = strict_kl_divergence(&ref_dec_logits[step], out.full_logits.as_ref().unwrap());
            max_dec_kl = max_dec_kl.max(kl);
            ptok = out.argmax_token;
            pipe_dec_toks.push(ptok);
        }
        exec.release_sequence(pseq).unwrap();
        eprintln!(
            "[{label} PIPELINED ALL-ROW M=128 PARITY] bank_A_max_KL={max_a_kl:.3e} | bank_B_max_KL={max_b_kl:.3e} | post_decode_max_KL={max_dec_kl:.3e} | decode_match={}/4",
            pipe_dec_toks.iter().zip(&ref_dec_toks).filter(|(a, b)| a == b).count(),
        );
        assert!(max_a_kl < 1e-3, "{label}: Bank A max_KL {max_a_kl:.3e} >= 1e-3");
        assert!(max_b_kl < 1e-3, "{label}: Bank B max_KL {max_b_kl:.3e} >= 1e-3");
        assert!(max_dec_kl < 1e-3, "{label}: post-pipelined decode max_KL {max_dec_kl:.3e} >= 1e-3");
        assert_eq!(pipe_dec_toks, ref_dec_toks, "{label}: post-pipelined decode tokens diverged");
    }
}

#[test]
fn inkling2_block_attention_2gpu_parity_and_bench_e2e() {
    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-inkling2-2gpu-{}.gguf",
        std::process::id()
    ));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(gguf_path.clone());
    let (layers, hidden, q_heads, kv_heads, head_dim, experts, selected, expert_inter, vocab) =
        (4, 512, 8, 2, 64, 8, 2, 512, 1024);
    write_synthetic_inkling2_gguf(
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        experts,
        selected,
        expert_inter,
        vocab,
    )
    .expect("write synthetic inkling2 GGUF");
    run_synthetic_2gpu_parity_and_bench(
        "Inkling2-Mini BlockAttention",
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        expert_inter,
        vocab,
        None,
        false,
    );
}

#[test]
fn deepseek41_hyper_connections_engram_2gpu_parity_and_bench_e2e() {
    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-deepseek41-2gpu-{}.gguf",
        std::process::id()
    ));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(gguf_path.clone());
    let (layers, hidden, q_heads, head_dim, query_rank, groups, output_rank, experts, selected, expert_inter, streams, vocab) =
        (2, 512, 8, 128, 256, 4, 128, 8, 2, 512, 4, 1024);
    write_synthetic_deepseek41_gguf(
        &gguf_path,
        layers,
        hidden,
        q_heads,
        head_dim,
        query_rank,
        groups,
        output_rank,
        experts,
        selected,
        expert_inter,
        streams,
        vocab,
    )
    .expect("write synthetic deepseek41 GGUF");
    run_synthetic_2gpu_parity_and_bench(
        "DeepSeek-4.1 HyperConnections+Engram+MLA",
        &gguf_path,
        layers,
        hidden,
        q_heads,
        1,
        head_dim,
        expert_inter,
        vocab,
        None,
        false,
    );
}

#[test]
fn qwen35moe_gated_delta_pipelined_prefill_all_rows_e2e() {
    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-qwen35moe-pipe-2gpu-{}.gguf",
        std::process::id()
    ));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(gguf_path.clone());
    let (layers, hidden, q_heads, kv_heads, head_dim, experts, selected, expert_inter, shared_inter, vocab) =
        (4, 1024, 8, 2, 128, 16, 4, 512, 512, 1024);
    write_synthetic_qwen36_moe_q2k_gguf(
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        experts,
        selected,
        expert_inter,
        shared_inter,
        vocab,
    )
    .expect("write synthetic qwen35moe GGUF");
    run_synthetic_2gpu_parity_and_bench(
        "Qwen3.5-MoE GatedDelta+Attention+RoutedFfn",
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        expert_inter,
        vocab,
        None,
        false,
    );
}

#[test]
fn streamed_mesh_expert_bank_2gpu_parity_and_misses_e2e() {
    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-streamed-bank-2gpu-{}.gguf",
        std::process::id()
    ));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(gguf_path.clone());
    let (layers, hidden, q_heads, kv_heads, head_dim, experts, selected, expert_inter, shared_inter, vocab) =
        (4, 1024, 8, 2, 128, 64, 8, 512, 512, 1024);
    write_synthetic_qwen36_moe_q2k_gguf(
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        experts,
        selected,
        expert_inter,
        shared_inter,
        vocab,
    )
    .expect("write synthetic streamed MoE GGUF");
    // Cap per-rank device room so Tier-0 holds ~14-18 slots (enough for
    // real `tier0_hits > 0` across the 64-row grouped prefill + decode loop)
    // while still forcing `Holding::Banked` host misses (`host_misses > 0`),
    // OwnWrite CE-DMA landings, and physical `(rank, group, slot_id)` +
    // flight-ring reuse across completed generations.
    let tight_cap = magnitude_executor::WeightBound::Room(76 << 20);
    run_synthetic_2gpu_parity_and_bench(
        "Streamed MeshExpertBank MoE",
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        expert_inter,
        vocab,
        Some(tight_cap),
        true,
    );
}

#[test]
fn streamed_mesh_expert_bank_2gpu_partial_rank_refusal_teardown_e2e() {
    let Some(devices) = open_cuda_devices(false) else {
        eprintln!("skipping streamed_mesh_expert_bank_2gpu_partial_rank_refusal_teardown_e2e: <2 CUDA GPUs");
        return;
    };
    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-streamed-bank-refusal-2gpu-{}.gguf",
        std::process::id()
    ));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(gguf_path.clone());
    let (layers, hidden, q_heads, kv_heads, head_dim, experts, selected, expert_inter, shared_inter, vocab) =
        (4, 1024, 8, 2, 128, 64, 8, 512, 512, 1024);
    write_synthetic_qwen36_moe_q2k_gguf(
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        experts,
        selected,
        expert_inter,
        shared_inter,
        vocab,
    )
    .expect("write synthetic streamed MoE GGUF");

    let tight_cap = magnitude_executor::WeightBound::Room(56 << 20);
    let kernel_cache = resolve_test_kernel_cache(Some(tight_cap));
    let resolved = EngineConfiguration {
        package: PackageOptions::single(gguf_path.clone(), ProjectorSelection::Disabled, None),
        model: ModelPolicy {
            draft_policy: None,
            method: ModelMethod::Plain,
            mtp_proposals: None,
            kv_codec: Some(KvCodec::Dense),
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound: Some(tight_cap),
            record_routes: false,
        },
        context_tokens: Some(512),
        image_cells: None,
        service: ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(128),
            decode_tokens: 32,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        },
        path: ExecutionPath::Native,
        device: DeviceRequest::Automatic,
        kernel_cache,
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .expect("resolve streamed-bank refusal manifest");
    settle_mesh_load_measurements(
        &resolved.manifest,
        &devices,
        "streamed-bank-refusal",
    );
    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
            .expect("open synthetic package"),
    );
    let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
    let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
    let geom = ModelGeometry::dense(
        hidden,
        expert_inter,
        kv_heads,
        q_heads,
        layers,
        vocab,
        0.5625,
        head_dim,
    );
    let solved = solve_placement(&PlacementInput::two_device(
        [rtx5090.clone(), rtx5090],
        link,
        geom,
        2 << 30,
        WorkloadPrior::default(),
    ))
    .expect("solve 2-GPU placement");
    let placement =
        build_custom_placement(&solved, q_heads, kv_heads, expert_inter, vocab, 0.5);

    let mut exec = load_sharded_mesh_executor(
        &resolved.manifest,
        Arc::clone(&package),
        &placement,
        devices,
        UnpreparedUnits::ServeDefaults,
        512,
    )
    .expect("load streamed-bank P=2 ShardedMeshExecutor");
    exec.set_collective_wire_precision(seismic_collectives::CollectiveWirePrecision::ExactF32);

    let seq = exec.create_sequence().unwrap();
    let prompt: Vec<i32> = (0..16).map(|i| ((i * 17 + 3) % (vocab as i32 - 4)) + 1).collect();
    let (mut seq, pf_out) = exec.step_tokens(seq, &prompt, false).unwrap();
    let mut tok = pf_out.argmax_token;
    for _ in 0..2 {
        let (next_seq, out) = exec.step_tokens(seq, &[tok as i32], false).unwrap();
        seq = next_seq;
        tok = out.argmax_token;
    }
    let pre_refusal_pos = seq.position();
    let pre_refusal_settled = exec.mesh_bank_settled_gen();
    let pre_refusal_issued = exec.mesh_bank_last_issued_gen();
    assert!(
        pre_refusal_settled > 0,
        "expected settled_gen > 0 before refusal"
    );
    assert!(
        pre_refusal_issued > 0,
        "expected last_issued_gen > 0 before refusal"
    );

    // Partial-rank refusal: rank 0 begins flight and attaches entry while rank 1
    // refuses mid-step -> rank 1 cancels its flight and rank 0 drains/tears down
    // cleanly within bounded time (zero hang!).
    exec.fail_next_after_outputs_take(1);
    let t_refusal = Instant::now();
    let (seq_back, err) = match exec.step_tokens_recoverable(seq, &[tok as i32], false) {
        Err(pair) => pair,
        Ok(_) => panic!("injected rank-1 refusal must return Err"),
    };
    let refusal_elapsed = t_refusal.elapsed();
    eprintln!(
        "[streamed-bank partial-rank refusal] elapsed={:?} | pos={} | err={err}",
        refusal_elapsed,
        seq_back.position(),
    );
    assert!(
        refusal_elapsed < std::time::Duration::from_secs(10),
        "partial-rank refusal/teardown hung: {refusal_elapsed:?}"
    );
    assert!(
        err.contains("simulated failure after entry.outputs.take() on rank 1"),
        "expected exact injected rank-1 refusal error cause, got: {err}"
    );
    assert_eq!(seq_back.position(), pre_refusal_pos, "sequence position must be unchanged on refusal");

    // Clean recovery: next decode step succeeds and advances settled_gen
    // to >= the actual `last_issued_gen` from the flight owner (proving
    // all-rank retirement through the recovery generation, including all-hit
    // and cancelled generations), and teardown (`drop(exec)`) completes bounded.
    let (seq_ok, out_ok) = exec
        .step_tokens_recoverable(seq_back, &[tok as i32], false)
        .unwrap_or_else(|(_, e)| panic!("recovery step after partial-rank refusal failed: {e}"));
    let post_recovery_settled = exec.mesh_bank_settled_gen();
    let recovery_last_issued_gen = exec.mesh_bank_last_issued_gen();
    eprintln!(
        "[streamed-bank partial-rank refusal] settled_gen: before={pre_refusal_settled} -> after_recovery={post_recovery_settled} | last_issued_gen: before={pre_refusal_issued} -> after_recovery={recovery_last_issued_gen}"
    );
    assert!(
        recovery_last_issued_gen > pre_refusal_issued,
        "expected recovery step to issue new flight generations ({recovery_last_issued_gen} > {pre_refusal_issued})"
    );
    assert!(
        post_recovery_settled >= recovery_last_issued_gen,
        "expected settled_gen ({post_recovery_settled}) >= recovery_last_issued_gen ({recovery_last_issued_gen}) proving all-rank retirement through recovery generation"
    );
    assert_eq!(seq_ok.position(), pre_refusal_pos + 1);
    assert!(out_ok.argmax_token < vocab as u32);
    exec.release_sequence(seq_ok).unwrap();
    let t_drop = Instant::now();
    drop(exec);
    let drop_elapsed = t_drop.elapsed();
    eprintln!("[streamed-bank partial-rank refusal] drop elapsed={drop_elapsed:?}");
    assert!(
        drop_elapsed < std::time::Duration::from_secs(10),
        "streamed-bank executor teardown hung: {drop_elapsed:?}"
    );
}

#[test]
fn deepseek41_engram_2gpu_interleaved_sequences_and_ngram_refusal_retry_e2e() {
    let Some(devices) = open_cuda_devices(false) else {
        eprintln!("skipping deepseek41_engram_2gpu_interleaved_sequences_and_ngram_refusal_retry_e2e: <2 CUDA GPUs");
        return;
    };
    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-deepseek41-engram-iso-2gpu-{}.gguf",
        std::process::id()
    ));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(gguf_path.clone());
    let (layers, hidden, q_heads, head_dim, query_rank, groups, output_rank, experts, selected, expert_inter, streams, vocab) =
        (2, 512, 8, 128, 256, 4, 128, 8, 2, 512, 4, 1024);
    write_synthetic_deepseek41_gguf(
        &gguf_path,
        layers,
        hidden,
        q_heads,
        head_dim,
        query_rank,
        groups,
        output_rank,
        experts,
        selected,
        expert_inter,
        streams,
        vocab,
    )
    .expect("write synthetic deepseek41 GGUF");

    let resolved = EngineConfiguration {
        package: PackageOptions::single(gguf_path.clone(), ProjectorSelection::Disabled, None),
        model: ModelPolicy {
            draft_policy: None,
            method: ModelMethod::Plain,
            mtp_proposals: None,
            kv_codec: Some(KvCodec::Dense),
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound: None,
            record_routes: false,
        },
        context_tokens: Some(512),
        image_cells: None,
        service: ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(128),
            decode_tokens: 32,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::new(4).unwrap(),
        },
        path: ExecutionPath::Native,
        device: DeviceRequest::Automatic,
        kernel_cache: None,
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .expect("resolve deepseek41 manifest");
    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
            .expect("open synthetic deepseek41 package"),
    );

    let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
    let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
    let geom = ModelGeometry::dense(
        hidden,
        expert_inter,
        1,
        q_heads,
        layers,
        vocab,
        0.5625,
        head_dim,
    );
    let solved = solve_placement(&PlacementInput::two_device(
        [rtx5090.clone(), rtx5090],
        link,
        geom,
        2 << 30,
        WorkloadPrior::default(),
    ))
    .expect("solve 2-GPU placement");
    let placement =
        build_custom_placement(&solved, q_heads, 1, expert_inter, vocab, 0.5);

    let mut exec = load_sharded_mesh_executor(
        &resolved.manifest,
        Arc::clone(&package),
        &placement,
        devices,
        UnpreparedUnits::ServeDefaults,
        512,
    )
    .expect("load deepseek41 P=2 ShardedMeshExecutor");
    exec.set_collective_wire_precision(seismic_collectives::CollectiveWirePrecision::ExactF32);

    let prompt_a: Vec<i32> = vec![11, 23, 37, 41, 53, 67, 71, 83];
    let cont_a: Vec<i32> = vec![97, 101, 103, 107];
    let dec_a: i32 = 113;
    let prompt_b: Vec<i32> = vec![901, 887, 863, 853, 839, 827, 811, 797];

    // 1. Isolated reference run of sequence A.
    let seq_iso = exec.create_sequence().unwrap();
    let (seq_iso, _) = exec.step_tokens(seq_iso, &prompt_a, true).unwrap();
    let (seq_iso, iso_cont) = exec.step_tokens(seq_iso, &cont_a, true).unwrap();
    let (seq_iso, iso_dec) = exec.step_tokens(seq_iso, &[dec_a], true).unwrap();
    let iso_cont_logits = iso_cont.full_logits.unwrap();
    let iso_dec_logits = iso_dec.full_logits.unwrap();
    exec.release_sequence(seq_iso).unwrap();

    // 2. Interleaved run: prefill A -> prefill B -> continue A -> decode A.
    let seq_a = exec.create_sequence().unwrap();
    let seq_b = exec.create_sequence().unwrap();
    let (seq_a, _) = exec.step_tokens(seq_a, &prompt_a, true).unwrap();
    let (seq_b, _) = exec.step_tokens(seq_b, &prompt_b, true).unwrap();
    let (seq_b, _) = exec.step_tokens(seq_b, &[773, 769], true).unwrap();
    let (seq_a, int_cont) = exec.step_tokens(seq_a, &cont_a, true).unwrap();
    let (seq_a, int_dec) = exec.step_tokens(seq_a, &[dec_a], true).unwrap();
    let int_cont_logits = int_cont.full_logits.unwrap();
    let int_dec_logits = int_dec.full_logits.unwrap();

    assert_eq!(
        int_cont.argmax_token, iso_cont.argmax_token,
        "interleaved A continuation argmax diverged from isolated A"
    );
    assert_eq!(
        int_dec.argmax_token, iso_dec.argmax_token,
        "interleaved A decode argmax diverged from isolated A"
    );
    let cont_max_diff: f32 = int_cont_logits
        .iter()
        .zip(&iso_cont_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let dec_max_diff: f32 = int_dec_logits
        .iter()
        .zip(&iso_dec_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[deepseek41 NGramInput interleaved A/B/A] cont_max_diff={cont_max_diff:.3e} | dec_max_diff={dec_max_diff:.3e}"
    );
    assert_eq!(
        int_cont_logits, iso_cont_logits,
        "interleaved A continuation logits must match isolated A bit-for-bit"
    );
    assert_eq!(
        int_dec_logits, iso_dec_logits,
        "interleaved A decode logits must match isolated A bit-for-bit"
    );
    exec.release_sequence(seq_b).unwrap();

    // 3. Post-queue pre-submit refusal right after `StoredTable::queue()` on
    //    rank 1 -> `QueuedNGramReads` abandons unissued reads cleanly -> retry
    //    succeeds immediately without wedging the `StoredTable` timeline!
    let pre_pos = seq_a.position();
    let pre_recent = seq_a.committed_tokens().to_vec();
    exec.fail_next_after_ngram_queue(1);
    let t_fail = Instant::now();
    let (seq_back, err) = match exec.step_tokens_recoverable(seq_a, &[127], true) {
        Err(pair) => pair,
        Ok(_) => panic!("injected post-queue pre-submit refusal must return Err"),
    };
    let fail_elapsed = t_fail.elapsed();
    assert!(
        fail_elapsed < std::time::Duration::from_secs(5),
        "post-queue pre-submit refusal stalled: {fail_elapsed:?}"
    );
    assert!(
        err.contains("ngram StoredTable::queue"),
        "unexpected refusal error: {err}"
    );
    assert_eq!(seq_back.position(), pre_pos, "sequence position must be unchanged on refusal");
    assert_eq!(
        seq_back.committed_tokens(),
        pre_recent.as_slice(),
        "sequence committed_tokens must not be mutated before commit"
    );

    let t_retry = Instant::now();
    let (seq_retry, retry_out) = exec
        .step_tokens_recoverable(seq_back, &[127], true)
        .unwrap_or_else(|(_, e)| panic!("clean retry after ngram pre-submit refusal failed: {e}"));
    let retry_elapsed = t_retry.elapsed();
    eprintln!(
        "[deepseek41 NGramInput refusal+retry] fail={fail_elapsed:?} | retry={retry_elapsed:?} | argmax={}",
        retry_out.argmax_token,
    );
    assert!(
        retry_elapsed < std::time::Duration::from_secs(5),
        "retry after ngram pre-submit refusal stalled (StoredTable timeline wedged?): {retry_elapsed:?}"
    );
    assert_eq!(seq_retry.position(), pre_pos + 1);
    assert_eq!(seq_retry.committed_tokens().last().copied(), Some(127u64));
    exec.release_sequence(seq_retry).unwrap();
}

// =============================================================================
// Multi-vendor / Cross-API / Mixed-Device Opt-In Hardware E2E Receipts
// =============================================================================

struct DiscoveredRank {
    id: seismic::ExecutorId,
    physical_id: seismic::PhysicalDeviceId,
    physical_identity: seismic::PhysicalIdentity,
    selector: seismic::ExecutorSelector,
    backend: BackendName,
    kind: ExecutorKind,
    name: String,
    driver: String,
}

fn discover_available_executors(catalog: &Devices, backend: BackendName) -> Vec<DiscoveredRank> {
    let topology = catalog.topology();
    topology
        .executors()
        .iter()
        .filter(|ex| {
            ex.backend() == backend
                && matches!(ex.availability(), Availability::Available)
                && match backend {
                    BackendName::Cpu => matches!(ex.kind(), ExecutorKind::Cpu),
                    _ => matches!(
                        ex.kind(),
                        ExecutorKind::DiscreteGpu | ExecutorKind::IntegratedGpu
                    ),
                }
        })
        .map(|ex| {
            let physical_id = ex.physical();
            let physical_identity = topology
                .physical_device(physical_id)
                .expect("executor physical device exists in topology")
                .identity()
                .clone();
            DiscoveredRank {
                id: ex.id(),
                physical_id,
                physical_identity,
                selector: ex.selector(),
                backend: ex.backend(),
                kind: ex.kind(),
                name: ex.name().to_owned(),
                driver: ex.driver().to_owned(),
            }
        })
        .collect()
}

struct TempGgufCleanup(Option<PathBuf>);

impl Drop for TempGgufCleanup {
    fn drop(&mut self) {
        if let Some(path) = &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn resolve_or_create_compact_gguf(tag: &str) -> (PathBuf, TempGgufCleanup, bool) {
    if let Some(path) = resolve_gguf_path() {
        return (path, TempGgufCleanup(None), false);
    }
    let path = std::env::temp_dir().join(format!("magnitude-{tag}-{}.gguf", std::process::id()));
    write_synthetic_llama_q4k_gguf(&path, 4, 512, 8, 4, 64, 1024, 1024)
        .expect("generate compact synthetic Llama Q4_K GGUF");
    (path.clone(), TempGgufCleanup(Some(path)), true)
}

struct MultiBackendParityRef {
    manifest: magnitude_engine::options::ExecutionManifest,
    package: Arc<magnitude_artifacts::Package>,
    prompt_tokens: Vec<i32>,
    decode_steps: usize,
    p1_prefill_logits: Vec<f32>,
    p1_decode_logits: Vec<Vec<f32>>,
    p1_tokens: Vec<u32>,
    p1_prefill_tps: f64,
    p1_decode_tps: f64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    ffn_intermediate: u64,
    vocab: u64,
    hidden: u64,
    layers: u64,
}

fn run_p1_reference_for_selector(
    gguf_path: &std::path::Path,
    ref_selector: seismic::ExecutorSelector,
    prompt_len: usize,
    decode_steps: usize,
) -> MultiBackendParityRef {
    let limits = ServiceLimits {
        prefill: magnitude_scheduler::PrefillAllowance::Explicit(128),
        decode_tokens: 16,
        decode_share: 0.5,
        locality_seconds: 1.0,
        conversations: std::num::NonZeroUsize::MIN,
    };
    let resolved = EngineConfiguration {
        package: PackageOptions::single(gguf_path.to_path_buf(), ProjectorSelection::Disabled, None),
        model: ModelPolicy {
            draft_policy: None,
            method: ModelMethod::Plain,
            mtp_proposals: None,
            kv_codec: Some(KvCodec::Dense),
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound: None,
            record_routes: false,
        },
        context_tokens: Some(512),
        image_cells: None,
        service: limits,
        path: ExecutionPath::Native,
        device: DeviceRequest::Selector(ref_selector),
        kernel_cache: resolve_test_kernel_cache(None),
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .expect("resolve GGUF manifest for P=1 reference");

    magnitude_engine::composition::settle_load_measurements(&resolved.manifest)
        .expect("settle P=1 cross-backend reference load measurements");

    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
            .expect("open GGUF package"),
    );
    let tokenizer = resolved.host.shared_tokenizer();
    let decoder = &resolved.manifest.definition.decoder;
    let (q_heads, kv_heads, head_dim) = decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            Operator::Attention(a) => Some((a.heads, a.kv_heads, a.width)),
            _ => None,
        })
        .expect("model must have Attention sublayer");
    let ffn_intermediate = decoder
        .blocks
        .iter()
        .flat_map(|b| b.sublayers.iter())
        .find_map(|s| match &s.op {
            Operator::DenseFfn(d) => Some(d.intermediate),
            _ => None,
        })
        .unwrap_or(decoder.hidden * 2);
    let vocab = decoder.vocabulary;
    let hidden = decoder.hidden;
    let layers = decoder.blocks.len() as u64;

    let prompt_text = "In distributed multi-backend inference, tensor parallelism partitions attention heads and feed-forward columns across distinct physical devices.";
    let mut prompt_tokens: Vec<i32> = tokenizer
        .encode(prompt_text, SpecialTokens::Literal)
        .expect("tokenize prompt")
        .into_iter()
        .map(|t| t.0 as i32)
        .collect();
    while prompt_tokens.len() < prompt_len {
        let extra = prompt_tokens.clone();
        prompt_tokens.extend(extra);
    }
    prompt_tokens.truncate(prompt_len);

    let (mut domain, mut bindings, _plan) =
        build_native_domain(&resolved.manifest, Arc::clone(&package))
            .expect("build P=1 native reference domain");

    let req_id = RequestId(1);
    let token_ids: Vec<TokenId> = prompt_tokens.iter().map(|&t| TokenId(t as u32)).collect();
    let prepared = PreparedModelInput::from_text_coordinates(
        TokenPlan::new(
            token_ids.clone(),
            InputLayout::new(token_ids.len(), vec![]).expect("input layout"),
        )
        .expect("token plan"),
        (0..token_ids.len()).map(|row| [row as i32; 3]).collect(),
    )
    .expect("prepared input");
    domain
        .install_input(req_id, prepared)
        .expect("install P=1 input");
    domain
        .open_served(&mut bindings, req_id, None)
        .expect("open P=1 request");

    let extract_logits = |outcome: &Outcome| -> Vec<f32> {
        match outcome {
            Outcome::Forward { rows, .. } => rows
                .last()
                .and_then(|r| r.logits.as_ref())
                .expect("P=1 logits present")
                .read_to_host()
                .expect("read P=1 logits"),
            other => panic!("unexpected P=1 outcome: {other:?}"),
        }
    };

    let t_pf = Instant::now();
    let pf_op = Operation::Forward {
        request: req_id,
        position: 0,
        tokens: token_ids.clone(),
        kind: WorkKind::Prefill,
        conditioning: None,
        demand: Demand::SELECT | Demand::LOGITS,
        select: vec![SelectSpec {
            sampling: Sampling::Greedy,
            seed: 0,
            position: token_ids.len() - 1,
            domain: 0,
            mask: None,
            shaping: Shaping::default(),
            history: None,
        }],
        committed: token_ids.len(),
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let ReservedResources::Target(res) = domain
        .reserve(&mut bindings, std::slice::from_ref(&pf_op))
        .expect("reserve P=1 prefill")
        .into_resources()
    else {
        panic!("expected target reservation");
    };
    let flight = domain
        .submit_target(bindings, std::slice::from_ref(&pf_op), res)
        .unwrap_or_else(|e| panic!("submit P=1 prefill failed: {:?}", e.error()));
    let (mut done, b_back) = domain.finish_target(flight).expect("finish P=1 prefill");
    bindings = b_back;
    let pending = done.pop().expect("P=1 prefill outcome");
    let p1_prefill_logits = extract_logits(pending.outcome());
    let p1_prefill_tps = prompt_tokens.len() as f64 / t_pf.elapsed().as_secs_f64();
    let mut cur_tok = argmax_token(&p1_prefill_logits);
    let mut p1_tokens = vec![cur_tok];
    let mut p1_decode_logits = Vec::with_capacity(decode_steps);
    domain
        .reconcile(pending, PhysicalDecision::rows(prompt_tokens.len()))
        .expect("reconcile P=1 prefill");

    let t_dec = Instant::now();
    for step in 0..decode_steps {
        let pos = prompt_tokens.len() + step;
        let dec_op = Operation::Forward {
            request: req_id,
            position: pos,
            tokens: vec![TokenId(cur_tok)],
            kind: WorkKind::Decode,
            conditioning: None,
            demand: Demand::SELECT | Demand::LOGITS,
            select: vec![SelectSpec {
                sampling: Sampling::Greedy,
                seed: 0,
                position: 0,
                domain: 0,
                mask: None,
                shaping: Shaping::default(),
                history: None,
            }],
            committed: 1,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let ReservedResources::Target(res) = domain
            .reserve(&mut bindings, std::slice::from_ref(&dec_op))
            .expect("reserve P=1 decode")
            .into_resources()
        else {
            panic!("expected target reservation");
        };
        let flight = domain
            .submit_target(bindings, std::slice::from_ref(&dec_op), res)
            .unwrap_or_else(|e| panic!("submit P=1 decode failed: {:?}", e.error()));
        let (mut done, b_back) = domain.finish_target(flight).expect("finish P=1 decode");
        bindings = b_back;
        let pending = done.pop().expect("P=1 decode outcome");
        let logits = extract_logits(pending.outcome());
        cur_tok = argmax_token(&logits);
        p1_tokens.push(cur_tok);
        p1_decode_logits.push(logits);
        domain
            .reconcile(pending, PhysicalDecision::rows(1))
            .expect("reconcile P=1 decode");
    }
    let p1_decode_tps = decode_steps as f64 / t_dec.elapsed().as_secs_f64();
    domain.close(req_id).expect("close P=1 request");

    MultiBackendParityRef {
        manifest: resolved.manifest,
        package,
        prompt_tokens,
        decode_steps,
        p1_prefill_logits,
        p1_decode_logits,
        p1_tokens,
        p1_prefill_tps,
        p1_decode_tps,
        q_heads,
        kv_heads,
        head_dim,
        ffn_intermediate,
        vocab,
        hidden,
        layers,
    }
}

fn run_p2_cross_backend_parity_arm(
    receipt_label: &str,
    reference: &MultiBackendParityRef,
    ranks: [&DiscoveredRank; 2],
    devices: Vec<seismic::Device>,
) {
    assert_eq!(devices.len(), 2, "P=2 arm requires exactly 2 opened devices");
    assert_ne!(
        ranks[0].physical_id, ranks[1].physical_id,
        "[{receipt_label}] rank 0 and rank 1 must be distinct physical devices (both resolved to {:?})",
        ranks[0].physical_id
    );
    assert_ne!(
        ranks[0].physical_identity, ranks[1].physical_identity,
        "[{receipt_label}] rank 0 and rank 1 share identical physical UUID/identity ({})",
        ranks[0].physical_identity
    );

    eprintln!("\n[RECEIPT: {receipt_label}]");
    for (idx, info) in ranks.iter().enumerate() {
        eprintln!(
            "  rank {idx}: name={:?} | backend={:?} | kind={:?} | driver={:?} | selector={} | physical_id={:?} | physical_identity={}",
            info.name,
            info.backend,
            info.kind,
            info.driver,
            info.selector,
            info.physical_id,
            info.physical_identity,
        );
    }

    // Explicitly verify DeviceGroup::from_devices selects HostStagedCrossBackend.
    {
        let probe_group = magnitude_executor::DeviceGroup::from_devices(devices.clone())
            .unwrap_or_else(|e| panic!("[{receipt_label}] DeviceGroup::from_devices failed: {e}"));
        assert!(
            matches!(
                probe_group.collectives(),
                seismic_collectives::CollectiveGroup::HostStagedCrossBackend(_)
            ),
            "[{receipt_label}] expected HostStagedCrossBackend collective group"
        );
    }

    let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 12.0e9, 15e-6);
    let cap = DeviceCapability::measured(500e9, 50e12, 16 << 30, 20e-6);
    let geom = ModelGeometry::dense(
        reference.hidden,
        reference.ffn_intermediate,
        reference.kv_heads,
        reference.q_heads,
        reference.layers,
        reference.vocab,
        0.5625,
        reference.head_dim,
    );
    let solved = solve_placement(&PlacementInput::two_device(
        [cap.clone(), cap],
        link,
        geom,
        1 << 30,
        WorkloadPrior::default(),
    ))
    .expect("solve 2-device placement");
    let placement = build_custom_placement(
        &solved,
        reference.q_heads,
        reference.kv_heads,
        reference.ffn_intermediate,
        reference.vocab,
        0.5,
    );

    settle_mesh_load_measurements(&reference.manifest, &devices, receipt_label);

    let mut exec = load_sharded_mesh_executor(
        &reference.manifest,
        Arc::clone(&reference.package),
        &placement,
        devices,
        UnpreparedUnits::ServeDefaults,
        512,
    )
    .unwrap_or_else(|e| panic!("[{receipt_label}] load_sharded_mesh_executor failed: {e}"));

    // 1. Parity pass (full logits: KL < 1e-3 and exact argmax on prefill + decode).
    let seq = exec.create_sequence().expect("create P=2 sequence");
    let (mut seq, prefill_out) = exec
        .step_tokens(seq, &reference.prompt_tokens, true)
        .unwrap_or_else(|e| panic!("[{receipt_label}] P=2 prefill failed: {e}"));
    let kl_prefill = strict_kl_divergence(
        &reference.p1_prefill_logits,
        prefill_out
            .full_logits
            .as_ref()
            .expect("P=2 prefill full logits"),
    );
    assert!(
        kl_prefill < 1e-3,
        "[{receipt_label}] prefill KL {kl_prefill:.3e} >= 1e-3"
    );
    assert_eq!(
        prefill_out.argmax_token, reference.p1_tokens[0],
        "[{receipt_label}] prefill argmax mismatch"
    );

    let mut max_kl = kl_prefill;
    let mut p2_tokens = vec![prefill_out.argmax_token];
    let mut cur_tok = prefill_out.argmax_token;
    for step in 0..reference.decode_steps {
        let (next_seq, out) = exec
            .step_tokens(seq, &[cur_tok as i32], true)
            .unwrap_or_else(|e| panic!("[{receipt_label}] P=2 decode step {step} failed: {e}"));
        seq = next_seq;
        let kl = strict_kl_divergence(
            &reference.p1_decode_logits[step],
            out.full_logits.as_ref().expect("P=2 decode full logits"),
        );
        max_kl = max_kl.max(kl);
        assert!(
            kl < 1e-3,
            "[{receipt_label}] decode step {step} KL {kl:.3e} >= 1e-3"
        );
        cur_tok = out.argmax_token;
        p2_tokens.push(cur_tok);
    }
    exec.release_sequence(seq).expect("release P=2 parity sequence");
    assert_eq!(
        p2_tokens, reference.p1_tokens,
        "[{receipt_label}] token sequence mismatch vs P=1"
    );

    // 2. Steady-state throughput pass (`collect_full_logits = false`).
    let bench_seq = exec.create_sequence().expect("create P=2 bench sequence");
    let t_pf = Instant::now();
    let (mut bench_seq, pf_bench) = exec
        .step_tokens(bench_seq, &reference.prompt_tokens, false)
        .unwrap_or_else(|e| panic!("[{receipt_label}] P=2 bench prefill failed: {e}"));
    let p2_prefill_tps = reference.prompt_tokens.len() as f64 / t_pf.elapsed().as_secs_f64();
    let mut tok = pf_bench.argmax_token;
    let mut fast_tokens = vec![tok];
    let t_dec = Instant::now();
    for step in 0..reference.decode_steps {
        let (next_seq, out) = exec
            .step_tokens(bench_seq, &[tok as i32], false)
            .unwrap_or_else(|e| {
                panic!("[{receipt_label}] P=2 bench decode step {step} failed: {e}")
            });
        bench_seq = next_seq;
        tok = out.argmax_token;
        fast_tokens.push(tok);
    }
    let p2_decode_tps = reference.decode_steps as f64 / t_dec.elapsed().as_secs_f64();
    exec.release_sequence(bench_seq)
        .expect("release P=2 bench sequence");
    assert_eq!(
        fast_tokens, reference.p1_tokens,
        "[{receipt_label}] device-sampled token sequence mismatch vs P=1"
    );

    eprintln!(
        "[RECEIPT: {receipt_label}] PASS | max_KL={max_kl:.3e} (< 1e-3) | exact_argmax={}/{} | P=1 prefill={:.1} tok/s decode={:.1} tok/s | P=2 prefill={:.1} tok/s decode={:.1} tok/s",
        p2_tokens.len(),
        reference.p1_tokens.len(),
        reference.p1_prefill_tps,
        reference.p1_decode_tps,
        p2_prefill_tps,
        p2_decode_tps,
    );
}

#[test]
fn dual_gpu_vulkan_and_cross_api_p2_parity_e2e() {
    if std::env::var("MAGNITUDE_RUN_VULKAN_MULTI_GPU").as_deref() != Ok("1") {
        eprintln!(
            "SKIP dual_gpu_vulkan_and_cross_api_p2_parity_e2e: MAGNITUDE_RUN_VULKAN_MULTI_GPU!=1"
        );
        return;
    }
    let require_multi_gpu = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    let catalog =
        Devices::discover(&[]).unwrap_or_else(|e| panic!("failed to discover devices: {e}"));
    let vulkan_devs = discover_available_executors(&catalog, BackendName::Vulkan);
    if vulkan_devs.len() < 2 {
        if require_multi_gpu {
            panic!(
                "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but only {} Vulkan GPU(s) available (need >= 2)",
                vulkan_devs.len()
            );
        }
        eprintln!(
            "SKIP dual_gpu_vulkan_and_cross_api_p2_parity_e2e: < 2 Vulkan GPUs available (found {})",
            vulkan_devs.len()
        );
        return;
    }

    let vk0 = &vulkan_devs[0];
    let Some(vk1) = vulkan_devs
        .iter()
        .skip(1)
        .find(|d| d.physical_id != vk0.physical_id && d.physical_identity != vk0.physical_identity)
    else {
        if require_multi_gpu {
            panic!(
                "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but discovered Vulkan executors do not map to 2 distinct physical GPUs"
            );
        }
        eprintln!(
            "SKIP dual_gpu_vulkan_and_cross_api_p2_parity_e2e: < 2 distinct physical Vulkan GPUs"
        );
        return;
    };

    let (gguf_path, _cleanup, is_synthetic) =
        resolve_or_create_compact_gguf("vulkan-cross-api-p2");
    eprintln!(
        "\n=== dual_gpu_vulkan_and_cross_api_p2_parity_e2e: model={} (synthetic={is_synthetic}) ===",
        gguf_path.display()
    );

    let reference = run_p1_reference_for_selector(&gguf_path, vk0.selector, 32, 8);

    // Arm 1: Dual-GPU Vulkan ([Vulkan GPU 0, Vulkan GPU 1]).
    let arm1_devices = vec![
        catalog
            .open(vk0.id)
            .unwrap_or_else(|e| panic!("failed to open Vulkan GPU 0 ({}): {e}", vk0.selector)),
        catalog
            .open(vk1.id)
            .unwrap_or_else(|e| panic!("failed to open Vulkan GPU 1 ({}): {e}", vk1.selector)),
    ];
    run_p2_cross_backend_parity_arm(
        "dual-NVIDIA/same-vendor Vulkan",
        &reference,
        [vk0, vk1],
        arm1_devices,
    );

    // Arm 2: Cross-API Dual-GPU ([CUDA GPU 0, Vulkan GPU != CUDA GPU 0]) when CUDA is present.
    let cuda_devs = discover_available_executors(&catalog, BackendName::Cuda);
    if let Some(cuda0) = cuda_devs.first() {
        let Some(vk_other) = vulkan_devs.iter().find(|vk| {
            vk.physical_id != cuda0.physical_id && vk.physical_identity != cuda0.physical_identity
        }) else {
            panic!(
                "CUDA GPU 0 ({} / {}) is present alongside {} Vulkan GPU(s), but none has a distinct physical UUID",
                cuda0.selector,
                cuda0.physical_identity,
                vulkan_devs.len()
            );
        };
        assert_ne!(
            cuda0.physical_id, vk_other.physical_id,
            "cross-API dual-GPU must use distinct physical cards (cuda_id == vulkan_id)"
        );
        assert_ne!(
            cuda0.physical_identity, vk_other.physical_identity,
            "cross-API dual-GPU must use distinct physical GPU UUIDs (cuda={} vs vulkan={})",
            cuda0.physical_identity, vk_other.physical_identity
        );
        let arm2_devices = vec![
            catalog
                .open(cuda0.id)
                .unwrap_or_else(|e| panic!("failed to open CUDA GPU 0 ({}): {e}", cuda0.selector)),
            catalog.open(vk_other.id).unwrap_or_else(|e| {
                panic!("failed to open Vulkan GPU ({}): {e}", vk_other.selector)
            }),
        ];
        run_p2_cross_backend_parity_arm(
            "cross-API dual-GPU (CUDA + Vulkan, distinct physical GPUs)",
            &reference,
            [cuda0, vk_other],
            arm2_devices,
        );
    } else {
        eprintln!(
            "[INFO] Arm 2 (cross-API CUDA + Vulkan) skipped: no available CUDA GPU on this host"
        );
    }
}

#[test]
fn amd_radv_plus_cpu_mixed_p2_parity_e2e() {
    if std::env::var("MAGNITUDE_RUN_MIXED_VULKAN_CPU").as_deref() != Ok("1") {
        eprintln!(
            "SKIP amd_radv_plus_cpu_mixed_p2_parity_e2e: MAGNITUDE_RUN_MIXED_VULKAN_CPU!=1"
        );
        return;
    }
    let require_multi_gpu = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    let catalog =
        Devices::discover(&[]).unwrap_or_else(|e| panic!("failed to discover devices: {e}"));
    let vulkan_devs = discover_available_executors(&catalog, BackendName::Vulkan);
    let cpu_devs = discover_available_executors(&catalog, BackendName::Cpu);

    let (Some(vk0), Some(cpu0)) = (vulkan_devs.first(), cpu_devs.first()) else {
        if require_multi_gpu {
            panic!(
                "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but missing Vulkan GPU ({}) or CPU ({})",
                vulkan_devs.len(),
                cpu_devs.len()
            );
        }
        eprintln!(
            "SKIP amd_radv_plus_cpu_mixed_p2_parity_e2e: missing Vulkan GPU ({}) or CPU ({})",
            vulkan_devs.len(),
            cpu_devs.len()
        );
        return;
    };

    let (gguf_path, _cleanup, is_synthetic) = resolve_or_create_compact_gguf("vulkan-cpu-mixed-p2");
    eprintln!(
        "\n=== amd_radv_plus_cpu_mixed_p2_parity_e2e: model={} (synthetic={is_synthetic}) ===",
        gguf_path.display()
    );

    let reference = run_p1_reference_for_selector(&gguf_path, vk0.selector, 32, 8);
    let mixed_devices = vec![
        catalog
            .open(vk0.id)
            .unwrap_or_else(|e| panic!("failed to open Vulkan GPU 0 ({}): {e}", vk0.selector)),
        catalog
            .open(cpu0.id)
            .unwrap_or_else(|e| panic!("failed to open CPU device ({}): {e}", cpu0.selector)),
    ];
    run_p2_cross_backend_parity_arm(
        "Vulkan + CPU mixed-device",
        &reference,
        [vk0, cpu0],
        mixed_devices,
    );
}

#[allow(clippy::too_many_arguments)]
fn write_synthetic_ergo_gguf(
    path: &std::path::Path,
    layers: u64,
    hidden: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    dense_inter: u64,
    experts: u64,
    selected: u64,
    expert_inter: u64,
    shared_inter: u64,
    vocab: u64,
) -> std::io::Result<()> {
    use std::io::{BufWriter, Write};

    assert!(layers >= 2);
    assert_eq!(hidden % 256, 0);
    assert_eq!(dense_inter % 256, 0);
    assert_eq!(expert_inter % 256, 0);
    assert_eq!(shared_inter % 256, 0);

    let q2k_bytes = |shape: &[u64]| -> u64 {
        let total_elems: u64 = shape.iter().product();
        assert_eq!(
            total_elems % 256,
            0,
            "Q2_K tensor shape {shape:?} not multiple of 256"
        );
        (total_elems / 256) * 84
    };
    let f32_bytes = |shape: &[u64]| -> u64 { shape.iter().product::<u64>() * 4 };

    // Tensor kinds:
    // 0 = Q2_K weights
    // 1 = F32 ones (input/qk/output norms)
    // 2 = F32 small deterministic (routers / biases)
    // 3 = F32 varied positive (post-norms / expert & shared output norms ~0.75..1.25)
    // 4 = F32 varied signed (post_*_res_scale ~-0.6..0.6 for spherical skip + sigmoid)
    let mut tensors: Vec<(String, Vec<u64>, u8, u64)> = Vec::new();
    let mut add = |name: String, shape: Vec<u64>, kind: u8| {
        let nbytes = if kind == 0 {
            q2k_bytes(&shape)
        } else {
            f32_bytes(&shape)
        };
        tensors.push((name, shape, kind, nbytes));
    };

    add("token_embd.weight".into(), vec![vocab, hidden], 0);
    add("output_norm.weight".into(), vec![hidden], 1);
    add("output.weight".into(), vec![vocab, hidden], 0);

    for l in 0..layers {
        add(format!("blk.{l}.attn_norm.weight"), vec![hidden], 1);
        add(
            format!("blk.{l}.attn_q.weight"),
            vec![q_heads * head_dim, hidden],
            0,
        );
        add(format!("blk.{l}.attn_q_norm.weight"), vec![head_dim], 1);
        add(
            format!("blk.{l}.attn_k.weight"),
            vec![kv_heads * head_dim, hidden],
            0,
        );
        add(format!("blk.{l}.attn_k_norm.weight"), vec![head_dim], 1);
        add(
            format!("blk.{l}.attn_v.weight"),
            vec![kv_heads * head_dim, hidden],
            0,
        );
        add(
            format!("blk.{l}.attn_output.weight"),
            vec![hidden, q_heads * head_dim],
            0,
        );
        add(format!("blk.{l}.post_attention_norm.weight"), vec![hidden], 3);
        add(
            format!("blk.{l}.post_attention_res_scale.weight"),
            vec![hidden],
            4,
        );

        add(format!("blk.{l}.ffn_norm.weight"), vec![hidden], 1);
        if l == 0 {
            add(
                format!("blk.{l}.ffn_up.weight"),
                vec![dense_inter, hidden],
                0,
            );
            add(
                format!("blk.{l}.ffn_down.weight"),
                vec![hidden, dense_inter],
                0,
            );
        } else {
            add(format!("blk.{l}.ffn_gate_inp.weight"), vec![experts, hidden], 2);
            add(format!("blk.{l}.exp_probs_b.bias"), vec![experts], 2);
            add(
                format!("blk.{l}.ffn_up_exps.rht256.weight"),
                vec![experts, expert_inter, hidden],
                0,
            );
            add(
                format!("blk.{l}.ffn_down_exps.rht256.weight"),
                vec![experts, hidden, expert_inter],
                0,
            );
            add(
                format!("blk.{l}.ffn_exp_out_norm.weight"),
                vec![experts, hidden],
                3,
            );
            add(
                format!("blk.{l}.ffn_up_shexp.weight"),
                vec![shared_inter, hidden],
                0,
            );
            add(
                format!("blk.{l}.ffn_down_shexp.weight"),
                vec![hidden, shared_inter],
                0,
            );
            add(
                format!("blk.{l}.ffn_shexp_out_norm.weight"),
                vec![hidden],
                3,
            );
        }
        add(format!("blk.{l}.post_ffw_norm.weight"), vec![hidden], 3);
        add(format!("blk.{l}.post_ffw_res_scale.weight"), vec![hidden], 4);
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
    let push_kv_u64 = |buf: &mut Vec<u8>, k: &str, v: u64| {
        push_str(buf, k);
        buf.extend_from_slice(&10u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_bool = |buf: &mut Vec<u8>, k: &str, v: bool| {
        push_str(buf, k);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(v));
    };
    let push_kv_bool_arr = |buf: &mut Vec<u8>, k: &str, vals: &[bool]| {
        push_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&7u32.to_le_bytes()); // BOOL
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            buf.push(u8::from(b));
        }
    };

    let kv_count = 35u64;
    let mut hdr = Vec::with_capacity(4 << 20);
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&kv_count.to_le_bytes());

    push_kv_str(&mut hdr, "general.architecture", "ergo");
    push_kv_str(&mut hdr, "general.name", "synthetic-ergo-rht256");
    push_kv_u32(&mut hdr, "ergo.block_count", layers as u32);
    push_kv_u32(&mut hdr, "ergo.context_length", 4096);
    push_kv_u32(&mut hdr, "ergo.embedding_length", hidden as u32);
    push_kv_u32(&mut hdr, "ergo.feed_forward_length", dense_inter as u32);
    push_kv_u32(&mut hdr, "ergo.attention.head_count", q_heads as u32);
    push_kv_u32(&mut hdr, "ergo.attention.head_count_kv", kv_heads as u32);
    push_kv_u32(&mut hdr, "ergo.attention.key_length", head_dim as u32);
    push_kv_u32(&mut hdr, "ergo.attention.value_length", head_dim as u32);
    push_kv_f32(&mut hdr, "ergo.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_u32(&mut hdr, "ergo.attention.sliding_window", 256);
    let swa_pattern: Vec<bool> = (0..layers).map(|l| (l + 1) % 4 != 0).collect();
    push_kv_bool_arr(&mut hdr, "ergo.attention.sliding_window_pattern", &swa_pattern);
    push_kv_f32(&mut hdr, "ergo.attention.global_scale", 1.15);
    push_kv_f32(&mut hdr, "ergo.rope.freq_base", 10_000.0);
    push_kv_u32(&mut hdr, "ergo.rope.dimension_count", head_dim as u32);
    let layer_is_moe: Vec<bool> = (0..layers).map(|l| l > 0).collect();
    push_kv_bool_arr(&mut hdr, "ergo.layer_is_moe", &layer_is_moe);
    push_kv_u32(&mut hdr, "ergo.leading_dense_block_count", 1);
    push_kv_u32(&mut hdr, "ergo.expert_count", experts as u32);
    push_kv_u32(&mut hdr, "ergo.expert_used_count", selected as u32);
    push_kv_u32(&mut hdr, "ergo.expert_feed_forward_length", expert_inter as u32);
    push_kv_u32(
        &mut hdr,
        "ergo.expert_shared_feed_forward_length",
        shared_inter as u32,
    );
    push_kv_f32(&mut hdr, "ergo.expert_weights_scale", 1.0);
    push_kv_bool(&mut hdr, "ergo.expert_weights_norm", true);
    push_kv_u32(&mut hdr, "ergo.expert_gating_func", 2);
    push_kv_u64(&mut hdr, "magnitude.input_basis.version", 1);
    push_kv_str(&mut hdr, "magnitude.input_basis.kind", "rht256");
    push_kv_u64(&mut hdr, "magnitude.input_basis.seed", 0x4120_E260);

    // Minimal GPT-2 byte-level vocabulary
    let mut alphabet: Vec<u8> = Vec::new();
    for b in 33u8..=126 {
        alphabet.push(b);
    }
    for b in 161u8..=172 {
        alphabet.push(b);
    }
    for b in 174u8..=255 {
        alphabet.push(b);
    }
    let mut codes: Vec<u32> = alphabet.iter().map(|&b| b as u32).collect();
    let mut next_code = 256u32;
    for b in 0u8..=255 {
        if !alphabet.contains(&b) {
            alphabet.push(b);
            codes.push(next_code);
            next_code += 1;
        }
    }
    let mut byte_pieces = vec![String::new(); 256];
    for (b, code) in alphabet.into_iter().zip(codes) {
        byte_pieces[b as usize] = char::from_u32(code).unwrap().to_string();
    }
    push_kv_str(&mut hdr, "tokenizer.ggml.model", "gpt2");
    push_kv_str(&mut hdr, "tokenizer.ggml.pre", "qwen35");
    push_str(&mut hdr, "tokenizer.ggml.tokens");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&vocab.to_le_bytes());
    for i in 0..vocab {
        if (i as usize) < 256 {
            push_str(&mut hdr, &byte_pieces[i as usize]);
        } else if i + 1 == vocab {
            push_str(&mut hdr, "<|eos|>");
        } else {
            push_str(&mut hdr, &format!("t{i}"));
        }
    }
    push_str(&mut hdr, "tokenizer.ggml.token_type");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&5u32.to_le_bytes());
    hdr.extend_from_slice(&vocab.to_le_bytes());
    for i in 0..vocab {
        let ty: i32 = if i + 1 == vocab { 3 } else { 1 };
        hdr.extend_from_slice(&ty.to_le_bytes());
    }
    push_str(&mut hdr, "tokenizer.ggml.merges");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
    push_kv_u32(&mut hdr, "tokenizer.ggml.eos_token_id", (vocab - 1) as u32);
    push_kv_str(&mut hdr, "tokenizer.chat_template", "{{ messages[0].content }}");

    let q2k_type = magnitude_artifacts::gguf::Encoding::Q2K.ggml_id();
    let f32_type = magnitude_artifacts::gguf::Encoding::F32.ggml_id();
    let mut offset = 0u64;
    for (name, shape, kind, nbytes) in &tensors {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &dim in shape.iter().rev() {
            hdr.extend_from_slice(&dim.to_le_bytes());
        }
        hdr.extend_from_slice(&(if *kind == 0 { q2k_type } else { f32_type }).to_le_bytes());
        hdr.extend_from_slice(&offset.to_le_bytes());
        offset = (offset + *nbytes).div_ceil(32) * 32;
    }
    let aligned_hdr = hdr.len().div_ceil(32) * 32;
    hdr.resize(aligned_hdr, 0);

    let file = std::fs::File::create(path)?;
    let mut w = BufWriter::with_capacity(8 << 20, file);
    w.write_all(&hdr)?;

    let pattern_blocks = 2048usize;
    let mut q2k_pattern = vec![0u8; pattern_blocks * 84];
    let mut rng: u64 = 0x4120_e260_9e37_79b9;
    for blk in 0..pattern_blocks {
        let base = blk * 84;
        for b in 0..16 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            q2k_pattern[base + b] = ((rng >> 56) as u8 & 0x03).max(1);
        }
        for b in 16..80 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            q2k_pattern[base + b] = (rng >> 56) as u8;
        }
        q2k_pattern[base + 80] = 0x00;
        q2k_pattern[base + 81] = 0x18;
        q2k_pattern[base + 82] = 0x00;
        q2k_pattern[base + 83] = 0x00;
    }

    let f32_ones: Vec<u8> = (0..16384).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let mut f32_small = Vec::with_capacity(65536 * 4);
    let mut f32_pos_varied = Vec::with_capacity(65536 * 4);
    let mut f32_signed_varied = Vec::with_capacity(65536 * 4);
    for _ in 0..65536 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((rng >> 40) as f32) / ((1u64 << 24) as f32);
        f32_small.extend_from_slice(&((u - 0.5) * 0.02).to_le_bytes());
        f32_pos_varied.extend_from_slice(&(0.75 + u * 0.5).to_le_bytes());
        f32_signed_varied.extend_from_slice(&((u - 0.5) * 1.2).to_le_bytes());
    }
    let pad_zeros = [0u8; 32];

    for (_, _, kind, nbytes) in &tensors {
        let mut remaining = *nbytes as usize;
        let src: &[u8] = match kind {
            0 => &q2k_pattern,
            1 => &f32_ones,
            2 => &f32_small,
            3 => &f32_pos_varied,
            _ => &f32_signed_varied,
        };
        while remaining > 0 {
            let chunk = remaining.min(src.len());
            w.write_all(&src[..chunk])?;
            remaining -= chunk;
        }
        let rem = (*nbytes % 32) as usize;
        if rem != 0 {
            w.write_all(&pad_zeros[..32 - rem])?;
        }
    }
    w.flush()?;
    Ok(())
}

/// Issue #412 E2E hardware proof (Part 1): Ergo (`GatedPostNorm` + `rht256` +
/// `ffn_exp_out_norm` + `ffn_shexp_out_norm` + local SWA + global NoPE +
/// leading dense layer) in **resident `ExpertOwned`** P=2 vs P=1 parity
/// (including 2-microbatch pipelined 128-row prefill).
#[test]
fn ergo_gated_post_norm_rht256_2gpu_resident_expert_owned_e2e() {
    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-ergo-resident-2gpu-{}.gguf",
        std::process::id()
    ));
    let _cleanup = TempGgufCleanup(Some(gguf_path.clone()));
    let (layers, hidden, q_heads, kv_heads, head_dim, dense_inter, experts, selected, expert_inter, shared_inter, vocab) =
        (4, 1024, 8, 2, 128, 1024, 16, 4, 512, 512, 1024);
    write_synthetic_ergo_gguf(
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        dense_inter,
        experts,
        selected,
        expert_inter,
        shared_inter,
        vocab,
    )
    .expect("write synthetic Ergo GGUF");
    run_synthetic_2gpu_parity_and_bench_with_experts(
        "Ergo GatedPostNorm+Rht256 Resident ExpertOwned",
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        dense_inter,
        vocab,
        None,
        false,
        Some(experts),
    );
}

/// Issue #412 E2E hardware proof (Part 2): Ergo (`GatedPostNorm` + `rht256` +
/// `ffn_exp_out_norm` + `ffn_shexp_out_norm` + local SWA + global NoPE +
/// leading dense layer) in **streamed `MeshExpertBank` Disjoint EP** P=2 vs P=1
/// parity with forced host misses, `StepRoute::Grouped`, and decode-tail chunking.
#[test]
fn ergo_gated_post_norm_rht256_2gpu_streamed_bank_e2e() {
    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-ergo-streamed-2gpu-{}.gguf",
        std::process::id()
    ));
    let _cleanup = TempGgufCleanup(Some(gguf_path.clone()));
    let (layers, hidden, q_heads, kv_heads, head_dim, dense_inter, experts, selected, expert_inter, shared_inter, vocab) =
        (4, 1024, 8, 2, 128, 1024, 96, 8, 768, 512, 1024);
    write_synthetic_ergo_gguf(
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        dense_inter,
        experts,
        selected,
        expert_inter,
        shared_inter,
        vocab,
    )
    .expect("write synthetic streamed Ergo GGUF");
    let tight_cap = magnitude_executor::WeightBound::Room(64 << 20);
    run_synthetic_2gpu_parity_and_bench_with_experts(
        "Ergo GatedPostNorm+Rht256 Streamed MeshExpertBank",
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        dense_inter,
        vocab,
        Some(tight_cap),
        true,
        None,
    );
}

/// Synthetic Ergo GGUF matching `magnitudedev/Ergo-GGUF/MXFP4`:
/// MXFP8 (`F8E4M3` + `I8` E8M0 scales, `V1_MXFP8_UE8M0` operand recipe) on all
/// non-routed projections, MXFP4 (`Mxfp4`, no `rht256`) on routed experts with
/// `ReluSquared` and `ffn_exp_out_norm`, `BF16` norms/routers, `rms_norm_eps = 1e-12`,
/// local SWA + global NoPE, and `GatedPostNorm`.
///
/// `up_exps_e8m0` controls the E8M0 scale byte on `ffn_up_exps.weight` (e.g.
/// `134` = 2^7 so `up_proj(x)` easily exceeds 2885 and `ReluSquared` exceeds
/// `127 * 65520 = 8.32e6`, exercising Metal 4 NAX INT8 scale overflow fallback
/// as well as F32/BF16 stability across every backend).
#[allow(clippy::too_many_arguments)]
fn write_synthetic_ergo_mxfp4_gguf(
    path: &std::path::Path,
    layers: u64,
    hidden: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    dense_inter: u64,
    experts: u64,
    selected: u64,
    expert_inter: u64,
    shared_inter: u64,
    vocab: u64,
    up_exps_e8m0: u8,
) -> std::io::Result<()> {
    use magnitude_artifacts::gguf::Encoding;
    use std::io::{BufWriter, Write};

    assert!(layers >= 2);
    assert_eq!(hidden % 32, 0);
    assert_eq!(dense_inter % 32, 0);
    assert_eq!(expert_inter % 32, 0);
    assert_eq!(shared_inter % 32, 0);

    let mxfp4_bytes = |shape: &[u64]| -> u64 {
        let total: u64 = shape.iter().product();
        assert_eq!(total % 32, 0);
        (total / 32) * 17
    };
    let elem_bytes = |shape: &[u64], enc: Encoding| -> u64 {
        let total: u64 = shape.iter().product();
        match enc {
            Encoding::Mxfp4 => mxfp4_bytes(shape),
            Encoding::F8E4M3 | Encoding::I8 => total,
            Encoding::BF16 => total * 2,
            Encoding::F32 => total * 4,
            other => panic!("unexpected encoding {other:?}"),
        }
    };

    // Fill kind:
    // 0 = F8E4M3 small signed bytes
    // 1 = I8 E8M0 scale = 123 (2^-4 = 0.0625)
    // 2 = MXFP4 small (E8M0 = 123)
    // 3 = MXFP4 high-scale up_exps (E8M0 = up_exps_e8m0)
    // 4 = BF16 ones
    // 5 = BF16 small signed (router weights)
    // 6 = F32 small signed (router biases)
    // 7 = BF16 varied positive (~0.75..1.25)
    // 8 = BF16 varied signed (~-0.6..0.6)
    let mut tensors: Vec<(String, Vec<u64>, Encoding, u8, u64)> = Vec::new();
    let mut recipe_tensors: Vec<String> = Vec::new();
    let push_tensor = |tensors: &mut Vec<(String, Vec<u64>, Encoding, u8, u64)>,
                       name: String,
                       shape: Vec<u64>,
                       enc: Encoding,
                       kind: u8| {
        let nbytes = elem_bytes(&shape, enc);
        tensors.push((name, shape, enc, kind, nbytes));
    };
    let push_mxfp8 = |tensors: &mut Vec<(String, Vec<u64>, Encoding, u8, u64)>,
                      recipe_tensors: &mut Vec<String>,
                      name: String,
                      rows: u64,
                      cols: u64,
                      with_recipe: bool| {
        let scale_name = format!("{}.scale", name.strip_suffix(".weight").unwrap());
        if with_recipe {
            recipe_tensors.push(name.clone());
        }
        let nbytes_w = elem_bytes(&[rows, cols], Encoding::F8E4M3);
        tensors.push((name, vec![rows, cols], Encoding::F8E4M3, 0, nbytes_w));
        let nbytes_s = elem_bytes(&[rows, cols / 32], Encoding::I8);
        tensors.push((scale_name, vec![rows, cols / 32], Encoding::I8, 1, nbytes_s));
    };

    push_mxfp8(&mut tensors, &mut recipe_tensors, "token_embd.weight".into(), vocab, hidden, false);
    push_tensor(&mut tensors, "output_norm.weight".into(), vec![hidden], Encoding::BF16, 4);
    push_mxfp8(&mut tensors, &mut recipe_tensors, "output.weight".into(), vocab, hidden, true);

    for l in 0..layers {
        push_tensor(&mut tensors, format!("blk.{l}.attn_norm.weight"), vec![hidden], Encoding::BF16, 4);
        push_mxfp8(&mut tensors, &mut recipe_tensors, format!("blk.{l}.attn_q.weight"), q_heads * head_dim, hidden, true);
        push_tensor(&mut tensors, format!("blk.{l}.attn_q_norm.weight"), vec![head_dim], Encoding::BF16, 4);
        push_mxfp8(&mut tensors, &mut recipe_tensors, format!("blk.{l}.attn_k.weight"), kv_heads * head_dim, hidden, true);
        push_tensor(&mut tensors, format!("blk.{l}.attn_k_norm.weight"), vec![head_dim], Encoding::BF16, 4);
        push_mxfp8(&mut tensors, &mut recipe_tensors, format!("blk.{l}.attn_v.weight"), kv_heads * head_dim, hidden, true);
        push_mxfp8(&mut tensors, &mut recipe_tensors, format!("blk.{l}.attn_output.weight"), hidden, q_heads * head_dim, true);
        push_tensor(&mut tensors, format!("blk.{l}.post_attention_norm.weight"), vec![hidden], Encoding::BF16, 7);
        push_tensor(&mut tensors, format!("blk.{l}.post_attention_res_scale.weight"), vec![hidden], Encoding::BF16, 8);

        push_tensor(&mut tensors, format!("blk.{l}.ffn_norm.weight"), vec![hidden], Encoding::BF16, 4);
        if l == 0 {
            push_mxfp8(&mut tensors, &mut recipe_tensors, format!("blk.{l}.ffn_up.weight"), dense_inter, hidden, true);
            push_mxfp8(&mut tensors, &mut recipe_tensors, format!("blk.{l}.ffn_down.weight"), hidden, dense_inter, true);
        } else {
            push_tensor(&mut tensors, format!("blk.{l}.ffn_gate_inp.weight"), vec![experts, hidden], Encoding::BF16, 5);
            push_tensor(&mut tensors, format!("blk.{l}.exp_probs_b.bias"), vec![experts], Encoding::F32, 6);
            push_tensor(
                &mut tensors,
                format!("blk.{l}.ffn_up_exps.weight"),
                vec![experts, expert_inter, hidden],
                Encoding::Mxfp4,
                3,
            );
            push_tensor(
                &mut tensors,
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![experts, hidden, expert_inter],
                Encoding::Mxfp4,
                2,
            );
            push_tensor(
                &mut tensors,
                format!("blk.{l}.ffn_exp_out_norm.weight"),
                vec![experts, hidden],
                Encoding::BF16,
                7,
            );
            push_mxfp8(&mut tensors, &mut recipe_tensors, format!("blk.{l}.ffn_up_shexp.weight"), shared_inter, hidden, true);
            push_mxfp8(&mut tensors, &mut recipe_tensors, format!("blk.{l}.ffn_down_shexp.weight"), hidden, shared_inter, true);
            push_tensor(&mut tensors, format!("blk.{l}.ffn_shexp_out_norm.weight"), vec![hidden], Encoding::BF16, 7);
        }
        push_tensor(&mut tensors, format!("blk.{l}.post_ffw_norm.weight"), vec![hidden], Encoding::BF16, 7);
        push_tensor(&mut tensors, format!("blk.{l}.post_ffw_res_scale.weight"), vec![hidden], Encoding::BF16, 8);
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
    let push_kv_bool = |buf: &mut Vec<u8>, k: &str, v: bool| {
        push_str(buf, k);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(v));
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
    let push_kv_str_arr = |buf: &mut Vec<u8>, k: &str, vals: &[&str]| {
        push_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            push_str(buf, s);
        }
    };

    let kv_count = 35u64;
    let mut hdr = Vec::with_capacity(4 << 20);
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&kv_count.to_le_bytes());

    push_kv_str(&mut hdr, "general.architecture", "ergo");
    push_kv_str(&mut hdr, "general.name", "synthetic-ergo-mxfp4");
    push_kv_u32(&mut hdr, "ergo.block_count", layers as u32);
    push_kv_u32(&mut hdr, "ergo.context_length", 4096);
    push_kv_u32(&mut hdr, "ergo.embedding_length", hidden as u32);
    push_kv_u32(&mut hdr, "ergo.feed_forward_length", dense_inter as u32);
    push_kv_u32(&mut hdr, "ergo.attention.head_count", q_heads as u32);
    push_kv_u32(&mut hdr, "ergo.attention.head_count_kv", kv_heads as u32);
    push_kv_u32(&mut hdr, "ergo.attention.key_length", head_dim as u32);
    push_kv_u32(&mut hdr, "ergo.attention.value_length", head_dim as u32);
    push_kv_f32(&mut hdr, "ergo.attention.layer_norm_rms_epsilon", 1e-12);
    push_kv_u32(&mut hdr, "ergo.attention.sliding_window", 512);
    let swa_pattern: Vec<bool> = (0..layers).map(|l| (l + 1) % 4 != 0).collect();
    push_kv_bool_arr(&mut hdr, "ergo.attention.sliding_window_pattern", &swa_pattern);
    push_kv_f32(&mut hdr, "ergo.attention.global_scale", 1.15);
    push_kv_f32(&mut hdr, "ergo.rope.freq_base", 10_000.0);
    push_kv_u32(&mut hdr, "ergo.rope.dimension_count", head_dim as u32);
    let layer_is_moe: Vec<bool> = (0..layers).map(|l| l > 0).collect();
    push_kv_bool_arr(&mut hdr, "ergo.layer_is_moe", &layer_is_moe);
    push_kv_u32(&mut hdr, "ergo.leading_dense_block_count", 1);
    push_kv_u32(&mut hdr, "ergo.expert_count", experts as u32);
    push_kv_u32(&mut hdr, "ergo.expert_used_count", selected as u32);
    push_kv_u32(&mut hdr, "ergo.expert_feed_forward_length", expert_inter as u32);
    push_kv_u32(&mut hdr, "ergo.expert_shared_feed_forward_length", shared_inter as u32);
    push_kv_f32(&mut hdr, "ergo.expert_weights_scale", 1.0);
    push_kv_bool(&mut hdr, "ergo.expert_weights_norm", true);
    push_kv_u32(&mut hdr, "ergo.expert_gating_func", 2);
    push_kv_u32(&mut hdr, "ergo.operand_recipe.version", 1);
    let recipe_tensor_refs: Vec<&str> = recipe_tensors.iter().map(String::as_str).collect();
    push_kv_str_arr(&mut hdr, "ergo.operand_recipe.tensors", &recipe_tensor_refs);
    let recipe_id = magnitude_family_contracts::ScaledActivations::V1_MXFP8_UE8M0;
    let recipe_ids: Vec<&str> = vec![recipe_id; recipe_tensors.len()];
    push_kv_str_arr(&mut hdr, "ergo.operand_recipe.recipes", &recipe_ids);

    // Minimal GPT-2 byte-level vocabulary
    let mut alphabet: Vec<u8> = Vec::new();
    for b in 33u8..=126 {
        alphabet.push(b);
    }
    for b in 161u8..=172 {
        alphabet.push(b);
    }
    for b in 174u8..=255 {
        alphabet.push(b);
    }
    let mut codes: Vec<u32> = alphabet.iter().map(|&b| b as u32).collect();
    let mut next_code = 256u32;
    for b in 0u8..=255 {
        if !alphabet.contains(&b) {
            alphabet.push(b);
            codes.push(next_code);
            next_code += 1;
        }
    }
    let mut byte_pieces = vec![String::new(); 256];
    for (b, code) in alphabet.into_iter().zip(codes) {
        byte_pieces[b as usize] = char::from_u32(code).unwrap().to_string();
    }
    push_kv_str(&mut hdr, "tokenizer.ggml.model", "gpt2");
    push_kv_str(&mut hdr, "tokenizer.ggml.pre", "qwen35");
    push_str(&mut hdr, "tokenizer.ggml.tokens");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&vocab.to_le_bytes());
    for i in 0..vocab {
        if (i as usize) < 256 {
            push_str(&mut hdr, &byte_pieces[i as usize]);
        } else if i + 1 == vocab {
            push_str(&mut hdr, "<|eos|>");
        } else {
            push_str(&mut hdr, &format!("t{i}"));
        }
    }
    push_str(&mut hdr, "tokenizer.ggml.token_type");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&5u32.to_le_bytes());
    hdr.extend_from_slice(&vocab.to_le_bytes());
    for i in 0..vocab {
        let ty: i32 = if i + 1 == vocab { 3 } else { 1 };
        hdr.extend_from_slice(&ty.to_le_bytes());
    }
    push_str(&mut hdr, "tokenizer.ggml.merges");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
    push_kv_u32(&mut hdr, "tokenizer.ggml.eos_token_id", (vocab - 1) as u32);
    push_kv_str(&mut hdr, "tokenizer.chat_template", "{{ messages[0].content }}");

    let mut offset = 0u64;
    for (name, shape, enc, _, nbytes) in &tensors {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &dim in shape.iter().rev() {
            hdr.extend_from_slice(&dim.to_le_bytes());
        }
        hdr.extend_from_slice(&enc.ggml_id().to_le_bytes());
        hdr.extend_from_slice(&offset.to_le_bytes());
        offset = (offset + *nbytes).div_ceil(32) * 32;
    }
    let aligned_hdr = hdr.len().div_ceil(32) * 32;
    hdr.resize(aligned_hdr, 0);

    let file = std::fs::File::create(path)?;
    let mut w = BufWriter::with_capacity(8 << 20, file);
    w.write_all(&hdr)?;

    let mut rng: u64 = 0x6060_e260_9e37_79b9;
    let next_u64 = |state: &mut u64| -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *state
    };
    let f32_to_bf16_le = |v: f32| -> [u8; 2] { ((v.to_bits() >> 16) as u16).to_le_bytes() };

    // Valid finite E4M3 codes (small magnitudes ~0.25..2.0, avoiding 0x7f/0xff NaN)
    const E4M3_POOL: [u8; 8] = [0x28, 0x30, 0x38, 0x40, 0xa8, 0xb0, 0xb8, 0xc0];
    let mut f8_pattern = vec![0u8; 65536];
    for b in &mut f8_pattern {
        *b = E4M3_POOL[(next_u64(&mut rng) >> 61) as usize];
    }
    let scale_small = vec![121u8; 65536]; // 2^-6

    let make_mxfp4_pattern = |e8m0: u8, seed: u64| -> Vec<u8> {
        let mut s = seed;
        let blocks = 4096usize;
        let mut buf = vec![0u8; blocks * 17];
        for blk in 0..blocks {
            let base = blk * 17;
            buf[base] = e8m0;
            for j in 1..17 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                buf[base + j] = (s >> 56) as u8;
            }
        }
        buf
    };
    let mxfp4_small = make_mxfp4_pattern(121, 0x1111_2222_3333_4444);
    let mxfp4_up = make_mxfp4_pattern(up_exps_e8m0, 0x5555_6666_7777_8888);

    let bf16_ones: Vec<u8> = (0..16384).flat_map(|_| f32_to_bf16_le(1.0)).collect();
    let mut bf16_small = Vec::with_capacity(65536 * 2);
    let mut f32_small = Vec::with_capacity(65536 * 4);
    let mut bf16_pos_varied = Vec::with_capacity(65536 * 2);
    let mut bf16_signed_varied = Vec::with_capacity(65536 * 2);
    for _ in 0..65536 {
        let u = ((next_u64(&mut rng) >> 40) as f32) / ((1u64 << 24) as f32);
        bf16_small.extend_from_slice(&f32_to_bf16_le((u - 0.5) * 0.2));
        f32_small.extend_from_slice(&((u - 0.5) * 0.05).to_le_bytes());
        bf16_pos_varied.extend_from_slice(&f32_to_bf16_le(0.75 + u * 0.5));
        bf16_signed_varied.extend_from_slice(&f32_to_bf16_le((u - 0.5) * 1.2));
    }
    let pad_zeros = [0u8; 32];

    for (_, _, _, kind, nbytes) in &tensors {
        let mut remaining = *nbytes as usize;
        let src: &[u8] = match kind {
            0 => &f8_pattern,
            1 => &scale_small,
            2 => &mxfp4_small,
            3 => &mxfp4_up,
            4 => &bf16_ones,
            5 => &bf16_small,
            6 => &f32_small,
            7 => &bf16_pos_varied,
            _ => &bf16_signed_varied,
        };
        while remaining > 0 {
            let chunk = remaining.min(src.len());
            w.write_all(&src[..chunk])?;
            remaining -= chunk;
        }
        let rem = (*nbytes % 32) as usize;
        if rem != 0 {
            w.write_all(&pad_zeros[..32 - rem])?;
        }
    }
    w.flush()?;
    Ok(())
}

/// Issue #606 regression test: single-GPU Ergo MXFP4+MXFP8 (with high-scale
/// `ReluSquared` activations exceeding `127 * 65520 = 8.32e6`, `ffn_exp_out_norm`,
/// `ffn_shexp_out_norm`, `GatedPostNorm`, local SWA + global NoPE, `eps = 1e-12`)
/// across resident, streamed single-window, and streamed multi-window (`windows > 1`)
/// plans with both Dense (BF16) and Affine (K8V4) KV caches.
#[test]
fn ergo_mxfp4_single_gpu_resident_and_streamed_e2e() {
    let catalog = Devices::discover(&[]).expect("discover devices");
    let topology = catalog.topology();
    let Some(gpu) = topology
        .executors()
        .iter()
        .find(|ex| {
            matches!(ex.backend(), BackendName::Metal | BackendName::Cuda | BackendName::Vulkan)
                && matches!(ex.availability(), Availability::Available)
                && matches!(
                    ex.kind(),
                    ExecutorKind::DiscreteGpu | ExecutorKind::IntegratedGpu
                )
        })
    else {
        eprintln!("SKIP ergo_mxfp4_single_gpu_resident_and_streamed_e2e: no GPU available");
        return;
    };
    let selector = gpu.selector();
    let device = catalog.open(gpu.id()).expect("open GPU device");
    let gguf_path = std::env::temp_dir().join(format!(
        "magnitude-ergo-mxfp4-606-{}.gguf",
        std::process::id()
    ));
    let _cleanup = TempGgufCleanup(Some(gguf_path.clone()));
    // 4 layers (1 dense + 3 MoE with SWA on layers 0,1,2 and global NoPE on layer 3),
    // 64 experts (top-8), hidden=1024, expert_inter=512, high up_exps E8M0=137 (2^10)
    // so `up_proj(x)` reaches ~10^4 and `ReluSquared` exceeds 10^8 (> 127 * 65520).
    let (layers, hidden, q_heads, kv_heads, head_dim, dense_inter, experts, selected, expert_inter, shared_inter, vocab) =
        (4, 1024, 8, 2, 128, 1024, 64, 8, 512, 512, 1024);
    write_synthetic_ergo_mxfp4_gguf(
        &gguf_path,
        layers,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        dense_inter,
        experts,
        selected,
        expert_inter,
        shared_inter,
        vocab,
        137,
    )
    .expect("write synthetic Ergo MXFP4 GGUF");

    let run_case = |label: &str, kv_codec: KvCodec, weight_bound: Option<magnitude_executor::WeightBound>, prompt_len: usize, decode_steps: usize| -> (Vec<f32>, Vec<u32>, u64) {
        let limits = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(128),
            decode_tokens: 32,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let resolved = EngineConfiguration {
            package: PackageOptions::single(gguf_path.clone(), ProjectorSelection::Disabled, None),
            model: ModelPolicy {
                draft_policy: None,
                method: ModelMethod::Plain,
                mtp_proposals: None,
                kv_codec: Some(kv_codec),
                lookahead: false,
                exported_logits_rows: 1,
                numerical_profile: None,
                weight_bound,
                record_routes: false,
            },
            context_tokens: Some(512),
            image_cells: None,
            service: limits,
            path: ExecutionPath::Native,
            device: DeviceRequest::Selector(selector),
            kernel_cache: resolve_test_kernel_cache(weight_bound),
            release: ReleaseRate::of_machine(None),
        }
        .resolve()
        .expect("resolve synthetic Ergo MXFP4 manifest");
        if weight_bound.is_some() {
            settle_mesh_load_measurements(&resolved.manifest, std::slice::from_ref(&device), label);
        }
        let package = Arc::new(
            magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
                .expect("open synthetic Ergo MXFP4 package"),
        );
        let (mut domain, mut bindings, plan) =
            build_native_domain(&resolved.manifest, Arc::clone(&package))
                .unwrap_or_else(|e| panic!("{label}: build_native_domain failed: {e}"));
        let weight_bytes = plan.bytes().target_weights;
        eprintln!("[ergo-mxfp4-606] {label}: kv={kv_codec:?} bound={weight_bound:?} target_weights={weight_bytes}");

        let token_ids: Vec<TokenId> = (0..prompt_len)
            .map(|i| TokenId(((i * 19 + 5) % (vocab as usize)) as u32))
            .collect();
        let req = RequestId(606);
        let prep = PreparedModelInput::from_text_coordinates(
            TokenPlan::new(
                token_ids.clone(),
                InputLayout::new(token_ids.len(), vec![]).unwrap(),
            )
            .unwrap(),
            (0..token_ids.len()).map(|r| [r as i32; 3]).collect(),
        )
        .unwrap();
        domain.install_input(req, prep).unwrap();
        domain.open_served(&mut bindings, req, None).unwrap();

        let prefill_op = Operation::Forward {
            request: req,
            position: 0,
            tokens: token_ids.clone(),
            kind: WorkKind::Prefill,
            conditioning: None,
            demand: Demand::SELECT | Demand::LOGITS,
            select: vec![SelectSpec {
                sampling: Sampling::Greedy,
                seed: 0,
                position: token_ids.len() - 1,
                domain: 0,
                mask: None,
                shaping: Shaping::default(),
                history: None,
            }],
            committed: token_ids.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let ReservedResources::Target(res) = domain
            .reserve(&mut bindings, std::slice::from_ref(&prefill_op))
            .unwrap()
            .into_resources()
        else {
            panic!("{label}: expected target reservation");
        };
        let flight = domain
            .submit_target(bindings, std::slice::from_ref(&prefill_op), res)
            .unwrap_or_else(|e| panic!("{label}: prefill submit failed: {:?}", e.error()));
        let (mut done, mut bindings) = domain
            .finish_target(flight)
            .unwrap_or_else(|e| panic!("{label}: prefill finish failed: {e}"));
        let pending = done.pop().expect("prefill outcome");
        let (prefill_logits, mut next_tok) = match pending.outcome() {
            Outcome::Forward { rows, .. } => {
                let last = rows.last().expect("prefill row");
                let logits = last.logits.as_ref().expect("prefill logits").read_to_host().expect("read logits");
                let tok = match last.selected {
                    Some(Selected::Token(t)) => t.0,
                    other => panic!("{label}: expected Selected::Token, got {other:?}"),
                };
                (logits, tok)
            }
            other => panic!("{label}: unexpected prefill outcome {other:?}"),
        };
        domain
            .reconcile(pending, PhysicalDecision::rows(token_ids.len()))
            .unwrap();
        assert!(
            prefill_logits.iter().all(|v| v.is_finite()),
            "{label}: prefill logits contain non-finite values"
        );

        let mut generated = vec![next_tok];
        for step in 0..decode_steps {
            let decode_op = Operation::Forward {
                request: req,
                position: token_ids.len() + step,
                tokens: vec![TokenId(next_tok)],
                kind: WorkKind::Decode,
                conditioning: None,
                demand: Demand::SELECT | Demand::LOGITS,
                select: vec![SelectSpec {
                    sampling: Sampling::Greedy,
                    seed: 0,
                    position: 0,
                    domain: 0,
                    mask: None,
                    shaping: Shaping::default(),
                    history: None,
                }],
                committed: 1,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let ReservedResources::Target(res) = domain
                .reserve(&mut bindings, std::slice::from_ref(&decode_op))
                .unwrap()
                .into_resources()
            else {
                panic!("{label}: expected decode reservation");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(&decode_op), res)
                .unwrap_or_else(|e| panic!("{label}: decode step {step} submit failed: {:?}", e.error()));
            let (mut done, b) = domain
                .finish_target(flight)
                .unwrap_or_else(|e| panic!("{label}: decode step {step} finish failed: {e}"));
            bindings = b;
            let pending = done.pop().expect("decode outcome");
            match pending.outcome() {
                Outcome::Forward { rows, .. } => {
                    let last = rows.last().expect("decode row");
                    let logits = last.logits.as_ref().expect("decode logits").read_to_host().expect("read logits");
                    assert!(
                        logits.iter().all(|v| v.is_finite()),
                        "{label}: decode step {step} logits contain non-finite values"
                    );
                    next_tok = match last.selected {
                        Some(Selected::Token(t)) => t.0,
                        other => panic!("{label}: decode step {step} expected token, got {other:?}"),
                    };
                    generated.push(next_tok);
                }
                other => panic!("{label}: unexpected decode outcome {other:?}"),
            }
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        }
        domain.close(req).unwrap();
        (prefill_logits, generated, weight_bytes)
    };

    // 1. Resident reference (Dense BF16 KV and Affine K8V4 KV, M=56, M=55, M=72).
    let (res_dense_56, res_dense_toks, res_bytes) = run_case("resident-dense-56", KvCodec::Dense, None, 56, 8);
    let (res_dense_55, _, _) = run_case("resident-dense-55", KvCodec::Dense, None, 55, 8);
    let (res_dense_72, _, _) = run_case("resident-dense-72", KvCodec::Dense, None, 72, 4);
    let (res_k8v4_56, res_k8v4_toks, _) = run_case("resident-k8v4-56", KvCodec::AffineK8V4, None, 56, 8);
    assert_eq!(res_dense_55.len(), vocab as usize);
    assert_eq!(res_dense_72.len(), vocab as usize);

    // Probe this backend's exact expert-bank floor so single-window and multi-window
    // streamed room bounds adapt cleanly across Metal (~83 MiB floor) and CUDA (~141 MiB floor).
    let probe_bound = magnitude_executor::WeightBound::Room(1);
    let probe_resolved = EngineConfiguration {
        package: PackageOptions::single(gguf_path.clone(), ProjectorSelection::Disabled, None),
        model: ModelPolicy {
            draft_policy: None,
            method: ModelMethod::Plain,
            mtp_proposals: None,
            kv_codec: Some(KvCodec::Dense),
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound: Some(probe_bound),
            record_routes: false,
        },
        context_tokens: Some(512),
        image_cells: None,
        service: ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(128),
            decode_tokens: 32,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        },
        path: ExecutionPath::Native,
        device: DeviceRequest::Selector(selector),
        kernel_cache: resolve_test_kernel_cache(Some(probe_bound)),
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .expect("resolve Ergo MXFP4 floor probe manifest");
    let bank_floor =
        match magnitude_engine::composition::settle_load_measurements(&probe_resolved.manifest) {
            Err(magnitude_engine::error::LoadError::WeightBound(below)) => below.needed,
            other => panic!("expected WeightBoundBelowWeights for Room(1) probe, got {other:?}"),
        };
    assert!(
        bank_floor < res_bytes,
        "expected streamable expert bank (bank_floor {bank_floor} < resident {res_bytes})"
    );
    let single_window_room = bank_floor + ((res_bytes - bank_floor) * 2) / 3;
    let multi_window_room = (bank_floor + (1 << 20)).min(single_window_room - 1);

    // 2. Streamed single-window (windows == 1): tight enough to stream, large enough for 1 window.
    let (s1_logits, s1_toks, s1_bytes) = run_case(
        "streamed-w1-dense-56",
        KvCodec::Dense,
        Some(magnitude_executor::WeightBound::Room(single_window_room)),
        56,
        8,
    );
    assert!(s1_bytes < res_bytes, "expected streamed bank (target_weights {s1_bytes} < resident {res_bytes})");
    let max_diff_s1 = res_dense_56
        .iter()
        .zip(&s1_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[ergo-mxfp4-606] streamed ({single_window_room} B) vs resident max_diff={max_diff_s1:.4e} toks={s1_toks:?} ref={res_dense_toks:?}");
    assert!(max_diff_s1 < 1e-2, "streamed ({single_window_room} B) diverged from resident: max_diff={max_diff_s1}");
    assert_eq!(s1_toks, res_dense_toks, "streamed ({single_window_room} B) tokens diverged from resident");

    // 3. Streamed multi-window (windows > 1): tight room just above the bank floor forcing multiple expert pass windows!
    let (sm_logits, sm_toks, sm_bytes) = run_case(
        "streamed-multiwindow-k8v4-56",
        KvCodec::AffineK8V4,
        Some(magnitude_executor::WeightBound::Room(multi_window_room)),
        56,
        8,
    );
    assert!(
        sm_bytes < res_bytes && sm_bytes <= s1_bytes,
        "expected streamed bank no larger than single-window ({sm_bytes} <= {s1_bytes} < {res_bytes})"
    );
    if gpu.backend() == BackendName::Metal {
        assert!(sm_bytes < s1_bytes, "expected tighter streamed bank on Metal ({sm_bytes} < {s1_bytes})");
    }
    let max_diff_sm = res_k8v4_56
        .iter()
        .zip(&sm_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[ergo-mxfp4-606] streamed multi-window ({multi_window_room} B) vs resident max_diff={max_diff_sm:.4e} toks={sm_toks:?} ref={res_k8v4_toks:?}");
    assert!(max_diff_sm < 1e-2, "multi-window streamed ({multi_window_room} B) diverged from resident: max_diff={max_diff_sm}");
    assert_eq!(sm_toks, res_k8v4_toks, "multi-window streamed ({multi_window_room} B) tokens diverged from resident");
}
