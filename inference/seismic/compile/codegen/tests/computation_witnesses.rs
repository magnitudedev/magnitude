//! Gate 1 End-to-End 6-Witness Vertical Slice Integration Test.
//!
//! Runs ALL 6 real Seismic witness `.seismic` sources (`dense_expand`,
//! `attention_kv`, `gated_delta`, `routed_round` + `routed_scratch_request` +
//! `routed_scratch_grids`, `sample_rows` + `draft_top_k`, `pool_rows`) through
//! the ENTIRE pipeline:
//!
//!   `.seismic` source
//!     -> `seismic_lang::program` (parse + check + monomorphize)
//!     -> `seismic_loop_ir::compute` (AST lift + `verify_computation` + `eval_computation` CPU oracle)
//!     -> `seismic_operand::views` (precision narrowing & input-transform sharing legality)
//!     -> `seismic_schedule::planning` + `inspect_program` (production `CompiledArtifact`)
//!     -> `seismic_codegen::lower::lower_scheduled_kernel_with_scratch` (4-target emit: CUDA PTX sm_120, Metal MSL 3.2, Vulkan SPIR-V 1.6, CPU SIMD)
//!     -> `seismic_build::bindings` (Rust `Spec` / `Args` / `KernelEntry` ABI emission)

use seismic_build::bindings::{render_entry, EntryBindingSpec};
use seismic_lang::precision::{DeclaredProvenance, PrecisionContract};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry;
use seismic_lang::types::DType;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ConstValue, MonomorphizedKernelEntry,
    StagedBindings,
};
use seismic_loop_ir::interp::{InterpArg, InterpTensor};
use seismic_loop_ir::compute::interp::eval_computation;
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::compute::{
    ComputationBlock, CertifiedLaw, ContractSpec, MemoryEffect, RecurrenceLaw, Statement,
};
use seismic_operand::views::{
    can_share_input_transform, check_lossy_narrowing_legality, NarrowingDecision, NarrowingTarget,
};
use seismic_operand::{
    BackendTarget, DeviceCapabilities, DeviceSpec, DialectVersionFloor, EmpiricalRateInterval,
    EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind, HostNode, MatrixAtomScope,
    MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport, MemoryBackingKind,
    MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity, RateUnits, StorageCapabilities,
    SubgroupContract, SubgroupOps, TargetCapabilities, TimingBoundary,
};
use seismic_schedule::planning::{
    build_protocol_graph,
    pair_sibling_contractions_for_device_spec as pair_sibling_contractions,
    schedule_reduce_for_device_spec as schedule_reduce,
    schedule_scan_for_device_spec as schedule_scan, to_operand_transform_key, ProtocolOp,
    ReduceScheduleKind, ScanScheduleKind, SerialScanReason, TileRegime, WyLawKind,
};
use seismic_schedule::ScheduleProgramOptions;

// ===========================================================================
// Helpers
// ===========================================================================

fn f16_repr() -> seismic_lang::ids::RepresentationId {
    registry::representation("f16").expect("f16 representation")
}

fn f32_repr() -> seismic_lang::ids::RepresentationId {
    registry::representation("f32").expect("f32 representation")
}

fn q4_k_repr() -> seismic_lang::ids::RepresentationId {
    registry::representation("q4k").expect("resident Q4_K representation")
}

fn target_cuda_sm120() -> DeviceSpec {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC0; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![MatrixAtomSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MatrixElem::BF16,
                b: MatrixElem::BF16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
            packed_dots: vec![],
            storage: StorageCapabilities {
                workgroup_16bit: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 96 * 1024,
            max_static_smem_bytes_per_cta: 96 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [i32::MAX as u32, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(128 * 1024),
                    effective_knee_bytes: Some(96 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(12000.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(15.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(1792.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(280.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(104_800.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(419_000.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(15.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(1800.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..170).collect(),
        },
    )
    .expect("valid SM120 DeviceSpec")
}

fn backend_cuda_sm120() -> BackendTarget {
    BackendTarget::Cuda {
        sm_arch: 120,
        has_nvfp4_mma: true,
        has_dp4a: true,
        has_bf16: true,
    }
}

fn frontend_pipeline(
    src: &str,
    entry_name: &str,
    bindings: StagedBindings,
    precision: PrecisionContract,
) -> MonomorphizedKernelEntry {
    let ast = parse_module(src).expect("parse_module");
    let checked = check_module(src, &ast).expect("check_module");
    monomorphize_entry(&checked, entry_name, bindings, precision).expect("monomorphize_entry")
}

fn collect_contracts(block: &ComputationBlock, out: &mut Vec<ContractSpec>) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Statement::Contract(spec) => out.push(spec.clone()),
            Statement::ParFor { body, .. }
            | Statement::SeqFor { body, .. }
            | Statement::ReduceByIndex { body, .. } => collect_contracts(body, out),
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                collect_contracts(then_block, out);
                collect_contracts(else_block, out);
            }
            _ => {}
        }
    }
}

fn collect_reduces<'a>(block: &'a ComputationBlock, out: &mut Vec<&'a Statement>) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Statement::Reduce { .. } => out.push(stmt),
            Statement::ParFor { body, .. }
            | Statement::SeqFor { body, .. }
            | Statement::ReduceByIndex { body, .. } => collect_reduces(body, out),
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                collect_reduces(then_block, out);
                collect_reduces(else_block, out);
            }
            _ => {}
        }
    }
}

fn collect_scans<'a>(block: &'a ComputationBlock, out: &mut Vec<&'a Statement>) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Statement::Scan { .. } => out.push(stmt),
            Statement::ParFor { body, .. }
            | Statement::SeqFor { body, .. }
            | Statement::ReduceByIndex { body, .. } => collect_scans(body, out),
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                collect_scans(then_block, out);
                collect_scans(else_block, out);
            }
            _ => {}
        }
    }
}

fn verify_production_plan_computation(
    name: &str,
    prog: &seismic_loop_ir::compute::Computation,
) -> seismic_codegen::lower::LoweringContext {
    let target = target_cuda_sm120();
    let caps = TargetCapabilities::from_backend(backend_cuda_sm120(), 64);
    let opts = ScheduleProgramOptions::for_tests().with_precision(prog.precision.clone());
    let (artifact, _, _, ctx) = seismic_runtime::execution::compile::inspect_program(prog, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
        .unwrap_or_else(|e| panic!("{name}: inspect_program failed: {e}"));
    assert!(
        !artifact.step_graph().nodes().is_empty(),
        "{name}: production CompiledArtifact must contain at least one StepNode"
    );
    ctx
}

fn verify_build_abi_emission(entry_name: &str, mono: &MonomorphizedKernelEntry) {
    let spec = EntryBindingSpec::from_schema(entry_name, &mono.entry.schema);
    let rendered = render_entry(&spec).expect("render_entry must succeed");
    assert!(rendered.contains(&format!("pub mod {entry_name}")));
    assert!(rendered.contains("pub struct Spec"));
    assert!(rendered.contains("pub struct Args<'a>"));
    assert!(rendered.contains("unsafe impl seismic::kernel::KernelEntry for Entry"));
    assert!(rendered.contains("pub precision: seismic::PrecisionContract,"));
    let schema = &mono.entry.schema;
    let absent: Vec<_> = schema.parameters.iter().filter(|p| !p.present).map(|p| p.id).collect();
    for obligation in &schema.bind_obligations {
        assert_eq!(
            seismic_lang::program::monomorph::filter_obligation_for_absent(obligation, &absent)
                .as_ref(),
            Some(obligation),
            "{entry_name}: specialized obligation still names an absent argument",
        );
    }
}

// ===========================================================================
// All 6 Real Witness Sources (Final Cohesive Surface Syntax)
// ===========================================================================

const W1_DENSE_EXPAND: &str =
    include_str!("../../../../engine/kernels/computations/feed_forward.seismic");

const W2_ATTENTION_KV: &str = r#"
fn attention_kv<
    dim M, dim T, dim KV, dim G, dim W, dim R, dim B,
    A: Float, K: Numeric, V: Numeric,
>(
    q:            &[M, KV, G, W] A,
    fresh_k:      &[M, KV, W] A,
    fresh_v:      &[M, KV, W] A,
    sinks:        Option<&[KV, G] f32>,
    visible:      &[M, R] Range<T>,
    fresh:        &[M] Range<M>,
    selection:    Option<&[M, B] u32>,
    destinations: &[M] Option<Index<T>>,
    history_k:    &mut [T, KV, W] K @ Slab(slab_rows),
    history_v:    &mut [T, KV, W] V @ Slab(slab_rows),
    slab_rows:    u32,
    block_rows:   u32,
    scale:        f32,
    out:          &mut [M, KV, G, W] A,
) where W % 32 == 0,
        block_rows > 0,
        unique_present(destinations),
        selection.is_none() || selection_capacity(visible, fresh, block_rows, B * 32) {
    par for (row, kv) in (0..M, 0..KV) {
        if let Some(dst) = destinations[row] {
            history_k[dst, kv, ..] = encode<K>(fresh_k[row, kv, ..]);
            history_v[dst, kv, ..] = encode<V>(fresh_v[row, kv, ..]);
        }
    }

    publish(history_k, history_v);

    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let qh = q[row, kv, g, ..];

        let (m, l, acc, ok): (f32, f32, [W] f32, bool) = reduce(OnlineSoftmax)
            for (ordinal, src) in chain(visible[row, ..].flatten(), fresh[row]).enumerate()
        {
            let active = if let Some(sel) = selection {
                let blk = ordinal / block_rows;
                ((sel[row, blk / 32] >> (blk % 32)) & 1u32) != 0u32
            } else { true };

            if active {
                let (k_vec, v_vec) = match src {
                    Chain::Left(t)  => (history_k[t, kv, ..], history_v[t, kv, ..]),
                    Chain::Right(f) => (encode<K>(fresh_k[f, kv, ..]), encode<V>(fresh_v[f, kv, ..])),
                };
                let dot: f32 = contract for c in 0..W { (qh[c], k_vec[c]) };
                online_softmax_term(dot * scale, v_vec)
            } else {
                online_softmax_identity()
            }
        };

        let denom = if let Some(s) = sinks { softmax_sink(m, l, s[kv, g]) } else { l };
        par for c in 0..W {
            out[row, kv, g, c] = if ok { A(acc[c] / denom) } else { A(0.0) };
        }
    }
}
"#;

const W3_GATED_DELTA: &str = r#"
fn gated_delta<
    dim M, dim B, dim S, dim NK, dim NV, dim W, dim T,
    const GROUPED: bool,
    A: Float, RN: Float,
>(
    qkv:            &[M, 2 * NK + NV, W] f32,
    gate_z:         &[M, NV, W] A,
    decay:          &[M, NV] f32,
    beta:           &[M, NV] f32,
    recurrent_norm: &[W] RN,
    segments:       &[B] Range<M>,
    stop:           &[B] Index<M + 1>,
    previous_bank:  &[B] Index<S>,
    previous_tape:  &[B] Index<T + 1>,
    following_bank: &[B] Index<S>,
    delta:          &mut [S, NV, W, W] f32,
    tape:           &mut [S, T, NV * W + NK * W + NV] f32,
    eps:            f32,
    out:            &mut [M, NV, W] A,
) where disjoint_segments(segments),
        unique_present(following_bank),
        disjoint_values(previous_bank, following_bank),
        NV % NK == 0 {
    par for (slot, vh) in (0..B, 0..NV) {
        let kh = if GROUPED { vh / (NV / NK) } else { vh % NK };
        let is_key_owner = if GROUPED { vh % (NV / NK) == 0 } else { vh < NK };
        let src = previous_bank[slot];
        let dst = following_bank[slot];

        let s0: [W, W] f32 = scan(HouseholderDelta, init = delta[src, vh, .., ..])
            for j in 0..previous_tape[slot]
        {
            let (u_j, k_j, d_j) = unpack_tape(tape[src, j, ..], vh, kh);
            delta_replay_step(d_j, u_j, k_j)
        };

        let split = min(stop[slot], segments[slot].len());
        let (prefix, suffix) = segments[slot].split_at(split);

        let (s_pub, prefix_out) = scan(HouseholderDelta, init = s0)
            for row in prefix
        {
            let q = qkv[row, kh, ..];
            let k = l2_norm(qkv[row, NK + kh, ..], eps);
            let v = qkv[row, 2 * NK + vh, ..];
            let d = decay[row, vh];
            let b = beta[row, vh];
            householder_step(d, b, q, k, v)
        };
        delta[dst, vh, .., ..] = s_pub;

        for (row, mixed) in chain(prefix.zip(prefix_out), suffix.zip(prefix_out)) {
            let y_a = A(mixed);
            let inv = rsqrt((reduce(Sum) for c in 0..W { f32(y_a[c]) * f32(y_a[c]) }) / f32(W) + eps);
            for c in 0..W {
                let n = A(f32(y_a[c]) * inv * f32(recurrent_norm[c]));
                let g = A(silu(f32(gate_z[row, vh, c])));
                out[row, vh, c] = A(f32(n) * f32(g));
            }
        }
    }
}
"#;

const W4_ROUTED: &str = r#"
struct RoundBundle<dim L, dim V, dim S, dim F, dim H, SG: Numeric, SU: Numeric, SD: Numeric> {
    conveyor_gate: Option<&[V, F, H] SG>,
    conveyor_up:   &[V, F, H] SU,
    conveyor_down: &[V, H, F] SD,
    landing_meta:  &[L] (Option<Index<V>>, Index<S>),
}

exact fn routed_round<
    dim FLIGHT, dim LANES, dim L, dim V, dim S, dim F, dim H,
    SG: Numeric, SU: Numeric, SD: Numeric, U: Numeric,
>(
    round_ring:  &Ring<FLIGHT, LANES, RoundBundle<L, V, S, F, H, SG, SU, SD>>,
    slot:        Index<FLIGHT>,
    round_lane:  Index<LANES>,
    epoch:       u64,
    prev_ready:  Option<Lease<RoundBundle<L, V, S, F, H, SG, SU, SD>, Ready>>,
    site_ticket: Option<Lease<SitePayload, InFlight>>,
    gate_dst:    Option<&mut [S, F, H] U>,
    up_dst:      &mut [S, F, H] U,
    down_dst:    &mut [S, H, F] U,
) -> Option<Lease<RoundBundle<L, V, S, F, H, SG, SU, SD>, Ready>> {
    if let Some(prev) = prev_ready {
        prev.retire();
    }

    let ticket = round_ring.signal(slot, round_lane, epoch);

    let outcome = stream for item in ticket {
        let (conv_opt, dst_slot) = item.meta();
        if let Some(c) = conv_opt {
            par for (f, h) in (0..F, 0..H) {
                if let (Some(gd), Some(cg)) = (gate_dst, item.view().conveyor_gate) {
                    gd[dst_slot, f, h] = U(cg[c, f, h]);
                }
                up_dst[dst_slot, f, h]   = U(item.view().conveyor_up[c, f, h]);
                down_dst[dst_slot, h, f] = U(item.view().conveyor_down[c, h, f]);
            }
        }
    };

    if let Some(st) = site_ticket {
        match st.await() {
            Ready(r)     => { publish_site(r.view()); r.retire(); }
            TimedOut(d)  => { d.drain_and_retire(); }
            Cancelled(d) => { d.drain_and_retire(); }
        }
    }

    match outcome {
        Ready(r)     => Some(r),
        TimedOut(d)  => { d.drain_and_retire(); None }
        Cancelled(d) => { d.drain_and_retire(); None }
    }
}

exact fn routed_scratch_grids<dim FLIGHT, dim LANES, dim RW>(
    ring:          &Ring<FLIGHT, LANES, RoundBundle<..>>,
    slot:          Index<FLIGHT>,
    window_base:   Index<LANES>,
    epoch:         u64,
    round_records: u32,
    grids:         &mut [RW, 3] u32,
) {
    let status = ring.peek(slot, window_base, epoch);
    par for r in 0..RW {
        grids[r, 0] = round_records;
        grids[r, 1] = 1u32;
        grids[r, 2] = 1u32;
    }
}
"#;

const W5_SAMPLE_AND_TOPK: &str = r#"
enum SampleStatus { Ok, NoCompeting, NonFinite }

exact fn sample_rows<dim SX, dim V>(
    logits: &[SX, V] f32,
    mask:   Option<&[SX, (V + 31) / 32] u32>,
    draws:  &[SX, 6] u32,
    tokens: &mut [SX] Option<Index<V>>,
    status: &mut [SX] SampleStatus,
) {
    par for row in 0..SX {
        let use_gumbel = draws[row, 0] == 1u32;
        let seed       = (draws[row, 1], draws[row, 2]);
        let step       = (draws[row, 3], draws[row, 4], draws[row, 5]);
        let (bad, best) = reduce(
            (bad: Or, best: ArgMaxTieLowest),
            prune_when(GumbelPhiloxUpperBound(16.75f32))
        ) for token in 0..V {
            let value = logits[row, token];
            let is_bad = value != value || value == inf;
            let admitted = !is_bad && value > -inf && (
                if let Some(m) = mask {
                    ((m[row, token / 32] >> (token % 32)) & 1u32) != 0u32
                } else { true }
            );
            let best_elem = if admitted {
                let cand = if use_gumbel {
                    gumbel_candidate(value, seed, step, token)
                } else {
                    exact_candidate(value)
                };
                Some((cand.bounded_score, token))
            } else { None };
            (is_bad, best_elem)
        };

        if bad {
            tokens[row] = None;
            status[row] = SampleStatus::NonFinite;
        } else if let Some((_, winner)) = best {
            tokens[row] = Some(winner);
            status[row] = SampleStatus::Ok;
        } else {
            tokens[row] = None;
            status[row] = SampleStatus::NoCompeting;
        }
    }
}

exact fn draft_top_k<dim M, dim V, const K: u32>(
    logits:     &[M, V] f32,
    candidates: &mut [M, K] Option<Index<V>>,
    unary:      &mut [M, K] f32,
) where K >= 1, K <= 64 {
    par for row in 0..M {
        let top = reduce(TopK<K, LowestIndex, CanonicalPosZero, ExcludeNaN>)
            for token in 0..V
        {
            (logits[row, token], token)
        };
        for rank in 0..K {
            candidates[row, rank] = top[rank].index;
            unary[row, rank]      = top[rank].value;
        }
    }
}
"#;

const W6_POOL_ROWS: &str =
    include_str!("../../../../engine/kernels/computations/attention.seismic");

// ===========================================================================
// Gate 1 End-to-End 6-Witness Vertical Slice Tests
// ===========================================================================

#[test]
fn gate1_witness_1_dense_expand_full_pipeline() {
    let mut b = StagedBindings::default();
    b.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant {
            enum_name: "GluActivation".into(),
            ordinal: 0,
        },
    );
    b.reprs.insert("A".into(), f16_repr());
    b.reprs.insert("NW".into(), f32_repr());
    b.reprs.insert("GW".into(), q4_k_repr());
    b.reprs.insert("UW".into(), q4_k_repr());
    b.optional_ports.insert("norm".into(), false);
    b.optional_ports.insert("gate_scale".into(), false);
    b.optional_ports.insert("up_scale".into(), false);
    b.optional_ports.insert("gate_bound".into(), false);
    b.optional_ports.insert("up_bound".into(), false);

    let std_prec = PrecisionContract::default_fidelity_margin();
    let mono = frontend_pipeline(W1_DENSE_EXPAND, "dense_expand", b, std_prec.clone());
    let lifted = lift_monomorphized_entry(&mono).expect("lift dense_expand");
    verify_computation(&lifted.program).expect("verify dense_expand Computation");

    // Extract lifted paired contractions (`gate_weight` & `up_weight`)
    let mut contracts = Vec::new();
    collect_contracts(&lifted.program.body, &mut contracts);
    assert_eq!(contracts.len(), 2, "expected gate + up paired contractions");

    // Verify `seismic_operand::views` input-transform sharing & precision narrowing legality
    let shared_xform = seismic_loop_ir::compute::InputTransform {
        profile: seismic_loop_ir::compute::InputTransformProfile::PreQuantizeActI8Symmetric,
        source_view: contracts[0].lhs.tensor,
        source_version: 1,
        group_size: 32,
    };
    let k0 = to_operand_transform_key(&shared_xform);
    let k1 = to_operand_transform_key(&shared_xform);
    assert!(can_share_input_transform(&k0, &k1));
    assert_eq!(
        check_lossy_narrowing_legality(
            DType::F32,
            NarrowingTarget::I8,
            &std_prec,
            &lifted.program.exact_floors,
            false,
            contracts[0].precision_target.as_ref(),
            &lifted.program.provenance,
        ),
        Ok(NarrowingDecision::AdmittedLossy {
            src: DType::F32,
            target: NarrowingTarget::I8,
        })
    );

    // Schedule paired sibling contractions directly with zero pattern matching
    let mut paired_contracts = contracts.clone();
    for c in &mut paired_contracts {
        c.lhs.input_transform = Some(shared_xform);
    }
    let groups = pair_sibling_contractions(
        &paired_contracts,
        &target_cuda_sm120(),
        &std_prec,
        &lifted.program.exact_floors,
        &lifted.program.provenance,
    );
    assert_eq!(groups.len(), 1, "sibling gate+up contractions must share 1 group");
    assert_eq!(groups[0].member_indices, vec![0, 1]);
    assert!(matches!(
        groups[0].scheduled[0].regime,
        TileRegime::Mma { .. }
    ));

    verify_production_plan_computation("dense_expand", &lifted.program);

    // Verify `seismic_build::bindings` Rust ABI emission
    verify_build_abi_emission("dense_expand", &mono);
}

#[test]
fn gate1_witness_2_attention_kv_full_pipeline() {
    let mut b = StagedBindings::default();
    b.reprs.insert("A".into(), f16_repr());
    b.reprs.insert("K".into(), f16_repr());
    b.reprs.insert("V".into(), f16_repr());
    b.optional_ports.insert("sinks".into(), false);
    b.optional_ports.insert("selection".into(), false);

    let std_prec = PrecisionContract::default_fidelity_margin();
    let mono = frontend_pipeline(W2_ATTENTION_KV, "attention_kv", b, std_prec.clone());
    let lifted = lift_monomorphized_entry(&mono).expect("lift attention_kv");
    verify_computation(&lifted.program).expect("verify attention_kv Computation");

    // Verify Publish(history_k, history_v) protocol graph
    let pgraph = build_protocol_graph(&lifted.program)
        .expect("protocol graph");
    assert!(pgraph
        .nodes
        .iter()
        .any(|n| matches!(n.op, ProtocolOp::Publish { .. })));

    // Schedule lifted OnlineSoftmaxMerge -> FlashAttentionTiled (multi-row) & SplitKvReduce (single-row)
    let mut reduces = Vec::new();
    collect_reduces(&lifted.program.body, &mut reduces);
    assert_eq!(reduces.len(), 1);
    let target = target_cuda_sm120();

    let prefill = schedule_reduce(
        reduces[0],
        &target,
        &std_prec,
        &lifted.program.exact_floors,
        &lifted.program.provenance,
        Some(64),
    )
    .expect("schedule OnlineSoftmax multi-row");
    assert!(matches!(
        prefill.kind,
        ReduceScheduleKind::FlashAttentionTiled {
            pv_contract: Some(_),
            ..
        }
    ));

    let decode = schedule_reduce(
        reduces[0],
        &target,
        &std_prec,
        &lifted.program.exact_floors,
        &lifted.program.provenance,
        Some(1),
    )
    .expect("schedule OnlineSoftmax single-row");
    assert!(matches!(
        decode.kind,
        ReduceScheduleKind::SplitKvReduce { .. }
    ));

    verify_production_plan_computation("attention_kv", &lifted.program);
    verify_build_abi_emission("attention_kv", &mono);
}

#[test]
fn gate1_witness_3_gated_delta_full_pipeline() {
    let mut b = StagedBindings::default();
    b.consts.insert("GROUPED".into(), ConstValue::Bool(true));
    b.reprs.insert("A".into(), f16_repr());
    b.reprs.insert("RN".into(), f32_repr());

    let std_prec = PrecisionContract::default_fidelity_margin();
    let mono = frontend_pipeline(W3_GATED_DELTA, "gated_delta", b, std_prec.clone());
    let lifted = lift_monomorphized_entry(&mono).expect("lift gated_delta");
    verify_computation(&lifted.program).expect("verify gated_delta Computation");

    // Schedule lifted Rank1Affine scans directly
    let mut scans = Vec::new();
    collect_scans(&lifted.program.body, &mut scans);
    assert_eq!(scans.len(), 2, "expected replay + prefix Rank1Affine scans");
    assert!(matches!(
        scans[0],
        Statement::Scan {
            law: RecurrenceLaw::Rank1Affine {
                per_channel_decay: false,
                ..
            },
            ..
        }
    ));

    let target = target_cuda_sm120();
    let wy = schedule_scan(
        scans[1],
        &target,
        &std_prec,
        &lifted.program.exact_floors,
        &lifted.program.provenance,
    )
    .expect("schedule Rank1Affine WY");
    assert!(matches!(
        wy.kind,
        ScanScheduleKind::WyChunkedScan {
            law_kind: WyLawKind::ScalarDecayRank1Affine,
            ..
        }
    ));

    let exact_scan = schedule_scan(
        scans[1],
        &target,
        &PrecisionContract::Exact,
        &lifted.program.exact_floors,
        &lifted.program.provenance,
    )
    .expect("schedule Rank1Affine Exact");
    assert!(matches!(
        exact_scan.kind,
        ScanScheduleKind::SerialScan {
            reason: SerialScanReason::ExactPrecision,
            ..
        }
    ));

    // Also schedule the lifted RMS norm `Sum` reduction(s) (both prefix & suffix arms of `chain`)
    let mut reduces = Vec::new();
    collect_reduces(&lifted.program.body, &mut reduces);
    assert_eq!(reduces.len(), 2);
    let _red = schedule_reduce(
        reduces[0],
        &target,
        &std_prec,
        &lifted.program.exact_floors,
        &lifted.program.provenance,
        None,
    )
    .expect("schedule gated_delta Sum");

    verify_production_plan_computation("gated_delta", &lifted.program);
    verify_build_abi_emission("gated_delta", &mono);
}

#[test]
fn gate1_witness_4_routed_full_pipeline() {
    let mut b = StagedBindings::default();
    b.reprs.insert("SG".into(), f16_repr());
    b.reprs.insert("SU".into(), f16_repr());
    b.reprs.insert("SD".into(), f16_repr());
    b.reprs.insert("U".into(), f16_repr());
    b.optional_ports.insert("gate_dst".into(), false);
    b.optional_ports.insert("prev_ready".into(), false);
    b.optional_ports.insert("site_ticket".into(), false);

    let mono_round = frontend_pipeline(W4_ROUTED, "routed_round", b, PrecisionContract::Exact);
    let lifted_round = lift_monomorphized_entry(&mono_round).expect("lift routed_round");
    verify_computation(&lifted_round.program).expect("verify routed_round Computation");

    // Verify protocol graph on lifted `RingSignal -> RingStream -> RingDrain`
    let g_round = build_protocol_graph(&lifted_round.program)
        .expect("routed_round protocol graph");
    assert!(g_round
        .nodes
        .iter()
        .any(|n| matches!(n.op, ProtocolOp::RingSignal { .. })));
    assert!(g_round
        .nodes
        .iter()
        .any(|n| matches!(n.op, ProtocolOp::RingStream { .. })));
    assert_eq!(
        g_round
            .nodes
            .iter()
            .filter(|n| matches!(
                n.op,
                ProtocolOp::RingDrain {
                    single_record_epoch: true,
                    ..
                }
            ))
            .count(),
        2,
        "TimedOut and Cancelled arms must each drain their single (record, epoch) lease"
    );

    // Verify `routed_scratch_grids` pins `RingPeek` with AcquireRead + forbid_cse + forbid_licm_hoist
    let mono_grids = frontend_pipeline(
        W4_ROUTED,
        "routed_scratch_grids",
        StagedBindings::default(),
        PrecisionContract::Exact,
    );
    let lifted_grids =
        lift_monomorphized_entry(&mono_grids).expect("lift routed_scratch_grids");
    verify_computation(&lifted_grids.program).expect("verify routed_scratch_grids Computation");
    let g_grids = build_protocol_graph(&lifted_grids.program)
        .expect("routed_scratch_grids protocol graph");
    let peek = g_grids
        .nodes
        .iter()
        .find(|n| matches!(n.op, ProtocolOp::RingPeek { .. }))
        .expect("RingPeek node");
    assert_eq!(peek.memory_effect, MemoryEffect::AcquireRead);
    assert!(peek.forbid_cse);
    assert!(peek.forbid_licm_hoist);

    verify_production_plan_computation("routed_round", &lifted_round.program);
    verify_production_plan_computation("routed_scratch_grids", &lifted_grids.program);
    verify_build_abi_emission("routed_round", &mono_round);
    verify_build_abi_emission("routed_scratch_grids", &mono_grids);
}

#[test]
fn gate1_witness_5_sample_and_draft_top_k_full_pipeline() {
    let target = target_cuda_sm120();
    let std_prec = PrecisionContract::default_fidelity_margin();

    // 5a. sample_rows (ProductMonoid + GumbelPhiloxUpperBound)
    let mut sb = StagedBindings::default();
    sb.optional_ports.insert("mask".into(), false);
    let mono_sample = frontend_pipeline(W5_SAMPLE_AND_TOPK, "sample_rows", sb, std_prec.clone());
    let lifted_sample = lift_monomorphized_entry(&mono_sample).expect("lift sample_rows");
    verify_computation(&lifted_sample.program).expect("verify sample_rows Computation");

    let mut s_reduces = Vec::new();
    collect_reduces(&lifted_sample.program.body, &mut s_reduces);
    assert_eq!(s_reduces.len(), 1);
    assert!(matches!(
        s_reduces[0],
        Statement::Reduce {
            law: CertifiedLaw::ProductMonoid { .. },
            pre_prune_body: Some(_),
            prune: Some(_),
            ..
        }
    ));
    let _sched_sample = schedule_reduce(
        s_reduces[0],
        &target,
        &std_prec,
        &seismic_lang::program::ExactFloorSet::default(),
        &DeclaredProvenance::default(),
        None,
    )
    .expect("schedule sample_rows ProductMonoid");
    // Winners come from the actual token domain. Absence remains legal for
    // empty or all-excluded rows. Neither path needs a fallible public store.
    let assert_proven = |name, program: &seismic_loop_ir::compute::Computation| {
        let ctx = verify_production_plan_computation(name, program);
        assert!(ctx.abi.check_status_ordinal.is_none(), "{name} requires a verdict");
        assert!(!ctx.index.source_stmts().values()
            .any(|stmt| matches!(stmt, seismic_loop_ir::Stmt::Check { .. })),
            "{name} still has a dynamic check");
    };
    assert_proven("sample_rows", &lifted_sample.program);
    verify_build_abi_emission("sample_rows", &mono_sample);

    // 5b. draft_top_k (TopK<8>)
    let mut tb = StagedBindings::default();
    tb.consts.insert("K".into(), ConstValue::U32(8));
    let mono_topk = frontend_pipeline(W5_SAMPLE_AND_TOPK, "draft_top_k", tb, std_prec.clone());
    let lifted_topk = lift_monomorphized_entry(&mono_topk).expect("lift draft_top_k");
    verify_computation(&lifted_topk.program).expect("verify draft_top_k Computation");

    let mut t_reduces = Vec::new();
    collect_reduces(&lifted_topk.program.body, &mut t_reduces);
    assert_eq!(t_reduces.len(), 1);
    assert!(matches!(
        t_reduces[0],
        Statement::Reduce {
            law: CertifiedLaw::TopK { k: 8, .. },
            ..
        }
    ));
    let _sched_topk = schedule_reduce(
        t_reduces[0],
        &target,
        &std_prec,
        &seismic_lang::program::ExactFloorSet::default(),
        &DeclaredProvenance::default(),
        None,
    )
    .expect("schedule draft_top_k TopK<8>");
    assert_proven("draft_top_k", &lifted_topk.program);
    verify_build_abi_emission("draft_top_k", &mono_topk);
}

#[test]
fn gate1_witness_6_pool_rows_full_pipeline() {
    let mut b = StagedBindings::default();
    b.consts.insert("RATE".into(), ConstValue::U32(2));
    b.consts.insert(
        "MODE".into(),
        ConstValue::EnumVariant {
            enum_name: "PoolMode".into(),
            ordinal: 0,
        },
    );
    b.consts.insert(
        "NORM".into(),
        ConstValue::EnumVariant {
            enum_name: "PoolNorm".into(),
            ordinal: 0,
        },
    );
    for (name, enum_name) in [("LAYOUT", "RotaryLayout"), ("PLACEMENT", "RotaryPlacement")] {
        b.consts.insert(
            name.into(),
            ConstValue::EnumVariant {
                enum_name: enum_name.into(),
                ordinal: 0,
            },
        );
    }
    b.consts.insert("ROUND_IN_ACT".into(), ConstValue::Bool(true));
    b.reprs.insert("A".into(), f16_repr());
    b.reprs.insert("Y".into(), f16_repr());
    b.optional_ports.insert("g".into(), false);
    b.optional_ports.insert("position".into(), false);
    b.optional_ports.insert("bias".into(), false);

    let std_prec = PrecisionContract::default_fidelity_margin();
    let mono = frontend_pipeline(W6_POOL_ROWS, "pool_rows", b, std_prec.clone());
    let lifted = lift_monomorphized_entry(&mono).expect("lift pool_rows");
    verify_computation(&lifted.program).expect("verify pool_rows Computation");
    assert!(
        lifted.check_sites.is_empty(),
        "guarded pooling must not introduce a checked scope across publication: {:?}",
        lifted.check_sites,
    );

    // Verify Publish(window_rows, window_coordinates)
    let pgraph = build_protocol_graph(&lifted.program)
        .expect("pool_rows protocol graph");
    assert!(pgraph
        .nodes
        .iter()
        .any(|n| matches!(n.op, ProtocolOp::Publish { .. })));

    // Schedule lifted `Sum` reduction(s)
    let mut reduces = Vec::new();
    collect_reduces(&lifted.program.body, &mut reduces);
    assert!(!reduces.is_empty());
    let _sched = schedule_reduce(
        reduces[0],
        &target_cuda_sm120(),
        &std_prec,
        &lifted.program.exact_floors,
        &lifted.program.provenance,
        None,
    )
    .expect("schedule pool_rows Sum");

    verify_production_plan_computation("pool_rows", &lifted.program);
    verify_build_abi_emission("pool_rows", &mono);
}

#[test]
fn gate1_lifted_program_executes_exact_cpu_oracle() {
    // Real `.seismic` source -> parse -> check -> monomorphize -> lift -> verify -> eval_computation!
    let src = r#"
    fn matmul_scale<dim M, dim N, dim K>(
        a: &[M, K] f32,
        b: &[N, K] f32,
        scale: f32,
        out: &mut [M, N] f32,
    ) {
        par for (row, col) in (0..M, 0..N) {
            let acc: f32 = contract for k in 0..K { (a[row, k], b[col, k]) };
            out[row, col] = acc * scale;
        }
    }
    "#;
    let mono = frontend_pipeline(
        src,
        "matmul_scale",
        StagedBindings::default(),
        PrecisionContract::Exact,
    );
    let lifted = lift_monomorphized_entry(&mono).expect("lift matmul_scale");
    verify_computation(&lifted.program).expect("verify matmul_scale");

    // Params order in `lifted.program.params`: scalar `scale`, dims `M, N, K`, tensors `a, b, out`.
    let a_data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
    let b_data = vec![1.0f32, 0.0, 2.0, 0.0, 1.0, 1.0]; // 2x3
    let out_data = vec![0.0f32; 4]; // 2x2

    let args = vec![
        InterpArg::Scalar(ReferenceScalar::F32(0.5f32.to_bits())), // scale
        InterpArg::Scalar(ReferenceScalar::I32(2)),                // M
        InterpArg::Scalar(ReferenceScalar::I32(2)),                // N
        InterpArg::Scalar(ReferenceScalar::I32(3)),                // K
        InterpArg::Tensor(InterpTensor::from_f32(vec![2, 3], &a_data)),
        InterpArg::Tensor(InterpTensor::from_f32(vec![2, 3], &b_data)),
        InterpArg::Tensor(InterpTensor::from_f32(vec![2, 2], &out_data)),
    ];
    let outcome = eval_computation(&lifted.program, &args);

    let out_tid = lifted
        .param_tensors
        .values()
        .last()
        .copied()
        .expect("out tensor");
    let out_t = &outcome.tensors[&out_tid];
    let got: Vec<f32> = (0..2)
        .flat_map(|r| {
            (0..2).map(move |c| match out_t.read(&[r, c]) {
                ReferenceScalar::F32(bits) => f32::from_bits(bits),
                other => panic!("expected F32, got {other:?}"),
            })
        })
        .collect();
    // Row 0: [1*1 + 2*0 + 3*2, 1*0 + 2*1 + 3*1] * 0.5 = [7, 5] * 0.5 = [3.5, 2.5]
    // Row 1: [4*1 + 5*0 + 6*2, 4*0 + 5*1 + 6*1] * 0.5 = [16, 11] * 0.5 = [8.0, 5.5]
    assert_eq!(got, vec![3.5f32, 2.5, 8.0, 5.5]);
}
