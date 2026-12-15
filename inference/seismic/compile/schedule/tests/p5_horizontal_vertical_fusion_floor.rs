mod common;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_lang::registry::representation;
use seismic_loop_ir::compute::lift_ast::lift_monomorphized_entry;
use seismic_loop_ir::compute::{Computation, Statement, ViewDecl};
use seismic_loop_ir::{RegionParam, StorageId, TensorId, TensorRole};
use seismic_operand::recipe::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
    StorageCapabilities,
};
use seismic_operand::{DevicePhysics, DeviceSpec, PhysicalService};
use seismic_schedule::planner::{
    BarrierEmission, BarrierSites, DagLaunchNode, DagMaterializationEdge, DagPlanCandidate,
    EventDemand, FormedKernelResources, MissingServiceRates, evaluate_dag_plan_critical_path,
};
use seismic_schedule::planning::partition::{
    materialize_span_families, prepare_bound_plan_graph_families,
    propose_plan_graph_alternatives_for_device_spec, RegionAlternative,
};
use seismic_schedule::planning::plan_graph::{
    build_plan_graph_from_composed_for_device_spec, ScheduledOpKind,
};
use seismic_schedule::planning::providers::{
    ContractMapPayload, ProductionProviderId, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{
    compose_region_for_device_spec, ComposedRegion, EntryPortBinding, EntryResourceEstimate,
    ParallelDomainSummary, RegionDispatchRegime, RegionEntryInput, RegionPortTarget,
    RegionValueId,
};
use seismic_schedule::{DispatchGrid, ResolvedLaunchPayload};

const FEED_FORWARD_SRC: &str =
    include_str!("../../../../engine/kernels/computations/feed_forward.seismic");
const RECURRENT_SRC: &str =
    include_str!("../../../../engine/kernels/computations/recurrent.seismic");
const RECURRENT_PREPARE_SRC: &str =
    include_str!("../../../../seismic-std/lib/kernels/recurrent_prepare.seismic");
const RMS_NORM_SRC: &str =
    include_str!("../../../../seismic-std/lib/kernels/rms_norm.seismic");
const LINEAR_SRC: &str =
    include_str!("../../../../seismic-std/lib/kernels/linear.seismic");

fn with_mma_capabilities(base: DeviceSpec, atoms: Vec<MatrixAtomSpec>) -> DeviceSpec {
    let (id, mut caps, limits, dialect, hierarchy) = base.into_parts();
    caps.matrix_atoms = atoms;
    caps.storage = StorageCapabilities {
        storage_buffer_16bit: true,
        storage_buffer_8bit: true,
        workgroup_16bit: true,
        shader_float16: true,
        ..StorageCapabilities::default()
    };
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).expect("valid MMA DeviceSpec")
}

fn sm86_mma_device_spec() -> DeviceSpec {
    let mk_fp = |elem| MatrixAtomSpec {
        m: 16,
        n: 8,
        k: 16,
        a: elem,
        b: elem,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    with_mma_capabilities(
        common::sm86_device_spec(),
        vec![mk_fp(MatrixElem::F16), mk_fp(MatrixElem::BF16)],
    )
}

fn wire(id: u32, is_producer: bool) -> RegionPortTarget {
    RegionPortTarget::Intermediate {
        value_id: RegionValueId(id),
        is_producer,
        escaped_external: false,
        has_implicit_or_inverse_consumer: false,
        has_external_state_effect: false,
    }
}

fn external_port_bindings_for(program: &Computation) -> Vec<EntryPortBinding> {
    program
        .params
        .iter()
        .enumerate()
        .filter_map(|(i, p)| match p {
            RegionParam::Tensor(tid) => {
                let is_mut = program.views.iter().any(|v| match v {
                    ViewDecl::Physical { id, view, .. } if id == tid => view.access.is_mutable(),
                    _ => false,
                });
                Some(EntryPortBinding {
                    port_name: format!("p{i}"),
                    local_tensor: *tid,
                    target: RegionPortTarget::External {
                        name: format!("ext_{i}"),
                        is_mut,
                    },
                })
            }
            _ => None,
        })
        .collect()
}

fn tensor_params_in_order(program: &Computation) -> Vec<(usize, TensorId, bool)> {
    program
        .params
        .iter()
        .enumerate()
        .filter_map(|(i, p)| match p {
            RegionParam::Tensor(tid) => {
                let is_mut = program.views.iter().any(|v| match v {
                    ViewDecl::Physical { id, view, .. } if id == tid => view.access.is_mutable(),
                    _ => false,
                });
                Some((i, *tid, is_mut))
            }
            _ => None,
        })
        .collect()
}

fn lift_inline_with_precision(
    src: &str,
    entry: &str,
    dims: &[(&str, u32)],
    reprs: &[(&str, &str)],
    precision: PrecisionContract,
) -> Computation {
    let parsed = parse_module(src).expect("parse inline seismic");
    let checked = check_module(src, &parsed).expect("check inline seismic");
    let mut b = StagedBindings::default();
    for &(k, v) in dims {
        b.known_dims.insert(k.into(), v);
    }
    for &(k, v) in reprs {
        b.reprs.insert(k.into(), representation(v).unwrap());
    }
    let mono = monomorphize_entry(&checked, entry, b, precision).expect("monomorphize inline");
    lift_monomorphized_entry(&mono).expect("lift inline").program
}

fn lift_inline(src: &str, entry: &str, dims: &[(&str, u32)], reprs: &[(&str, &str)]) -> Computation {
    lift_inline_with_precision(
        src,
        entry,
        dims,
        reprs,
        PrecisionContract::default_fidelity_margin(),
    )
}

fn lift_dense_expand(rows: u32, h: u32, f: u32, with_norm: bool, a: &str, w: &str) -> Computation {
    let parsed = parse_module(FEED_FORWARD_SRC).expect("parse feed_forward.seismic");
    let checked = check_module(FEED_FORWARD_SRC, &parsed).expect("check feed_forward.seismic");
    let mut b = StagedBindings::default();
    b.known_dims.insert("M".into(), rows);
    b.known_dims.insert("O".into(), rows);
    b.known_dims.insert("H".into(), h);
    b.known_dims.insert("F".into(), f);
    b.known_dims.insert("GATE_RUNS".into(), 0);
    b.known_dims.insert("UP_RUNS".into(), 0);
    b.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant {
            enum_name: "GluActivation".into(),
            ordinal: 0,
        },
    );
    b.optional_ports.insert("norm".into(), with_norm);
    b.optional_ports.insert("gate_scale".into(), false);
    b.optional_ports.insert("up_scale".into(), false);
    b.optional_ports.insert("gate_bound".into(), false);
    b.optional_ports.insert("up_bound".into(), false);
    b.reprs.insert("A".into(), representation(a).unwrap());
    b.reprs.insert("NW".into(), representation("f32").unwrap());
    b.reprs.insert("GW".into(), representation(w).unwrap());
    b.reprs.insert("UW".into(), representation(w).unwrap());
    let mono = monomorphize_entry(
        &checked,
        "dense_expand",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize dense_expand");
    lift_monomorphized_entry(&mono).expect("lift dense_expand").program
}

fn lift_gated_delta_project(rows: u32) -> Computation {
    let parsed = parse_module(RECURRENT_SRC).expect("parse recurrent.seismic");
    let checked = check_module(RECURRENT_SRC, &parsed).expect("check recurrent.seismic");
    let mut b = StagedBindings::default();
    b.known_dims.insert("M".into(), rows);
    b.known_dims.insert("H".into(), 2560);
    b.known_dims.insert("PT".into(), 1);
    b.known_dims.insert("NK".into(), 16);
    b.known_dims.insert("NV".into(), 32);
    b.known_dims.insert("W".into(), 128);
    b.known_dims.insert("QKV_RUNS".into(), 0);
    b.known_dims.insert("GATE_RUNS".into(), 0);
    b.optional_ports.insert("input_norm".into(), true);
    b.optional_ports.insert("qkv_bound".into(), false);
    b.optional_ports.insert("gate_bound".into(), false);
    b.reprs.insert("A".into(), representation("f16").unwrap());
    b.reprs.insert("NW".into(), representation("f32").unwrap());
    b.reprs.insert("QW".into(), representation("q8g32s").unwrap());
    b.reprs.insert("GW".into(), representation("q8g32s").unwrap());
    b.reprs.insert("AW".into(), representation("f16").unwrap());
    b.reprs.insert("BW".into(), representation("f16").unwrap());
    let mono = monomorphize_entry(
        &checked,
        "gated_delta_project",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize gated_delta_project");
    lift_monomorphized_entry(&mono).expect("lift gated_delta_project").program
}

fn lift_recurrent_prepare() -> Computation {
    let parsed = parse_module(RECURRENT_PREPARE_SRC).expect("parse recurrent_prepare.seismic");
    let checked =
        check_module(RECURRENT_PREPARE_SRC, &parsed).expect("check recurrent_prepare.seismic");
    let mut b = StagedBindings::default();
    b.known_dims.insert("NK".into(), 16);
    b.known_dims.insert("NV".into(), 32);
    b.known_dims.insert("W".into(), 128);
    b.known_dims.insert("C".into(), 4);
    b.reprs.insert("A".into(), representation("f16").unwrap());
    b.reprs.insert("CW".into(), representation("f32").unwrap());
    let mono = monomorphize_entry(
        &checked,
        "recurrent_prepare",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize recurrent_prepare");
    lift_monomorphized_entry(&mono)
        .expect("lift recurrent_prepare")
        .program
}

fn lift_rms_norm(rows: u32, width: u32, t: &str, u: &str, v: &str) -> Computation {
    let parsed = parse_module(RMS_NORM_SRC).expect("parse rms_norm.seismic");
    let checked = check_module(RMS_NORM_SRC, &parsed).expect("check rms_norm.seismic");
    let mut b = StagedBindings::default();
    b.known_dims.insert("R".into(), rows);
    b.known_dims.insert("W".into(), width);
    b.reprs.insert("T".into(), representation(t).unwrap());
    b.reprs.insert("U".into(), representation(u).unwrap());
    b.reprs.insert("V".into(), representation(v).unwrap());
    let mono = monomorphize_entry(
        &checked,
        "rms_norm",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize rms_norm");
    lift_monomorphized_entry(&mono).expect("lift rms_norm").program
}

fn lift_linear(m: u32, n: u32, k: u32, t: &str, u: &str, v: &str) -> Computation {
    let parsed = parse_module(LINEAR_SRC).expect("parse linear.seismic");
    let checked = check_module(LINEAR_SRC, &parsed).expect("check linear.seismic");
    let mut b = StagedBindings::default();
    b.known_dims.insert("M".into(), m);
    b.known_dims.insert("N".into(), n);
    b.known_dims.insert("K".into(), k);
    b.reprs.insert("T".into(), representation(t).unwrap());
    b.reprs.insert("U".into(), representation(u).unwrap());
    b.reprs.insert("V".into(), representation(v).unwrap());
    let mono = monomorphize_entry(
        &checked,
        "linear",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize linear");
    lift_monomorphized_entry(&mono).expect("lift linear").program
}

fn compose_single(
    entry_name: &str,
    program: Computation,
    rows: u32,
    is_prefill: bool,
    device: &DeviceSpec,
) -> seismic_schedule::planning::region_compose::ComposedRegion {
    let pb = external_port_bindings_for(&program);
    compose_region_for_device_spec(
        &[RegionEntryInput {
            entry_name: entry_name.into(),
            bindings_signature: format!("{entry_name}_m{rows}"),
            program,
            port_bindings: pb,
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        }],
        if is_prefill {
            RegionDispatchRegime::Prefill { batch_m: rows }
        } else {
            RegionDispatchRegime::Decode { batch_m: rows }
        },
        device,
    )
    .expect("compose_region_for_device_spec")
}

fn is_serial_fallback_alternative(alt: &RegionAlternative) -> bool {
    let is_serial = |p: &TypedOpExecutionPayload| {
        matches!(
            p.production_provider_id(),
            ProductionProviderId::ContractExactSerial | ProductionProviderId::ScanTokenByToken
        )
    };
    alt.launch_units.iter().any(|u| is_serial(&u.payload))
        || alt
            .origin_sub_dags
            .iter()
            .any(|sub| is_serial(&sub.alternative.payload))
}

fn best_alternative(alts: &[RegionAlternative]) -> &RegionAlternative {
    alts.iter()
        .min_by_key(|a| {
            let has_fallback = is_serial_fallback_alternative(a);
            let has_unresolved = a.launch_units.iter().any(|u| {
                !u.launch_payload
                    .physical_spec
                    .instruction_demand
                    .unresolved
                    .is_empty()
            });
            let total_bytes: u64 = a
                .launch_units
                .iter()
                .map(|u| u.launch_payload.physical_spec.global_bytes)
                .sum();
            (a.launch_units.len(), has_fallback, has_unresolved, total_bytes)
        })
        .expect("at least one alternative")
}

fn find_realization_with_stmts<'a>(
    composed: &'a ComposedRegion,
    expected_stmts: usize,
) -> Option<&'a ComposedRegion> {
    composed
        .reachable_realizations()
        .find(|r| r.program.body.stmts.len() == expected_stmts)
}

fn scratch_views_of(program: &Computation) -> Vec<(TensorId, Vec<seismic_loop_ir::SymExpr>)> {
    program
        .views
        .iter()
        .filter_map(|v| match v {
            ViewDecl::Physical {
                id,
                role: TensorRole::Scratch,
                view,
                ..
            } => Some((*id, view.extents.clone())),
            _ => None,
        })
        .collect()
}

fn count_contracts_with_epilogue(block: &seismic_loop_ir::compute::ComputationBlock) -> (usize, usize, usize) {
    let mut total = 0usize;
    let mut with_ep = 0usize;
    let mut direct_store_ep = 0usize;
    for (_, st) in &block.stmts {
        match st {
            Statement::Contract(spec) => {
                total += 1;
                if let Some(ep) = &spec.epilogue {
                    with_ep += 1;
                    if ep.is_direct_terminal_store() {
                        direct_store_ep += 1;
                    }
                }
            }
            Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => {
                let (t, w, d) = count_contracts_with_epilogue(body);
                total += t;
                with_ep += w;
                direct_store_ep += d;
            }
            _ => {}
        }
    }
    (total, with_ep, direct_store_ep)
}

fn set_tensor_storage(program: &mut Computation, tid: TensorId, storage: StorageId) {
    for v in &mut program.views {
        if let ViewDecl::Physical { id, view, .. } = v {
            if *id == tid {
                view.storage = storage;
            }
        }
    }
}

fn tensor_storage(program: &Computation, tid: TensorId) -> StorageId {
    program
        .views
        .iter()
        .find_map(|v| match v {
            ViewDecl::Physical { id, view, .. } if *id == tid => Some(view.storage),
            _ => None,
        })
        .expect("tensor view present")
}

// ===========================================================================
// 1. Horizontal Sibling Contractions + Pointwise Activation (`dense_expand`)
// ===========================================================================

#[test]
fn p5_dense_expand_decode_m1_fuses_norm_siblings_and_glu_into_one_launch() {
    for (dev_name, device) in [
        ("sm86_mma", sm86_mma_device_spec()),
        ("apple9", common::apple9_device_spec()),
    ] {
        for (with_norm, weight_repr) in [(true, "q8g32s"), (false, "q8g32s"), (true, "f16")] {
            let raw = lift_dense_expand(1, 2560, 9216, with_norm, "f16", weight_repr);
            assert_eq!(
                raw.body.local_scratches.len(),
                3,
                "raw dense_expand should start with [x, gate, up_values]"
            );

            let composed = compose_single("dense_expand", raw, 1, false, &device);
            // Both `gate` and `up_values` global scratches must be completely eliminated;
            // only row-local `x` ([1, 2560]) stays inside the fused 1-statement `ParFor(row)`.
            // When `device` has MMA tiles whose SMEM residency is reduced by the 5 KiB `x`
            // scratch, primary keeps unfused reachable while `alternative_realizations`
            // exposes the fused 1-statement realization.
            let fused = find_realization_with_stmts(&composed, 1).unwrap_or_else(|| {
                panic!(
                    "[{dev_name} norm={with_norm} w={weight_repr}] dense_expand(M=1) must keep a 1-statement fused realization reachable"
                )
            });
            assert_eq!(
                fused.program.body.local_scratches.len(),
                1,
                "[{dev_name} norm={with_norm} w={weight_repr}] gate & up_values scratches must be eliminated"
            );
            assert_eq!(
                scratch_views_of(&fused.program).len(),
                1,
                "[{dev_name} norm={with_norm} w={weight_repr}] gate & up_values scratch views must be pruned"
            );

            let (n_contracts, n_with_ep, n_direct) =
                count_contracts_with_epilogue(&fused.program.body);
            assert_eq!(n_contracts, 2);
            assert_eq!(
                n_with_ep, 1,
                "final sibling contraction must own the absorbed GLU epilogue"
            );
            assert_eq!(
                n_direct, 0,
                "absorbed GLU epilogue is non-direct (computes SiLU(gate)*up)"
            );

            let graph = build_plan_graph_from_composed_for_device_spec(
                fused,
                &device,
                Some(1),
                None,
                None,
                None,
            )
            .expect("build plan graph");
            let alts = propose_plan_graph_alternatives_for_device_spec(
                &graph,
                &fused.program,
                false,
                &device,
                false,
                None,
            )
            .expect("propose alternatives");
            let best = best_alternative(&alts.alternatives);
            assert_eq!(
                best.launch_units.len(),
                1,
                "[{dev_name} norm={with_norm} w={weight_repr}] dense_expand(M=1) must hit 1-launch physical floor"
            );
            assert!(
                !is_serial_fallback_alternative(best),
                "[{dev_name} norm={with_norm} w={weight_repr}] must not fall back to serial kernel: {}",
                best.launch_units[0].launch_payload.physical_spec.id
            );
            let spec = &best.launch_units[0].launch_payload.physical_spec;
            assert!(
                spec.instruction_demand.unresolved.is_empty(),
                "[{dev_name} norm={with_norm} w={weight_repr}] fused 1-launch kernel must have zero unresolved proof gaps, got {:?}",
                spec.instruction_demand.unresolved
            );
        }
    }
}

#[test]
fn p5_dense_expand_prefill_m512_eliminates_gate_up_dram_without_duplicating_norm() {
    for (dev_name, device) in [
        ("sm86_mma", sm86_mma_device_spec()),
        ("apple9", common::apple9_device_spec()),
    ] {
        let raw = lift_dense_expand(512, 2560, 9216, true, "f16", "q8g32s");
        assert_eq!(raw.body.local_scratches.len(), 3);

        let composed = compose_single("dense_expand", raw, 512, true, &device);
        // Prefill M=512: RMSNorm stays separate (zero norm duplication across N tiles),
        // while `gate + up_values + SiLU(gate)*up` fuses horizontally and eliminates both
        // [512, 9216] F32 scratch tensors (~37.7 MB written + read = ~56.6 MB DRAM saved).
        assert_eq!(
            composed.program.body.stmts.len(),
            2,
            "[{dev_name}] prefill dense_expand(M=512) must keep norm separate from fused gate+up+GLU"
        );
        assert_eq!(
            composed.program.body.local_scratches.len(),
            1,
            "[{dev_name}] gate & up_values [512, 9216] scratches must be eliminated at prefill"
        );
        assert_eq!(scratch_views_of(&composed.program).len(), 1);

        let graph = build_plan_graph_from_composed_for_device_spec(
            &composed,
            &device,
            Some(512),
            None,
            None,
            None,
        )
        .expect("build prefill plan graph");
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &composed.program,
            true,
            &device,
            false,
            None,
        )
        .expect("propose prefill alternatives");
        let best = best_alternative(&alts.alternatives);
        assert_eq!(
            best.launch_units.len(),
            2,
            "[{dev_name}] prefill dense_expand(M=512) must execute in 2 launches (norm + fused gate+up+GLU)"
        );
        let total_global_bytes: u64 = best
            .launch_units
            .iter()
            .map(|u| u.launch_payload.physical_spec.global_bytes)
            .sum();
        // Unfused 3-launch baseline was ~156.4 MB (including 47.2 MB separate GLU map);
        // fused 2-launch eliminates gate/up DRAM traffic completely (~99.8 MB).
        assert!(
            total_global_bytes < 115_000_000,
            "[{dev_name}] expected >40 MB DRAM elimination at M=512, got {total_global_bytes} bytes"
        );
        for u in &best.launch_units {
            assert!(
                u.launch_payload
                    .physical_spec
                    .instruction_demand
                    .unresolved
                    .is_empty(),
                "[{dev_name}] unexpected unresolved gap on {}: {:?}",
                u.launch_payload.physical_spec.id,
                u.launch_payload.physical_spec.instruction_demand.unresolved
            );
        }
    }
}

#[test]
fn p5_generic_sibling_contractions_horizontal_fusion_zero_hardcoding() {
    // Completely arbitrary names (no `dense_expand`, `gate`, or `up` identifiers):
    // proves the horizontal sibling fusion + epilogue absorption pass is 100% general.
    let src = r#"
fn arbitrary_twin_proj<dim M, dim K, dim N>(
    inp: &[M, K] f16,
    w_alpha: &[N, K] f16,
    w_beta: &[N, K] f16,
    dst: &mut [M, N] f16,
) {
    let p_a: [M, N] f32 = par for (r, c) in (0..M, 0..N) {
        contract for k in 0..K { (inp[r, k], w_alpha[c, k]) }
    };
    let p_b: [M, N] f32 = par for (r, c) in (0..M, 0..N) {
        contract for k in 0..K { (inp[r, k], w_beta[c, k]) }
    };
    par for (r, c) in (0..M, 0..N) {
        let a = p_a[r, c];
        let b = p_b[r, c];
        dst[r, c] = f16(a * (1.0 / (1.0 + exp(-b))));
    }
}
"#;
    let device = sm86_mma_device_spec();
    for (rows, is_prefill) in [(1u32, false), (64u32, true)] {
        let raw = lift_inline(
            src,
            "arbitrary_twin_proj",
            &[("M", rows), ("K", 256), ("N", 512)],
            &[],
        );
        assert_eq!(raw.body.local_scratches.len(), 2);

        let composed = compose_single("arbitrary_twin_proj", raw, rows, is_prefill, &device);
        assert_eq!(composed.program.body.stmts.len(), 1);
        assert!(
            composed.program.body.local_scratches.is_empty(),
            "[M={rows}] both arbitrary sibling scratches must be eliminated"
        );
        assert!(scratch_views_of(&composed.program).is_empty());

        let graph = build_plan_graph_from_composed_for_device_spec(
            &composed,
            &device,
            Some(rows),
            None,
            None,
            None,
        )
        .expect("build generic twin plan graph");
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &composed.program,
            is_prefill,
            &device,
            false,
            None,
        )
        .expect("propose generic twin alts");
        let best = best_alternative(&alts.alternatives);
        assert_eq!(
            best.launch_units.len(),
            1,
            "[M={rows}] arbitrary twin sibling projections + pointwise epilogue must fuse to 1 launch"
        );
        assert!(best.launch_units[0]
            .launch_payload
            .physical_spec
            .instruction_demand
            .unresolved
            .is_empty());
    }
}

// ===========================================================================
// 2. `gated_delta_project` Post-Projection Absorption & Tiny Pointwise Fusion
// ===========================================================================

#[test]
fn p5_gated_delta_project_eliminates_post_proj_maps_and_segments_to_two_launches() {
    let device = sm86_mma_device_spec();

    for (rows, is_prefill) in [(1u32, false), (512u32, true)] {
        let raw = lift_gated_delta_project(rows);
        let composed = compose_single("gated_delta_project", raw, rows, is_prefill, &device);

        // All 4 column-slice contractions (`qkv` at base=0, `gate` at 8192,
        // `alpha` at 12288, `beta` at 12320) must fold their `out[row, base + col] = A(sum)`
        // stores into single-statement direct terminal store epilogues.
        let (n_contracts, n_with_ep, n_direct) =
            count_contracts_with_epilogue(&composed.program.body);
        assert_eq!(n_contracts, 4, "[M={rows}] expected 4 contractions");
        assert_eq!(n_with_ep, 4, "[M={rows}] all 4 contractions must absorb their epilogue");
        assert_eq!(
            n_direct, 4,
            "[M={rows}] all 4 column-slice stores (base=0 and base>0) must satisfy is_direct_terminal_store"
        );

        let graph = build_plan_graph_from_composed_for_device_spec(
            &composed,
            &device,
            Some(rows),
            None,
            None,
            None,
        )
        .expect("build gated_delta_project plan graph");
        // 1 Reduce + 1 norm Map + 4 direct-store Contracts = 6 ops (ZERO post-proj Maps;
        // baseline before P5 had 10 ops with 4 separate post-proj `map_thread_strided_scalar` launches!).
        let map_count = graph
            .ops
            .iter()
            .filter(|op| matches!(op.kind, ScheduledOpKind::Map(_)))
            .count();
        assert_eq!(
            graph.ops.len(),
            6,
            "[M={rows}] all 4 post-projection Map ops must be eliminated"
        );
        assert_eq!(
            map_count, 1,
            "[M={rows}] only the RMSNorm Map should remain (0 post-projection Maps)"
        );

        if rows == 1 {
            // Inspect compact zero-expansion families and horizontal covers (`n_u <= 2`)
            // via `prepare_bound_plan_graph_families`.
            let prepared = prepare_bound_plan_graph_families(
                &graph,
                &composed.program,
                false,
                &device,
                false,
                None,
                None,
                None,
            )
            .expect("prepare gated_delta_project families");
            let mut min_launches = prepared.groups.len();
            let mut best_two_launch: Option<Vec<(String, bool)>> = None;
            for (span, seg_fam) in &prepared.horizontal {
                if span.start == 1 && span.end == prepared.groups.len() {
                    for norm_fam in &prepared.groups[0].families {
                        let norm_param = match norm_fam {
                            seismic_schedule::planning::family::RealizationFamily::Singleton(_) => {
                                seismic_schedule::planning::family::ParamBinding::Unit
                            }
                            seismic_schedule::planning::family::RealizationFamily::Parametric(p) => {
                                seismic_schedule::planning::family::ParamBinding::Split(
                                    p.domain.iter().next().expect("non-empty parametric domain"),
                                )
                            }
                        };
                        let seg_param = match seg_fam {
                            seismic_schedule::planning::family::RealizationFamily::Singleton(_) => {
                                seismic_schedule::planning::family::ParamBinding::Unit
                            }
                            seismic_schedule::planning::family::RealizationFamily::Parametric(p) => {
                                seismic_schedule::planning::family::ParamBinding::Split(
                                    p.domain.iter().next().expect("non-empty parametric domain"),
                                )
                            }
                        };
                        let mat = materialize_span_families(
                            &[(norm_fam, norm_param), (seg_fam, seg_param)],
                            &[Vec::new(), vec![0]],
                            &prepared.collective_hops,
                        );
                        let n_u = mat.launch_units.len();
                        min_launches = min_launches.min(n_u);
                        if n_u > 2 {
                            continue;
                        }
                        let has_fb = is_serial_fallback_alternative(&mat);
                        let all_clean = mat.launch_units.iter().all(|u| {
                            u.launch_payload
                                .physical_spec
                                .instruction_demand
                                .unresolved
                                .is_empty()
                        });
                        if !has_fb && all_clean {
                            best_two_launch = Some(
                                mat.launch_units
                                    .iter()
                                    .map(|u| {
                                        (
                                            u.launch_payload.physical_spec.id.clone(),
                                            u.launch_payload
                                                .physical_spec
                                                .instruction_demand
                                                .unresolved
                                                .is_empty(),
                                        )
                                    })
                                    .collect(),
                            );
                        }
                    }
                }
            }
            assert_eq!(
                min_launches, 2,
                "gated_delta_project(M=1) must collapse from 9 launches -> 2 launches (norm + 4-way segmented MRW)"
            );
            let units = best_two_launch
                .expect("must have a clean non-fallback 2-launch segmented alternative");
            assert_eq!(units.len(), 2);
            assert!(
                units[1].0.contains('+'),
                "second launch must be 4-way segmented contraction, got {}",
                units[1].0
            );
            assert!(units.iter().all(|(_, clean)| *clean));
        }
    }
}

#[test]
fn p5_tiny_pointwise_post_projection_ops_collapse_to_minimal_launches() {
    let device = sm86_mma_device_spec();

    // Part A: Four tiny decode `(M=1, NV=32)` / `(M=1, 1)` post-projection pointwise ops
    // (softplus -> decay, sigmoid -> beta, bias-shift, gate-scale) composed across multiple
    // entries with both producer-consumer scratches and independent sibling outputs.
    // Must collapse from 4 separate tiny launches -> 1 single launch with 0 scratches!
    let src = r#"
fn post_proj_softplus<dim M, dim NV>(
    alpha: &[M, NV] f32,
    dt_bias: &[NV] f32,
    sp_out: &mut [M, NV] f32,
) {
    par for (r, h) in (0..M, 0..NV) {
        let x = alpha[r, h] + dt_bias[h];
        sp_out[r, h] = max(x, 0.0) + log(1.0 + exp(-abs(x)));
    }
}
fn post_proj_decay<dim M, dim NV>(
    sp_in: &[M, NV] f32,
    rate: &[NV] f32,
    decay_out: &mut [NV] f32,
) {
    par for h in 0..NV {
        decay_out[h] = exp(rate[h] * sp_in[0, h]);
    }
}
fn post_proj_beta<dim M, dim NV>(
    beta_in: &[M, NV] f32,
    beta_out: &mut [M, NV] f16,
) {
    par for (r, h) in (0..M, 0..NV) {
        beta_out[r, h] = f16(1.0 / (1.0 + exp(-beta_in[r, h])));
    }
}
fn post_proj_gate_aux<dim M, dim NV>(
    beta_in: &[M, NV] f32,
    aux_out: &mut [NV] f32,
) {
    par for h in 0..NV {
        let v = beta_in[0, h];
        aux_out[h] = v / (1.0 + exp(-v));
    }
}
"#;
    let p0 = lift_inline(src, "post_proj_softplus", &[("M", 1), ("NV", 32)], &[]);
    let p1 = lift_inline(src, "post_proj_decay", &[("M", 1), ("NV", 32)], &[]);
    let p2 = lift_inline(src, "post_proj_beta", &[("M", 1), ("NV", 32)], &[]);
    let p3 = lift_inline(src, "post_proj_gate_aux", &[("M", 1), ("NV", 32)], &[]);

    let tp0 = tensor_params_in_order(&p0);
    let tp1 = tensor_params_in_order(&p1);
    let tp2 = tensor_params_in_order(&p2);
    let tp3 = tensor_params_in_order(&p3);

    let composed = compose_region_for_device_spec(
        &[
            RegionEntryInput {
                entry_name: "post_proj_softplus".into(),
                bindings_signature: "sp".into(),
                program: p0,
                port_bindings: vec![
                    EntryPortBinding {
                        port_name: "alpha".into(),
                        local_tensor: tp0[0].1,
                        target: RegionPortTarget::External { name: "alpha".into(), is_mut: false },
                    },
                    EntryPortBinding {
                        port_name: "dt_bias".into(),
                        local_tensor: tp0[1].1,
                        target: RegionPortTarget::External { name: "dt_bias".into(), is_mut: false },
                    },
                    EntryPortBinding {
                        port_name: "sp_out".into(),
                        local_tensor: tp0[2].1,
                        target: wire(10, true),
                    },
                ],
                parallel_domain: ParallelDomainSummary::default(),
                resource_estimate: EntryResourceEstimate::default(),
            },
            RegionEntryInput {
                entry_name: "post_proj_beta".into(),
                bindings_signature: "beta".into(),
                program: p2,
                port_bindings: vec![
                    EntryPortBinding {
                        port_name: "beta_in".into(),
                        local_tensor: tp2[0].1,
                        target: RegionPortTarget::External { name: "beta_in".into(), is_mut: false },
                    },
                    EntryPortBinding {
                        port_name: "beta_out".into(),
                        local_tensor: tp2[1].1,
                        target: RegionPortTarget::External { name: "beta_out".into(), is_mut: true },
                    },
                ],
                parallel_domain: ParallelDomainSummary::default(),
                resource_estimate: EntryResourceEstimate::default(),
            },
            RegionEntryInput {
                entry_name: "post_proj_decay".into(),
                bindings_signature: "decay".into(),
                program: p1,
                port_bindings: vec![
                    EntryPortBinding {
                        port_name: "sp_in".into(),
                        local_tensor: tp1[0].1,
                        target: wire(10, false),
                    },
                    EntryPortBinding {
                        port_name: "rate".into(),
                        local_tensor: tp1[1].1,
                        target: RegionPortTarget::External { name: "rate".into(), is_mut: false },
                    },
                    EntryPortBinding {
                        port_name: "decay_out".into(),
                        local_tensor: tp1[2].1,
                        target: RegionPortTarget::External { name: "decay_out".into(), is_mut: true },
                    },
                ],
                parallel_domain: ParallelDomainSummary::default(),
                resource_estimate: EntryResourceEstimate::default(),
            },
            RegionEntryInput {
                entry_name: "post_proj_gate_aux".into(),
                bindings_signature: "aux".into(),
                program: p3,
                port_bindings: vec![
                    EntryPortBinding {
                        port_name: "beta_in".into(),
                        local_tensor: tp3[0].1,
                        target: RegionPortTarget::External { name: "beta_in".into(), is_mut: false },
                    },
                    EntryPortBinding {
                        port_name: "aux_out".into(),
                        local_tensor: tp3[1].1,
                        target: RegionPortTarget::External { name: "aux_out".into(), is_mut: true },
                    },
                ],
                parallel_domain: ParallelDomainSummary::default(),
                resource_estimate: EntryResourceEstimate::default(),
            },
        ],
        RegionDispatchRegime::Decode { batch_m: 1 },
        &device,
    )
    .expect("compose tiny post-proj ops");

    // Intermediate `sp_out` (value 10) must be completely elided across the intervening `beta` op!
    assert!(
        composed.program.body.local_scratches.is_empty(),
        "sp_out scratch must be forwarded & elided via lookahead coalescing + unit-axis normalization"
    );

    let graph = build_plan_graph_from_composed_for_device_spec(
        &composed,
        &device,
        Some(1),
        None,
        None,
        None,
    )
    .expect("build tiny post-proj plan graph");
    let alts = propose_plan_graph_alternatives_for_device_spec(
        &graph,
        &composed.program,
        false,
        &device,
        false,
        None,
    )
    .expect("propose tiny post-proj alts");
    let best = best_alternative(&alts.alternatives);
    assert_eq!(
        best.launch_units.len(),
        1,
        "4 tiny decode post-projection pointwise ops must collapse into 1 single launch!"
    );
    let unres = &best.launch_units[0]
        .launch_payload
        .physical_spec
        .instruction_demand
        .unresolved;
    assert!(
        !unres.contains(MissingServiceRates::MOVEMENT_ACCESS)
            && !unres.contains(MissingServiceRates::SYMBOLIC_DOMAIN),
        "fused tiny pointwise launch must have zero access/domain proof gaps, got {unres:?}"
    );

    // Part B: Untouched real `recurrent_prepare.seismic::recurrent_prepare`:
    // Baseline had 10 launches; coalescing + partitioning + unit-axis normalization
    // reduces launch count significantly without breaking verification.
    let rp_raw = lift_recurrent_prepare();
    let rp_composed = compose_single("recurrent_prepare", rp_raw, 1, false, &device);
    let rp_graph = build_plan_graph_from_composed_for_device_spec(
        &rp_composed,
        &device,
        Some(1),
        None,
        None,
        None,
    )
    .expect("build recurrent_prepare plan graph");
    let rp_alts = propose_plan_graph_alternatives_for_device_spec(
        &rp_graph,
        &rp_composed.program,
        false,
        &device,
        false,
        None,
    )
    .expect("propose recurrent_prepare alts");
    let rp_best = best_alternative(&rp_alts.alternatives);
    assert!(
        rp_best.launch_units.len() <= 6,
        "recurrent_prepare must drop well below its 10-launch baseline, got {}",
        rp_best.launch_units.len()
    );
}

// ===========================================================================
// 3. Vertical Prologue Fusion (`RMSNorm` / Scale -> Consumer Contraction)
// ===========================================================================

#[test]
fn p5_vertical_prologue_rmsnorm_to_linear_fuses_at_decode_only() {
    let device = sm86_mma_device_spec();

    // Decode (M=1): real `rms_norm.seismic::rms_norm` -> real `linear.seismic::linear`
    // MUST fuse vertically under shared `ParFor(row: 0..1)` into 1 single launch!
    {
        let norm_prog = lift_rms_norm(1, 2560, "f32", "f32", "f16");
        let lin_prog = lift_linear(1, 2560, 2560, "f16", "q8g32s", "f16");
        let np = tensor_params_in_order(&norm_prog);
        let lp = tensor_params_in_order(&lin_prog);

        let composed = compose_region_for_device_spec(
            &[
                RegionEntryInput {
                    entry_name: "rms_norm".into(),
                    bindings_signature: "norm_m1".into(),
                    program: norm_prog,
                    port_bindings: vec![
                        EntryPortBinding {
                            port_name: "x".into(),
                            local_tensor: np[0].1,
                            target: RegionPortTarget::External { name: "x".into(), is_mut: false },
                        },
                        EntryPortBinding {
                            port_name: "weight".into(),
                            local_tensor: np[1].1,
                            target: RegionPortTarget::External { name: "nw".into(), is_mut: false },
                        },
                        EntryPortBinding {
                            port_name: "y".into(),
                            local_tensor: np[2].1,
                            target: wire(1, true),
                        },
                    ],
                    parallel_domain: ParallelDomainSummary::default(),
                    resource_estimate: EntryResourceEstimate::default(),
                },
                RegionEntryInput {
                    entry_name: "linear".into(),
                    bindings_signature: "lin_m1".into(),
                    program: lin_prog,
                    port_bindings: vec![
                        EntryPortBinding {
                            port_name: "x".into(),
                            local_tensor: lp[0].1,
                            target: wire(1, false),
                        },
                        EntryPortBinding {
                            port_name: "weight".into(),
                            local_tensor: lp[1].1,
                            target: RegionPortTarget::External { name: "w".into(), is_mut: false },
                        },
                        EntryPortBinding {
                            port_name: "y".into(),
                            local_tensor: lp[2].1,
                            target: RegionPortTarget::External { name: "out".into(), is_mut: true },
                        },
                    ],
                    parallel_domain: ParallelDomainSummary::default(),
                    resource_estimate: EntryResourceEstimate::default(),
                },
            ],
            RegionDispatchRegime::Decode { batch_m: 1 },
            &device,
        )
        .expect("compose rms_norm -> linear M=1");

        let fused = find_realization_with_stmts(&composed, 1)
            .expect("rms_norm -> linear at M=1 must expose a 1-statement fused realization");
        assert!(
            find_realization_with_stmts(&composed, 2).is_some(),
            "rms_norm -> linear at M=1 must ALSO preserve the unfused 2-statement realization"
        );
        let graph = build_plan_graph_from_composed_for_device_spec(
            fused,
            &device,
            Some(1),
            None,
            None,
            None,
        )
        .expect("plan graph rms_norm -> linear M=1");
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &fused.program,
            false,
            &device,
            false,
            None,
        )
        .expect("alts rms_norm -> linear M=1");
        let best = best_alternative(&alts.alternatives);
        assert_eq!(
            best.launch_units.len(),
            1,
            "rms_norm -> linear at decode M=1 must hit 1-launch physical floor"
        );
        assert!(best.launch_units[0]
            .launch_payload
            .physical_spec
            .instruction_demand
            .unresolved
            .is_empty());
    }

    // Prefill (M=512): MUST NOT fuse `rms_norm` into `linear` (prevents duplicating
    // RMSNorm across every N-tile of prefill MMA!).
    {
        let norm_prog = lift_rms_norm(512, 2560, "f32", "f32", "f16");
        let lin_prog = lift_linear(512, 2560, 2560, "f16", "q8g32s", "f16");
        let np = tensor_params_in_order(&norm_prog);
        let lp = tensor_params_in_order(&lin_prog);

        let composed = compose_region_for_device_spec(
            &[
                RegionEntryInput {
                    entry_name: "rms_norm".into(),
                    bindings_signature: "norm_m512".into(),
                    program: norm_prog,
                    port_bindings: vec![
                        EntryPortBinding {
                            port_name: "x".into(),
                            local_tensor: np[0].1,
                            target: RegionPortTarget::External { name: "x".into(), is_mut: false },
                        },
                        EntryPortBinding {
                            port_name: "weight".into(),
                            local_tensor: np[1].1,
                            target: RegionPortTarget::External { name: "nw".into(), is_mut: false },
                        },
                        EntryPortBinding {
                            port_name: "y".into(),
                            local_tensor: np[2].1,
                            target: wire(1, true),
                        },
                    ],
                    parallel_domain: ParallelDomainSummary::default(),
                    resource_estimate: EntryResourceEstimate::default(),
                },
                RegionEntryInput {
                    entry_name: "linear".into(),
                    bindings_signature: "lin_m512".into(),
                    program: lin_prog,
                    port_bindings: vec![
                        EntryPortBinding {
                            port_name: "x".into(),
                            local_tensor: lp[0].1,
                            target: wire(1, false),
                        },
                        EntryPortBinding {
                            port_name: "weight".into(),
                            local_tensor: lp[1].1,
                            target: RegionPortTarget::External { name: "w".into(), is_mut: false },
                        },
                        EntryPortBinding {
                            port_name: "y".into(),
                            local_tensor: lp[2].1,
                            target: RegionPortTarget::External { name: "out".into(), is_mut: true },
                        },
                    ],
                    parallel_domain: ParallelDomainSummary::default(),
                    resource_estimate: EntryResourceEstimate::default(),
                },
            ],
            RegionDispatchRegime::Prefill { batch_m: 512 },
            &device,
        )
        .expect("compose rms_norm -> linear M=512");

        assert_eq!(
            composed.program.body.stmts.len(),
            2,
            "rms_norm -> linear at prefill M=512 must NOT fuse across MMA tiles"
        );
        let graph = build_plan_graph_from_composed_for_device_spec(
            &composed,
            &device,
            Some(512),
            None,
            None,
            None,
        )
        .expect("plan graph rms_norm -> linear M=512");
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &composed.program,
            true,
            &device,
            false,
            None,
        )
        .expect("alts rms_norm -> linear M=512");
        let best = best_alternative(&alts.alternatives);
        assert_eq!(best.launch_units.len(), 2);
    }
}

#[test]
fn p5_vertical_prologue_uniform_scale_and_per_col_scale() {
    let device = sm86_mma_device_spec();

    // Part A: Pure uniform scalar-scale (`s[0]` and `s[row]`) prologue -> contraction:
    // Absorbed into contraction epilogue at BOTH decode (M=1) and prefill (M=512),
    // 100% eliminating `scaled` scratch and collapsing to 1 launch!
    let uniform_src = r#"
fn uniform_scaled_linear<dim M, dim K, dim N>(
    x: &[M, K] f32,
    s: &[1] f32,
    w: &[N, K] f32,
    out: &mut [M, N] f32,
) {
    let scaled: [M, K] f32 = par for (r, k) in (0..M, 0..K) {
        x[r, k] * s[0]
    };
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (scaled[r, k], w[c, k]) };
        out[r, c] = acc;
    }
}
fn row_scaled_linear<dim M, dim K, dim N>(
    x: &[M, K] f32,
    s: &[M] f32,
    w: &[N, K] f32,
    out: &mut [M, N] f32,
) {
    let scaled: [M, K] f32 = par for (r, k) in (0..M, 0..K) {
        x[r, k] * s[r]
    };
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (scaled[r, k], w[c, k]) };
        out[r, c] = acc;
    }
}
"#;
    for entry in ["uniform_scaled_linear", "row_scaled_linear"] {
        for (rows, is_prefill) in [(1u32, false), (512u32, true)] {
            let raw = lift_inline(uniform_src, entry, &[("M", rows), ("K", 256), ("N", 512)], &[]);
            assert_eq!(raw.body.local_scratches.len(), 1);

            let composed = compose_single(entry, raw, rows, is_prefill, &device);
            assert_eq!(
                composed.program.body.stmts.len(),
                1,
                "[{entry} M={rows}] uniform scale prologue must be absorbed into contraction"
            );
            assert!(
                composed.program.body.local_scratches.is_empty(),
                "[{entry} M={rows}] `scaled` scratch must be completely eliminated"
            );
            assert!(scratch_views_of(&composed.program).is_empty());

            let graph = build_plan_graph_from_composed_for_device_spec(
                &composed,
                &device,
                Some(rows),
                None,
                None,
                None,
            )
            .expect("plan graph uniform scale");
            let alts = propose_plan_graph_alternatives_for_device_spec(
                &graph,
                &composed.program,
                is_prefill,
                &device,
                false,
                None,
            )
            .expect("alts uniform scale");
            let best = best_alternative(&alts.alternatives);
            assert_eq!(
                best.launch_units.len(),
                1,
                "[{entry} M={rows}] uniform scale + contraction must run in 1 launch"
            );
            assert!(best.launch_units[0]
                .launch_payload
                .physical_spec
                .instruction_demand
                .unresolved
                .is_empty());
        }
    }

    // Part B: Per-column (`k`-dependent `col_scale[k]`) prologue -> contraction:
    // CANNOT be pulled out of the `k` dot product (not uniform scale!), so:
    // - At decode M=1: fuses cleanly via row-local `ParFor(row: 0..1)` into 1 launch (`scaled` kept in CTA SMEM).
    // - At prefill M=512: stays 2 launches (`scaled` materialized, zero false algebraic pull-out!).
    let per_col_src = r#"
fn per_col_scaled_linear<dim M, dim K, dim N>(
    x: &[M, K] f32,
    col_scale: &[K] f32,
    w: &[N, K] f32,
    out: &mut [M, N] f32,
) {
    let scaled: [M, K] f32 = par for (r, k) in (0..M, 0..K) {
        x[r, k] * col_scale[k]
    };
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (scaled[r, k], w[c, k]) };
        out[r, c] = acc;
    }
}
"#;
    let raw_m1 = lift_inline(
        per_col_src,
        "per_col_scaled_linear",
        &[("M", 1), ("K", 256), ("N", 512)],
        &[],
    );
    let cmp_m1 = compose_single("per_col_scaled_linear", raw_m1, 1, false, &device);
    let fused_m1 = find_realization_with_stmts(&cmp_m1, 1)
        .expect("at decode M=1, k-dependent scale must expose a vertically fused 1-statement realization");
    assert_eq!(
        fused_m1.program.body.local_scratches.len(),
        1,
        "k-dependent scale MUST NOT be falsely pulled out of the dot product"
    );
    let g_m1 = build_plan_graph_from_composed_for_device_spec(
        fused_m1, &device, Some(1), None, None, None,
    )
    .expect("graph per_col M=1");
    let a_m1 = propose_plan_graph_alternatives_for_device_spec(
        &g_m1, &fused_m1.program, false, &device, false, None,
    )
    .expect("alts per_col M=1");
    assert_eq!(best_alternative(&a_m1.alternatives).launch_units.len(), 1);

    // Prove there is NO arbitrary `M <= 8` cutoff: at M=16, K=256 (16 KiB <= physical
    // CTA SMEM capacity), per-column scale still exposes a vertically fused realization
    // under `ParFor(row)` (while keeping unfused reachable when MMA SMEM residency drops),
    // whereas at M=512, K=256 (512 KiB > CTA SMEM capacity), physical SMEM legality alone
    // keeps it materialized as 2 launches with zero fused alternative.
    let raw_m16 = lift_inline(
        per_col_src,
        "per_col_scaled_linear",
        &[("M", 16), ("K", 256), ("N", 512)],
        &[],
    );
    let cmp_m16 = compose_single("per_col_scaled_linear", raw_m16, 16, false, &device);
    let fused_m16 = find_realization_with_stmts(&cmp_m16, 1)
        .expect("M=16, K=256 (16 KiB <= CTA SMEM) must expose a vertically fused realization with zero arbitrary M<=8 cutoff");
    assert_eq!(fused_m16.program.body.local_scratches.len(), 1);

    let raw_m512 = lift_inline(
        per_col_src,
        "per_col_scaled_linear",
        &[("M", 512), ("K", 256), ("N", 512)],
        &[],
    );
    let cmp_m512 = compose_single("per_col_scaled_linear", raw_m512, 512, true, &device);
    assert_eq!(
        cmp_m512.program.body.local_scratches.len(),
        1,
        "k-dependent scale at M=512 must keep `scaled` materialized"
    );
    assert_eq!(
        cmp_m512.program.body.stmts.len(),
        2,
        "k-dependent scale at M=512 (512 KiB > CTA SMEM) must stay 2 launches"
    );
}

// ===========================================================================
// 4. Strict Negative Controls (Every Unsafe Case MUST Fail Closed!)
// ===========================================================================

#[test]
fn p5_negative_controls_storage_aliasing_fails_closed() {
    let device = sm86_mma_device_spec();

    // (a) Horizontal sibling contractions + GLU epilogue where `out` aliases `inp` (`StorageId`):
    // MUST fail closed — refusing epilogue absorption and keeping `p_a`/`p_b` materialized!
    let sibling_src = r#"
fn aliased_siblings<dim M, dim K, dim N>(
    inp: &[M, K] f32,
    w_a: &[N, K] f32,
    w_b: &[N, K] f32,
    dst: &mut [M, N] f32,
) {
    let p_a: [M, N] f32 = par for (r, c) in (0..M, 0..N) {
        contract for k in 0..K { (inp[r, k], w_a[c, k]) }
    };
    let p_b: [M, N] f32 = par for (r, c) in (0..M, 0..N) {
        contract for k in 0..K { (inp[r, k], w_b[c, k]) }
    };
    par for (r, c) in (0..M, 0..N) {
        dst[r, c] = p_a[r, c] * p_b[r, c];
    }
}
"#;
    let mut raw_sib = lift_inline(
        sibling_src,
        "aliased_siblings",
        &[("M", 16), ("K", 128), ("N", 128)],
        &[],
    );
    let params = tensor_params_in_order(&raw_sib);
    let inp_storage = tensor_storage(&raw_sib, params[0].1);
    set_tensor_storage(&mut raw_sib, params[3].1, inp_storage);
    let cmp_sib = compose_single("aliased_siblings", raw_sib, 16, true, &device);
    assert_eq!(
        cmp_sib.program.body.local_scratches.len(),
        2,
        "StorageId aliasing between `dst` and `inp` MUST prevent eliding `p_a`/`p_b` scratches"
    );

    // (b) Uniform scalar-scale prologue where `x` aliases `out` (`StorageId`):
    // MUST fail closed — `scaled` scratch MUST remain materialized!
    let scale_src = r#"
fn aliased_scale<dim M, dim K, dim N>(
    x: &[M, K] f32,
    s: &[1] f32,
    w: &[N, K] f32,
    out: &mut [M, N] f32,
) {
    let scaled: [M, K] f32 = par for (r, k) in (0..M, 0..K) {
        x[r, k] * s[0]
    };
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (scaled[r, k], w[c, k]) };
        out[r, c] = acc;
    }
}
"#;
    let mut raw_sc = lift_inline(
        scale_src,
        "aliased_scale",
        &[("M", 16), ("K", 128), ("N", 128)],
        &[],
    );
    let sp = tensor_params_in_order(&raw_sc);
    let x_storage = tensor_storage(&raw_sc, sp[0].1);
    set_tensor_storage(&mut raw_sc, sp[3].1, x_storage);
    let cmp_sc = compose_single("aliased_scale", raw_sc, 16, true, &device);
    assert_eq!(
        cmp_sc.program.body.local_scratches.len(),
        1,
        "StorageId aliasing between `x` and `out` MUST prevent uniform-scale absorption"
    );
    assert_eq!(cmp_sc.program.body.stmts.len(), 2);

    // (c) Distinct `TensorId`s sharing a `StorageId` across pointwise `ParFor`s:
    // `a` writes `buf_alias_w`, `b` reads `buf_alias_r` (same StorageId!), `c` writes `out_c`
    // (same domain as `a`): `c` MUST NOT reorder past `b` if `b` shares storage with `c`,
    // and `a`/`b` MUST NOT be coupled as independent!
    let pw_alias_src = r#"
fn aliased_pointwise<dim N>(
    inp: &[N] f32,
    alias_r: &[N] f32,
    alias_w: &mut [N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        alias_w[i] = inp[i] + 1.0;
    }
    par for i in 0..N {
        out[i] = alias_r[(i + 1) % N] * 2.0;
    }
}
"#;
    let mut raw_pw = lift_inline(pw_alias_src, "aliased_pointwise", &[("N", 32)], &[]);
    let pp = tensor_params_in_order(&raw_pw);
    let alias_storage = tensor_storage(&raw_pw, pp[2].1);
    set_tensor_storage(&mut raw_pw, pp[1].1, alias_storage);
    let cmp_pw = compose_single("aliased_pointwise", raw_pw, 1, false, &device);
    assert_eq!(
        cmp_pw.program.body.stmts.len(),
        2,
        "StorageId aliasing between distinct TensorIds must remain two separate ordered ParFors"
    );
}

#[test]
fn p5_negative_controls_multi_consumer_scratch_fails_closed() {
    let device = sm86_mma_device_spec();

    // (a) Multi-consumer sibling contraction: `p_a` is consumed by BOTH `dst` AND `a_copy`.
    // MUST NOT elide `p_a`!
    let multi_sib_src = r#"
fn multi_consumer_siblings<dim M, dim K, dim N>(
    inp: &[M, K] f32,
    w_a: &[N, K] f32,
    w_b: &[N, K] f32,
    dst: &mut [M, N] f32,
    a_copy: &mut [M, N] f32,
) {
    let p_a: [M, N] f32 = par for (r, c) in (0..M, 0..N) {
        contract for k in 0..K { (inp[r, k], w_a[c, k]) }
    };
    let p_b: [M, N] f32 = par for (r, c) in (0..M, 0..N) {
        contract for k in 0..K { (inp[r, k], w_b[c, k]) }
    };
    par for (r, c) in (0..M, 0..N) {
        dst[r, c] = p_a[r, c] * p_b[r, c];
    }
    par for (r, c) in (0..M, 0..N) {
        a_copy[r, c] = p_a[r, c] + 1.0;
    }
}
"#;
    let raw_ms = lift_inline(
        multi_sib_src,
        "multi_consumer_siblings",
        &[("M", 16), ("K", 128), ("N", 128)],
        &[],
    );
    let cmp_ms = compose_single("multi_consumer_siblings", raw_ms, 16, true, &device);
    assert!(
        !cmp_ms.program.body.local_scratches.is_empty(),
        "multi-consumer scratch `p_a` MUST remain materialized"
    );

    // (b) Multi-consumer uniform scale scratch: `scaled` read by contraction AND `copy`.
    // MUST NOT eliminate `scaled`!
    let multi_sc_src = r#"
fn multi_consumer_scale<dim M, dim K, dim N>(
    x: &[M, K] f32,
    s: &[1] f32,
    w: &[N, K] f32,
    out: &mut [M, N] f32,
    scaled_copy: &mut [M, K] f32,
) {
    let scaled: [M, K] f32 = par for (r, k) in (0..M, 0..K) {
        x[r, k] * s[0]
    };
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (scaled[r, k], w[c, k]) };
        out[r, c] = acc;
    }
    par for (r, k) in (0..M, 0..K) {
        scaled_copy[r, k] = scaled[r, k];
    }
}
"#;
    let raw_msc = lift_inline(
        multi_sc_src,
        "multi_consumer_scale",
        &[("M", 1), ("K", 128), ("N", 128)],
        &[],
    );
    let cmp_msc = compose_single("multi_consumer_scale", raw_msc, 1, false, &device);
    assert_eq!(
        cmp_msc.program.body.local_scratches.len(),
        1,
        "multi-consumer `scaled` scratch MUST NOT be eliminated"
    );
    assert!(
        cmp_msc.program.body.stmts.len() >= 2,
        "multi-consumer `scaled` MUST NOT fuse into only one consumer"
    );
}

#[test]
fn p5_negative_controls_mismatched_domains_and_bounds_fail_closed() {
    let device = sm86_mma_device_spec();

    // (a) Sibling contractions with mismatched `N` (`N1=64` vs `N2=128`): MUST NOT merge horizontally.
    let mismatch_n_src = r#"
fn mismatched_n<dim M, dim K, dim N1, dim N2>(
    inp: &[M, K] f32,
    w_a: &[N1, K] f32,
    w_b: &[N2, K] f32,
    out_a: &mut [M, N1] f32,
    out_b: &mut [M, N2] f32,
) {
    par for (r, c) in (0..M, 0..N1) {
        let a: f32 = contract for k in 0..K { (inp[r, k], w_a[c, k]) };
        out_a[r, c] = a;
    }
    par for (r, c) in (0..M, 0..N2) {
        let b: f32 = contract for k in 0..K { (inp[r, k], w_b[c, k]) };
        out_b[r, c] = b;
    }
}
"#;
    let raw_mn = lift_inline(
        mismatch_n_src,
        "mismatched_n",
        &[("M", 16), ("K", 128), ("N1", 64), ("N2", 128)],
        &[],
    );
    let cmp_mn = compose_single("mismatched_n", raw_mn, 16, true, &device);
    assert_eq!(
        cmp_mn.program.body.stmts.len(),
        2,
        "contractions with mismatched N extents MUST NOT merge into one ParFor"
    );

    // (b) Sibling contractions with distinct `lhs` activations (`inp1` vs `inp2`) feeding a shared epilogue:
    // MUST refuse horizontal sibling epilogue absorption (keep scratches materialized)!
    let distinct_lhs_src = r#"
fn distinct_lhs_siblings<dim M, dim K, dim N>(
    inp1: &[M, K] f32,
    inp2: &[M, K] f32,
    w_a: &[N, K] f32,
    w_b: &[N, K] f32,
    dst: &mut [M, N] f32,
) {
    let p_a: [M, N] f32 = par for (r, c) in (0..M, 0..N) {
        contract for k in 0..K { (inp1[r, k], w_a[c, k]) }
    };
    let p_b: [M, N] f32 = par for (r, c) in (0..M, 0..N) {
        contract for k in 0..K { (inp2[r, k], w_b[c, k]) }
    };
    par for (r, c) in (0..M, 0..N) {
        dst[r, c] = p_a[r, c] * p_b[r, c];
    }
}
"#;
    let raw_dl = lift_inline(
        distinct_lhs_src,
        "distinct_lhs_siblings",
        &[("M", 16), ("K", 128), ("N", 128)],
        &[],
    );
    let cmp_dl = compose_single("distinct_lhs_siblings", raw_dl, 16, true, &device);
    assert_eq!(
        cmp_dl.program.body.local_scratches.len(),
        2,
        "contractions with distinct lhs activations MUST fail closed and keep scratches materialized"
    );

    // (c) Unproven symbolic extent `SN` (not known == 1): MUST NOT drop/inline axis `0..SN`!
    let sym_src = r#"
fn symbolic_lane_pw<dim SN, dim N>(
    inp: &[SN, N] f32,
    out: &mut [SN, N] f32,
) {
    par for (s, i) in (0..SN, 0..N) {
        out[s, i] = inp[s, i] * 2.0;
    }
}
"#;
    let raw_sym = lift_inline(sym_src, "symbolic_lane_pw", &[("N", 32)], &[]);
    let cmp_sym = compose_single("symbolic_lane_pw", raw_sym, 1, false, &device);
    match &cmp_sym.program.body.stmts[0].1 {
        Statement::ParFor { axes, .. } => assert_eq!(
            axes.len(),
            2,
            "unproven symbolic dimension SN MUST NOT be stripped as a unit axis"
        ),
        other => panic!("expected ParFor, got {other:?}"),
    }

    // (d) Out-of-bounds translated column store (`out[r, 4 + c]` where `c in 0..64`
    // into `[1, 64]` so `4 + 64 = 68 > 64`): MUST fail closed in `try_fold_direct_terminal_store_epilogue`
    // and refuse folding into `is_direct_terminal_store()`.
    let oob_col_src = r#"
fn oob_translated_col<dim M, dim K, dim N>(
    inp: &[M, K] f32,
    w: &[N, K] f32,
    out: &mut [M, N + 4] f32,
) {
    par for (r, c) in (0..M, 0..N) {
        let sum: f32 = contract for k in 0..K { (inp[r, k], w[c, k]) };
        out[r, 4 + c] = sum;
    }
}
"#;
    let mut raw_oob = lift_inline(
        oob_col_src,
        "oob_translated_col",
        &[("M", 1), ("K", 64), ("N", 64)],
        &[],
    );
    // Shrink `out`'s second extent from 68 -> 64 (and drop any preexisting epilogue if lifted)
    // so `base (4) + width (64) = 68 > pitch (64)` is out of bounds.
    let oob_params = tensor_params_in_order(&raw_oob);
    let out_tid = oob_params[2].1;
    for v in &mut raw_oob.views {
        if let ViewDecl::Physical { id, view, .. } = v {
            if *id == out_tid {
                view.extents[1] = seismic_loop_ir::SymExpr::Const(64);
            }
        }
    }
    let cmp_oob = compose_single("oob_translated_col", raw_oob, 1, false, &device);
    let (_, _, n_direct) = count_contracts_with_epilogue(&cmp_oob.program.body);
    assert_eq!(
        n_direct, 0,
        "out-of-bounds translated column `4 + c` (`4 + 64 > 64`) MUST NOT fold into direct terminal store"
    );
}

#[test]
fn p5_negative_controls_cross_lane_non_elementwise_and_exact_precision_fail_closed() {
    let device = sm86_mma_device_spec();

    // (a) Cross-column indexing in sibling epilogue (`p_a[r, (c + 1) % N]`):
    // MUST refuse epilogue absorption & scratch elision!
    let cross_col_src = r#"
fn cross_col_siblings<dim M, dim K, dim N>(
    inp: &[M, K] f32,
    w_a: &[N, K] f32,
    w_b: &[N, K] f32,
    dst: &mut [M, N] f32,
) {
    let p_a: [M, N] f32 = par for (r, c) in (0..M, 0..N) {
        contract for k in 0..K { (inp[r, k], w_a[c, k]) }
    };
    let p_b: [M, N] f32 = par for (r, c) in (0..M, 0..N) {
        contract for k in 0..K { (inp[r, k], w_b[c, k]) }
    };
    par for (r, c) in (0..M, 0..N) {
        dst[r, c] = p_a[r, (c + 1) % N] * p_b[r, c];
    }
}
"#;
    let raw_cc = lift_inline(
        cross_col_src,
        "cross_col_siblings",
        &[("M", 16), ("K", 128), ("N", 128)],
        &[],
    );
    let cmp_cc = compose_single("cross_col_siblings", raw_cc, 16, true, &device);
    assert_eq!(
        cmp_cc.program.body.local_scratches.len(),
        2,
        "cross-column indexing `p_a[r, (c+1)%N]` MUST fail closed"
    );

    // (b) Cross-lane indexing in uniform scale prologue (`x[r, (k + 1) % K] * s[0]`):
    // MUST NOT absorb scale prologue!
    let cross_k_src = r#"
fn cross_k_scale<dim M, dim K, dim N>(
    x: &[M, K] f32,
    s: &[1] f32,
    w: &[N, K] f32,
    out: &mut [M, N] f32,
) {
    let scaled: [M, K] f32 = par for (r, k) in (0..M, 0..K) {
        x[r, (k + 1) % K] * s[0]
    };
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (scaled[r, k], w[c, k]) };
        out[r, c] = acc;
    }
}
"#;
    let raw_ck = lift_inline(
        cross_k_src,
        "cross_k_scale",
        &[("M", 512), ("K", 128), ("N", 128)],
        &[],
    );
    let cmp_ck = compose_single("cross_k_scale", raw_ck, 512, true, &device);
    assert_eq!(
        cmp_ck.program.body.local_scratches.len(),
        1,
        "cross-lane indexing `x[r, (k+1)%K]` MUST prevent uniform-scale prologue absorption"
    );
    assert_eq!(cmp_ck.program.body.stmts.len(), 2);

    // (c) Cross-row indexing in row-local prologue (`x[(r + 1) % M, k]` at M=2):
    // MUST NOT fuse vertically under `ParFor(row)`!
    let cross_row_src = r#"
fn cross_row_prologue<dim M, dim K, dim N>(
    x: &[M, K] f32,
    col_scale: &[K] f32,
    w: &[N, K] f32,
    out: &mut [M, N] f32,
) {
    let shifted: [M, K] f32 = par for (r, k) in (0..M, 0..K) {
        x[r, k] * col_scale[k]
    };
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (shifted[(r + 1) % M, k], w[c, k]) };
        out[r, c] = acc;
    }
}
"#;
    let raw_cr = lift_inline(
        cross_row_src,
        "cross_row_prologue",
        &[("M", 2), ("K", 128), ("N", 128)],
        &[],
    );
    let cmp_cr = compose_single("cross_row_prologue", raw_cr, 2, false, &device);
    assert_eq!(
        cmp_cr.program.body.stmts.len(),
        2,
        "cross-row indexing `shifted[(r+1)%M, k]` MUST prevent row-local vertical fusion"
    );

    // (d) `PrecisionContract::Exact` on uniform scalar-scale prologue:
    // MUST refuse algebraic reassociation `(x * s) @ W -> (x @ W) * s`!
    let exact_sc_src = r#"
fn exact_uniform_scale<dim M, dim K, dim N>(
    x: &[M, K] f32,
    s: &[1] f32,
    w: &[N, K] f32,
    out: &mut [M, N] f32,
) {
    let scaled: [M, K] f32 = par for (r, k) in (0..M, 0..K) {
        x[r, k] * s[0]
    };
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (scaled[r, k], w[c, k]) };
        out[r, c] = acc;
    }
}
"#;
    let raw_ex = lift_inline_with_precision(
        exact_sc_src,
        "exact_uniform_scale",
        &[("M", 512), ("K", 128), ("N", 128)],
        &[],
        PrecisionContract::Exact,
    );
    let cmp_ex = compose_single("exact_uniform_scale", raw_ex, 512, true, &device);
    assert_eq!(
        cmp_ex.program.body.local_scratches.len(),
        1,
        "PrecisionContract::Exact MUST forbid uniform-scale reassociation"
    );
    assert_eq!(cmp_ex.program.body.stmts.len(), 2);

    // (e) Non-elementwise reduction inside trailing consumer of sibling contractions:
    // MUST refuse epilogue absorption and keep `p_a`/`p_b` scratches materialized!
    let non_elem_src = r#"
fn non_elementwise_epilogue<dim M, dim K, dim N>(
    inp: &[M, K] f32,
    w_a: &[N, K] f32,
    w_b: &[N, K] f32,
    dst: &mut [M, N] f32,
) {
    let p_a: [M, N] f32 = par for (r, c) in (0..M, 0..N) {
        contract for k in 0..K { (inp[r, k], w_a[c, k]) }
    };
    let p_b: [M, N] f32 = par for (r, c) in (0..M, 0..N) {
        contract for k in 0..K { (inp[r, k], w_b[c, k]) }
    };
    par for (r, c) in (0..M, 0..N) {
        let row_sum: f32 = reduce(Sum) for j in 0..N { p_a[r, j] };
        dst[r, c] = p_b[r, c] + row_sum;
    }
}
"#;
    let raw_ne = lift_inline(
        non_elem_src,
        "non_elementwise_epilogue",
        &[("M", 16), ("K", 128), ("N", 64)],
        &[],
    );
    let cmp_ne = compose_single("non_elementwise_epilogue", raw_ne, 16, true, &device);
    assert_eq!(
        cmp_ne.program.body.local_scratches.len(),
        2,
        "non-elementwise Reduce in consumer MUST fail closed and keep sibling scratches materialized"
    );
}

// ===========================================================================
// 5. SMEM Extent Audit & Unfused Fallback Reachability (`m6d9az`)
// ===========================================================================

fn with_cta_smem_limit(base: DeviceSpec, smem_bytes: u32) -> DeviceSpec {
    let (id, caps, mut limits, dialect, mut hierarchy) = base.into_parts();
    limits.max_smem_bytes_per_cta = smem_bytes;
    limits.max_static_smem_bytes_per_cta = smem_bytes;
    limits.reserved_smem_bytes_per_cta = 0;
    for level in &mut hierarchy.memory_levels {
        if level.role == seismic_operand::MemoryLevelRole::Workgroup {
            level.capacity_bytes = Some(u64::from(smem_bytes));
        }
    }
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).expect("valid tight-SMEM DeviceSpec")
}

#[test]
fn p5_m32_w4096_f16_matches_whole_tensor_contraction_smem_and_keeps_unfused_reachable() {
    // Contraction lowering (`scratch.rs::plan_program_scratch_workspace_with_smem_cap`
    // disables `detect_cta_direct_prefix_smem` when `has_contract`, and
    // `codegen/src/lower/contract.rs::resolve_dense_row_source` indexes shared scratch
    // by the full `row_delta`) allocates the whole `[M, W]` tensor, NOT 1 row.
    //
    // For `M = 32, W = 4096, f16`:
    //   - whole tensor = 32 * 4096 * 2 = 262,144 B (256 KiB)
    //   - 1 row        =      4096 * 2 =   8,192 B (  8 KiB)
    // On both a 48 KiB SMEM MMA device and SM86 (100 KiB SMEM), `region_compose` MUST
    // NOT under-count as 8 KiB and fuse destructively; it must keep the unfused
    // 2-statement form so clean 2-launch unfused MMA scheduling remains reachable.
    let sm86_100k = sm86_mma_device_spec();
    let sm86_48k = with_cta_smem_limit(sm86_mma_device_spec(), 48 * 1024);

    let per_col_f16_src = r#"
fn per_col_scaled_linear_f16<dim M, dim K, dim N>(
    x: &[M, K] f16,
    col_scale: &[K] f16,
    w: &[N, K] f16,
    out: &mut [M, N] f16,
) {
    let scaled: [M, K] f16 = par for (r, k) in (0..M, 0..K) {
        f16(f32(x[r, k]) * f32(col_scale[k]))
    };
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (scaled[r, k], w[c, k]) };
        out[r, c] = f16(acc);
    }
}
"#;

    for (dev_label, device) in [("sm86_48k", &sm86_48k), ("sm86_100k", &sm86_100k)] {
        // Case A: `per_col_scaled_linear_f16` at M=32, K=4096, N=256 (256 KiB whole vs 8 KiB/row).
        let raw = lift_inline(
            per_col_f16_src,
            "per_col_scaled_linear_f16",
            &[("M", 32), ("K", 4096), ("N", 256)],
            &[],
        );
        let composed = compose_single("per_col_scaled_linear_f16", raw, 32, true, device);
        assert_eq!(
            composed.program.body.stmts.len(),
            2,
            "[{dev_label}] M=32, W=4096 f16 (256 KiB whole > CTA SMEM) must NOT under-count as 8 KiB/row and fuse"
        );
        assert_eq!(composed.program.body.local_scratches.len(), 1);

        let graph = build_plan_graph_from_composed_for_device_spec(
            &composed,
            device,
            Some(32),
            None,
            None,
            None,
        )
        .expect("build M=32 W=4096 plan graph");
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &composed.program,
            true,
            device,
            false,
            None,
        )
        .expect("propose M=32 W=4096 unfused alternatives");
        let avail_smem = seismic_schedule::physics::device_avail_smem_per_cta(device);
        let has_clean_unfused_mma = alts.alternatives.iter().any(|alt| {
            alt.launch_units.len() == 2
                && !is_serial_fallback_alternative(alt)
                && alt.launch_units.iter().all(|u| {
                    let s = &u.launch_payload.physical_spec;
                    s.instruction_demand.unresolved.is_empty() && s.smem_bytes <= avail_smem
                })
                && alt
                    .launch_units
                    .iter()
                    .any(|u| u.launch_payload.physical_spec.compute.uses_matrix_unit())
        });
        assert!(
            has_clean_unfused_mma,
            "[{dev_label}] M=32, W=4096 f16 must keep a clean 2-launch unfused Tensor Core MMA alternative within {avail_smem} B SMEM"
        );

        // Case B: real `rms_norm(M=32, W=4096, f16)` -> real `linear(M=32, N=256, K=4096, f16/f16)`.
        let norm_prog = lift_rms_norm(32, 4096, "f32", "f32", "f16");
        let lin_prog = lift_linear(32, 256, 4096, "f16", "f16", "f16");
        let np = tensor_params_in_order(&norm_prog);
        let lp = tensor_params_in_order(&lin_prog);
        let composed_nl = compose_region_for_device_spec(
            &[
                RegionEntryInput {
                    entry_name: "rms_norm".into(),
                    bindings_signature: "norm_m32_w4096".into(),
                    program: norm_prog,
                    port_bindings: vec![
                        EntryPortBinding {
                            port_name: "x".into(),
                            local_tensor: np[0].1,
                            target: RegionPortTarget::External {
                                name: "x".into(),
                                is_mut: false,
                            },
                        },
                        EntryPortBinding {
                            port_name: "weight".into(),
                            local_tensor: np[1].1,
                            target: RegionPortTarget::External {
                                name: "nw".into(),
                                is_mut: false,
                            },
                        },
                        EntryPortBinding {
                            port_name: "y".into(),
                            local_tensor: np[2].1,
                            target: wire(1, true),
                        },
                    ],
                    parallel_domain: ParallelDomainSummary::default(),
                    resource_estimate: EntryResourceEstimate::default(),
                },
                RegionEntryInput {
                    entry_name: "linear".into(),
                    bindings_signature: "lin_m32_w4096".into(),
                    program: lin_prog,
                    port_bindings: vec![
                        EntryPortBinding {
                            port_name: "x".into(),
                            local_tensor: lp[0].1,
                            target: wire(1, false),
                        },
                        EntryPortBinding {
                            port_name: "weight".into(),
                            local_tensor: lp[1].1,
                            target: RegionPortTarget::External {
                                name: "w".into(),
                                is_mut: false,
                            },
                        },
                        EntryPortBinding {
                            port_name: "y".into(),
                            local_tensor: lp[2].1,
                            target: RegionPortTarget::External {
                                name: "out".into(),
                                is_mut: true,
                            },
                        },
                    ],
                    parallel_domain: ParallelDomainSummary::default(),
                    resource_estimate: EntryResourceEstimate::default(),
                },
            ],
            RegionDispatchRegime::Prefill { batch_m: 32 },
            device,
        )
        .expect("compose rms_norm -> linear M=32 W=4096");
        assert_eq!(
            composed_nl.program.body.stmts.len(),
            2,
            "[{dev_label}] rms_norm -> linear at M=32, W=4096 (256 KiB whole) must stay unfused"
        );
    }
}

#[test]
fn p5_tight_smem_joint_tile_and_scratch_preserves_unfused_fallback() {
    // Subcase A: `rms_norm(M=1, W=2560, f16) -> linear(M=1, N=2560, K=2560, f16/q8g32s)`
    // where scratch `y` is `[1, 2560] f16 = 5,120 B`, on a tight-SMEM device whose
    // CTA SMEM cap is EXACTLY `5,120 B` (`total_dep_bytes == avail_smem`, leaving 0 B
    // for RMSNorm's `CTA_REDUCE_PARTIALS` = 32 B!).
    //
    // A naive `total_dep_bytes <= avail_smem` check mutates `stmts` in-place to fuse,
    // making the legal unfused 2-launch plan unreachable while joint SMEM (5,120 + 32
    // = 5,152 B > 5,120 B) overflows. Joint admission must keep unfused reachable!
    {
        let tight_5k = with_cta_smem_limit(common::apple9_device_spec(), 5_120);
        let norm_prog = lift_rms_norm(1, 2560, "f32", "f32", "f16");
        let lin_prog = lift_linear(1, 2560, 2560, "f16", "q8g32s", "f16");
        let np = tensor_params_in_order(&norm_prog);
        let lp = tensor_params_in_order(&lin_prog);

        let composed = compose_region_for_device_spec(
            &[
                RegionEntryInput {
                    entry_name: "rms_norm".into(),
                    bindings_signature: "norm_tight5k".into(),
                    program: norm_prog,
                    port_bindings: vec![
                        EntryPortBinding {
                            port_name: "x".into(),
                            local_tensor: np[0].1,
                            target: RegionPortTarget::External {
                                name: "x".into(),
                                is_mut: false,
                            },
                        },
                        EntryPortBinding {
                            port_name: "weight".into(),
                            local_tensor: np[1].1,
                            target: RegionPortTarget::External {
                                name: "nw".into(),
                                is_mut: false,
                            },
                        },
                        EntryPortBinding {
                            port_name: "y".into(),
                            local_tensor: np[2].1,
                            target: wire(1, true),
                        },
                    ],
                    parallel_domain: ParallelDomainSummary::default(),
                    resource_estimate: EntryResourceEstimate::default(),
                },
                RegionEntryInput {
                    entry_name: "linear".into(),
                    bindings_signature: "lin_tight5k".into(),
                    program: lin_prog,
                    port_bindings: vec![
                        EntryPortBinding {
                            port_name: "x".into(),
                            local_tensor: lp[0].1,
                            target: wire(1, false),
                        },
                        EntryPortBinding {
                            port_name: "weight".into(),
                            local_tensor: lp[1].1,
                            target: RegionPortTarget::External {
                                name: "w".into(),
                                is_mut: false,
                            },
                        },
                        EntryPortBinding {
                            port_name: "y".into(),
                            local_tensor: lp[2].1,
                            target: RegionPortTarget::External {
                                name: "out".into(),
                                is_mut: true,
                            },
                        },
                    ],
                    parallel_domain: ParallelDomainSummary::default(),
                    resource_estimate: EntryResourceEstimate::default(),
                },
            ],
            RegionDispatchRegime::Decode { batch_m: 1 },
            &tight_5k,
        )
        .expect("compose rms_norm -> linear under tight 5,120 B SMEM");

        assert_eq!(
            composed.program.body.stmts.len(),
            2,
            "when scratch (5,120 B) + CTA_REDUCE_PARTIALS (32 B) > 5,120 B SMEM, vertical fusion must NOT mutate destructively"
        );
        let graph = build_plan_graph_from_composed_for_device_spec(
            &composed,
            &tight_5k,
            Some(1),
            None,
            None,
            None,
        )
        .expect("plan graph tight 5k");
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &composed.program,
            false,
            &tight_5k,
            false,
            None,
        )
        .expect("unfused 2-launch plan must stay reachable under tight 5k SMEM");
        let best = best_alternative(&alts.alternatives);
        assert_eq!(best.launch_units.len(), 2);
        for u in &best.launch_units {
            let s = &u.launch_payload.physical_spec;
            assert!(
                s.smem_bytes <= 5_120 && s.instruction_demand.unresolved.is_empty(),
                "unfused launch {} must fit 5,120 B SMEM cleanly, got {} B / {:?}",
                s.id,
                s.smem_bytes,
                s.instruction_demand.unresolved
            );
        }
    }

    // Subcase B: Tight MMA SMEM where unfused MMA tiles fit `avail_smem`, `scratch`
    // alone also fits `avail_smem`, but `scratch + min_mma_tile_smem > avail_smem`.
    //
    // `per_col_scaled_linear_f16(M=16, K=256, N=512)` has scratch `[16, 256] f16 = 8,192 B`
    // (8 KiB). First measure the exact minimum clean MMA tile SMEM of the standalone
    // linear contraction on `sm86_mma`, then set CTA SMEM = `min_mma_smem` (so unfused
    // MMA fits, 8 KiB scratch alone fits, but fused `8 KiB + min_mma_smem > avail_smem`).
    {
        let sm86 = sm86_mma_device_spec();
        let lin_only = lift_linear(16, 512, 256, "f16", "f16", "f16");
        let lin_cmp = compose_single("linear", lin_only, 16, true, &sm86);
        let lin_graph = build_plan_graph_from_composed_for_device_spec(
            &lin_cmp,
            &sm86,
            Some(16),
            None,
            None,
            None,
        )
        .expect("standalone linear graph");
        let lin_alts = propose_plan_graph_alternatives_for_device_spec(
            &lin_graph,
            &lin_cmp.program,
            true,
            &sm86,
            false,
            None,
        )
        .expect("standalone linear alts");
        let min_mma_smem = lin_alts
            .alternatives
            .iter()
            .filter_map(|alt| {
                let u = alt.launch_units.first()?;
                let s = &u.launch_payload.physical_spec;
                (alt.launch_units.len() == 1
                    && s.compute.uses_matrix_unit()
                    && !is_serial_fallback_alternative(alt)
                    && s.instruction_demand.unresolved.is_empty()
                    && s.smem_bytes > 0)
                    .then_some(s.smem_bytes)
            })
            .min()
            .expect("sm86_mma must have at least one clean MMA candidate for f16 M=16 K=256 N=512");

        let per_col_f16_src = r#"
fn per_col_scaled_linear_f16<dim M, dim K, dim N>(
    x: &[M, K] f16,
    col_scale: &[K] f16,
    w: &[N, K] f16,
    out: &mut [M, N] f16,
) {
    let scaled: [M, K] f16 = par for (r, k) in (0..M, 0..K) {
        f16(f32(x[r, k]) * f32(col_scale[k]))
    };
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (scaled[r, k], w[c, k]) };
        out[r, c] = f16(acc);
    }
}
"#;
        // Generous 100 KiB SMEM: 8 KiB scratch + MMA tiles fit jointly, AND because 8 KiB
        // scratch reduces SMEM-limited CTA residency on unfused MMA tiles, primary stays
        // unfused (2 statements) while `alternative_realizations` preserves the legal
        // 1-statement fused realization so BOTH compete on physical cost!
        let raw_generous = lift_inline(
            per_col_f16_src,
            "per_col_scaled_linear_f16",
            &[("M", 16), ("K", 256), ("N", 512)],
            &[],
        );
        let cmp_generous =
            compose_single("per_col_scaled_linear_f16", raw_generous, 16, true, &sm86);
        assert_eq!(
            cmp_generous.program.body.stmts.len(),
            2,
            "on 100 KiB SMEM, 8 KiB scratch reduces MMA SMEM occupancy so primary must NOT destructively erase unfused"
        );
        assert!(
            find_realization_with_stmts(&cmp_generous, 1).is_some(),
            "on 100 KiB SMEM, 8 KiB scratch + MMA tiles ({min_mma_smem} B) fit jointly and must remain reachable as a fused realization"
        );

        // Tight SMEM = `max(min_mma_smem, 8_192)` so scratch (8 KiB) alone <= cap AND unfused
        // MMA (`min_mma_smem`) <= cap, while fused joint `8 KiB + min_mma_smem > cap`!
        let tight_cap = min_mma_smem.max(8_192);
        assert!(
            u64::from(min_mma_smem) + 8_192 > u64::from(tight_cap),
            "tight_cap={tight_cap} must be strictly below joint 8 KiB + min_mma_smem ({min_mma_smem})"
        );
        let tight_mma_dev = with_cta_smem_limit(sm86_mma_device_spec(), tight_cap);

        let raw_tight = lift_inline(
            per_col_f16_src,
            "per_col_scaled_linear_f16",
            &[("M", 16), ("K", 256), ("N", 512)],
            &[],
        );
        let cmp_tight = compose_single(
            "per_col_scaled_linear_f16",
            raw_tight,
            16,
            true,
            &tight_mma_dev,
        );
        assert_eq!(
            cmp_tight.program.body.stmts.len(),
            2,
            "tight SMEM ({tight_cap} B < 8 KiB + {min_mma_smem} B MMA) must refuse destructive fusion so unfused MMA stays reachable"
        );
        assert!(
            cmp_tight.alternative_realizations.is_empty(),
            "when fused evicts ALL MMA tiles, no fused alternative should be emitted"
        );
        let tight_graph = build_plan_graph_from_composed_for_device_spec(
            &cmp_tight,
            &tight_mma_dev,
            Some(16),
            None,
            None,
            None,
        )
        .expect("build tight MMA plan graph");
        let tight_alts = propose_plan_graph_alternatives_for_device_spec(
            &tight_graph,
            &cmp_tight.program,
            true,
            &tight_mma_dev,
            false,
            None,
        )
        .expect("propose tight MMA unfused alternatives");
        let unfused_mma_reachable = tight_alts.alternatives.iter().any(|alt| {
            alt.launch_units.len() == 2
                && !is_serial_fallback_alternative(alt)
                && alt.launch_units.iter().all(|u| {
                    let s = &u.launch_payload.physical_spec;
                    s.instruction_demand.unresolved.is_empty() && s.smem_bytes <= tight_cap
                })
                && alt
                    .launch_units
                    .iter()
                    .any(|u| u.launch_payload.physical_spec.compute.uses_matrix_unit())
        });
        assert!(
            unfused_mma_reachable,
            "unfused 2-launch Tensor Core MMA schedule MUST remain reachable when fused joint tile+scratch exceeds {tight_cap} B SMEM"
        );
    }
}

#[test]
fn p5_differential_compute_demand_loaded_mma_unfused_beats_fused_when_scratch_cuts_occupancy() {
    // Differential physical-cost test exercising Lane H's `ComputeDemand` pricing on real
    // loaded (`FormedKernelResources`) MMA candidates where BOTH fused and unfused fit SMEM
    // with Tensor Core MMA:
    // - `per_col_scaled_linear_f16(M=16, K=512, N=8192)` has scratch `[16, 512] f16` = 16 KiB.
    // - On a 20-SM, 32 KiB SMEM SM86 MMA device (`avail_smem = 32,768 B`):
    //   * Unfused fits the high-intensity `16 KiB` MMA tile at **2 CTAs/SM** (40 CTAs/wave -> 4 waves
    //     for 128 CTAs), whereas fused adds 16 KiB scratch (`32 KiB`), cutting EVERY fused MMA tile
    //     to **1 CTA/SM** (20 CTAs/wave -> 7 waves)!
    // - On a 20-SM, 26 KiB SMEM SM86 MMA device (`avail_smem = 26,624 B`):
    //   * Fused EVICTS the larger `tile_n=64, tile_k=32` MMA tiles (`>= 12 KiB + 16 KiB = 28 KiB > 26 KiB`)
    //     and is forced onto a strictly smaller MMA tile (`8 KiB + 16 KiB = 24 KiB <= 26 KiB`),
    //     increasing waves/barriers so UNFUSED 2-LAUNCH BEATS FUSED 1-LAUNCH!
    // - In BOTH cases `compose_region_for_device_spec` MUST keep unfused as primary AND preserve
    //   fused in `alternative_realizations` (both independently reachable).
    // - Under realistic calibrated `DevicePhysics` (2.0 us launch overhead, 25 ns barrier,
    //   N=8192 multi-wave grid), unfused 2-launch beats fused 1-launch by physical cost
    //   (`critical_path_us`); under high launch overhead on small N=64, fused 1-launch beats
    //   unfused 2-launch!
    let make_20sm_dev = |smem_bytes: u32| -> DeviceSpec {
        let base = with_cta_smem_limit(sm86_mma_device_spec(), smem_bytes);
        let (id, caps, limits, dialect, mut hierarchy) = base.into_parts();
        hierarchy.execution_domain_ids = (0..20).collect();
        DeviceSpec::try_new(id, caps, limits, dialect, hierarchy)
            .expect("valid 20-SM MMA DeviceSpec")
    };
    let dev_32k = make_20sm_dev(32 * 1024);
    let dev_26k = make_20sm_dev(26 * 1024);

    let per_col_f16_src = r#"
fn per_col_scaled_linear_f16<dim M, dim K, dim N>(
    x: &[M, K] f16,
    col_scale: &[K] f16,
    w: &[N, K] f16,
    out: &mut [M, N] f16,
) {
    let scaled: [M, K] f16 = par for (r, k) in (0..M, 0..K) {
        f16(f32(x[r, k]) * f32(col_scale[k]))
    };
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (scaled[r, k], w[c, k]) };
        out[r, c] = f16(acc);
    }
}
"#;

    let build_physics = |dev: &DeviceSpec, launch_overhead_ns: f64| -> DevicePhysics {
        let legal = dev.legal_matrix_atoms();
        let f16_atom_id = legal[0].id();
        DevicePhysics::test_fixture(dev, |svc| {
            Ok(match svc {
                PhysicalService::Matrix(id) if id == f16_atom_id => 142_000.0, // 142 TFLOP/s
                PhysicalService::Matrix(_) => 142_000.0,
                PhysicalService::VectorF32 => 35_600.0, // 35.6 TFLOP/s
                PhysicalService::DramRead => 3_350.0, // HBM3 (e.g. H100 3.35 TB/s)
                PhysicalService::L2Read => 5_400.0,
                PhysicalService::WorkgroupMemory => 12_000.0,
                PhysicalService::LoadStore => 10_000.0,
                PhysicalService::WorkgroupBarrier => 25.0,
                PhysicalService::SubgroupBarrier => 8.0,
                PhysicalService::Launch => launch_overhead_ns,
                PhysicalService::GpuGroup
                | PhysicalService::GpuFmaStep
                | PhysicalService::GpuFmaWave => 1e6,
                _ => 10_000.0,
            })
        })
        .expect("valid calibrated SM86 DevicePhysics")
    };

    let price_best_mma_realization = |dev: &DeviceSpec,
                                      realization: &ComposedRegion,
                                      extra_scratch_bytes: u32,
                                      physics: &DevicePhysics|
     -> (f64, u32, usize, f64, u32) {
        let avail_smem = seismic_schedule::physics::device_avail_smem_per_cta(dev);
        let max_smem_per_sm = seismic_schedule::physics::device_max_smem_per_sm_for_spec(dev);
        let reported = dev
            .limits()
            .residency
            .reported()
            .expect("reported SM86 residency");
        let max_ctas_per_sm = reported.max_ctas_per_sm;
        let max_warps_per_sm = reported.max_warps_per_sm;
        let sg_width = dev.capabilities().subgroup.fixed_width_or_scalar();

        let graph = build_plan_graph_from_composed_for_device_spec(
            realization,
            dev,
            Some(16),
            None,
            None,
            None,
        )
        .expect("build plan graph for realization");
        let proposals = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &realization.program,
            true,
            dev,
            false,
            None,
        )
        .expect("propose alternatives for realization");

        let mut best: Option<(f64, u32, usize, f64, u32)> = None;
        for alt in &proposals.alternatives {
            if is_serial_fallback_alternative(alt) {
                continue;
            }
            if !alt
                .launch_units
                .iter()
                .any(|u| u.launch_payload.physical_spec.compute.uses_matrix_unit())
            {
                continue;
            }
            let winning = alt.clone().into_execution(0, vec![0]);
            let mut nodes = Vec::with_capacity(alt.launch_units.len());
            let mut valid = true;
            let mut mma_ctas_per_sm = 0u32;
            let mut mma_tile_k = 0u32;
            for (li, unit) in alt.launch_units.iter().enumerate() {
                let mut spec = unit.launch_payload.physical_spec.clone();
                if !spec.instruction_demand.unresolved.is_empty() {
                    valid = false;
                    break;
                }
                let mma_info = match &unit.payload {
                    TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::ContractTensorCoreMma {
                            tile_k,
                            realization,
                            ..
                        },
                    ) => Some((*tile_k, realization.as_ref())),
                    _ => alt.origin_sub_dags.iter().find_map(|sub| {
                        if sub.launch_indices.contains(&(li as u32)) {
                            if let TypedOpExecutionPayload::ContractMap(
                                ContractMapPayload::ContractTensorCoreMma {
                                    tile_k,
                                    realization,
                                    ..
                                },
                            ) = &sub.alternative.payload
                            {
                                return Some((*tile_k, realization.as_ref()));
                            }
                        }
                        None
                    }),
                };
                if let Some((tk, realization)) = mma_info {
                    mma_tile_k = tk;
                    let mut resolved = ResolvedLaunchPayload::from_winning_region(
                        &winning,
                        li,
                        DispatchGrid::Direct(realization.symbolic_grid.clone()),
                    )
                    .expect("resolve MMA launch")
                    .with_tile_pipeline(realization.tile_pipeline.clone());
                    resolved.resolve_matrix_service(dev);
                    spec.compute = resolved.launch_payload.physical_spec.compute;
                }

                // Exact joint CTA SMEM (align_up_16(tile_smem) + fused scratch if fused).
                let aligned_smem = spec.smem_bytes.next_multiple_of(16);
                let joint_smem = aligned_smem.saturating_add(extra_scratch_bytes);
                if joint_smem > avail_smem {
                    valid = false;
                    break;
                }
                spec.smem_bytes = joint_smem;

                let warps_per_cta = spec.block_threads.div_ceil(sg_width).max(1);
                let by_warp = (max_warps_per_sm / warps_per_cta).max(1);
                let by_smem = if joint_smem > 0 {
                    max_smem_per_sm / joint_smem
                } else {
                    max_ctas_per_sm
                };
                let ctas = by_warp.min(by_smem).min(max_ctas_per_sm);
                if ctas == 0 {
                    valid = false;
                    break;
                }
                if spec.compute.uses_matrix_unit() {
                    mma_ctas_per_sm = ctas;
                }
                let wg_sites = match spec.dynamic_barriers_per_cta {
                    EventDemand::Exact(n) | EventDemand::Conditional(n) if n > 0 => 1,
                    _ => 0,
                };
                let sg_sites = match spec.instruction_demand.subgroup_barriers {
                    EventDemand::Exact(n) | EventDemand::Conditional(n) if n > 0 => 1,
                    _ => 0,
                };
                let loaded = FormedKernelResources {
                    emission: BarrierEmission::Generated(BarrierSites {
                        workgroup: wg_sites,
                        subgroup: sg_sites,
                        async_wait: 0,
                    }),
                    block_threads: spec.block_threads,
                    registers_per_thread: spec.regs_per_thread.max(32),
                    static_shared_bytes: joint_smem,
                    dynamic_shared_bytes: 0,
                    max_blocks_per_sm: std::num::NonZeroU32::new(ctas).unwrap(),
                    local_bytes_per_thread: 0,
                };
                nodes.push(DagLaunchNode {
                    id: spec.id.clone(),
                    launch: spec,
                    residency: Some(loaded),
                });
            }
            if !valid {
                continue;
            }
            let mut edges = alt.internal_edges.clone();
            if nodes.len() == 2 && edges.is_empty() {
                edges.push(DagMaterializationEdge::ordering(0, 1));
            }
            let dag = DagPlanCandidate {
                id: alt.alternative.physical_spec.id.clone(),
                nodes,
                edges,
                exchanges: Vec::new(),
            };
            let cost = evaluate_dag_plan_critical_path(&dag, physics)
                .expect("loaded MMA DAG must evaluate cleanly");
            assert!(
                !cost
                    .service_load
                    .missing
                    .contains(MissingServiceRates::UNSUPPORTED),
                "realized MMA DAG '{}' must have ZERO UNSUPPORTED: {:?}",
                dag.id,
                cost.service_load.missing
            );
            assert!(
                !cost
                    .service_load
                    .missing
                    .contains(MissingServiceRates::MATRIX_IDENTITY),
                "realized MMA DAG '{}' must clear MATRIX_IDENTITY: {:?}",
                dag.id,
                cost.service_load.missing
            );
            assert!(
                !cost
                    .service_load
                    .missing
                    .contains(MissingServiceRates::REGISTER_RESIDENCY),
                "loaded MMA DAG '{}' must clear REGISTER_RESIDENCY: {:?}",
                dag.id,
                cost.service_load.missing
            );
            assert!(
                cost.service_load.matrix_fp_us > 0.0,
                "MMA DAG '{}' must bill real matrix_fp_us via Lane H ComputeDemand",
                dag.id
            );

            let candidate_tuple = (
                cost.critical_path_us,
                mma_ctas_per_sm,
                alt.launch_units.len(),
                cost.service_load.matrix_fp_us,
                mma_tile_k,
            );
            if best.is_none_or(|b| candidate_tuple.0 < b.0) {
                best = Some(candidate_tuple);
            }
        }
        best.expect("at least one clean loaded MMA alternative must fit SMEM")
    };

    let scratch_16k = 16 * 512 * 2; // exact `[16, 512] f16` = 16,384 B

    // Case 1A (32 KiB SMEM, 20 SMs, N=16384, HBM3 3.35 TB/s): BOTH fused and unfused fit the
    // `tile_k=32` MMA tile, but 16 KiB scratch drops SMEM CTA residency (`unfused_ctas == 2 >
    // fused_ctas == 1`), nearly doubling wave count (`7 -> 13` waves) so barrier + wave critical
    // path outweighs 1 saved launch and UNFUSED 2-LAUNCH BEATS FUSED 1-LAUNCH!
    {
        let raw = lift_inline(
            per_col_f16_src,
            "per_col_scaled_linear_f16",
            &[("M", 16), ("K", 512), ("N", 16384)],
            &[],
        );
        let cmp = compose_single("per_col_scaled_linear_f16", raw, 16, true, &dev_32k);
        assert_eq!(
            cmp.program.body.stmts.len(),
            2,
            "32 KiB SMEM: 16 KiB scratch drops MMA SMEM occupancy so primary MUST stay unfused"
        );
        let fused = find_realization_with_stmts(&cmp, 1)
            .expect("32 KiB SMEM: fused 1-statement MMA realization must stay independently reachable");
        assert_eq!(cmp.reachable_realizations().count(), 2);

        let phys = build_physics(&dev_32k, 2_000.0);
        let (unfused_us, unfused_ctas, unfused_launches, unfused_matrix_us, _) =
            price_best_mma_realization(&dev_32k, &cmp, 0, &phys);
        let (fused_us, fused_ctas, fused_launches, fused_matrix_us, _) =
            price_best_mma_realization(&dev_32k, fused, scratch_16k, &phys);
        assert_eq!(unfused_launches, 2);
        assert_eq!(fused_launches, 1);
        assert!(unfused_matrix_us > 0.0 && fused_matrix_us > 0.0);
        assert!(
            unfused_ctas > fused_ctas,
            "32 KiB SMEM: 16 KiB scratch must strictly lower fused MMA CTA residency (unfused={unfused_ctas}, fused={fused_ctas})"
        );
        assert!(
            unfused_us < fused_us,
            "32 KiB SMEM occupancy drop: unfused 2-launch ({unfused_us:.3} us, {unfused_ctas} CTAs/SM) MUST beat fused 1-launch ({fused_us:.3} us, {fused_ctas} CTAs/SM)"
        );
    }

    // Case 1B (26 KiB SMEM, 20 SMs, N=16384): BOTH fused and unfused fit SMEM with MMA,
    // but 16 KiB scratch EVICTS the larger `tile_n=64, tile_k=32` MMA tiles (`>= 28 KiB > 26 KiB`),
    // forcing fused onto a strictly smaller MMA tile (`24 KiB <= 26 KiB`), so UNFUSED 2-LAUNCH
    // BEATS FUSED 1-LAUNCH!
    {
        let raw = lift_inline(
            per_col_f16_src,
            "per_col_scaled_linear_f16",
            &[("M", 16), ("K", 512), ("N", 16384)],
            &[],
        );
        let cmp = compose_single("per_col_scaled_linear_f16", raw, 16, true, &dev_26k);
        assert_eq!(
            cmp.program.body.stmts.len(),
            2,
            "26 KiB SMEM: 16 KiB scratch evicts larger MMA tiles so primary MUST stay unfused"
        );
        let fused = find_realization_with_stmts(&cmp, 1)
            .expect("26 KiB SMEM: fused 1-statement MMA realization must stay independently reachable");

        let phys = build_physics(&dev_26k, 2_000.0);
        let (unfused_us, unfused_ctas, _, _, unfused_tk) =
            price_best_mma_realization(&dev_26k, &cmp, 0, &phys);
        let (fused_us, fused_ctas, _, _, fused_tk) =
            price_best_mma_realization(&dev_26k, fused, scratch_16k, &phys);
        assert!(
            unfused_tk > fused_tk && unfused_ctas > fused_ctas,
            "26 KiB SMEM: fused scratch must evict larger tile_k={unfused_tk} (ctas={unfused_ctas}) and force smaller tile_k={fused_tk} (ctas={fused_ctas})"
        );
        assert!(
            unfused_us < fused_us,
            "26 KiB SMEM tile eviction: unfused 2-launch ({unfused_us:.3} us, tile_k={unfused_tk}, {unfused_ctas} CTAs/SM) MUST beat fused 1-launch ({fused_us:.3} us, tile_k={fused_tk}, {fused_ctas} CTAs/SM)"
        );
    }

    // Case 2: Positive contrast on the EXACT SAME mechanism with small `N = 64` and high
    // launch overhead (250 us): BOTH realizations are still reachable, and now FUSED 1-launch
    // beats UNFUSED 2-launch by physical cost!
    {
        let raw_small_n = lift_inline(
            per_col_f16_src,
            "per_col_scaled_linear_f16",
            &[("M", 16), ("K", 512), ("N", 64)],
            &[],
        );
        let cmp_small_n =
            compose_single("per_col_scaled_linear_f16", raw_small_n, 16, true, &dev_32k);
        assert_eq!(cmp_small_n.program.body.stmts.len(), 2);
        let fused_small_n = find_realization_with_stmts(&cmp_small_n, 1)
            .expect("fused realization must stay reachable on small N=64 too");
        let high_launch_physics = build_physics(&dev_32k, 250_000.0); // 250 us launch overhead
        let (unfused_small_us, _, _, _, _) =
            price_best_mma_realization(&dev_32k, &cmp_small_n, 0, &high_launch_physics);
        let (fused_small_us, _, _, _, _) =
            price_best_mma_realization(&dev_32k, fused_small_n, scratch_16k, &high_launch_physics);
        assert!(
            fused_small_us < unfused_small_us,
            "under high launch overhead on small N=64, fused 1-launch ({fused_small_us:.3} us) MUST beat unfused 2-launch ({unfused_small_us:.3} us)"
        );
    }
}

#[test]
fn p5_multi_pair_mixed_winner_complete_enumeration_distinct_keys_and_bounded_residual() {
    use seismic_schedule::planning::providers::FrontierCut;
    use seismic_schedule::planning::region_compose::MAX_EXACT_VERTICAL_CHOICE_PAIRS;
    use std::collections::HashSet;

    let make_20sm_dev = |smem_bytes: u32| -> DeviceSpec {
        let base = with_cta_smem_limit(sm86_mma_device_spec(), smem_bytes);
        let (id, caps, limits, dialect, mut hierarchy) = base.into_parts();
        hierarchy.execution_domain_ids = (0..20).collect();
        DeviceSpec::try_new(id, caps, limits, dialect, hierarchy)
            .expect("valid 20-SM MMA DeviceSpec")
    };
    let dev_32k = make_20sm_dev(32 * 1024);

    // 1. Single-entry span with TWO independent legal vertical prologue->contraction pairs
    //    (cannot be split across spans because both live in one entry):
    //    - Pair 0 (K1 = 256, N1 = 64 -> 1 CTA along N, 8 KiB scratch): FUSED saves 1 launch (~2 us).
    //    - Pair 1 (K2 = 512, N2 = 16384 -> 256 CTAs on 20 SMs, 16 KiB scratch): 16 KiB scratch cuts
    //      MMA SMEM residency from 2 -> 1 CTAs/SM (7 -> 13 waves), so UNFUSED beats FUSED.
    //    - Distinct K1 != K2 ensures `sc0` and `sc1` have distinct shapes and cannot horizontally
    //      merge in `{U, U}`.
    //    Therefore the MIXED `{F, U}` realization MUST be emitted with a strictly distinct
    //    `ComposedRegionCacheKey` and MUST strictly beat `{F, F}`, `{U, U}`, and `{U, F}`!
    let dual_src = r#"
fn dual_vertical_pair_entry<dim M, dim K1, dim K2, dim N1, dim N2>(
    x0: &[M, K1] f16,
    s0: &[K1] f16,
    w0: &[N1, K1] f16,
    out0: &mut [M, N1] f16,
    x1: &[M, K2] f16,
    s1: &[K2] f16,
    w1: &[N2, K2] f16,
    out1: &mut [M, N2] f16,
) {
    let sc0: [M, K1] f16 = par for (r, k) in (0..M, 0..K1) {
        f16(f32(x0[r, k]) * f32(s0[k]))
    };
    par for (r, c) in (0..M, 0..N1) {
        let acc0: f32 = contract for k in 0..K1 { (sc0[r, k], w0[c, k]) };
        out0[r, c] = f16(acc0);
    }
    let sc1: [M, K2] f16 = par for (r, k) in (0..M, 0..K2) {
        f16(f32(x1[r, k]) * f32(s1[k]))
    };
    par for (r, c) in (0..M, 0..N2) {
        let acc1: f32 = contract for k in 0..K2 { (sc1[r, k], w1[c, k]) };
        out1[r, c] = f16(acc1);
    }
}
"#;
    let raw_dual = lift_inline(
        dual_src,
        "dual_vertical_pair_entry",
        &[("M", 16), ("K1", 256), ("K2", 512), ("N1", 64), ("N2", 16384)],
        &[],
    );
    let composed_dual = compose_single("dual_vertical_pair_entry", raw_dual, 16, true, &dev_32k);

    assert_eq!(
        composed_dual.realization_count(),
        4,
        "2 independent legal vertical pairs must enumerate all 2^2 = 4 realizations ({{UU, FU, UF, FF}})"
    );
    assert!(
        composed_dual.incomplete_fusion_cuts.is_empty(),
        "k=2 <= MAX_EXACT_VERTICAL_CHOICE_PAIRS ({MAX_EXACT_VERTICAL_CHOICE_PAIRS}) must have zero incomplete cuts"
    );

    // Verify all 4 realizations have strictly distinct structural `ComposedRegionCacheKey`s
    // and exact `[pair0, pair1]` decision bitvectors covering all 4 combinations.
    let mut keys = HashSet::new();
    let mut hashes = HashSet::new();
    let mut bit_pairs = HashSet::new();
    for real in composed_dual.reachable_realizations() {
        assert!(
            keys.insert(real.cache_key.clone()),
            "every realization must have a strictly distinct ComposedRegionCacheKey"
        );
        assert!(
            hashes.insert(real.cache_key.structural_hash()),
            "every realization must have a distinct structural_hash()"
        );
        assert_eq!(real.cache_key.vertical_fusion_decisions.len(), 2);
        let b0 = real.cache_key.vertical_fusion_decisions[0].fused;
        let b1 = real.cache_key.vertical_fusion_decisions[1].fused;
        bit_pairs.insert((b0, b1));
    }
    assert_eq!(
        bit_pairs,
        HashSet::from([(false, false), (true, false), (false, true), (true, true)]),
        "must enumerate exact {{UU, FU, UF, FF}} combinations"
    );

    let legal = dev_32k.legal_matrix_atoms();
    let f16_atom_id = legal[0].id();
    let phys = DevicePhysics::test_fixture(&dev_32k, |svc| {
        Ok(match svc {
            PhysicalService::Matrix(id) if id == f16_atom_id => 142_000.0,
            PhysicalService::Matrix(_) => 142_000.0,
            PhysicalService::VectorF32 => 35_600.0,
            PhysicalService::DramRead => 3_350.0,
            PhysicalService::L2Read => 5_400.0,
            PhysicalService::WorkgroupMemory => 12_000.0,
            PhysicalService::LoadStore => 10_000.0,
            PhysicalService::WorkgroupBarrier => 25.0,
            PhysicalService::SubgroupBarrier => 8.0,
            PhysicalService::Launch => 2_000.0,
            PhysicalService::GpuGroup
            | PhysicalService::GpuFmaStep
            | PhysicalService::GpuFmaWave => 1e6,
            _ => 10_000.0,
        })
    })
    .expect("valid calibrated SM86 DevicePhysics");

    let avail_smem = seismic_schedule::physics::device_avail_smem_per_cta(&dev_32k);
    let max_smem_per_sm = seismic_schedule::physics::device_max_smem_per_sm_for_spec(&dev_32k);
    let reported = dev_32k.limits().residency.reported().unwrap();
    let sg_width = dev_32k.capabilities().subgroup.fixed_width_or_scalar();
    let scratch_pair0 = 16u32 * 256 * 2;
    let scratch_pair1 = 16u32 * 512 * 2;

    // Price each of the 4 realizations by finding its exact minimum loaded MMA critical path.
    // Because the 2 pairs are independent sequential launch groups within the single composed
    // span, we find the exact minimum per group from the bound PlanGraph frontier and then
    // evaluate the resulting exact joint `RegionAlternative` DAG via `evaluate_dag_plan_critical_path`.
    let price_unit = |alt: &seismic_schedule::planning::RegionAlternative,
                      winning: &seismic_schedule::planning::partition::WinningRegionExecution,
                      li: usize|
     -> Option<DagLaunchNode> {
        let unit = &alt.launch_units[li];
        let mut spec = unit.launch_payload.physical_spec.clone();
        if !spec.instruction_demand.unresolved.is_empty() {
            return None;
        }
        let mma_real = match &unit.payload {
            TypedOpExecutionPayload::ContractMap(
                ContractMapPayload::ContractTensorCoreMma { realization, .. },
            ) => Some(realization.as_ref()),
            _ => alt.origin_sub_dags.iter().find_map(|sub| {
                if sub.launch_indices.contains(&(li as u32)) {
                    if let TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::ContractTensorCoreMma { realization, .. },
                    ) = &sub.alternative.payload
                    {
                        return Some(realization.as_ref());
                    }
                }
                None
            }),
        };
        if let Some(realization) = mma_real {
            let mut resolved = ResolvedLaunchPayload::from_winning_region(
                winning,
                li,
                DispatchGrid::Direct(realization.symbolic_grid.clone()),
            )
            .expect("resolve MMA launch")
            .with_tile_pipeline(realization.tile_pipeline.clone());
            resolved.resolve_matrix_service(&dev_32k);
            spec.compute = resolved.launch_payload.physical_spec.compute;
        }
        // A coupled fused prologue+contract launch carries multiple owned_origins
        // (prologue Map + Contract), so it needs its exact `[M, K_pair] f16` scratch slot in SMEM.
        let is_fused_mma_launch =
            spec.compute.uses_matrix_unit() && unit.owned_origins.len() > 1;
        let extra = if is_fused_mma_launch {
            if unit.owned_origins.iter().any(|o| o.stmt_id.0 == 0) {
                scratch_pair0
            } else {
                scratch_pair1
            }
        } else {
            0
        };
        let joint_smem = spec.smem_bytes.next_multiple_of(16).saturating_add(extra);
        if joint_smem > avail_smem {
            return None;
        }
        spec.smem_bytes = joint_smem;
        let warps_per_cta = spec.block_threads.div_ceil(sg_width).max(1);
        let by_warp = (reported.max_warps_per_sm / warps_per_cta).max(1);
        let by_smem = if joint_smem > 0 {
            max_smem_per_sm / joint_smem
        } else {
            reported.max_ctas_per_sm
        };
        let ctas = by_warp.min(by_smem).min(reported.max_ctas_per_sm);
        if ctas == 0 {
            return None;
        }
        let wg_sites = match spec.dynamic_barriers_per_cta {
            EventDemand::Exact(n) | EventDemand::Conditional(n) if n > 0 => 1,
            _ => 0,
        };
        let sg_sites = match spec.instruction_demand.subgroup_barriers {
            EventDemand::Exact(n) | EventDemand::Conditional(n) if n > 0 => 1,
            _ => 0,
        };
        Some(DagLaunchNode {
            id: spec.id.clone(),
            launch: spec,
            residency: Some(FormedKernelResources {
                emission: BarrierEmission::Generated(BarrierSites {
                    workgroup: wg_sites,
                    subgroup: sg_sites,
                    async_wait: 0,
                }),
                block_threads: unit.launch_payload.physical_spec.block_threads,
                registers_per_thread: unit
                    .launch_payload
                    .physical_spec
                    .regs_per_thread
                    .max(32),
                static_shared_bytes: joint_smem,
                dynamic_shared_bytes: 0,
                max_blocks_per_sm: std::num::NonZeroU32::new(ctas).unwrap(),
                local_bytes_per_thread: 0,
            }),
        })
    };

    let mut costs: std::collections::BTreeMap<(bool, bool), f64> = std::collections::BTreeMap::new();
    for real in composed_dual.reachable_realizations() {
        let b0 = real.cache_key.vertical_fusion_decisions[0].fused;
        let b1 = real.cache_key.vertical_fusion_decisions[1].fused;
        let graph = build_plan_graph_from_composed_for_device_spec(
            real, &dev_32k, Some(16), None, None, None,
        )
        .expect("build plan graph for dual realization");

        let mut best_us = f64::INFINITY;
        let prepared = seismic_schedule::planning::partition::prepare_bound_plan_graph_families(
            &graph,
            &real.program,
            true,
            &dev_32k,
            false,
            None,
            None,
            None,
        )
        .expect("prepare dual plan graph families");
        let group_count = prepared.groups.len();
        let mut direct_incoming = vec![Vec::new(); group_count];
        for &(u, v) in &prepared.group_edges {
            direct_incoming[v].push(u);
        }
        let mut covers: Vec<(Vec<&[seismic_schedule::planning::family::RealizationFamily]>, Vec<Vec<usize>>)> =
            vec![(
                prepared.groups.iter().map(|g| g.families.as_slice()).collect(),
                direct_incoming,
            )];
        for (span, fam) in &prepared.horizontal {
            if span.start == 0 && span.end == group_count {
                covers.push((vec![std::slice::from_ref(fam)], vec![Vec::new()]));
            }
        }
        for (cover_groups, incoming) in covers {
            let mut best_selected: Vec<(
                &seismic_schedule::planning::family::RealizationFamily,
                seismic_schedule::planning::family::ParamBinding,
            )> = Vec::with_capacity(cover_groups.len());
            let mut all_groups_valid = true;
            for (g, fams) in cover_groups.iter().enumerate() {
                let mut best_group_us = f64::INFINITY;
                let mut best_choice = None;
                for (fi, fam) in fams.iter().enumerate() {
                    let bindings: Vec<seismic_schedule::planning::family::ParamBinding> = match fam {
                        seismic_schedule::planning::family::RealizationFamily::Singleton(_) => {
                            vec![seismic_schedule::planning::family::ParamBinding::Unit]
                        }
                        seismic_schedule::planning::family::RealizationFamily::Parametric(p) => {
                            p.domain
                                .iter()
                                .map(seismic_schedule::planning::family::ParamBinding::Split)
                                .collect()
                        }
                    };
                    for param in bindings {
                        let alt = seismic_schedule::planning::partition::materialize_span_families(
                            &[(fam, param)],
                            &[Vec::new()],
                            &prepared.collective_hops,
                        );
                        let winning = alt.clone().into_execution(0, vec![0]);
                        let mut nodes = Vec::new();
                        let mut ok = true;
                        for li in 0..alt.launch_units.len() {
                            match price_unit(&alt, &winning, li) {
                                Some(node) => nodes.push(node),
                                None => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if !ok {
                            continue;
                        }
                        let edges: Vec<DagMaterializationEdge> = (0..nodes.len().saturating_sub(1))
                            .map(|i| DagMaterializationEdge::ordering(i, i + 1))
                            .collect();
                        let dag = DagPlanCandidate {
                            id: format!("g{g}_f{fi}_{param:?}"),
                            nodes,
                            edges,
                            exchanges: Vec::new(),
                        };
                        let cost =
                            evaluate_dag_plan_critical_path(&dag, &phys).expect("price group DAG");
                        if cost.critical_path_us < best_group_us {
                            best_group_us = cost.critical_path_us;
                            best_choice = Some((fam, param));
                        }
                    }
                }
                if let Some(choice) = best_choice {
                    best_selected.push(choice);
                } else {
                    all_groups_valid = false;
                    break;
                }
            }
            if all_groups_valid {
                let alt = seismic_schedule::planning::partition::materialize_span_families(
                    &best_selected,
                    &incoming,
                    &prepared.collective_hops,
                );
                let winning = alt.clone().into_execution(0, vec![0]);
                let nodes: Option<Vec<DagLaunchNode>> = (0..alt.launch_units.len())
                    .map(|li| price_unit(&alt, &winning, li))
                    .collect();
                if let Some(nodes) = nodes {
                    let edges: Vec<DagMaterializationEdge> = (0..nodes.len().saturating_sub(1))
                        .map(|idx| DagMaterializationEdge::ordering(idx, idx + 1))
                        .collect();
                    let dag = DagPlanCandidate {
                        id: alt.alternative.physical_spec.id.clone(),
                        nodes,
                        edges,
                        exchanges: Vec::new(),
                    };
                    let cost =
                        evaluate_dag_plan_critical_path(&dag, &phys).expect("price dual DAG");
                    assert!(
                        !cost.service_load.missing.contains(MissingServiceRates::UNSUPPORTED)
                            && !cost
                                .service_load
                                .missing
                                .contains(MissingServiceRates::MATRIX_IDENTITY),
                        "dual DAG must price cleanly, got {:?}",
                        cost.service_load.missing
                    );
                    best_us = best_us.min(cost.critical_path_us);
                }
            }
        }
        assert!(best_us.is_finite(), "realization ({b0}, {b1}) must have a legal loaded MMA plan");
        costs.insert((b0, b1), best_us);
    }

    let c_uu = costs[&(false, false)];
    let c_fu = costs[&(true, false)];
    let c_uf = costs[&(false, true)];
    let c_ff = costs[&(true, true)];
    assert!(
        c_fu < c_uu && c_fu < c_ff && c_fu < c_uf,
        "mixed {{F, U}} ({c_fu:.3} us) MUST strictly beat {{U, U}} ({c_uu:.3} us), {{F, F}} ({c_ff:.3} us), and {{U, F}} ({c_uf:.3} us)"
    );

    // 2. Bounded residual control: k = 5 > MAX_EXACT_VERTICAL_CHOICE_PAIRS (4) MUST NOT
    //    silently drop mixed combinations — it retains a bounded set with distinct keys AND
    //    surfaces an explicit `FrontierCut::Provider` on `incomplete_fusion_cuts`!
    let five_pair_src = r#"
fn five_vertical_pairs<dim M, dim K, dim N>(
    x0: &[M, K] f32, s0: &[K] f32, w0: &[N, K] f32, o0: &mut [M, N] f32,
    x1: &[M, K] f32, s1: &[K] f32, w1: &[N, K] f32, o1: &mut [M, N] f32,
    x2: &[M, K] f32, s2: &[K] f32, w2: &[N, K] f32, o2: &mut [M, N] f32,
    x3: &[M, K] f32, s3: &[K] f32, w3: &[N, K] f32, o3: &mut [M, N] f32,
    x4: &[M, K] f32, s4: &[K] f32, w4: &[N, K] f32, o4: &mut [M, N] f32,
) {
    let sc0: [M, K] f32 = par for (r, k) in (0..M, 0..K) { x0[r, k] * s0[k] };
    par for (r, c) in (0..M, 0..N) { o0[r, c] = contract for k in 0..K { (sc0[r, k], w0[c, k]) }; }
    let sc1: [M, K] f32 = par for (r, k) in (0..M, 0..K) { x1[r, k] * s1[k] };
    par for (r, c) in (0..M, 0..N) { o1[r, c] = contract for k in 0..K { (sc1[r, k], w1[c, k]) }; }
    let sc2: [M, K] f32 = par for (r, k) in (0..M, 0..K) { x2[r, k] * s2[k] };
    par for (r, c) in (0..M, 0..N) { o2[r, c] = contract for k in 0..K { (sc2[r, k], w2[c, k]) }; }
    let sc3: [M, K] f32 = par for (r, k) in (0..M, 0..K) { x3[r, k] * s3[k] };
    par for (r, c) in (0..M, 0..N) { o3[r, c] = contract for k in 0..K { (sc3[r, k], w3[c, k]) }; }
    let sc4: [M, K] f32 = par for (r, k) in (0..M, 0..K) { x4[r, k] * s4[k] };
    par for (r, c) in (0..M, 0..N) { o4[r, c] = contract for k in 0..K { (sc4[r, k], w4[c, k]) }; }
}
"#;
    let raw_five = lift_inline(
        five_pair_src,
        "five_vertical_pairs",
        &[("M", 1), ("K", 64), ("N", 64)],
        &[],
    );
    let composed_five =
        compose_single("five_vertical_pairs", raw_five, 1, false, &common::apple9_device_spec());
    assert!(
        composed_five.realization_count() >= 7 && composed_five.realization_count() <= 16,
        "k=5 must retain bounded realizations (primary + all-unfused + single-flips), got {}",
        composed_five.realization_count()
    );
    assert!(
        composed_five.incomplete_fusion_cuts.iter().any(|c| match c {
            FrontierCut::Provider { detail } => detail.contains("5 independent legal pairs"),
            _ => false,
        }),
        "k=5 > MAX_EXACT_VERTICAL_CHOICE_PAIRS must emit explicit incomplete_fusion_cuts, got {:?}",
        composed_five.incomplete_fusion_cuts
    );
    let unique_five_keys: HashSet<_> = composed_five
        .reachable_realizations()
        .map(|r| r.cache_key.clone())
        .collect();
    assert_eq!(
        unique_five_keys.len(),
        composed_five.realization_count(),
        "all retained bounded realizations must have strictly distinct ComposedRegionCacheKeys"
    );
}
