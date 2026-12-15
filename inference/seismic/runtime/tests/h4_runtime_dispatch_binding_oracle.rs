//! Track 3 Claim `H4` Runtime Oracle: Planning -> Lowering -> Prepared Launch
//! Dispatch Binding Provenance Trace & Same-Price Swapped-Provenance Rejection.
//!
//! Closes Astra `mhr95g`'s H4 critique beyond `winning_dag`:
//! 1. Traces a selected realization from `plan_region_entries` (`GlobalPartitionSearchResult`,
//!    `winning_dag`, `winning_cost`, `winning_execution`, `resolved_plan_digest`) through
//!    real lowering (`inspect_selected_entry` / `compile_for_device_with_regime`),
//!    sealed `DispatchLayout` + `ExecutableManifest` (`fingerprint`, `compile_equiv_digest`,
//!    `graph_compat_digest`), and `KernelLaunchCompatSpec` — comparing demand, geometry,
//!    and loaded evidence identity end-to-end.
//! 2. Proves that TWO real `.seismic` programs with **identical physical demand and
//!    identical priced `winning_cost`** (`x + 1.0` vs `x + 2.0`) produce strictly
//!    distinct cryptographic provenance at every lowering & binding layer, and that
//!    `resolved_plan_digest` distinguishes same-price realizations whose loaded
//!    `FormedKernelResources` evidence differs.
//! 3. Exercises the real live CPU runtime dispatch-binding pipeline
//!    (`fuse_step_graph_with_regions` -> `CompiledStepPlan::compile_with_charges` ->
//!    `rebind_and_revalidate` -> `execute_revalidated`):
//!    - Positive control: authorized selection executes cleanly and matches exact math;
//!    - Negative control 1: binding a **same-price swapped-provenance** `FormedCompiledKernel`
//!      into the selected `CompiledStepPlan` fails closed with `StepGraphError::DispatchFailed`
//!      and leaves the poisoned output untouched;
//!    - Negative control 2: cross-plan swapped `RevalidatedStepRun` fails closed with
//!      `StepGraphError::RevalidatedRunMismatch`;
//!    - Negative control 3: foreign device opening fails closed in `producer_for`;
//!    - Negative control 4: unselected logical graph rejects `step_only` selected kernel.

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU32;
use std::sync::Arc;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{DeviceId, StagedBindings};
use seismic_lang::registry::{representation, BackendName};
use seismic_operand::{DevicePhysics, DeviceSpec, PhysicalService, ResidencyLimits, SampledRate};
use seismic_runtime::api::tensor::TensorInner;
use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
use seismic_runtime::compile_bridge::cuda_device_spec_from_props;
use seismic_runtime::devices::Devices;
use seismic_runtime::execution::compile::{
    compile_cache_key, compile_for_device_with_regime, inspect_selected_entry,
};
use seismic_runtime::execution::offer::{
    fuse_step_graph_with_regions, KernelNodeSpec, StepGraphComposer,
};
use seismic_runtime::execution::step_graph::builder::{
    plan_region_entries, resolved_plan_digest, ComposedSearchContext, PlanningTarget,
    RegionEntrySourceSpec,
};
use seismic_runtime::execution::step_graph::{
    BindingGenerations, CompiledStepPlan, KernelLaunchCompatSpec, NodeWorkloadMetrics,
    StepGraphError, StepNodeAction, StepNodeId,
};
use seismic_runtime::execution::{
    BoundArg, DispatchArgs, FormedRegionCompileCache, RowRegime,
};
use seismic_runtime::memory::Charges;
use seismic_schedule::planner::{BarrierEmission, FormedKernelResources};
use seismic_schedule::planning::{EntryResourceEstimate, OpBarrierFlags, ParallelDomainSummary};
use seismic_schedule::{ScheduleProgramOptions, StepNode};

const ADD_ONE_SOURCE: &str = r#"
fn h4_affine_entry<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 1.0f32;
    }
}
"#;

const ADD_TWO_SOURCE: &str = r#"
fn h4_affine_entry<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 2.0f32;
    }
}
"#;

fn sm86_calibrated_device_and_physics() -> (DeviceSpec, DevicePhysics) {
    let base = cuda_device_spec_from_props(None, Some((8, 6)));
    let (id, caps, mut limits, dialect, mut hierarchy) = base.into_parts();
    hierarchy.execution_domain_ids = (0..82).collect();
    if let ResidencyLimits::Reported(ref mut rep) = limits.residency {
        rep.max_ctas_per_sm = 16;
        rep.max_warps_per_sm = 48;
        rep.max_regs_per_thread = 255;
        rep.max_regs_per_sm = 65_536;
        rep.reg_alloc_granularity = 8;
    }
    let spec = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy)
        .expect("valid calibrated SM86 DeviceSpec");
    let physics = spec
        .calibrate_sampled_fixture(|svc| match svc {
            PhysicalService::DramRead => SampledRate::single(900.0),
            PhysicalService::L2Read => SampledRate::single(2_800.0),
            PhysicalService::LoadStore | PhysicalService::WorkgroupMemory => {
                SampledRate::single(8_000.0)
            }
            PhysicalService::VectorF32 => SampledRate::single(35_000.0),
            PhysicalService::Matrix(_) => SampledRate::single(140_000.0),
            PhysicalService::WorkgroupBarrier => SampledRate::single(40.0),
            PhysicalService::SubgroupBarrier => SampledRate::single(15.0),
            PhysicalService::Launch => SampledRate::single(2_000.0),
            PhysicalService::GpuGroup
            | PhysicalService::GpuFmaStep
            | PhysicalService::GpuFmaWave => SampledRate::single(1e6),
            _ => SampledRate::single(10_000.0),
        })
        .expect("valid calibrated SM86 physics");
    (spec, physics)
}

fn entry_bindings(n: u32) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.known_dims.insert("N".into(), n);
    b
}

fn entry_spec(source: &'static str, n: u32, precision: PrecisionContract) -> RegionEntrySourceSpec {
    RegionEntrySourceSpec {
        source,
        entry_name: "h4_affine_entry".to_string(),
        bindings: entry_bindings(n),
        precision,
        parallel_domain: ParallelDomainSummary::default(),
        barrier_flags: OpBarrierFlags::default(),
        resource_estimate: EntryResourceEstimate::default(),
        shared_input_key: None,
        port_wires: Vec::new(),
    }
}

// ============================================================================
// Test 1 (Pure Offline, ZERO `Devices::discover`):
// End-to-End Trace: Plan Selection (`winning_dag`, `winning_cost`,
// `resolved_plan_digest`) -> Lowering (`inspect_selected_entry`) ->
// `PreparedCompiledKernel` (`CompiledArtifact`, `LoweredKernelSource`,
// `DispatchLayout`, `ExecutableManifest`, `KernelLaunchCompatSpec`).
// ============================================================================

#[test]
fn h4_runtime_offline_plan_to_lowering_and_dispatch_binding_trace() {
    let (spec, physics) = sm86_calibrated_device_and_physics();
    let precision = PrecisionContract::Exact;
    let n = 1024u32;
    let bindings = entry_bindings(n);
    let history = BTreeMap::new();

    // 1. Plan through production `plan_region_entries` against calibrated `DevicePhysics`.
    let search = plan_region_entries(
        &[entry_spec(ADD_ONE_SOURCE, n, precision.clone())],
        RowRegime::Decode,
        1,
        PlanningTarget::Calibrated(&physics),
        &precision,
        &history,
        None,
    )
    .expect("plan_region_entries must succeed");
    assert_eq!(search.region_count, 1);
    assert!(search.total_launch_count >= 1);
    let winning_exec = search.winning_execution(0);
    let plan_digest = resolved_plan_digest(&winning_exec);
    assert_ne!(plan_digest, [0u8; 32], "resolved_plan_digest must be non-trivial");

    // 2. Lower the EXACT selected realization through production `inspect_selected_entry`
    //    (same port, ABI, scratch, codegen, and `DispatchLayout` / `ExecutableManifest` pipeline).
    let selected_exec_for_lower = winning_exec.clone();
    let prepared_selected = inspect_selected_entry(
        ADD_ONE_SOURCE,
        "h4_affine_entry",
        &bindings,
        &precision,
        &spec,
        RowRegime::Decode,
        move |_composed, _opts| selected_exec_for_lower,
    )
    .expect("inspect_selected_entry must lower the planned winning realization");

    // 3. Cross-check against the cached runtime compile path (`compile_for_device_with_regime`).
    let prepared_compiled = compile_for_device_with_regime(
        ADD_ONE_SOURCE,
        "h4_affine_entry",
        &bindings,
        precision.clone(),
        &spec,
        RowRegime::Decode,
    )
    .expect("compile_for_device_with_regime must succeed");

    // 4. Trace demand, launch geometry, emitted lowered source, dispatch layout,
    //    and sealed manifest provenance end-to-end!
    let kernel_nodes_in_artifact: Vec<_> = prepared_selected
        .artifact()
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|node| match node {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert_eq!(
        kernel_nodes_in_artifact.len(),
        search.winning_dag.nodes.len(),
        "lowered CompiledArtifact launch count must match winning_dag.nodes"
    );
    assert_eq!(
        prepared_selected.lowered_kernels().len(),
        search.winning_dag.nodes.len(),
        "lowered kernel source count must match winning_dag.nodes"
    );
    assert_eq!(
        prepared_selected.dispatch_layout().launches.len(),
        search.winning_dag.nodes.len(),
        "DispatchLayout launch count must match winning_dag.nodes"
    );

    for (idx, dag_node) in search.winning_dag.nodes.iter().enumerate() {
        let lowered = &prepared_selected.lowered_kernels()[idx];
        assert!(
            !lowered.source.text.is_empty(),
            "launch {idx} must emit real non-empty target source"
        );
        assert_ne!(
            lowered.source_digest, [0u8; 32],
            "launch {idx} lowered source digest must be non-trivial"
        );
        let dispatch_launch = &prepared_selected.dispatch_layout().launches[idx];
        let scheduled_kernel = kernel_nodes_in_artifact[idx];
        assert_eq!(
            dispatch_launch.block,
            scheduled_kernel.block(),
            "DispatchLayout block dims must match CompiledArtifact kernel block"
        );
        let dispatch_block_threads: u32 = dispatch_launch.block.iter().product();
        assert_eq!(
            dispatch_block_threads, dag_node.launch.block_threads,
            "bound DispatchLayout block_threads must match planned winning_dag demand"
        );
        let resolved_alt = scheduled_kernel
            .resolved_alternative()
            .expect("lowered ScheduledKernel must retain its resolved ExecutableAlternative");
        assert_eq!(
            resolved_alt.physical_spec, dag_node.launch,
            "lowered ScheduledKernel physical_spec demand must match winning_dag.nodes[{idx}]"
        );
        assert_eq!(
            resolved_alt.payload, winning_exec.alternative.payload,
            "lowered ScheduledKernel payload must match planned winning realization"
        );
        assert_eq!(
            prepared_selected.lowered_kernels()[idx].source_digest,
            prepared_compiled.lowered_kernels()[idx].source_digest,
            "selected realization lowering must match runtime compile_for_device_with_regime"
        );
    }

    let manifest_sel = prepared_selected
        .dispatch_layout()
        .manifest
        .as_ref()
        .expect("selected DispatchLayout must carry a sealed ExecutableManifest");
    let manifest_cmp = prepared_compiled
        .dispatch_layout()
        .manifest
        .as_ref()
        .expect("compiled DispatchLayout must carry a sealed ExecutableManifest");
    assert_eq!(
        manifest_sel.graph_compat_digest, manifest_cmp.graph_compat_digest,
        "selected lowering and runtime compile must agree on graph_compat_digest"
    );
    assert_ne!(manifest_sel.fingerprint, [0u8; 32]);
    assert_ne!(manifest_sel.compile_equiv_digest, [0u8; 32]);
    assert_eq!(
        manifest_sel.origin_manifests.len(),
        search.origin_manifests.len(),
        "manifest origin count must match search.origin_manifests"
    );

    // Derive `KernelLaunchCompatSpec` directly from the sealed `DispatchLayout`.
    let compat = KernelLaunchCompatSpec::from_layout(
        StepNodeId(0),
        manifest_sel.fingerprint,
        prepared_selected.dispatch_layout(),
        None,
        Vec::new(),
    );
    assert_eq!(compat.code_digest, manifest_sel.fingerprint);
    assert_eq!(compat.abi_compat_digest, manifest_sel.graph_compat_digest);
}

// ============================================================================
// Test 2 (Pure Offline, ZERO `Devices::discover`):
// Same-Price Swapped-Provenance Binding Negative Controls:
// - Two distinct `.seismic` programs (`+ 1.0f32` vs `+ 2.0f32`) with IDENTICAL
//   physical demand & IDENTICAL priced `winning_cost` produce strictly distinct
//   provenance at EVERY layer (`source_digest`, `compile_equiv_digest`,
//   `fingerprint`, `KernelLaunchCompatSpec::code_digest`, `compile_cache_key`).
// - Two same-price `WinningRegionExecution`s whose loaded `FormedKernelResources`
//   evidence differs produce strictly distinct `resolved_plan_digest`s.
// ============================================================================

#[test]
fn h4_runtime_offline_same_price_swapped_provenance_binding_rejected() {
    let (spec, physics) = sm86_calibrated_device_and_physics();
    let precision = PrecisionContract::Exact;
    let n = 1024u32;
    let bindings = entry_bindings(n);
    let history = BTreeMap::new();
    let options = ScheduleProgramOptions::for_device(&spec).with_precision(precision.clone());

    let plan_a = plan_region_entries(
        &[entry_spec(ADD_ONE_SOURCE, n, precision.clone())],
        RowRegime::Decode,
        1,
        PlanningTarget::Calibrated(&physics),
        &precision,
        &history,
        None,
    )
    .expect("plan_a");
    let plan_b = plan_region_entries(
        &[entry_spec(ADD_TWO_SOURCE, n, precision.clone())],
        RowRegime::Decode,
        1,
        PlanningTarget::Calibrated(&physics),
        &precision,
        &history,
        None,
    )
    .expect("plan_b");

    // 1. Confirm BOTH have IDENTICAL physical demand & IDENTICAL priced `winning_cost`!
    assert_eq!(
        plan_a.winning_cost.effective_wall_us,
        plan_b.winning_cost.effective_wall_us,
        "negative control requires exact same priced wall time"
    );
    assert_eq!(
        plan_a.winning_cost.service_load,
        plan_b.winning_cost.service_load,
        "negative control requires identical physical service load"
    );
    assert_eq!(plan_a.winning_dag.nodes.len(), plan_b.winning_dag.nodes.len());
    for (na, nb) in plan_a.winning_dag.nodes.iter().zip(&plan_b.winning_dag.nodes) {
        assert_eq!(na.launch.compute, nb.launch.compute);
        assert_eq!(na.launch.global_bytes, nb.launch.global_bytes);
        assert_eq!(na.launch.block_threads, nb.launch.block_threads);
        assert_eq!(na.launch.smem_bytes, nb.launch.smem_bytes);
    }

    // 2. Lower & bind BOTH through production `compile_for_device_with_regime`.
    let prep_a = compile_for_device_with_regime(
        ADD_ONE_SOURCE,
        "h4_affine_entry",
        &bindings,
        precision.clone(),
        &spec,
        RowRegime::Decode,
    )
    .expect("compile_a");
    let prep_b = compile_for_device_with_regime(
        ADD_TWO_SOURCE,
        "h4_affine_entry",
        &bindings,
        precision.clone(),
        &spec,
        RowRegime::Decode,
    )
    .expect("compile_b");

    // Same ABI layout, same launch geometry, same price...
    let manifest_a = prep_a.dispatch_layout().manifest.as_ref().expect("manifest_a");
    let manifest_b = prep_b.dispatch_layout().manifest.as_ref().expect("manifest_b");
    assert_eq!(
        prep_a.dispatch_layout().launches.len(),
        prep_b.dispatch_layout().launches.len()
    );
    assert_eq!(
        manifest_a.graph_compat_digest, manifest_b.graph_compat_digest,
        "same ABI layout + launch geometry yields identical graph_compat_digest"
    );

    // ...yet STRICTLY DISTINCT cryptographic provenance at EVERY sealed layer!
    assert!(
        !Arc::ptr_eq(prep_a.artifact(), prep_b.artifact()),
        "same-price distinct source must never alias in INSPECTION_CACHE"
    );
    assert_ne!(
        compile_cache_key(ADD_ONE_SOURCE, "h4_affine_entry", &bindings, &precision, &spec, &options),
        compile_cache_key(ADD_TWO_SOURCE, "h4_affine_entry", &bindings, &precision, &spec, &options),
        "compile_cache_key must reject same-price source swap"
    );
    assert_ne!(
        prep_a.lowered_kernels()[0].source_digest,
        prep_b.lowered_kernels()[0].source_digest,
        "lowered source_digest must reject same-price source swap"
    );
    assert_ne!(
        manifest_a.compile_equiv_digest, manifest_b.compile_equiv_digest,
        "ExecutableManifest::compile_equiv_digest must reject same-price provenance swap"
    );
    assert_ne!(
        manifest_a.fingerprint, manifest_b.fingerprint,
        "ExecutableManifest::fingerprint must reject same-price provenance swap"
    );

    let compat_a = KernelLaunchCompatSpec::from_layout(
        StepNodeId(0),
        manifest_a.fingerprint,
        prep_a.dispatch_layout(),
        None,
        Vec::new(),
    );
    let compat_b = KernelLaunchCompatSpec::from_layout(
        StepNodeId(0),
        manifest_b.fingerprint,
        prep_b.dispatch_layout(),
        None,
        Vec::new(),
    );
    assert_ne!(
        compat_a, compat_b,
        "KernelLaunchCompatSpec must reject swapping a same-price foreign provenance"
    );

    // 3. Same-price swapped loaded-residency evidence negative control:
    //    applying different loaded `FormedKernelResources` onto a `WinningRegionExecution`
    //    (matching `GlobalPartitionSearchResult::attach_selected_resources`) MUST change
    //    `resolved_plan_digest` even when both realizations have identical priced cost!
    let mut exec_loaded_a = plan_a.winning_execution(0);
    let mut exec_loaded_b = exec_loaded_a.clone();
    let res_a = FormedKernelResources {
        emission: BarrierEmission::Generated(Default::default()),
        block_threads: exec_loaded_a.launch_units[0].launch_payload.physical_spec.block_threads,
        registers_per_thread: 32,
        local_bytes_per_thread: 0,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        max_blocks_per_sm: NonZeroU32::new(8).unwrap(),
    };
    let mut res_b = res_a;
    res_b.registers_per_thread = 48;
    exec_loaded_a.launch_units[0].loaded = Some(res_a);
    exec_loaded_a.launch_units[0].launch_payload.physical_spec.regs_per_thread =
        res_a.registers_per_thread;
    exec_loaded_a.launch_payloads[0].physical_spec.regs_per_thread = res_a.registers_per_thread;
    exec_loaded_b.launch_units[0].loaded = Some(res_b);
    exec_loaded_b.launch_units[0].launch_payload.physical_spec.regs_per_thread =
        res_b.registers_per_thread;
    exec_loaded_b.launch_payloads[0].physical_spec.regs_per_thread = res_b.registers_per_thread;
    assert_ne!(
        resolved_plan_digest(&exec_loaded_a),
        resolved_plan_digest(&exec_loaded_b),
        "swapping loaded FormedKernelResources evidence must change resolved_plan_digest"
    );

    // 4. Precision-contract provenance negative control on the SAME source:
    //    `Exact` vs `default_fidelity_margin()` must never alias in `compile_equiv_digest`.
    let alt_precision = PrecisionContract::default_fidelity_margin();
    let prep_alt_prec = compile_for_device_with_regime(
        ADD_ONE_SOURCE,
        "h4_affine_entry",
        &bindings,
        alt_precision,
        &spec,
        RowRegime::Decode,
    )
    .expect("compile_alt_prec");
    let manifest_alt_prec = prep_alt_prec
        .dispatch_layout()
        .manifest
        .as_ref()
        .expect("manifest_alt_prec");
    assert_ne!(
        manifest_a.compile_equiv_digest, manifest_alt_prec.compile_equiv_digest,
        "swapping PrecisionContract must invalidate compile_equiv_digest"
    );
    let _ = ScheduleProgramOptions::for_device(&spec);
}

// ============================================================================
// Test 3 (Live CPU Runtime Dispatch Binding & Fail-Closed Negative Controls):
// Real `fuse_step_graph_with_regions` -> `CompiledStepPlan::compile_with_charges`
// -> `rebind_and_revalidate` -> `execute_revalidated`:
// - Positive control: authorized selection executes cleanly & matches oracle.
// - Negative control 1: same-price swapped-provenance `FormedCompiledKernel` is
//   REJECTED fail-closed (`StepGraphError::DispatchFailed`) with output untouched!
// - Negative control 2: cross-plan swapped `RevalidatedStepRun` token is REJECTED
//   fail-closed (`StepGraphError::RevalidatedRunMismatch`)!
// - Negative control 3: foreign device opening fails closed in `producer_for`!
// - Negative control 4: unselected logical graph rejects `step_only` kernel!
// ============================================================================

#[test]
fn h4_runtime_live_cpu_dispatch_binding_traces_selection_and_rejects_same_price_swap() {
    let store = Arc::new(ProgramStore::new(Arc::new(MemoryStore::default())));
    let device = Devices::discover(&[])
        .expect("discover host devices")
        .open_backend_with(
            BackendName::Cpu,
            DeviceOptions {
                artifacts: Some(store),
                graph_cost: None,
            },
        )
        .expect("open real CPU backend");
    let charges = Charges::tally(&device);

    const N: usize = 64;
    let precision = PrecisionContract::Exact;

    let build_unfused = || {
        let mut composer = StepGraphComposer::new(DeviceId(0), false);
        composer
            .add_kernel_node(KernelNodeSpec::new(
                "h4_affine_entry",
                DeviceId(0),
                Vec::new(),
                NodeWorkloadMetrics::default(),
            ))
            .expect("add kernel node");
        composer
            .finalize_with_specs()
            .expect("finalize unfused step graph")
    };

    let (unfused_add, scratch_add) = build_unfused();
    let (unfused_two, scratch_two) = build_unfused();
    let wire_map = HashMap::new();

    let mut cache_add = FormedRegionCompileCache::new();
    let fused_add = fuse_step_graph_with_regions(
        &device,
        &unfused_add,
        &scratch_add,
        &[entry_spec(ADD_ONE_SOURCE, N as u32, precision.clone())],
        &wire_map,
        RowRegime::Decode,
        1,
        &precision,
        ComposedSearchContext::default(),
        &mut cache_add,
    )
    .expect("fuse_step_graph_with_regions(ADD_ONE_SOURCE) must succeed");

    let mut cache_two = FormedRegionCompileCache::new();
    let fused_two = fuse_step_graph_with_regions(
        &device,
        &unfused_two,
        &scratch_two,
        &[entry_spec(ADD_TWO_SOURCE, N as u32, precision.clone())],
        &wire_map,
        RowRegime::Decode,
        1,
        &precision,
        ComposedSearchContext::default(),
        &mut cache_two,
    )
    .expect("fuse_step_graph_with_regions(ADD_TWO_SOURCE) must succeed");

    let search_add = &fused_add.region_plan().search_result;
    let search_two = &fused_two.region_plan().search_result;

    // 1. Verify BOTH selections have identical priced `winning_cost` and authorized `winning_dag`.
    assert_eq!(
        search_add.winning_cost.effective_wall_us,
        search_two.winning_cost.effective_wall_us,
        "live CPU negative control requires identical priced cost"
    );
    assert_eq!(
        search_add.winning_cost.service_load,
        search_two.winning_cost.service_load,
        "live CPU negative control requires identical physical service load"
    );

    let formed_add = &fused_add.region_plan().regions[0].formed;
    let formed_two = &fused_two.region_plan().regions[0].formed;
    let node_add = fused_add.region_step_nodes()[0];
    let node_two = fused_two.region_step_nodes()[0];

    // 2. Verify end-to-end provenance binding:
    //    `producer_digest()` equals `compiled_code_digest` over the authorized `FormedCompiledKernel`,
    //    and strictly separates the two same-price selections!
    assert_eq!(
        fused_add.graph().producer_digest(),
        fused_add
            .graph()
            .compiled_code_digest([(node_add, formed_add.as_ref())], fused_add.graph().is_graph_captured()),
        "selected step graph producer_digest must bind the exact authorized FormedCompiledKernel"
    );
    assert_ne!(
        fused_add.graph().producer_digest(),
        fused_two.graph().producer_digest(),
        "two same-price programs must produce distinct selected step producer_digests"
    );
    assert_ne!(
        formed_add.prepared().lowered_kernels()[0].source_digest,
        formed_two.prepared().lowered_kernels()[0].source_digest,
        "formed lowered source digests must be distinct"
    );
    let m_add = formed_add
        .prepared()
        .dispatch_layout()
        .manifest
        .as_ref()
        .expect("formed_add manifest");
    let m_two = formed_two
        .prepared()
        .dispatch_layout()
        .manifest
        .as_ref()
        .expect("formed_two manifest");
    assert_ne!(m_add.fingerprint, m_two.fingerprint);
    assert_ne!(m_add.compile_equiv_digest, m_two.compile_equiv_digest);

    // 3. Negative Control 3 (foreign opening): `producer_for` rejects any foreign opening ID.
    let opening = device.device_id();
    let producer_add = fused_add
        .graph()
        .producer_for(opening)
        .expect("owning opening must attest producer");
    let producer_two = fused_two
        .graph()
        .producer_for(opening)
        .expect("owning opening must attest producer");
    assert_ne!(producer_add, producer_two);
    assert!(
        fused_add.graph().producer_for(opening.wrapping_add(1)).is_err(),
        "foreign device opening must fail closed in producer_for"
    );

    // 4. Compile executable `CompiledStepPlan`s for both selections + the logical unfused graph.
    let mut plan_add = CompiledStepPlan::compile_with_charges(
        fused_add.graph().clone(),
        Arc::clone(&device),
        producer_add,
        charges.clone(),
    );
    let mut plan_two = CompiledStepPlan::compile_with_charges(
        fused_two.graph().clone(),
        Arc::clone(&device),
        producer_two,
        charges.clone(),
    );
    let mut plan_unfused = CompiledStepPlan::compile_with_charges(
        unfused_add.clone(),
        Arc::clone(&device),
        producer_add,
        charges.clone(),
    );

    // Allocate host-uploaded input + poisoned `NaN` output tensors.
    let f32_repr = representation("f32").expect("f32 repr");
    let input_vals: Vec<f32> = (0..N).map(|i| (i as f32) * 0.5 - 10.0).collect();
    let input_bytes: Vec<u8> = input_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let poison_bytes: Vec<u8> = vec![f32::NAN; N]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let x_tensor = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[N as u64], &input_bytes)
            .expect("upload input tensor"),
    );
    let make_poisoned_out = || {
        Arc::new(
            TensorInner::from_host(&charges, f32_repr, &[N as u64], &poison_bytes)
                .expect("upload poisoned output"),
        )
    };
    fn make_args<'a>(
        x_tensor: &'a Arc<TensorInner>,
        out: &'a Arc<TensorInner>,
    ) -> DispatchArgs<'a> {
        DispatchArgs {
            params: vec![
                ("N", BoundArg::Dim(N as u64)),
                (
                    "x",
                    BoundArg::Tensor {
                        tensor: x_tensor,
                        cert: None,
                        mutable: false,
                    },
                ),
                (
                    "out",
                    BoundArg::Tensor {
                        tensor: out,
                        cert: None,
                        mutable: true,
                    },
                ),
            ],
            outputs: Vec::new(),
        }
    }
    let no_failures: HashMap<StepNodeId, String> = HashMap::new();

    // 5. Positive control: dispatch `plan_add` with its authorized `formed_add` kernel!
    {
        let out_ok = make_poisoned_out();
        let run_ok = plan_add
            .rebind_and_revalidate(None, BindingGenerations::new(1), &no_failures, None)
            .expect("rebind_and_revalidate(plan_add) must succeed");
        let mut actions = HashMap::new();
        actions.insert(
            node_add,
            StepNodeAction::FormedKernel {
                formed: formed_add,
                args: make_args(&x_tensor, &out_ok),
                indirect_count_tensor: None,
            },
        );
        plan_add
            .execute_revalidated(run_ok, actions, None)
            .expect("authorized formed_add dispatch must succeed");
        let raw = out_ok.read_to_host().expect("read output");
        let actual: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for (i, (&got, &inp)) in actual.iter().zip(&input_vals).enumerate() {
            assert_eq!(got, inp + 1.0, "positive control mismatch at element {i}");
        }
    }

    // 6. Negative Control 1: bind the SAME-PRICE SWAPPED-PROVENANCE `formed_two`
    //    into `plan_add` -> MUST FAIL CLOSED at dispatch binding (`permits_kernel`)
    //    and leave the poisoned output untouched!
    {
        let out_swapped = make_poisoned_out();
        let run_swap = plan_add
            .rebind_and_revalidate(None, BindingGenerations::new(2), &no_failures, None)
            .expect("rebind_and_revalidate(plan_add)");
        let mut actions = HashMap::new();
        actions.insert(
            node_add,
            StepNodeAction::FormedKernel {
                formed: formed_two,
                args: make_args(&x_tensor, &out_swapped),
                indirect_count_tensor: None,
            },
        );
        let err = plan_add
            .execute_revalidated(run_swap, actions, None)
            .expect_err("same-price swapped-provenance kernel MUST fail closed at dispatch");
        assert!(
            matches!(&err, StepGraphError::DispatchFailed(msg) if msg.contains("does not belong to this selection")),
            "expected DispatchFailed('does not belong to this selection'), got {err:?}"
        );
        let raw = out_swapped.read_to_host().expect("read poisoned output");
        for (i, chunk) in raw.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            assert!(
                v.is_nan(),
                "rejected swapped-provenance dispatch must leave poisoned output untouched at {i}, got {v}"
            );
        }
    }

    // 7. Negative Control 2: cross-plan swapped `RevalidatedStepRun` token from
    //    same-price `plan_two` passed to `plan_add` -> MUST FAIL CLOSED with
    //    `StepGraphError::RevalidatedRunMismatch`!
    {
        let out_cross = make_poisoned_out();
        let run_from_two = plan_two
            .rebind_and_revalidate(None, BindingGenerations::new(1), &no_failures, None)
            .expect("rebind_and_revalidate(plan_two)");
        let mut actions = HashMap::new();
        actions.insert(
            node_two,
            StepNodeAction::FormedKernel {
                formed: formed_add,
                args: make_args(&x_tensor, &out_cross),
                indirect_count_tensor: None,
            },
        );
        let err = plan_add
            .execute_revalidated(run_from_two, actions, None)
            .expect_err("cross-plan swapped RevalidatedStepRun token MUST fail closed");
        assert!(
            matches!(err, StepGraphError::RevalidatedRunMismatch { .. }),
            "expected RevalidatedRunMismatch, got {err:?}"
        );
    }

    // 8. Negative Control 4: attempting to bind the `step_only` selected `formed_add`
    //    into the unselected logical `plan_unfused` -> MUST FAIL CLOSED!
    {
        let out_logical = make_poisoned_out();
        let run_logical = plan_unfused
            .rebind_and_revalidate(None, BindingGenerations::new(1), &no_failures, None)
            .expect("rebind_and_revalidate(plan_unfused)");
        let mut actions = HashMap::new();
        actions.insert(
            StepNodeId(0),
            StepNodeAction::FormedKernel {
                formed: formed_add,
                args: make_args(&x_tensor, &out_logical),
                indirect_count_tensor: None,
            },
        );
        let err = plan_unfused
            .execute_revalidated(run_logical, actions, None)
            .expect_err("unselected logical graph MUST reject step_only selected kernel");
        assert!(
            matches!(&err, StepGraphError::DispatchFailed(msg) if msg.contains("does not belong to this selection")),
            "expected DispatchFailed('does not belong to this selection'), got {err:?}"
        );
    }
}
