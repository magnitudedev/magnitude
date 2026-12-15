//! R1: Cold-vs-Reuse Identity-Axis Fault-Injection Harness.
//!
//! Mutates each R1 identity axis independently while holding all other inputs
//! fixed, asserting cache miss + cold recompilation / re-formation / recapture
//! (zero false reuse) against paired positive controls:
//!
//! 1. Source bytes (real `INSPECTION_CACHE` via `compile_for_device_with_options` + `#[ignore]` live CPU parity)
//! 2. Entry scope & sibling entry (real `INSPECTION_CACHE` + `#[ignore]` live CPU parity)
//! 3. Precision bounds (real `INSPECTION_CACHE` + `#[ignore]` live CPU)
//! 4. Bind owner, plane, alignment, and proof obligations (real `INSPECTION_CACHE` on staged bindings + unit-level `compute_compile_equiv_digest`)
//! 5. Device legality fields (real `INSPECTION_CACHE` + `PhysicalIdentity` invariance + `#[ignore]` live mismatched-spec rejection)
//! 6. Subgroup mode (real `INSPECTION_CACHE` on `SubgroupContract` + `SubgroupStageMode::cache_key` + `VulkanCoopMatScope`)
//! 7. Compat digest (`ComposedStepGraph`, `KernelLaunchCompatSpec`, `compute_graph_compat_digest` + `#[ignore]` live `CompiledStepPlan` rejection)
//! 8. Compiled table membership (`#[ignore]` live `ProgramStore` pointer/table tampering + blob corruption + CPU parity)
//! 9. Same-address fresh allocation incarnation (real `ValidatedIndexCache::validate_or_lookup_host` + `BindingGenerations` + `#[ignore]` live backing reuse)
//! 10. Distinct load handle (`#[ignore]` live separate device openings, fresh loads, and cross-plan `StaleRevalidatedRun` rejection)
//! 11. Mid-update capture failure (real `resolve_cuda_graph_submission` state machine)
//!
//! Hardware rule: normal `cargo test` runs only pure host/offline compilation and
//! runtime state-machine checks without ever calling `Devices::discover`. Every
//! test that opens a real device is gated behind `#[ignore = "opens real device; run via mrig"]`.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use seismic_lang::device::SubgroupStageMode;
use seismic_lang::ids::StableEntryId;
use seismic_lang::precision::{ObservableTarget, PrecisionBound, PrecisionContract};
use seismic_lang::program::{DeviceId, StagedBindings};
use seismic_lang::registry::{representation, BackendName};
use seismic_loop_ir::{AxisId, StorageId, SymExpr, TensorId};
use seismic_operand::recipe::SubgroupContract;
use seismic_operand::{BindRequirement, DeviceSpec, PhysicalIdentity, ResidencyLimits};
use seismic_runtime::api::device::DeviceInner;
use seismic_runtime::api::tensor::TensorInner;
use seismic_runtime::artifacts::{
    ArtifactKey, ArtifactStore, DeviceOptions, HeldFile, MemoryStore, ProgramStore,
};
use seismic_runtime::compile_bridge::cuda_device_spec_from_props;
use seismic_runtime::compile_cache::{
    compute_compile_equiv_digest, compute_graph_compat_digest, hash_device_spec_legality,
    hash_schedule_flags, SEISMIC_CPU_BIN_NAMESPACE,
};
use seismic_runtime::devices::Devices;
use seismic_runtime::execution::cert::{
    CertError, CertValidationError, HostObligationData, InputGenSnapshot, ObligationKey,
    ResolvedObligation, SlabLeaseId, ViewGeometryKey,
};
use seismic_runtime::execution::compile::{
    compile_cache_key, compile_for_device_with_options, form_for_device,
    form_for_device_with_options, CompilationError, FormedCompiledKernel,
};
use seismic_runtime::execution::dispatch::{
    device_index_cache, reset_host_readback_count, tensor_geometry, thread_host_readback_count,
    DispatchError,
};
use seismic_runtime::execution::step_graph::{
    resolve_cuda_graph_submission, CudaGraphSubmitError, IndirectGridSpec, KernelLaunchCompatSpec,
    ScratchSlotId, ScratchSlotSpec, StaticBakedBinding, StaticBakedSlotKind, StepExecutionMode,
};
use seismic_runtime::execution::{
    enqueue_formed, BindingGenerations, BoundArg, CompiledStepPlan, ComposedStepGraphBuilder,
    DispatchArgs, NodeWorkloadMetrics, StepGraphError, StepLaunchNode, StepNodeId, StepNodeKind,
    ValidatedIndexCache,
};
use seismic_runtime::memory::Charges;
use seismic_runtime::pool::{
    mint_slab_lease_id, Pool, PoolCharges, SlabFill, SlabGeometry, SlabStore, BLOCK_ALIGNMENT,
};
use seismic_topology::Contract;
use seismic_schedule::planning::region_compose::ProofObligation;
use seismic_schedule::{ScheduleError, ScheduleProgramOptions, TensorBindRequirement};

// ---------------------------------------------------------------------------
// Shared helpers (offline + `#[ignore]` live-device helpers)
// ---------------------------------------------------------------------------

fn offline_cuda_spec() -> DeviceSpec {
    cuda_device_spec_from_props(None, Some((12, 0)))
}

fn open_cpu_device(store: Arc<ProgramStore>) -> Arc<DeviceInner> {
    Devices::discover(&[])
        .expect("discover devices")
        .open_backend_with(
            BackendName::Cpu,
            DeviceOptions {
                artifacts: Some(store),
                graph_cost: None,
            },
        )
        .expect("open CPU device")
}

fn open_isolated_cpu_device() -> Arc<DeviceInner> {
    open_cpu_device(Arc::new(ProgramStore::new(Arc::new(MemoryStore::default()))))
}

fn run_unary_f32(device: &Arc<DeviceInner>, formed: &FormedCompiledKernel, input: &[f32]) -> Vec<f32> {
    let charges = Charges::tally(device);
    let f32_repr = representation("f32").expect("f32 repr");
    let in_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let inp = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[input.len() as u64], &in_bytes)
            .expect("upload input tensor"),
    );
    let out = Arc::new(
        TensorInner::zeros(&charges, f32_repr, &[input.len() as u64])
            .expect("allocate output tensor"),
    );
    let args = DispatchArgs {
        params: vec![
            ("N", BoundArg::Dim(input.len() as u64)),
            (
                "x",
                BoundArg::Tensor {
                    tensor: &inp,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "out",
                BoundArg::Tensor {
                    tensor: &out,
                    cert: None,
                    mutable: true,
                },
            ),
        ],
        outputs: Vec::new(),
    };
    enqueue_formed(device, formed, &args)
        .expect("enqueue formed kernel")
        .wait()
        .expect("wait for formed kernel");
    let raw = out.read_to_host().expect("read output to host");
    raw.chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Inspectable and fault-injectable `ArtifactStore` wrapper over `MemoryStore`.
#[derive(Default)]
struct FaultInjectingStore {
    inner: MemoryStore,
    writes: Mutex<Vec<(String, ArtifactKey, Vec<u8>)>>,
}

impl FaultInjectingStore {
    fn entries_in(&self, namespace: &str) -> Vec<(ArtifactKey, Vec<u8>)> {
        let writes = self.writes.lock().expect("writes lock");
        let mut latest: HashMap<ArtifactKey, Vec<u8>> = HashMap::new();
        for (ns, key, bytes) in writes.iter() {
            if ns == namespace {
                latest.insert(key.clone(), bytes.clone());
            }
        }
        latest.into_iter().collect()
    }

    fn overwrite(&self, namespace: &str, key: &ArtifactKey, bytes: &[u8]) {
        self.inner.put(namespace, key, bytes);
        self.writes
            .lock()
            .expect("writes lock")
            .push((namespace.to_string(), key.clone(), bytes.to_vec()));
    }
}

impl ArtifactStore for FaultInjectingStore {
    fn get(&self, namespace: &str, key: &ArtifactKey) -> Option<Vec<u8>> {
        self.inner.get(namespace, key)
    }

    fn contains(&self, namespace: &str, key: &ArtifactKey) -> bool {
        self.inner.contains(namespace, key)
    }

    fn held(&self, namespace: &str, key: &ArtifactKey) -> Option<(Vec<u8>, HeldFile)> {
        self.inner.held(namespace, key)
    }

    fn put(&self, namespace: &str, key: &ArtifactKey, bytes: &[u8]) {
        self.inner.put(namespace, key, bytes);
        self.writes
            .lock()
            .expect("writes lock")
            .push((namespace.to_string(), key.clone(), bytes.to_vec()));
    }
}

// ===========================================================================
// Offline Production-Cache & State-Machine Tests (no hardware device opened)
// ===========================================================================

// ---------------------------------------------------------------------------
// Axis 1: Source bytes (real production INSPECTION_CACHE)
// ---------------------------------------------------------------------------

#[test]
fn r1_axis_01_source_bytes_misses_production_compile_cache() {
    let device_spec = offline_cuda_spec();
    let spec = StagedBindings::default();
    let precision = PrecisionContract::Exact;
    let options = ScheduleProgramOptions::for_device(&device_spec).with_precision(precision.clone());

    let src_a = r#"
fn r1_offline_src_axis<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 1.0f32;
    }
}
"#;
    let src_b = r#"
fn r1_offline_src_axis<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 2.0f32;
    }
}
"#;

    let key_a = compile_cache_key(src_a, "r1_offline_src_axis", &spec, &precision, &device_spec, &options);
    let key_b = compile_cache_key(src_b, "r1_offline_src_axis", &spec, &precision, &device_spec, &options);
    assert_ne!(key_a, key_b, "mutating source bytes must change compile_cache_key");

    let cold_a = compile_for_device_with_options(
        src_a,
        "r1_offline_src_axis",
        &spec,
        precision.clone(),
        &device_spec,
        &options,
    )
    .expect("cold compile src_a");

    // Control: identical source bytes hit the production INSPECTION_CACHE (same Arc<CompiledArtifact>).
    let warm_a = compile_for_device_with_options(
        src_a,
        "r1_offline_src_axis",
        &spec,
        precision.clone(),
        &device_spec,
        &options,
    )
    .expect("warm reuse src_a");
    assert!(
        Arc::ptr_eq(cold_a.artifact(), warm_a.artifact()),
        "identical source bytes must hit production INSPECTION_CACHE"
    );

    // Fault injection: mutate source bytes while keeping entry, bindings, precision, and ABI fixed.
    let cold_b = compile_for_device_with_options(
        src_b,
        "r1_offline_src_axis",
        &spec,
        precision,
        &device_spec,
        &options,
    )
    .expect("cold recompile src_b");
    assert!(
        !Arc::ptr_eq(cold_a.artifact(), cold_b.artifact()),
        "mutated source bytes must miss production INSPECTION_CACHE and cold-recompile"
    );
    assert_ne!(
        cold_a.lowered_kernels()[0].source_digest,
        cold_b.lowered_kernels()[0].source_digest,
        "cold-recompiled artifact must emit distinct lowered code"
    );
}

// ---------------------------------------------------------------------------
// Axis 2: Entry scope & distinct module entry (real production INSPECTION_CACHE)
// ---------------------------------------------------------------------------

#[test]
fn r1_axis_02_entry_scope_misses_production_compile_cache() {
    let device_spec = offline_cuda_spec();
    let spec = StagedBindings::default();
    let src = r#"
fn r1_offline_scope_a<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 10.0f32;
    }
}

fn r1_offline_scope_b<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 20.0f32;
    }
}
"#;

    let policy_for_scope = |scope: u64| {
        let target = ObservableTarget::scoped(scope, Some(&ObservableTarget::result(0)));
        let limits = vec![
            PrecisionBound::fidelity_margin(1.85, 0.001660).unwrap(),
            PrecisionBound::relative_rms(0.001).unwrap(),
        ];
        PrecisionContract::try_per_observable(PrecisionBound::Exact, [(target, limits)]).unwrap()
    };

    let policy_s0 = policy_for_scope(0);
    let policy_s1 = policy_for_scope(1);
    let opts_s0 = ScheduleProgramOptions::for_device(&device_spec).with_precision(policy_s0.clone());
    let opts_s1 = ScheduleProgramOptions::for_device(&device_spec).with_precision(policy_s1.clone());

    assert_ne!(hash_schedule_flags(&opts_s0), hash_schedule_flags(&opts_s1));
    assert_ne!(
        compile_cache_key(src, "r1_offline_scope_a", &spec, &policy_s0, &device_spec, &opts_s0),
        compile_cache_key(src, "r1_offline_scope_a", &spec, &policy_s1, &device_spec, &opts_s1),
    );
    assert_ne!(
        compile_cache_key(src, "r1_offline_scope_a", &spec, &policy_s0, &device_spec, &opts_s0),
        compile_cache_key(src, "r1_offline_scope_b", &spec, &policy_s0, &device_spec, &opts_s0),
    );

    let cold_s0 = compile_for_device_with_options(
        src,
        "r1_offline_scope_a",
        &spec,
        policy_s0.clone(),
        &device_spec,
        &opts_s0,
    )
    .expect("compile scope 0");
    let warm_s0 = compile_for_device_with_options(
        src,
        "r1_offline_scope_a",
        &spec,
        policy_s0.clone(),
        &device_spec,
        &opts_s0,
    )
    .expect("reuse scope 0");
    assert!(
        Arc::ptr_eq(cold_s0.artifact(), warm_s0.artifact()),
        "identical entry scope must hit production INSPECTION_CACHE"
    );

    // Fault injection 1: mutate only entry scope 0 -> 1.
    let cold_s1 = compile_for_device_with_options(
        src,
        "r1_offline_scope_a",
        &spec,
        policy_s1.clone(),
        &device_spec,
        &opts_s1,
    )
    .expect("compile scope 1");
    assert!(
        !Arc::ptr_eq(cold_s0.artifact(), cold_s1.artifact()),
        "mutated entry scope must miss production INSPECTION_CACHE"
    );
    assert_ne!(
        cold_s0.precision(),
        cold_s1.precision(),
        "cold-recompiled artifact for scope 1 must not reuse scope 0's precision contract"
    );
    let expected_wrapped_s1 =
        ObservableTarget::scoped(0, Some(&ObservableTarget::scoped(1, Some(&ObservableTarget::result(0)))));
    assert!(
        matches!(
            cold_s1.precision(),
            PrecisionContract::PerObservable { per_observable, .. }
                if per_observable.iter().any(|(target, _)| target == &expected_wrapped_s1)
        ),
        "cold-recompiled scope 1 artifact must retain its scoped target: {:?}",
        cold_s1.precision()
    );

    // Fault injection 2: select sibling entry in the same module.
    let cold_b = compile_for_device_with_options(
        src,
        "r1_offline_scope_b",
        &spec,
        policy_s0,
        &device_spec,
        &opts_s0,
    )
    .expect("compile sibling entry_b");
    assert!(
        !Arc::ptr_eq(cold_s0.artifact(), cold_b.artifact()),
        "distinct entry in the same module must miss production INSPECTION_CACHE"
    );
    assert_ne!(
        cold_s0.lowered_kernels()[0].source_digest,
        cold_b.lowered_kernels()[0].source_digest
    );
}

// ---------------------------------------------------------------------------
// Axis 3: Precision bounds (real production INSPECTION_CACHE)
// ---------------------------------------------------------------------------

#[test]
fn r1_axis_03_precision_bounds_misses_production_compile_cache() {
    let device_spec = offline_cuda_spec();
    let spec = StagedBindings::default();
    let src = r#"
fn r1_offline_prec_axis<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] * 1.5f32 + 0.25f32;
    }
}
"#;

    let make_contract = |margin_slack: f64, rel_rms: f64| {
        let target = ObservableTarget::scoped(0, Some(&ObservableTarget::result(0)));
        let limits = vec![
            PrecisionBound::fidelity_margin(1.85, margin_slack).unwrap(),
            PrecisionBound::relative_rms(rel_rms).unwrap(),
        ];
        PrecisionContract::try_per_observable(PrecisionBound::Exact, [(target, limits)]).unwrap()
    };

    let p_base = make_contract(0.001660, 0.001);
    let opts_base = ScheduleProgramOptions::for_device(&device_spec).with_precision(p_base.clone());
    let cold_base = compile_for_device_with_options(
        src,
        "r1_offline_prec_axis",
        &spec,
        p_base.clone(),
        &device_spec,
        &opts_base,
    )
    .expect("cold compile base precision");
    let warm_base = compile_for_device_with_options(
        src,
        "r1_offline_prec_axis",
        &spec,
        p_base.clone(),
        &device_spec,
        &opts_base,
    )
    .expect("warm reuse base precision");
    assert!(
        Arc::ptr_eq(cold_base.artifact(), warm_base.artifact()),
        "identical precision contract must hit production INSPECTION_CACHE"
    );

    let eq_base = compute_compile_equiv_digest(
        [0x33; 32],
        &[],
        &[],
        &[],
        &p_base,
        &device_spec,
        16,
        &opts_base,
    )
    .expect("base compile_equiv_digest");

    for (label, mutated) in [
        ("relative_rms", make_contract(0.001660, 0.002)),
        ("fidelity_margin", make_contract(0.003320, 0.001)),
        ("exact_vs_scoped", PrecisionContract::Exact),
    ] {
        let opts_mut =
            ScheduleProgramOptions::for_device(&device_spec).with_precision(mutated.clone());
        assert_ne!(
            hash_schedule_flags(&opts_base),
            hash_schedule_flags(&opts_mut),
            "precision bound ({label}) must change hash_schedule_flags"
        );
        let eq_mut = compute_compile_equiv_digest(
            [0x33; 32],
            &[],
            &[],
            &[],
            &mutated,
            &device_spec,
            16,
            &opts_mut,
        )
        .expect("mutated compile_equiv_digest");
        assert_ne!(
            eq_base, eq_mut,
            "precision bound ({label}) must change compile_equiv_digest"
        );

        let cold_mut = compile_for_device_with_options(
            src,
            "r1_offline_prec_axis",
            &spec,
            mutated.clone(),
            &device_spec,
            &opts_mut,
        )
        .expect("cold recompile mutated precision");
        assert!(
            !Arc::ptr_eq(cold_base.artifact(), cold_mut.artifact()),
            "precision bound ({label}) must miss production INSPECTION_CACHE"
        );
        assert_ne!(
            cold_base.precision(),
            cold_mut.precision(),
            "cold-recompiled artifact for ({label}) must not reuse base precision contract"
        );
        if let PrecisionContract::PerObservable { per_observable: expected_entries, .. } = &mutated {
            assert!(
                matches!(
                    cold_mut.precision(),
                    PrecisionContract::PerObservable { per_observable, .. }
                        if expected_entries.iter().all(|(target, bounds)| {
                            let wrapped = ObservableTarget::scoped(0, Some(target));
                            per_observable.iter().any(|(t, b)| t == &wrapped && b == bounds)
                        })
                ),
                "cold-recompiled artifact for ({label}) must retain mutated bounds: {:?}",
                cold_mut.precision()
            );
        } else {
            assert!(
                matches!(
                    cold_mut.precision(),
                    PrecisionContract::PerObservable { per_observable, .. }
                        if per_observable.iter().all(|(_, b)| b.as_slice() == [PrecisionBound::Exact])
                ),
                "Exact contract must retain only Exact bounds: {:?}",
                cold_mut.precision()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Axis 4: Bind owner, plane, alignment, and proof obligations
//   - Production INSPECTION_CACHE miss on StagedBindings mutation
//   - Unit-level digest separation for every TensorBindRequirement / ProofObligation axis
// ---------------------------------------------------------------------------

#[test]
fn r1_axis_04_staged_bindings_miss_production_compile_cache() {
    let device_spec = offline_cuda_spec();
    let precision = PrecisionContract::Exact;
    let options = ScheduleProgramOptions::for_device(&device_spec).with_precision(precision.clone());
    let src = r#"
fn r1_offline_bind_axis<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 1.0f32;
    }
}
"#;

    let mut spec_a = StagedBindings::default();
    spec_a.known_dims.insert("N".into(), 64);
    let mut spec_b = StagedBindings::default();
    spec_b.known_dims.insert("N".into(), 128);

    let cold_a = compile_for_device_with_options(
        src,
        "r1_offline_bind_axis",
        &spec_a,
        precision.clone(),
        &device_spec,
        &options,
    )
    .expect("compile spec_a");
    let warm_a = compile_for_device_with_options(
        src,
        "r1_offline_bind_axis",
        &spec_a,
        precision.clone(),
        &device_spec,
        &options,
    )
    .expect("reuse spec_a");
    assert!(Arc::ptr_eq(cold_a.artifact(), warm_a.artifact()));

    let cold_b = compile_for_device_with_options(
        src,
        "r1_offline_bind_axis",
        &spec_b,
        precision,
        &device_spec,
        &options,
    )
    .expect("compile spec_b");
    assert!(
        !Arc::ptr_eq(cold_a.artifact(), cold_b.artifact()),
        "mutating staged binding known_dims must miss production INSPECTION_CACHE"
    );
}

#[test]
fn r1_axis_04_unit_bind_owner_plane_and_proof_separate_compile_equiv_digest() {
    let device = offline_cuda_spec();
    let precision = PrecisionContract::default_fidelity_margin();
    let options = ScheduleProgramOptions::for_tests().with_precision(precision.clone());
    let wiring = [0x44u8; 32];

    let base_bind = TensorBindRequirement {
        tensor: TensorId(0),
        requirement: BindRequirement::AlignedStride {
            plane_index: 0,
            align_bytes: 16,
        },
    };
    let base_proof = ProofObligation::AlignedOrigin {
        origin: "k0".into(),
        tensor: TensorId(0),
        align_bytes: 16,
    };

    let digest_for = |bind: TensorBindRequirement, proof: ProofObligation| {
        compute_compile_equiv_digest(
            wiring,
            &[],
            &[proof],
            &[bind],
            &precision,
            &device,
            64,
            &options,
        )
        .expect("compute_compile_equiv_digest")
    };

    let base_key = digest_for(base_bind.clone(), base_proof.clone());
    assert_eq!(
        base_key,
        digest_for(base_bind.clone(), base_proof.clone()),
        "control bind owner/plane/proof must be deterministic"
    );

    let faults: Vec<(&str, TensorBindRequirement, ProofObligation)> = vec![
        (
            "bind_owner",
            TensorBindRequirement {
                tensor: TensorId(1),
                requirement: base_bind.requirement.clone(),
            },
            base_proof.clone(),
        ),
        (
            "bind_plane",
            TensorBindRequirement {
                tensor: TensorId(0),
                requirement: BindRequirement::AlignedStride {
                    plane_index: 1,
                    align_bytes: 16,
                },
            },
            base_proof.clone(),
        ),
        (
            "bind_alignment",
            TensorBindRequirement {
                tensor: TensorId(0),
                requirement: BindRequirement::AlignedStride {
                    plane_index: 0,
                    align_bytes: 32,
                },
            },
            base_proof.clone(),
        ),
        (
            "bind_variant",
            TensorBindRequirement {
                tensor: TensorId(0),
                requirement: BindRequirement::VulkanCoopMatScope { subgroup_size: 32 },
            },
            base_proof.clone(),
        ),
        (
            "proof_owner",
            base_bind.clone(),
            ProofObligation::AlignedOrigin {
                origin: "k0".into(),
                tensor: TensorId(1),
                align_bytes: 16,
            },
        ),
        (
            "proof_origin",
            base_bind.clone(),
            ProofObligation::AlignedOrigin {
                origin: "k1".into(),
                tensor: TensorId(0),
                align_bytes: 16,
            },
        ),
        (
            "proof_align",
            base_bind.clone(),
            ProofObligation::AlignedOrigin {
                origin: "k0".into(),
                tensor: TensorId(0),
                align_bytes: 32,
            },
        ),
        (
            "proof_kind_stride",
            base_bind.clone(),
            ProofObligation::AlignedStride {
                origin: "k0".into(),
                tensor: TensorId(0),
                axis: 0,
                align_bytes: 16,
            },
        ),
        (
            "proof_kind_decoded_weight",
            base_bind.clone(),
            ProofObligation::DecodedWeightFitsF16 {
                origin: "k0".into(),
                tensor: TensorId(0),
            },
        ),
        (
            "proof_kind_no_alias",
            base_bind.clone(),
            ProofObligation::NoAlias {
                origin: "k0".into(),
                a: StorageId(0),
                b: StorageId(1),
            },
        ),
        (
            "proof_kind_extent",
            base_bind,
            ProofObligation::ExtentAtMost {
                origin: "k0".into(),
                expr: SymExpr::Axis(AxisId(0)),
                max_cap: 1024,
            },
        ),
    ];

    for (label, bind, proof) in faults {
        assert_ne!(
            base_key,
            digest_for(bind, proof),
            "mutating {label} must change compile_equiv_digest"
        );
    }
}

// ---------------------------------------------------------------------------
// Axis 5: Device legality (real production INSPECTION_CACHE + legality digest)
// ---------------------------------------------------------------------------

#[test]
fn r1_axis_05_device_legality_misses_production_compile_cache() {
    let base_device = offline_cuda_spec();
    let precision = PrecisionContract::Exact;
    let options = ScheduleProgramOptions::for_device(&base_device).with_precision(precision.clone());
    let spec = StagedBindings::default();
    let src = r#"
fn r1_offline_legality_axis<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 1.0f32;
    }
}
"#;

    let cold_base = compile_for_device_with_options(
        src,
        "r1_offline_legality_axis",
        &spec,
        precision.clone(),
        &base_device,
        &options,
    )
    .expect("cold compile base device");
    let warm_base = compile_for_device_with_options(
        src,
        "r1_offline_legality_axis",
        &spec,
        precision.clone(),
        &base_device,
        &options,
    )
    .expect("warm reuse base device");
    assert!(
        Arc::ptr_eq(cold_base.artifact(), warm_base.artifact()),
        "identical DeviceSpec must hit production INSPECTION_CACHE"
    );

    let base_legality = hash_device_spec_legality(&base_device);
    let base_equiv = compute_compile_equiv_digest(
        [0x55; 32],
        &[],
        &[],
        &[],
        &precision,
        &base_device,
        64,
        &options,
    )
    .expect("base equiv");

    // Positive control: PhysicalIdentity rename must remain legality-invariant.
    let (_, caps, limits, floor, hierarchy) = base_device.clone().into_parts();
    let renamed = DeviceSpec::try_new(
        PhysicalIdentity::Registry(4242),
        caps.clone(),
        limits.clone(),
        floor,
        hierarchy.clone(),
    )
    .expect("renamed device");
    assert_eq!(base_legality, hash_device_spec_legality(&renamed));
    assert_eq!(
        base_equiv,
        compute_compile_equiv_digest([0x55; 32], &[], &[], &[], &precision, &renamed, 64, &options)
            .expect("renamed equiv")
    );

    // Fault 1: register residency limit.
    let mut diff_regs_limits = limits.clone();
    diff_regs_limits.residency.reported_mut().unwrap().max_regs_per_thread =
        limits.residency.reported().unwrap().max_regs_per_thread.saturating_sub(32);
    let diff_regs = DeviceSpec::try_new(
        base_device.device_id().clone(),
        caps.clone(),
        diff_regs_limits,
        floor,
        hierarchy.clone(),
    )
    .expect("diff regs");

    // Fault 2: 16-bit workgroup storage capability.
    let mut diff_u16_caps = caps.clone();
    diff_u16_caps.storage.workgroup_16bit = !caps.storage.workgroup_16bit;
    let diff_u16 = DeviceSpec::try_new(
        base_device.device_id().clone(),
        diff_u16_caps,
        limits.clone(),
        floor,
        hierarchy.clone(),
    )
    .expect("diff u16");

    // Fault 3: max grid dimensions.
    let mut diff_grid_limits = limits.clone();
    diff_grid_limits.max_grid_dim = [65535, 65535, 1];
    let diff_grid = DeviceSpec::try_new(
        base_device.device_id().clone(),
        caps.clone(),
        diff_grid_limits,
        floor,
        hierarchy.clone(),
    )
    .expect("diff grid");

    // Fault 4: matrix atoms legality.
    let mut diff_atoms_caps = caps;
    assert!(!diff_atoms_caps.matrix_atoms.is_empty(), "SM120 fixture should expose matrix atoms");
    diff_atoms_caps.matrix_atoms.pop();
    let diff_atoms = DeviceSpec::try_new(
        base_device.device_id().clone(),
        diff_atoms_caps,
        limits,
        floor,
        hierarchy,
    )
    .expect("diff atoms");

    for (label, mutated) in [
        ("max_regs_per_thread", &diff_regs),
        ("workgroup_16bit", &diff_u16),
        ("max_grid_dim", &diff_grid),
        ("matrix_atoms", &diff_atoms),
    ] {
        assert_ne!(
            base_legality,
            hash_device_spec_legality(mutated),
            "legality fault ({label}) must change hash_device_spec_legality"
        );
        let eq_mut = compute_compile_equiv_digest(
            [0x55; 32],
            &[],
            &[],
            &[],
            &precision,
            mutated,
            64,
            &options,
        )
        .expect("mutated equiv");
        assert_ne!(base_equiv, eq_mut, "legality fault ({label}) must change compile_equiv_digest");

        let opts_mut =
            ScheduleProgramOptions::for_device(mutated).with_precision(precision.clone());
        let cold_mut = compile_for_device_with_options(
            src,
            "r1_offline_legality_axis",
            &spec,
            precision.clone(),
            mutated,
            &opts_mut,
        )
        .expect("cold recompile mutated legality");
        assert!(
            !Arc::ptr_eq(cold_base.artifact(), cold_mut.artifact()),
            "legality fault ({label}) must miss production INSPECTION_CACHE and cold-recompile"
        );
    }
}

// ---------------------------------------------------------------------------
// Axis 6: Subgroup mode (real production INSPECTION_CACHE + SubgroupStageMode)
// ---------------------------------------------------------------------------

#[test]
fn r1_axis_06_subgroup_mode_misses_production_compile_cache_and_separates_keys() {
    // 1. Every SubgroupStageMode variant maps to a unique canonical cache key and round-trips.
    let modes = [
        SubgroupStageMode::DeviceDefault,
        SubgroupStageMode::Varying {
            require_full_subgroups: false,
        },
        SubgroupStageMode::Varying {
            require_full_subgroups: true,
        },
        SubgroupStageMode::Pinned {
            size: 16,
            require_full_subgroups: false,
        },
        SubgroupStageMode::Pinned {
            size: 32,
            require_full_subgroups: false,
        },
        SubgroupStageMode::Pinned {
            size: 32,
            require_full_subgroups: true,
        },
        SubgroupStageMode::Pinned {
            size: 64,
            require_full_subgroups: true,
        },
    ];
    let mut seen_keys = BTreeMap::new();
    for mode in modes {
        let key = mode.cache_key();
        assert_eq!(SubgroupStageMode::from_cache_key(key), Some(mode));
        if let Some(prev) = seen_keys.insert(key, mode) {
            panic!("subgroup mode collision: {prev:?} and {mode:?} share key {key:?}");
        }
    }

    // 2. Real production INSPECTION_CACHE miss when mutating DeviceCapabilities::subgroup.
    let dev_32 = offline_cuda_spec();
    let (id, caps, limits, floor, hierarchy) = dev_32.clone().into_parts();
    let mut caps_64 = caps.clone();
    caps_64.subgroup = SubgroupContract::GuaranteedFixed(64);
    caps_64.matrix_atoms.clear();
    let dev_64 = DeviceSpec::try_new(id.clone(), caps_64, limits.clone(), floor, hierarchy.clone())
        .expect("dev fixed 64");
    let mut caps_none = caps;
    caps_none.subgroup = SubgroupContract::NoSubgroup;
    caps_none.matrix_atoms.clear();
    let mut limits_none = limits;
    limits_none.residency = ResidencyLimits::CompilerManaged;
    let dev_none =
        DeviceSpec::try_new(id, caps_none, limits_none, floor, hierarchy).expect("dev no subgroup");

    let precision = PrecisionContract::Exact;
    let spec = StagedBindings::default();
    let src = r#"
fn r1_offline_subgroup_axis<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 1.0f32;
    }
}
"#;
    let opts_32 = ScheduleProgramOptions::for_device(&dev_32).with_precision(precision.clone());
    let opts_64 = ScheduleProgramOptions::for_device(&dev_64).with_precision(precision.clone());
    let opts_none = ScheduleProgramOptions::for_device(&dev_none).with_precision(precision.clone());

    let cold_32 = compile_for_device_with_options(
        src,
        "r1_offline_subgroup_axis",
        &spec,
        precision.clone(),
        &dev_32,
        &opts_32,
    )
    .expect("compile subgroup 32");
    let warm_32 = compile_for_device_with_options(
        src,
        "r1_offline_subgroup_axis",
        &spec,
        precision.clone(),
        &dev_32,
        &opts_32,
    )
    .expect("reuse subgroup 32");
    assert!(Arc::ptr_eq(cold_32.artifact(), warm_32.artifact()));

    let cold_64 = compile_for_device_with_options(
        src,
        "r1_offline_subgroup_axis",
        &spec,
        precision.clone(),
        &dev_64,
        &opts_64,
    )
    .expect("compile subgroup 64");
    assert!(
        !Arc::ptr_eq(cold_32.artifact(), cold_64.artifact()),
        "subgroup width 32 -> 64 must miss production INSPECTION_CACHE"
    );

    let cold_none = compile_for_device_with_options(
        src,
        "r1_offline_subgroup_axis",
        &spec,
        precision.clone(),
        &dev_none,
        &opts_none,
    )
    .expect("compile NoSubgroup");
    assert!(
        !Arc::ptr_eq(cold_32.artifact(), cold_none.artifact()),
        "subgroup GuaranteedFixed -> NoSubgroup must miss production INSPECTION_CACHE"
    );
    assert!(!Arc::ptr_eq(cold_64.artifact(), cold_none.artifact()));

    // 3. Unit-level VulkanCoopMatScope subgroup_size digest separation.
    let bind_digest = |subgroup_size| {
        let bind = TensorBindRequirement {
            tensor: TensorId(0),
            requirement: BindRequirement::VulkanCoopMatScope { subgroup_size },
        };
        compute_compile_equiv_digest(
            [0x66; 32],
            &[],
            &[],
            &[bind],
            &precision,
            &dev_32,
            32,
            &opts_32,
        )
        .expect("equiv digest")
    };
    assert_ne!(
        bind_digest(32),
        bind_digest(64),
        "VulkanCoopMatScope subgroup_size must separate compile_equiv_digest"
    );
}

// ---------------------------------------------------------------------------
// Axis 7: Compat digest (offline ComposedStepGraph + KernelLaunchCompatSpec)
// ---------------------------------------------------------------------------

#[test]
fn r1_axis_07_compat_digest_detects_topology_and_abi_mutations() {
    let build_graph = |scratch_bytes: u64, extra_node: bool, captured: bool, indirect: bool| {
        let mut b = ComposedStepGraphBuilder::new();
        b.set_graph_captured(captured);
        b.add_scratch_slot(ScratchSlotSpec {
            id: ScratchSlotId(0),
            byte_len: scratch_bytes,
            align_bytes: 256,
            geometry: ViewGeometryKey {
                allocation_id: 0,
                slab_lease: None,
                byte_offset: 0,
                byte_len: scratch_bytes,
                repr: representation("u32").expect("u32 repr"),
                shape: vec![(scratch_bytes / 4) as usize],
                strides: vec![1],
            },
        })
        .expect("add scratch slot");
        b.add_node(StepLaunchNode {
            id: StepNodeId(0),
            name: "k0".into(),
            device: DeviceId(0),
            predecessors: vec![],
            pdl_eligible: false,
            kind: StepNodeKind::KernelLaunch {
                scratch_reads: vec![],
                scratch_writes: vec![],
                external_writes: vec![],
                cascade_groups: vec![],
                cert_inputs: vec![],
                lease_transitions: vec![],
                indirect_grid: indirect.then_some(IndirectGridSpec {
                    command_slot: Some(ScratchSlotId(0)),
                    command_param: None,
                    max_grid: [64, 1, 1],
                    producer: None,
                }),
            },
            workload: NodeWorkloadMetrics::default(),
        })
        .expect("add k0");
        if extra_node {
            b.add_node(StepLaunchNode {
                id: StepNodeId(1),
                name: "k1".into(),
                device: DeviceId(0),
                predecessors: vec![StepNodeId(0)],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .expect("add k1");
        }
        b.finalize().expect("finalize graph")
    };

    let base_graph = build_graph(256, false, false, false);
    assert_eq!(
        base_graph.graph_compat_digest(),
        build_graph(256, false, false, false).graph_compat_digest(),
        "identical graph must produce identical graph_compat_digest"
    );

    for (label, cand) in [
        ("scratch_bytes", build_graph(512, false, false, false)),
        ("topology_edge", build_graph(256, true, false, false)),
        ("capture_policy", build_graph(256, false, true, false)),
        ("indirect_grid", build_graph(256, false, false, true)),
    ] {
        assert_ne!(
            base_graph.graph_compat_digest(),
            cand.graph_compat_digest(),
            "mutating {label} must change graph_compat_digest"
        );
    }

    // KernelLaunchCompatSpec + compute_graph_compat_digest sensitivity from offline compiled layout.
    let device_spec = offline_cuda_spec();
    let options =
        ScheduleProgramOptions::for_device(&device_spec).with_precision(PrecisionContract::Exact);
    let src = r#"
fn r1_offline_compat_k<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 1.0f32;
    }
}
"#;
    let prepared = compile_for_device_with_options(
        src,
        "r1_offline_compat_k",
        &StagedBindings::default(),
        PrecisionContract::Exact,
        &device_spec,
        &options,
    )
    .expect("compile offline compat kernel");
    let base_layout = prepared.dispatch_layout();
    let mut smem_layout = base_layout.clone();
    smem_layout.manifest = None;
    smem_layout.launches[0].dynamic_smem_bytes += 256;

    let spec_base =
        KernelLaunchCompatSpec::from_layout(StepNodeId(0), [0x77; 32], base_layout, None, vec![]);
    let spec_smem =
        KernelLaunchCompatSpec::from_layout(StepNodeId(0), [0x77; 32], &smem_layout, None, vec![]);
    let spec_indirect = KernelLaunchCompatSpec::from_layout(
        StepNodeId(0),
        [0x77; 32],
        base_layout,
        Some([128, 1, 1]),
        vec![],
    );
    let spec_baked = KernelLaunchCompatSpec::from_layout(
        StepNodeId(0),
        [0x77; 32],
        base_layout,
        None,
        vec![StaticBakedBinding {
            slot_kind: StaticBakedSlotKind::ParamWord,
            slot_ordinal: 0,
            baked_value: 42,
        }],
    );

    assert_ne!(spec_base.abi_compat_digest, spec_smem.abi_compat_digest);
    assert_ne!(spec_base, spec_indirect);
    assert_ne!(spec_base, spec_baked);

    let d0 = compute_graph_compat_digest(
        &base_layout.step_ops,
        &[],
        &base_layout.tensor_params,
        &base_layout.scalar_params,
        &base_layout.explicit_dim_params,
        &base_layout.elided_dim_vals,
        &base_layout.all_tensor_extents,
        &base_layout.slab_rows_words,
        &base_layout.param_words,
        base_layout.buffer_count,
        base_layout.word_count,
        base_layout.scratch_workspace.as_ref(),
        &base_layout.dedicated_scratch_buffers,
        base_layout.check_status_ordinal,
        &base_layout.launches,
    )
    .expect("d0");
    let d1 = compute_graph_compat_digest(
        &base_layout.step_ops,
        &[],
        &base_layout.tensor_params,
        &base_layout.scalar_params,
        &base_layout.explicit_dim_params,
        &base_layout.elided_dim_vals,
        &base_layout.all_tensor_extents,
        &base_layout.slab_rows_words,
        &base_layout.param_words,
        base_layout.buffer_count,
        base_layout.word_count + 1,
        base_layout.scratch_workspace.as_ref(),
        &base_layout.dedicated_scratch_buffers,
        base_layout.check_status_ordinal,
        &base_layout.launches,
    )
    .expect("d1");
    assert_ne!(d0, d1, "ABI word_count mutation must change compute_graph_compat_digest");
}

// ---------------------------------------------------------------------------
// Axis 9: Same-address fresh allocation incarnation (real ValidatedIndexCache)
// ---------------------------------------------------------------------------

#[test]
fn r1_axis_09_fresh_allocation_incarnation_misses_validated_index_cache() {
    let u32_repr = representation("u32").expect("u32 repr");
    let cache = ValidatedIndexCache::new();
    let make_snapshot = |allocation_id: u64| InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id,
            slab_lease: None,
            byte_offset: 0,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen: cache.current_write_gen(allocation_id),
    };

    let obligation = ResolvedObligation::IndexBounds {
        bound: 16,
        absent_sentinel: None,
    };

    let snap_inc1 = make_snapshot(1001);
    let snap_inc2 = make_snapshot(1002);

    // 1. Cold validation for incarnation 1001 -> cache miss (was_hit = false).
    let (cert1, guard1, hit1) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_inc1),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 2, 3]),
        )
        .expect("cold validate inc1");
    assert!(!hit1, "initial validation must be a cache miss");
    drop((cert1, guard1));

    // 2. Control reuse of incarnation 1001 at identical geometry & write_gen -> cache HIT.
    let (_cert1_hit, guard1_hit, hit_ctrl) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_inc1),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 2, 3]),
        )
        .expect("warm reuse inc1");
    assert!(hit_ctrl, "same allocation incarnation must hit production ValidatedIndexCache");
    drop(guard1_hit);

    // 3. Fault injection: fresh allocation incarnation 1002 with IDENTICAL byte_offset,
    //    byte_len, shape, strides, repr, and write_gen=0, containing out-of-bounds data.
    //    MUST miss ValidatedIndexCache and fail closed on revalidation (zero false reuse!).
    let err = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_inc2),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 99, 3]),
        )
        .err()
        .expect("fresh allocation incarnation with invalid data must NOT reuse inc1's cached cert");
    assert!(
        matches!(
            err,
            CertError::Validation(CertValidationError::IndexOutOfBounds { value: 99, bound: 16, .. })
        ),
        "expected IndexOutOfBounds on fresh incarnation, got {err:?}"
    );

    // 4. Even with valid data, fresh incarnation 1002 MUST miss (was_hit = false) and revalidate.
    let (_cert2, guard2, hit2) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_inc2),
            obligation,
            HostObligationData::Indices(&[4, 5, 6, 7]),
        )
        .expect("cold validate inc2");
    assert!(!hit2, "fresh allocation incarnation must miss ValidatedIndexCache");
    drop(guard2);

    // 5. BindingGenerations digest must distinguish the two incarnations at identical write_gen.
    let bg1 = BindingGenerations::new(1).with_buffer("slot0", 1001, 0);
    let bg2 = BindingGenerations::new(1).with_buffer("slot0", 1002, 0);
    assert_eq!(bg1.digest(), BindingGenerations::new(1).with_buffer("slot0", 1001, 0).digest());
    assert_ne!(
        bg1.digest(),
        bg2.digest(),
        "fresh allocation incarnation must invalidate BindingGenerations digest"
    );

    // 6. Write-generation bumps & eviction on inc1 must remain isolated from inc2.
    let gen2_initial = cache.current_write_gen(1002);
    assert_eq!(cache.bump_write_gen(1001).expect("bump inc1"), cache.current_write_gen(1001));
    assert_eq!(cache.current_write_gen(1002), gen2_initial);
    cache.evict_allocation(1001).expect("evict inc1");
    assert_eq!(cache.current_write_gen(1002), gen2_initial);
}

#[test]
fn r1_axis_09_same_physical_alloc_distinct_slab_lease_rejects_oob_and_misses_shadow() {
    let u32_repr = representation("u32").expect("u32 repr");
    let cache = ValidatedIndexCache::new();
    let phys_alloc = 4096u64;
    let lease1 = SlabLeaseId::new(1).unwrap();
    let lease2 = SlabLeaseId::new(2).unwrap();
    let write_gen = cache.current_write_gen(phys_alloc);

    let make_snap = |lease: Option<SlabLeaseId>| InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: phys_alloc,
            slab_lease: lease,
            byte_offset: 0,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen,
    };
    let obligation = ResolvedObligation::IndexBounds {
        bound: 16,
        absent_sentinel: None,
    };

    let snap1 = make_snap(Some(lease1));
    let snap2 = make_snap(Some(lease2));
    let snap_plain = make_snap(None);

    // 1. Validate lease1 with valid indices + record host shadow.
    let (_c1, g1, hit1) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap1),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 2, 3]),
        )
        .expect("cold validate lease1");
    assert!(!hit1);
    let valid_bytes: Vec<u8> = [0u32, 1, 2, 3]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    cache.record_host_shadow(snap1.clone(), Arc::from(valid_bytes.as_slice()));
    drop(g1);

    // Control: lease1 hits both cert cache and host shadow.
    let (_c1_hit, g1_hit, hit1_ctrl) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap1),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 2, 3]),
        )
        .expect("warm hit lease1");
    assert!(hit1_ctrl);
    assert!(cache.host_shadow(&snap1).is_some());
    drop(g1_hit);

    // 2. Recycled slab lease2 on the IDENTICAL physical allocation_id, byte_offset,
    //    byte_len, shape, strides, repr, and write_gen with OOB data MUST miss and REJECT.
    assert!(
        cache.host_shadow(&snap2).is_none(),
        "recycled slab lease must not reuse prior lease's host shadow"
    );
    assert!(
        cache
            .pin_and_lookup_resolved(&snap2, &obligation, |_| true)
            .expect("lookup lease2")
            .is_none(),
        "recycled slab lease must miss pin_and_lookup_resolved"
    );
    let err = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap2),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 99, 3]),
        )
        .err()
        .expect("recycled slab lease with OOB data must fail closed");
    assert!(
        matches!(
            err,
            CertError::Validation(CertValidationError::IndexOutOfBounds {
                index: 2,
                value: 99,
                bound: 16,
            })
        ),
        "expected IndexOutOfBounds on recycled lease, got {err:?}"
    );

    // Plain view (slab_lease = None) at the identical physical address must also miss.
    assert!(
        cache
            .pin_and_lookup_resolved(&snap_plain, &obligation, |_| true)
            .expect("lookup plain")
            .is_none(),
        "plain alias view must not borrow a slab-leased certificate"
    );

    // 3. BindingGenerations digest must distinguish lease1, lease2, and None on the same physical alloc.
    let bg_l1 = BindingGenerations::new(1).with_buffer_slab_lease("slot0", phys_alloc, Some(lease1), write_gen);
    let bg_l2 = BindingGenerations::new(1).with_buffer_slab_lease("slot0", phys_alloc, Some(lease2), write_gen);
    let bg_none = BindingGenerations::new(1).with_buffer_slab_lease("slot0", phys_alloc, None, write_gen);
    assert_ne!(bg_l1.digest(), bg_l2.digest());
    assert_ne!(bg_l1.digest(), bg_none.digest());
    assert_ne!(bg_l2.digest(), bg_none.digest());
}

#[test]
fn r1_axis_09_same_lease_subview_hits_while_different_lease_subview_misses() {
    let u32_repr = representation("u32").expect("u32 repr");
    let cache = ValidatedIndexCache::new();
    let phys_alloc = 5001u64;
    let lease1 = SlabLeaseId::new(21).unwrap();
    let lease2 = SlabLeaseId::new(22).unwrap();
    let write_gen = cache.current_write_gen(phys_alloc);
    let obligation = ResolvedObligation::IndexBounds {
        bound: 16,
        absent_sentinel: None,
    };

    let parent = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: phys_alloc,
            slab_lease: Some(lease1),
            byte_offset: 0,
            byte_len: 32,
            repr: u32_repr,
            shape: vec![8],
            strides: vec![1],
        },
        write_gen,
    };
    let (_c, g, hit) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&parent),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 2, 3, 4, 5, 6, 7]),
        )
        .expect("validate parent");
    assert!(!hit);
    drop(g);

    // Same-lease contiguous subview [2..6) inside parent -> MUST HIT via proof_covers.
    let same_lease_subview = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: phys_alloc,
            slab_lease: Some(lease1),
            byte_offset: 8,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen,
    };
    let sub_hit = cache
        .pin_and_lookup_resolved(&same_lease_subview, &obligation, |_| true)
        .expect("lookup same-lease subview");
    assert!(
        sub_hit.is_some(),
        "same-lease subview inside validated parent must hit via proof_covers"
    );
    drop(sub_hit);

    // Different-lease subview at the identical physical offset -> MUST MISS.
    let other_lease_subview = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: phys_alloc,
            slab_lease: Some(lease2),
            byte_offset: 8,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen,
    };
    assert!(
        cache
            .pin_and_lookup_resolved(&other_lease_subview, &obligation, |_| true)
            .expect("lookup other-lease subview")
            .is_none(),
        "different-lease subview must NOT inherit parent's proof_covers cert"
    );

    // Plain (slab_lease = None) subview at the identical physical offset -> MUST MISS.
    let plain_subview = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: phys_alloc,
            slab_lease: None,
            byte_offset: 8,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen,
    };
    assert!(
        cache
            .pin_and_lookup_resolved(&plain_subview, &obligation, |_| true)
            .expect("lookup plain subview")
            .is_none(),
        "plain subview must NOT inherit slab-leased parent's cert"
    );
}

#[test]
fn r1_axis_09_alias_write_to_physical_backing_invalidates_all_sharing_leases_and_subviews() {
    let u32_repr = representation("u32").expect("u32 repr");
    let cache = ValidatedIndexCache::new();
    let phys_alloc = 6001u64;
    let lease_a = SlabLeaseId::new(31).unwrap();
    let lease_b = SlabLeaseId::new(32).unwrap();
    let gen0 = cache.current_write_gen(phys_alloc);
    let obligation = ResolvedObligation::IndexBounds {
        bound: 16,
        absent_sentinel: None,
    };

    let snap_a = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: phys_alloc,
            slab_lease: Some(lease_a),
            byte_offset: 0,
            byte_len: 32,
            repr: u32_repr,
            shape: vec![8],
            strides: vec![1],
        },
        write_gen: gen0,
    };
    let snap_a_sub = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: phys_alloc,
            slab_lease: Some(lease_a),
            byte_offset: 8,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen: gen0,
    };
    let snap_b = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: phys_alloc,
            slab_lease: Some(lease_b),
            byte_offset: 65536,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen: gen0,
    };
    let snap_alias = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: phys_alloc,
            slab_lease: None,
            byte_offset: 0,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen: gen0,
    };

    // Validate & shadow lease_a, lease_b, and plain alias sharing physical `phys_alloc`.
    let (_ca, ga, _) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_a),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 2, 3, 4, 5, 6, 7]),
        )
        .expect("validate lease_a");
    let (_cb, gb, _) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_b),
            obligation.clone(),
            HostObligationData::Indices(&[4, 5, 6, 7]),
        )
        .expect("validate lease_b");
    let (_cal, gal, _) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_alias),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 2, 3]),
        )
        .expect("validate plain alias");
    cache.record_host_shadow(snap_a.clone(), Arc::from(&[0u8; 32][..]));
    cache.record_host_shadow(snap_b.clone(), Arc::from(&[4u8; 16][..]));
    cache.record_host_shadow(snap_alias.clone(), Arc::from(&[0u8; 16][..]));

    // While any lease holds an active pin on physical `phys_alloc`, an alias write MUST be rejected.
    assert!(matches!(
        cache.bump_write_gen(phys_alloc),
        Err(CertError::AllocationPinned { allocation_id, active_pins: 3 }) if allocation_id == phys_alloc
    ));
    drop((ga, gb, gal));

    // Alias write to physical `phys_alloc` advances write_gen and invalidates ALL leases,
    // subviews, and shadows sharing `phys_alloc`.
    let gen1 = cache.bump_write_gen(phys_alloc).expect("alias write bump");
    assert!(gen1 > gen0);
    assert_eq!(cache.len(), 0, "physical write must evict every lease sharing phys_alloc");
    assert_eq!(cache.host_shadow_len(), 0, "physical write must evict every host shadow sharing phys_alloc");

    for old_snap in [&snap_a, &snap_a_sub, &snap_b, &snap_alias] {
        assert!(matches!(
            cache.pin_and_lookup_resolved(old_snap, &obligation, |_| true),
            Err(CertError::StaleWriteGen { allocation_id, expected, actual })
                if allocation_id == phys_alloc && expected == gen0 && actual == gen1
        ));
    }
    for mut refreshed in [snap_a, snap_a_sub, snap_b, snap_alias] {
        refreshed.write_gen = gen1;
        assert!(
            cache
                .pin_and_lookup_resolved(&refreshed, &obligation, |_| true)
                .expect("post-write lookup")
                .is_none(),
            "post-write lookups must miss for every sharing lease and subview"
        );
    }
}

#[test]
fn r1_axis_09_live_sibling_granule_retained_safely_on_free_and_recycle() {
    let u32_repr = representation("u32").expect("u32 repr");
    let cache = ValidatedIndexCache::new();
    let phys_block = 7001u64;
    let lease_g0_old = SlabLeaseId::new(41).unwrap();
    let lease_g1_sib = SlabLeaseId::new(42).unwrap();
    let lease_g0_new = SlabLeaseId::new(43).unwrap();
    let gen0 = cache.current_write_gen(phys_block);
    let obligation = ResolvedObligation::IndexBounds {
        bound: 16,
        absent_sentinel: None,
    };

    let snap_g0_old = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: phys_block,
            slab_lease: Some(lease_g0_old),
            byte_offset: 0,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen: gen0,
    };
    let snap_g1_sib = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: phys_block,
            slab_lease: Some(lease_g1_sib),
            byte_offset: 65536,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen: gen0,
    };
    let snap_g0_new = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: phys_block,
            slab_lease: Some(lease_g0_new),
            byte_offset: 0,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen: gen0,
    };

    // Validate & shadow both granules in the same physical PoolBlock.
    let (_c0, g0, _) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_g0_old),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 2, 3]),
        )
        .expect("validate g0_old");
    cache.record_host_shadow(snap_g0_old.clone(), Arc::from(&[0u8; 16][..]));
    drop(g0);

    let (_cs, g_sib_pin, _) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_g1_sib),
            obligation.clone(),
            HostObligationData::Indices(&[4, 5, 6, 7]),
        )
        .expect("validate g1_sib");
    cache.record_host_shadow(snap_g1_sib.clone(), Arc::from(&[4u8; 16][..]));

    // Free granule 0 while live sibling granule 1 STILL holds an active pin on `phys_block`.
    // `evict_slab_lease(lease_g0_old)` must succeed and drop ONLY granule 0, leaving
    // `phys_block`'s write_gen, active pin, and sibling granule 1 completely intact.
    cache.evict_slab_lease(lease_g0_old);
    assert_eq!(cache.current_write_gen(phys_block), gen0);
    assert_eq!(cache.active_pins(phys_block), 1);
    assert!(cache.host_shadow(&snap_g0_old).is_none());
    assert!(cache.host_shadow(&snap_g1_sib).is_some());

    // Recycle granule 0 under fresh lease_g0_new with OOB data -> misses & rejects.
    let err = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_g0_new),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 99, 3]),
        )
        .err()
        .expect("recycled granule 0 with OOB data must reject");
    assert!(matches!(
        err,
        CertError::Validation(CertValidationError::IndexOutOfBounds { value: 99, bound: 16, .. })
    ));

    // Validate granule 0 under fresh lease_g0_new with valid data -> misses, caches alongside sibling.
    let (_c_new, g_new, hit_new) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_g0_new),
            obligation.clone(),
            HostObligationData::Indices(&[8, 9, 10, 11]),
        )
        .expect("validate g0_new");
    assert!(!hit_new);
    drop(g_new);

    // Live sibling granule 1 MUST still warm-hit and retain its shadow and pin.
    let (_cs_hit, g_sib_hit, hit_sib) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_g1_sib),
            obligation,
            HostObligationData::Indices(&[4, 5, 6, 7]),
        )
        .expect("warm hit g1_sib");
    assert!(hit_sib, "live sibling granule must stay warm across peer free + recycle");
    assert!(cache.host_shadow(&snap_g1_sib).is_some());
    drop((g_sib_hit, g_sib_pin));
}

#[test]
fn r1_axis_09_move_and_adopt_preserve_and_separate_lease_identity() {
    let u32_repr = representation("u32").expect("u32 repr");
    let cache = ValidatedIndexCache::new();
    let src_block = 8001u64;
    let dst_block = 8002u64;
    let lease_src = SlabLeaseId::new(51).unwrap();
    let lease_stale_dst = SlabLeaseId::new(50).unwrap();
    let lease_adopted = SlabLeaseId::new(52).unwrap();
    let obligation = ResolvedObligation::IndexBounds {
        bound: 16,
        absent_sentinel: None,
    };

    // 1. Seed a stale cert on destination granule (dst_block, offset=0, lease_stale_dst).
    let dst_gen = cache.current_write_gen(dst_block);
    let snap_stale_dst = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: dst_block,
            slab_lease: Some(lease_stale_dst),
            byte_offset: 0,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen: dst_gen,
    };
    let (_c, g, _) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_stale_dst),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 2, 3]),
        )
        .expect("seed stale dst");
    cache.record_host_shadow(snap_stale_dst.clone(), Arc::from(&[0u8; 16][..]));
    drop(g);

    // 2. Source slab (src_block, offset=0, lease_src) is validated; moving/cloning its
    //    view geometry preserves `Some(lease_src)` cleanly and hits the cache.
    let src_gen = cache.current_write_gen(src_block);
    let snap_src = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: src_block,
            slab_lease: Some(lease_src),
            byte_offset: 0,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen: src_gen,
    };
    let (_c_src, g_src, hit_src) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_src),
            obligation.clone(),
            HostObligationData::Indices(&[2, 3, 4, 5]),
        )
        .expect("validate src");
    assert!(!hit_src);
    drop(g_src);

    let moved_view = snap_src.clone();
    assert_eq!(moved_view.geometry.slab_lease, Some(lease_src));
    let (_c_mv, g_mv, hit_mv) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&moved_view),
            obligation.clone(),
            HostObligationData::Indices(&[2, 3, 4, 5]),
        )
        .expect("moved view hits");
    assert!(hit_mv, "moving a view must preserve its typed slab_lease and hit");
    drop(g_mv);

    // 3. Adopting src -> dst installs a fresh monotonic lease_adopted > lease_stale_dst on
    //    (dst_block, offset=0). It must miss stale_dst, reject OOB data, and prune stale_dst
    //    when validated, while leaving src untouched if adoption rolls back before drop.
    let snap_adopted = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: dst_block,
            slab_lease: Some(lease_adopted),
            byte_offset: 0,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen: dst_gen,
    };
    assert!(cache.host_shadow(&snap_adopted).is_none());
    let err_oob = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_adopted),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 77, 3]),
        )
        .err()
        .expect("adopted destination lease must not reuse stale occupant's cert");
    assert!(matches!(
        err_oob,
        CertError::Validation(CertValidationError::IndexOutOfBounds { value: 77, bound: 16, .. })
    ));

    let (_c_ad, g_ad, hit_ad) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_adopted),
            obligation.clone(),
            HostObligationData::Indices(&[2, 3, 4, 5]),
        )
        .expect("validate adopted dst");
    assert!(!hit_ad);
    drop(g_ad);
    assert!(
        cache.host_shadow(&snap_stale_dst).is_none(),
        "validating fresh adopted lease on dst_block must prune superseded stale_dst shadow"
    );

    // If adoption rolls back before source SlabHold drops, source lease remains intact.
    let (_c_rb, g_rb, hit_rb) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap_src),
            obligation,
            HostObligationData::Indices(&[2, 3, 4, 5]),
        )
        .expect("rollback source lease remains valid");
    assert!(hit_rb);
    drop(g_rb);
}

#[test]
fn r1_axis_09_outstanding_fence_and_bounded_stale_entry_retirement() {
    let u32_repr = representation("u32").expect("u32 repr");
    let cache = ValidatedIndexCache::new();
    let phys_block = 9001u64;
    let obligation = ResolvedObligation::IndexBounds {
        bound: 16,
        absent_sentinel: None,
    };

    // 1. Validate lease1 and hand off its cert guard to an outstanding `ExecutionHazardPin`
    //    (simulating an in-flight device fence holding physical `phys_block` pinned).
    let lease1 = SlabLeaseId::new(100).unwrap();
    let live_gen = cache.current_write_gen(phys_block);
    let snap1 = InputGenSnapshot {
        geometry: ViewGeometryKey {
            allocation_id: phys_block,
            slab_lease: Some(lease1),
            byte_offset: 0,
            byte_len: 16,
            repr: u32_repr,
            shape: vec![4],
            strides: vec![1],
        },
        write_gen: live_gen,
    };
    let (_c1, guard1, hit1) = cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap1),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 2, 3]),
        )
        .expect("validate lease1");
    assert!(!hit1);
    cache.record_host_shadow(snap1.clone(), Arc::from(&[0u8; 16][..]));
    let outstanding_fence_pin = guard1.handoff_to_execution_hazard();
    assert_eq!(cache.active_pins(phys_block), 1);

    // While the outstanding fence pin is held, physical mutation/eviction is rejected fail-closed.
    assert!(matches!(
        cache.bump_write_gen(phys_block),
        Err(CertError::AllocationPinned { allocation_id, active_pins: 1 }) if allocation_id == phys_block
    ));
    assert!(matches!(
        cache.evict_allocation(phys_block),
        Err(CertError::AllocationPinned { allocation_id, active_pins: 1 }) if allocation_id == phys_block
    ));

    // Retiring lease1's stale cache entries while the physical pin is still held on `phys_block`
    // (e.g., sibling granule fence) drops lease1's entries without dropping the physical pin.
    cache.evict_slab_lease(lease1);
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.host_shadow_len(), 0);
    assert_eq!(cache.active_pins(phys_block), 1);

    // 2. Recycle the same (phys_block, offset=0) across 64 monotonic leases with host certs
    //    and host shadows. Stale entries are retired automatically to O(1) bounded memory.
    for raw in 101u64..165u64 {
        let lease = SlabLeaseId::new(raw).unwrap();
        let snap = InputGenSnapshot {
            geometry: ViewGeometryKey {
                allocation_id: phys_block,
                slab_lease: Some(lease),
                byte_offset: 0,
                byte_len: 16,
                repr: u32_repr,
                shape: vec![4],
                strides: vec![1],
            },
            write_gen: live_gen,
        };
        let (_c, g, hit) = cache
            .validate_or_lookup_host(
                std::slice::from_ref(&snap),
                obligation.clone(),
                HostObligationData::Indices(&[0, 1, 2, 3]),
            )
            .expect("validate recycled lease");
        assert!(!hit, "recycled lease {raw} must miss");
        cache.record_host_shadow(snap, Arc::from(&[0u8; 16][..]));
        drop(g);
        assert_eq!(
            cache.len(),
            1,
            "stale recycled lease certs must be retired (O(1) bounded)"
        );
        assert_eq!(
            cache.host_shadow_len(),
            1,
            "stale recycled lease host shadows must be retired (O(1) bounded)"
        );
    }

    // Releasing the outstanding fence pin drops active_pins back to 0, permitting physical writes.
    drop(outstanding_fence_pin);
    assert_eq!(cache.active_pins(phys_block), 0);
    cache.evict_slab_lease(SlabLeaseId::new(164).unwrap());
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.host_shadow_len(), 0);
    assert!(cache.bump_write_gen(phys_block).is_ok());
}

#[test]
fn r1_axis_09_mint_slab_lease_id_checked_overflow_fails_closed() {
    // 1. Normal monotonic sequence starting at 1.
    let counter = AtomicU64::new(1);
    assert_eq!(mint_slab_lease_id(&counter).get(), 1);
    assert_eq!(mint_slab_lease_id(&counter).get(), 2);
    assert_eq!(mint_slab_lease_id(&counter).get(), 3);
    assert_eq!(counter.load(Ordering::Relaxed), 4);

    // 2. Near-exhaustion boundary: u64::MAX - 1 succeeds once and parks counter at u64::MAX;
    //    subsequent mint panics fail-closed without wrapping to 0 or aliasing prior leases.
    let near_max = AtomicU64::new(u64::MAX - 1);
    assert_eq!(mint_slab_lease_id(&near_max).get(), u64::MAX - 1);
    assert_eq!(near_max.load(Ordering::Relaxed), u64::MAX);
    assert!(
        std::panic::catch_unwind(|| mint_slab_lease_id(&near_max)).is_err(),
        "exhausted slab lease counter at u64::MAX must panic fail-closed"
    );
    assert_eq!(
        near_max.load(Ordering::Relaxed),
        u64::MAX,
        "failed mint must never wrap counter to 0 or 1"
    );

    // 3. Corrupted zero counter must also fail closed rather than issuing a zero lease.
    let zero_counter = AtomicU64::new(0);
    assert!(
        std::panic::catch_unwind(|| mint_slab_lease_id(&zero_counter)).is_err(),
        "zero slab lease counter must fail closed"
    );
    assert_eq!(zero_counter.load(Ordering::Relaxed), 0);
}

// ---------------------------------------------------------------------------
// Axis 11: Mid-update capture failure (real resolve_cuda_graph_submission)
// ---------------------------------------------------------------------------

#[test]
fn r1_axis_11_mid_update_capture_failure_evicts_and_never_reuses() {
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct SyntheticCapture {
        generation: u64,
        slot0: u32,
        slot1: u32,
        corrupted_mid_update: bool,
    }

    let mut cached: Option<SyntheticCapture> = None;

    // 1. Cold capture -> RecordedAndLaunched (gen 1).
    let (obs1, mode1) = resolve_cuda_graph_submission(
        &mut cached,
        |_| unreachable!("no cached capture on cold step"),
        || {
            Ok((
                SyntheticCapture {
                    generation: 1,
                    slot0: 10,
                    slot1: 20,
                    corrupted_mid_update: false,
                },
                "captured_gen1",
            ))
        },
        || unreachable!("capture succeeded"),
    )
    .expect("cold capture");
    assert_eq!(mode1, StepExecutionMode::RecordedAndLaunched);
    assert_eq!(obs1, "captured_gen1");
    assert_eq!(cached.as_ref().map(|c| c.generation), Some(1));

    // 2. Control warm rebind & replay -> UpdatedAndReplayed (gen 1 retained).
    let (obs2, mode2) = resolve_cuda_graph_submission(
        &mut cached,
        |cap| {
            assert!(!cap.corrupted_mid_update, "must never replay a corrupted capture");
            cap.slot0 = 11;
            cap.slot1 = 21;
            Ok(Some("replayed_gen1"))
        },
        || unreachable!("warm replay succeeded"),
        || unreachable!("warm replay succeeded"),
    )
    .expect("warm replay");
    assert_eq!(mode2, StepExecutionMode::UpdatedAndReplayed);
    assert_eq!(obs2, "replayed_gen1");
    assert_eq!(cached.as_ref().map(|c| (c.generation, c.slot0, c.slot1)), Some((1, 11, 21)));

    // 3. Fault injection: mid-update pre-issue failure (slot0 mutated, slot1 update fails).
    //    State machine MUST evict the partially-mutated gen 1 and cold-recapture gen 2.
    let mut recaptured = false;
    let (obs3, mode3) = resolve_cuda_graph_submission(
        &mut cached,
        |cap| {
            cap.slot0 = 99;
            cap.corrupted_mid_update = true;
            Err(CudaGraphSubmitError::PreIssue("slot1 cuGraphExecKernelNodeSetParams failed".into()))
        },
        || {
            recaptured = true;
            Ok((
                SyntheticCapture {
                    generation: 2,
                    slot0: 99,
                    slot1: 100,
                    corrupted_mid_update: false,
                },
                "recaptured_gen2",
            ))
        },
        || unreachable!("recapture succeeded"),
    )
    .expect("mid-update pre-issue fault must evict and cold-recapture");
    assert!(recaptured, "mid-update failure must trigger cold recapture");
    assert_eq!(mode3, StepExecutionMode::RecordedAndLaunched);
    assert_eq!(obs3, "recaptured_gen2");
    assert_eq!(
        cached,
        Some(SyntheticCapture {
            generation: 2,
            slot0: 99,
            slot1: 100,
            corrupted_mid_update: false,
        }),
        "corrupted gen 1 must be evicted and replaced with clean gen 2"
    );

    // 4. Fault injection: mid-update pre-issue failure + recapture unavailable -> clean Fallback
    //    with cached slot evicted (`None`).
    let mut fallback_ran = false;
    let (obs4, mode4) = resolve_cuda_graph_submission(
        &mut cached,
        |cap| {
            cap.corrupted_mid_update = true;
            Err(CudaGraphSubmitError::PreIssue("mid-update patch failed".into()))
        },
        || Err(CudaGraphSubmitError::PreIssue("capture disabled".into())),
        || {
            fallback_ran = true;
            Ok("direct_fallback")
        },
    )
    .expect("pre-issue mid-update + capture unavailable must fall back cleanly");
    assert!(fallback_ran);
    assert_eq!(mode4, StepExecutionMode::Fallback);
    assert_eq!(obs4, "direct_fallback");
    assert!(cached.is_none(), "corrupted capture must stay evicted after fallback");

    // 5. Fault injection: post-issue uncertain failure -> MUST evict cache, MUST NOT recapture,
    //    MUST NOT fall back (zero duplicate submission).
    cached = Some(SyntheticCapture {
        generation: 3,
        slot0: 1,
        slot1: 2,
        corrupted_mid_update: false,
    });
    let mut recapture_called = false;
    let mut fallback_called = false;
    let err_post = resolve_cuda_graph_submission::<_, ()>(
        &mut cached,
        |_| Err(CudaGraphSubmitError::PostIssueUncertain("stream fault during launch".into())),
        || {
            recapture_called = true;
            unreachable!("must not recapture after PostIssueUncertain")
        },
        || {
            fallback_called = true;
            unreachable!("must not fall back after PostIssueUncertain")
        },
    )
    .err()
    .expect("PostIssueUncertain must fail closed");
    assert!(matches!(err_post, StepGraphError::DispatchFailed(_)));
    assert!(cached.is_none(), "PostIssueUncertain must evict cached capture");
    assert!(!recapture_called);
    assert!(!fallback_called);

    // 6. Fault injection: Unfenced failure -> MUST evict cache, MUST NOT recapture or fall back.
    cached = Some(SyntheticCapture {
        generation: 4,
        slot0: 1,
        slot1: 2,
        corrupted_mid_update: false,
    });
    let err_unfenced = resolve_cuda_graph_submission::<_, ()>(
        &mut cached,
        |_| Err(CudaGraphSubmitError::Unfenced("completion fence lost".into())),
        || unreachable!("must not recapture after Unfenced"),
        || unreachable!("must not fall back after Unfenced"),
    )
    .err()
    .expect("Unfenced must fail closed");
    assert!(matches!(err_unfenced, StepGraphError::Unfenced(_)));
    assert!(cached.is_none(), "Unfenced must evict cached capture");
}

// ===========================================================================
// Live-Device Cold-vs-Reuse Tests (gated behind `#[ignore]` for `mrig` runs)
// ===========================================================================

#[test]
#[ignore = "opens real device; run via mrig"]
fn r1_live_axis_01_02_03_05_device_formation_and_numerical_parity() {
    let device = open_isolated_cpu_device();
    let device_spec = device.device_spec();
    let mut spec = StagedBindings::default();
    spec.known_dims.insert("N".into(), 4);
    let precision = PrecisionContract::Exact;
    let options = ScheduleProgramOptions::for_device(&device_spec).with_precision(precision.clone());

    let src_a = r#"
fn r1_live_src<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 1.0f32;
    }
}
fn r1_live_src_sibling<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 20.0f32;
    }
}
"#;
    let src_b = r#"
fn r1_live_src<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 2.0f32;
    }
}
"#;

    // Axis 1: cold compile -> warm hit -> mutated source bytes cold recompile + parity.
    let cold_a = form_for_device_with_options(
        &device,
        src_a,
        "r1_live_src",
        &spec,
        precision.clone(),
        &device_spec,
        &options,
    )
    .expect("cold src_a");
    let c1 = device.programs_formed().compiles;
    assert_eq!(c1, 1);

    let warm_a = form_for_device_with_options(
        &device,
        src_a,
        "r1_live_src",
        &spec,
        precision.clone(),
        &device_spec,
        &options,
    )
    .expect("warm src_a");
    assert_eq!(device.programs_formed().compiles, c1);
    assert_eq!(cold_a.artifact_identity(), warm_a.artifact_identity());

    let cold_b = form_for_device_with_options(
        &device,
        src_b,
        "r1_live_src",
        &spec,
        precision.clone(),
        &device_spec,
        &options,
    )
    .expect("cold src_b");
    assert_eq!(device.programs_formed().compiles, c1 + 1);
    assert_ne!(cold_a.artifact_identity(), cold_b.artifact_identity());

    // Axis 2: sibling entry in same module cold-compiles and produces distinct output.
    let cold_sib = form_for_device_with_options(
        &device,
        src_a,
        "r1_live_src_sibling",
        &spec,
        precision,
        &device_spec,
        &options,
    )
    .expect("cold sibling");
    assert_eq!(device.programs_formed().compiles, c1 + 2);

    let input = [10.0f32, 20.0, 30.0, 40.0];
    assert_eq!(run_unary_f32(&device, &warm_a, &input), vec![11.0, 21.0, 31.0, 41.0]);
    assert_eq!(run_unary_f32(&device, &cold_b, &input), vec![12.0, 22.0, 32.0, 42.0]);
    assert_eq!(run_unary_f32(&device, &cold_sib, &input), vec![30.0, 40.0, 50.0, 60.0]);

    // Axis 3: precision bound mutation on live selection returns updated PrecisionContract.
    let target = ObservableTarget::scoped(1, Some(&ObservableTarget::result(0)));
    let p_scoped = PrecisionContract::try_per_observable(
        PrecisionBound::Exact,
        [(target, vec![PrecisionBound::relative_rms(0.002).unwrap()])],
    )
    .unwrap();
    let opts_scoped =
        ScheduleProgramOptions::for_device(&device_spec).with_precision(p_scoped.clone());
    let formed_scoped = form_for_device_with_options(
        &device,
        src_a,
        "r1_live_src",
        &spec,
        p_scoped.clone(),
        &device_spec,
        &opts_scoped,
    )
    .expect("form scoped precision");
    assert_ne!(
        formed_scoped.prepared().precision(),
        cold_a.prepared().precision(),
        "live scoped precision mutation must not reuse Exact precision contract"
    );

    // Axis 5: mismatched DeviceSpec fails closed on live opening.
    let wrong_spec = offline_cuda_spec();
    let wrong_opts =
        ScheduleProgramOptions::for_device(&wrong_spec).with_precision(PrecisionContract::Exact);
    let err = form_for_device_with_options(
        &device,
        src_a,
        "r1_live_src",
        &spec,
        PrecisionContract::Exact,
        &wrong_spec,
        &wrong_opts,
    )
    .err()
    .expect("mismatched DeviceSpec must fail closed");
    assert!(matches!(err, CompilationError::Schedule(ScheduleError::InvalidOption { .. })));
}

#[test]
#[ignore = "opens real device; run via mrig"]
fn r1_live_axis_07_step_plan_compat_digest_rejects_mismatched_graph() {
    let device = open_isolated_cpu_device();
    let charges = Charges::tally(&device);

    let make_graph = |scratch_bytes: u64| {
        let mut b = ComposedStepGraphBuilder::new();
        b.add_scratch_slot(ScratchSlotSpec {
            id: ScratchSlotId(0),
            byte_len: scratch_bytes,
            align_bytes: 256,
            geometry: ViewGeometryKey {
                allocation_id: 0,
                slab_lease: None,
                byte_offset: 0,
                byte_len: scratch_bytes,
                repr: representation("u32").expect("u32 repr"),
                shape: vec![(scratch_bytes / 4) as usize],
                strides: vec![1],
            },
        })
        .unwrap();
        b.add_node(StepLaunchNode {
            id: StepNodeId(0),
            name: "k0".into(),
            device: DeviceId(0),
            predecessors: vec![],
            pdl_eligible: false,
            kind: StepNodeKind::KernelLaunch {
                scratch_reads: vec![],
                scratch_writes: vec![],
                external_writes: vec![],
                cascade_groups: vec![],
                cert_inputs: vec![],
                lease_transitions: vec![],
                indirect_grid: None,
            },
            workload: NodeWorkloadMetrics::default(),
        })
        .unwrap();
        b.finalize().unwrap()
    };

    let g1 = make_graph(256);
    let g2 = make_graph(512);
    let producer = StableEntryId::from_step_digest(g1.graph_compat_digest().0);
    let mut plan = CompiledStepPlan::compile_with_charges(
        g1.clone(),
        Arc::clone(&device),
        producer,
        charges.clone(),
    );
    let no_failures = HashMap::new();

    let run = plan
        .rebind_and_revalidate(Some(&g1), BindingGenerations::new(1), &no_failures, None)
        .expect("matching graph revalidates");
    assert_eq!(plan.revalidate_epoch(), 1);
    drop(run);

    let err = plan
        .rebind_and_revalidate(Some(&g2), BindingGenerations::new(2), &no_failures, None)
        .err()
        .expect("mismatched compat digest must fail closed");
    assert!(matches!(err, StepGraphError::TopologyMismatch { .. }));
    assert_eq!(plan.revalidate_epoch(), 1, "rejected rebind must not advance epoch");

    let mut cold_plan = CompiledStepPlan::compile_with_charges(
        g2.clone(),
        device,
        StableEntryId::from_step_digest(g2.graph_compat_digest().0),
        charges,
    );
    let cold_run = cold_plan
        .rebind_and_revalidate(Some(&g2), BindingGenerations::new(2), &no_failures, None)
        .expect("cold-rebuilt plan accepts g2");
    drop(cold_run);
}

#[test]
#[ignore = "opens real device; run via mrig"]
fn r1_live_axis_08_compiled_table_membership_rejects_forged_store_entries() {
    let raw_store = Arc::new(FaultInjectingStore::default());
    let store = Arc::new(ProgramStore::new(raw_store.clone()));

    let src = r#"
fn r1_table_member_kernel_unique<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 7.0f32;
    }
}
"#;
    let mut spec = StagedBindings::default();
    spec.known_dims.insert("N".into(), 2);

    // 1. Cold compile populates ProgramStore under SEISMIC_CPU_BIN_NAMESPACE.
    {
        let cold_dev = open_cpu_device(Arc::clone(&store));
        let formed =
            form_for_device(&cold_dev, src, "r1_table_member_kernel_unique", &spec, PrecisionContract::Exact)
                .expect("cold compile");
        assert_eq!(cold_dev.programs_formed().compiles, 1);
        drop(formed);
    }

    // 2. Positive control: fresh opening loads verified binary from ProgramStore (0 compiles).
    {
        let warm_dev = open_cpu_device(Arc::clone(&store));
        let formed =
            form_for_device(&warm_dev, src, "r1_table_member_kernel_unique", &spec, PrecisionContract::Exact)
                .expect("warm store load");
        assert_eq!(warm_dev.programs_formed().compiles, 0);
        assert_eq!(warm_dev.programs_formed().programs, 1);
        drop(formed);
    }

    let entries = raw_store.entries_in(SEISMIC_CPU_BIN_NAMESPACE);
    let (ptr_key, ptr_bytes) = entries
        .iter()
        .find(|(_, v)| {
            std::str::from_utf8(v)
                .ok()
                .is_some_and(|s| s.contains('[') && s.contains("r1_table_member_kernel_unique"))
        })
        .expect("ProgramStore must hold a pointer entry with JSON compiled table")
        .clone();
    let ptr_text = std::str::from_utf8(&ptr_bytes).expect("utf8 pointer");
    let (artifact_hex, rest) = ptr_text.split_once(' ').expect("artifact key");
    let (digest_hex, json_table) = rest.split_once(' ').expect("digest + table");
    let artifact_key = ArtifactKey::parse(artifact_hex).expect("parse artifact key");
    assert!(raw_store.contains(SEISMIC_CPU_BIN_NAMESPACE, &artifact_key));

    let table_mutations = [
        (
            "phantom_sibling",
            format!(
                "{artifact_hex} {digest_hex} {}",
                json_table.replacen(']', r#",{"symbol":"phantom_sibling","group_size":null,"constants":[]}]"#, 1)
            ),
        ),
        ("omitted_entry", format!("{artifact_hex} {digest_hex} []")),
        (
            "duplicated_entry",
            format!(
                "{artifact_hex} {digest_hex} [{},{}]",
                json_table.trim_start_matches('[').trim_end_matches(']'),
                json_table.trim_start_matches('[').trim_end_matches(']'),
            ),
        ),
        (
            "renamed_symbol",
            format!(
                "{artifact_hex} {digest_hex} {}",
                json_table.replace("r1_table_member_kernel_unique", "forged_symbol")
            ),
        ),
    ];

    for (label, forged_ptr) in table_mutations {
        raw_store.overwrite(SEISMIC_CPU_BIN_NAMESPACE, &ptr_key, forged_ptr.as_bytes());
        {
            let dev = open_cpu_device(Arc::clone(&store));
            let formed =
                form_for_device(&dev, src, "r1_table_member_kernel_unique", &spec, PrecisionContract::Exact)
                    .expect("forged table must fall back to cold compile");
            let stats = dev.programs_formed();
            assert_eq!(stats.compiles, 1, "forged table ({label}) must cold-recompile");
            assert_eq!(stats.load_misses, 0, "forged table ({label}) rejected before dlopen");
            assert_eq!(run_unary_f32(&dev, &formed, &[5.0, 6.0]), vec![12.0, 13.0]);
            drop(formed);
        }
        {
            let repaired_dev = open_cpu_device(Arc::clone(&store));
            let formed =
                form_for_device(&repaired_dev, src, "r1_table_member_kernel_unique", &spec, PrecisionContract::Exact)
                    .expect("repaired load");
            assert_eq!(repaired_dev.programs_formed().compiles, 0, "repaired store after ({label})");
            drop(formed);
        }
    }

    // Re-read the live pointer after `table_mutations` repaired it: cold CPU
    // recompiles on Linux embed a fresh temp-file/build-id in the ELF, so
    // `Pointer::publish` legitimately updates `ptr_key` to a newer
    // content-addressed artifact key than the pre-mutation one.
    let current_ptr_bytes = raw_store
        .get(SEISMIC_CPU_BIN_NAMESPACE, &ptr_key)
        .expect("repaired pointer entry");
    let current_ptr_text = std::str::from_utf8(&current_ptr_bytes).expect("utf8 repaired pointer");
    let (current_artifact_hex, _) = current_ptr_text
        .split_once(' ')
        .expect("current artifact key");
    let current_artifact_key =
        ArtifactKey::parse(current_artifact_hex).expect("parse current artifact key");

    // Corrupting stored artifact bytes fails digest check before dlopen and cold-recompiles.
    let mut corrupted_blob = raw_store
        .get(SEISMIC_CPU_BIN_NAMESPACE, &current_artifact_key)
        .expect("artifact blob");
    corrupted_blob[0] ^= 0xff;
    raw_store.overwrite(
        SEISMIC_CPU_BIN_NAMESPACE,
        &current_artifact_key,
        &corrupted_blob,
    );
    {
        let dev = open_cpu_device(Arc::clone(&store));
        let formed =
            form_for_device(&dev, src, "r1_table_member_kernel_unique", &spec, PrecisionContract::Exact)
                .expect("corrupted blob must cold recompile");
        assert_eq!(dev.programs_formed().compiles, 1);
        assert_eq!(dev.programs_formed().load_misses, 0);
        drop(formed);
    }
}

#[test]
#[ignore = "opens real device; run via mrig"]
fn r1_live_axis_09_same_backing_fresh_allocation_incarnation_misses_index_cache() {
    let device = open_isolated_cpu_device();
    let charges = Charges::tally(&device);
    let u32_repr = representation("u32").expect("u32 repr");
    let f32_repr = representation("f32").expect("f32 repr");
    let dev_cache = device_index_cache(&device);
    let standalone_cache = ValidatedIndexCache::new();
    let obligation = ResolvedObligation::IndexBounds {
        bound: 16,
        absent_sentinel: None,
    };

    // Real Index<M> consumer kernel to exercise production write + validation + dispatch.
    const GATHER_SRC: &str = r#"
fn r1_live_axis_09_gather<dim N, dim M>(
    src: &[M] f32,
    idx: &[N] Index<M>,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        out[i] = src[idx[i]];
    }
}
"#;
    let mut gather_spec = StagedBindings::default();
    gather_spec.known_dims.insert("N".into(), 4);
    gather_spec.known_dims.insert("M".into(), 16);
    let formed_gather = form_for_device(
        &device,
        GATHER_SRC,
        "r1_live_axis_09_gather",
        &gather_spec,
        PrecisionContract::Exact,
    )
    .expect("form gather kernel");

    let src_vals: Vec<f32> = (0..16).map(|i| (i as f32) * 10.0).collect();
    let src_bytes: Vec<u8> = src_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let src = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[16], &src_bytes).expect("upload src"),
    );
    let out = Arc::new(TensorInner::zeros(&charges, f32_repr, &[4]).expect("alloc out"));

    let run_gather = |idx_tensor: &Arc<TensorInner>| -> Result<Vec<f32>, DispatchError> {
        let args = DispatchArgs {
            params: vec![
                ("N", BoundArg::Dim(4)),
                ("M", BoundArg::Dim(16)),
                (
                    "src",
                    BoundArg::Tensor {
                        tensor: &src,
                        cert: None,
                        mutable: false,
                    },
                ),
                (
                    "idx",
                    BoundArg::Tensor {
                        tensor: idx_tensor,
                        cert: None,
                        mutable: false,
                    },
                ),
                (
                    "out",
                    BoundArg::Tensor {
                        tensor: &out,
                        cert: None,
                        mutable: true,
                    },
                ),
            ],
            outputs: Vec::new(),
        };
        enqueue_formed(&device, &formed_gather, &args)?.wait()?;
        let raw = out.read_to_host().expect("read out");
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };

    // Two-granule PoolBlock: slot1 and sibling slot_sib share ONE physical PoolBlock
    // (`allocation_id`) while slot1 is freed and recycled into slot2.
    let pool = Pool::open(
        &PoolCharges::one(&charges),
        Contract::DeviceOnly,
        BLOCK_ALIGNMENT,
        2 * BLOCK_ALIGNMENT,
    )
    .expect("open 2-granule pool");
    let slabs = SlabStore::in_pool(
        &charges,
        &pool,
        SlabGeometry {
            rows_per_slab: 1,
            logical_rows: 2,
            capacity: 2,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(u32_repr, vec![4], 0)],
        },
        &[],
    )
    .expect("open slab store");

    let slot1 = slabs.add_slab(SlabFill::Zeroed).expect("alloc slab 1");
    let slot_sib = slabs.add_slab(SlabFill::Zeroed).expect("alloc sibling slab");
    let t_sib = Arc::new(
        slabs
            .slab_region(slot_sib, 0)
            .expect("slab_region sib")
            .expect("backed sib")
            .reshape(&[4])
            .expect("reshape sib"),
    );
    let sib_bytes: Vec<u8> = [4u32, 5, 6, 7].iter().flat_map(|v| v.to_le_bytes()).collect();
    t_sib.write_from_host(&sib_bytes).expect("write sibling indices");
    let geom_sib = tensor_geometry(&t_sib);

    let logical = slabs.logical_region(0).expect("logical_region 0");
    let logical_geom_before = tensor_geometry(&logical);
    assert!(logical_geom_before.slab_lease.is_some());

    let (addr1, host_ptr1, geom1) = {
        let t1 = Arc::new(
            slabs
                .slab_region(slot1, 0)
                .expect("slab_region 1")
                .expect("backed slab 1")
                .reshape(&[4])
                .expect("reshape t1"),
        );
        let valid_bytes: Vec<u8> = [0u32, 1, 2, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
        t1.write_from_host(&valid_bytes).expect("write valid indices to t1");

        let addr1 = t1.device_address();
        let host_ptr1 = t1.host_address().map(|p| p.as_ptr() as usize);
        let geom1 = tensor_geometry(&t1);
        assert_eq!(
            geom1.allocation_id, geom_sib.allocation_id,
            "sibling granules in the same PoolBlock must share physical allocation_id"
        );
        assert!(geom1.slab_lease.is_some());
        assert_ne!(geom1.slab_lease, geom_sib.slab_lease);

        // Same-lease subview preserves both physical allocation_id and typed slab_lease.
        let sub1 = t1.slice_leading(0, 2).expect("slice_leading t1");
        let geom_sub1 = tensor_geometry(&sub1);
        assert_eq!(geom_sub1.allocation_id, geom1.allocation_id);
        assert_eq!(geom_sub1.slab_lease, geom1.slab_lease);

        // Production dispatch warms device_index_cache for t1 and t_sib.
        assert_eq!(run_gather(&t1).expect("cold gather t1"), vec![0.0, 10.0, 20.0, 30.0]);
        reset_host_readback_count();
        assert_eq!(run_gather(&t1).expect("warm gather t1"), vec![0.0, 10.0, 20.0, 30.0]);
        assert_eq!(
            thread_host_readback_count(),
            0,
            "warm reuse of same slab lease must hit device_index_cache with zero readbacks"
        );
        assert_eq!(run_gather(&t_sib).expect("cold gather t_sib"), vec![40.0, 50.0, 60.0, 70.0]);

        // Also seed standalone_cache at a fixed write_gen to isolate lease discrimination
        // from write_gen bumps.
        let snap1 = InputGenSnapshot {
            geometry: geom1.clone(),
            write_gen: standalone_cache.current_write_gen(geom1.allocation_id),
        };
        let (_c, guard, hit) = standalone_cache
            .validate_or_lookup_host(
                std::slice::from_ref(&snap1),
                obligation.clone(),
                HostObligationData::Indices(&[0, 1, 2, 3]),
            )
            .expect("validate t1 in standalone_cache");
        assert!(!hit, "cold validate t1");
        drop(guard);
        let (_c2, guard2, hit2) = standalone_cache
            .validate_or_lookup_host(
                std::slice::from_ref(&snap1),
                obligation.clone(),
                HostObligationData::Indices(&[0, 1, 2, 3]),
            )
            .expect("warm reuse t1 in standalone_cache");
        assert!(hit2, "control t1 must hit production ValidatedIndexCache");
        drop(guard2);
        (addr1, host_ptr1, geom1)
    };

    let dev_gen_before_free = dev_cache.current_write_gen(geom1.allocation_id);
    assert!(
        slabs.free_slab(slot1).expect("free slab 1"),
        "slab 1 must return its granule to the pool"
    );

    // Live sibling granule must remain warm-cached after slot1 frees and retires its lease.
    assert_eq!(dev_cache.current_write_gen(geom1.allocation_id), dev_gen_before_free);
    reset_host_readback_count();
    assert_eq!(run_gather(&t_sib).expect("sibling warm gather after peer free"), vec![40.0, 50.0, 60.0, 70.0]);
    assert_eq!(
        thread_host_readback_count(),
        0,
        "live sibling granule must stay warm-cached when peer granule frees"
    );

    let slot2 = slabs.add_slab(SlabFill::Zeroed).expect("alloc slab 2");
    let t2 = Arc::new(
        slabs
            .slab_region(slot2, 0)
            .expect("slab_region 2")
            .expect("backed slab 2")
            .reshape(&[4])
            .expect("reshape t2"),
    );
    let addr2 = t2.device_address();
    let host_ptr2 = t2.host_address().map(|p| p.as_ptr() as usize);
    let geom2 = tensor_geometry(&t2);

    // Prove identical physical backing buffer/pointer reuse AND preserved physical allocation_id
    // with a distinct monotonic typed slab_lease.
    assert_ne!(addr1, 0, "device_address must be non-null");
    assert_eq!(
        addr1, addr2,
        "pool must reuse the identical physical backing address after free"
    );
    assert_eq!(
        host_ptr1, host_ptr2,
        "reallocated slab must reuse the identical host backing pointer"
    );
    assert_eq!(geom1.byte_offset, geom2.byte_offset);
    assert_eq!(geom1.byte_len, geom2.byte_len);
    assert_eq!(
        geom1.allocation_id, geom2.allocation_id,
        "reused physical PoolBlock must preserve its physical allocation_id"
    );
    assert!(geom2.slab_lease.is_some());
    assert_ne!(
        geom1.slab_lease, geom2.slab_lease,
        "reused physical backing must receive a distinct monotonic typed slab_lease"
    );

    // Logical table remap must preserve table allocation_id while rotating slab_lease.
    let logical_geom_after = tensor_geometry(&logical);
    assert_eq!(logical_geom_before.allocation_id, logical_geom_after.allocation_id);
    assert_ne!(
        logical_geom_before.slab_lease, logical_geom_after.slab_lease,
        "logical slab table remap must rotate typed slab_lease"
    );

    // Even at the IDENTICAL write_gen (no write_gen bump!), stale valid indices replaced by
    // OOB data on recycled lease geom2 MUST miss ValidatedIndexCache and REJECT OOB data.
    let snap2 = InputGenSnapshot {
        geometry: geom2.clone(),
        write_gen: standalone_cache.current_write_gen(geom2.allocation_id),
    };
    let oob_err = standalone_cache
        .validate_or_lookup_host(
            std::slice::from_ref(&snap2),
            obligation.clone(),
            HostObligationData::Indices(&[0, 1, 99, 3]),
        )
        .err()
        .expect("recycled slab lease with OOB data must miss and fail closed at identical write_gen");
    assert!(matches!(
        oob_err,
        CertError::Validation(CertValidationError::IndexOutOfBounds {
            index: 2,
            value: 99,
            bound: 16,
        })
    ));

    // Production write + validation + dispatch path: overwrite recycled t2 with OOB data and
    // verify real `enqueue_formed` rejects it fail-closed before execution.
    let oob_bytes: Vec<u8> = [0u32, 1, 99, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
    t2.write_from_host(&oob_bytes).expect("write OOB indices to t2");
    let dispatch_err = run_gather(&t2)
        .err()
        .expect("production dispatch on recycled slab with OOB indices must fail closed");
    assert!(
        matches!(
            dispatch_err,
            DispatchError::CertValidation {
                error: CertValidationError::IndexOutOfBounds {
                    index: 2,
                    value: 99,
                    bound: 16,
                },
                ..
            }
        ),
        "expected CertValidation::IndexOutOfBounds on recycled slab dispatch, got {dispatch_err:?}"
    );

    // Replacing t2 with valid indices succeeds and produces exact numerical parity.
    let valid2_bytes: Vec<u8> = [8u32, 9, 10, 11].iter().flat_map(|v| v.to_le_bytes()).collect();
    t2.write_from_host(&valid2_bytes).expect("write valid indices to t2");
    assert_eq!(run_gather(&t2).expect("gather valid t2"), vec![80.0, 90.0, 100.0, 110.0]);
    let _ = ObligationKey::from_resolved(&obligation);
}

#[test]
#[ignore = "opens real device; run via mrig"]
fn r1_live_axis_10_distinct_load_handle_separates_openings_and_plans() {
    let shared_store = Arc::new(ProgramStore::new(Arc::new(MemoryStore::default())));
    let src = r#"
fn r1_distinct_load_handle_kernel<dim N>(x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = x[i] + 4.0f32;
    }
}
"#;
    let mut spec = StagedBindings::default();
    spec.known_dims.insert("N".into(), 2);

    let dev_a = open_cpu_device(Arc::clone(&shared_store));
    let formed_a1 =
        form_for_device(&dev_a, src, "r1_distinct_load_handle_kernel", &spec, PrecisionContract::Exact)
            .expect("form on opening A");
    assert_eq!(dev_a.programs_formed().compiles, 1);
    let formed_a2 =
        form_for_device(&dev_a, src, "r1_distinct_load_handle_kernel", &spec, PrecisionContract::Exact)
            .expect("reuse on opening A");
    assert_eq!(dev_a.programs_formed().compiles, 1);
    assert_eq!(formed_a1.artifact_identity(), formed_a2.artifact_identity());
    drop(formed_a1);
    drop(formed_a2);
    drop(dev_a);

    let dev_b = open_cpu_device(Arc::clone(&shared_store));
    let formed_b =
        form_for_device(&dev_b, src, "r1_distinct_load_handle_kernel", &spec, PrecisionContract::Exact)
            .expect("form on opening B");
    assert_eq!(dev_b.programs_formed().programs, 1, "distinct opening performs its own load");
    assert_eq!(dev_b.programs_formed().compiles, 0, "verified store serves distinct opening");
    assert_eq!(run_unary_f32(&dev_b, &formed_b, &[1.0, 2.0]), vec![5.0, 6.0]);

    let dev_c = open_cpu_device(Arc::clone(&shared_store));
    assert!(!Arc::ptr_eq(&dev_b, &dev_c));

    let mut b = ComposedStepGraphBuilder::new();
    b.add_node(StepLaunchNode {
        id: StepNodeId(0),
        name: "k0".into(),
        device: DeviceId(0),
        predecessors: vec![],
        pdl_eligible: false,
        kind: StepNodeKind::KernelLaunch {
            scratch_reads: vec![],
            scratch_writes: vec![],
            external_writes: vec![],
            cascade_groups: vec![],
            cert_inputs: vec![],
            lease_transitions: vec![],
            indirect_grid: None,
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .unwrap();
    let graph = b.finalize().unwrap();
    let producer = StableEntryId::from_step_digest(graph.graph_compat_digest().0);

    let mut plan_b = CompiledStepPlan::compile_with_charges(
        graph.clone(),
        Arc::clone(&dev_b),
        producer,
        Charges::tally(&dev_b),
    );
    let mut plan_c = CompiledStepPlan::compile_with_charges(
        graph,
        Arc::clone(&dev_c),
        producer,
        Charges::tally(&dev_c),
    );
    assert_ne!(plan_b.plan_id(), plan_c.plan_id());

    let no_failures = HashMap::new();
    let run_from_b = plan_b
        .rebind_and_revalidate(None, BindingGenerations::new(1), &no_failures, None)
        .expect("revalidate plan_b");
    let cross_plan_err = plan_c
        .execute_revalidated(run_from_b, HashMap::new(), None)
        .err()
        .expect("plan_c must reject a RevalidatedStepRun owned by plan_b");
    assert!(matches!(cross_plan_err, StepGraphError::RevalidatedRunMismatch { .. }));
}
