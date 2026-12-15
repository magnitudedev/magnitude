//! Stage 1 — Lane D: ExecutableManifest, Single Fingerprint & Unified
//! Cold / Cache / Replay Bind Validator Acceptance Suite.
//!
//! Verifies:
//! 1. Strict separation of `compile_equiv_digest`, `graph_compat_digest`,
//!    `fingerprint`, and live allocation generation certificates.
//! 2. Fail-closed enforcement of every `ProofObligation` (`ExtentAtMost`,
//!    `DimEqual` on independent pre-union ABI witnesses, `AlignedOrigin`,
//!    `AlignedStride` including two distinct tensors with identical alignment
//!    requirements, `DecodedWeightFitsF16`, `NoAlias`) and `BindRequirement`.
//! 3. Identical manifest validation across cold compile, cache hit, and
//!    `CompiledStepPlan` graph replay.
//! 4. Multi-entry region per-entry-instance `known_dims` preservation keyed
//!    into `compile_equiv_digest` with zero cross-entry leakage.

use std::collections::HashMap;
use std::sync::Arc;

use seismic_lang::ids::StableEntryId;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry::{representation, BackendName};
use seismic_lang::program::{DeviceId, StagedBindings};
use seismic_loop_ir::{StorageId, SymExpr, TensorId, ValId};
use seismic_operand::BindRequirement;
use seismic_schedule::TensorBindRequirement;
use seismic_runtime::api::device::DeviceInner;
use seismic_runtime::api::tensor::TensorInner;
use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
use seismic_runtime::compile_cache::{
    compute_artifact_fingerprint, compute_compile_equiv_digest,
    compute_graph_compat_digest,
};
use seismic_runtime::devices::Devices;
use seismic_runtime::memory::Charges;
use seismic_runtime::execution::dispatch::{
    validate_manifest_obligations, BoundManifestScalars, BoundManifestTensors,
    ExecutableManifest, OriginLaunchManifest,
};
use seismic_runtime::execution::step_graph::builder::ScopedRegionKnownDims;
use seismic_runtime::execution::{
    compile_for_device, device_index_cache, enqueue_formed, form_for_device,
    prepare_launch, BindingGenerations, BoundArg, CompiledStepPlan,
    ComposedStepGraphBuilder, DispatchArgs, NodeWorkloadMetrics,
    RegionEntrySourceSpec, ScalarArg, StepLaunchNode, StepNodeAction, StepNodeId, StepNodeKind,
};
use seismic_schedule::planning::region_compose::ProofObligation;
use seismic_schedule::planning::{EntryResourceEstimate, OpBarrierFlags, ParallelDomainSummary};
use seismic_schedule::ScheduleProgramOptions;

const RESIDUAL_SOURCE: &str =
    include_str!("../../../engine/kernels/computations/residual.seismic");

fn open_cpu_device() -> (Arc<DeviceInner>, Charges) {
    let devices = Devices::discover(&[]).expect("discover devices");
    let store = Arc::new(ProgramStore::new(Arc::new(MemoryStore::default())));
    let device = devices
        .open_backend_with(
            BackendName::Cpu,
            DeviceOptions {
                artifacts: Some(store),
                graph_cost: None,
            },
        )
        .expect("open CPU backend");
    let charges = Charges::tally(&device);
    (device, charges)
}

fn alloc_f32_tensor(charges: &Charges, extents: &[u64], values: &[f32]) -> Arc<TensorInner> {
    let f32_repr = representation("f32").expect("f32 repr");
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Arc::new(TensorInner::from_host(charges, f32_repr, extents, &bytes).expect("f32 tensor"))
}

fn alloc_u32_tensor(charges: &Charges, extents: &[u64], values: &[u32]) -> Arc<TensorInner> {
    let u32_repr = representation("u32").expect("u32 repr");
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Arc::new(TensorInner::from_host(charges, u32_repr, extents, &bytes).expect("u32 tensor"))
}

/// Construct a 1-block (32-element) `q8_0` quantized tensor (`[1, 32]`) with an
/// explicit IEEE-754 binary16 scale bit pattern and uniform int8 code value.
fn alloc_q8_0_tensor(charges: &Charges, scale_f16_bits: u16, code: i8) -> Arc<TensorInner> {
    let q8_repr = representation("gguf_q8_0").expect("gguf_q8_0 repr");
    // GGML q8_0 block layout: 2-byte IEEE-754 F16 scale + 32 x i8 codes = 34 bytes.
    let mut bytes = Vec::with_capacity(34);
    bytes.extend_from_slice(&scale_f16_bits.to_le_bytes());
    bytes.extend(std::iter::repeat_n(code as u8, 32));
    Arc::new(TensorInner::from_host(charges, q8_repr, &[1, 32], &bytes).expect("q8_0 tensor"))
}

fn dummy_entry_id(byte: u8) -> StableEntryId {
    let raw = [byte; 32];
    let encoded = postcard::to_stdvec(&raw).expect("encode StableEntryId");
    postcard::from_bytes(&encoded).expect("decode StableEntryId")
}

fn empty_manifest(
    proof_obligations: Vec<ProofObligation>,
    bind_requirements: Vec<TensorBindRequirement>,
) -> ExecutableManifest {
    ExecutableManifest {
        fingerprint: [0u8; 32],
        compile_equiv_digest: [0u8; 32],
        graph_compat_digest: [0u8; 32],
        proof_obligations,
        bind_requirements,
        origin_manifests: Vec::new(),
    }
}

fn post_norm_bindings() -> StagedBindings {
    let mut spec = StagedBindings::default();
    spec.reprs
        .insert("NW".into(), representation("f32").expect("f32"));
    spec
}

#[test]
fn distinct_compile_equiv_graph_compat_fingerprint_and_live_certs() {
    let (device, _charges) = open_cpu_device();
    let device_spec = device.device_spec().as_ref();
    let spec_a = post_norm_bindings();
    let mut spec_b = post_norm_bindings();
    spec_b.known_dims.insert("D".into(), 64);

    // Cold compile + cache hit must yield identical manifest and digests.
    let cold = compile_for_device(
        RESIDUAL_SOURCE,
        "post_norm_residual",
        &spec_a,
        PrecisionContract::Exact,
        device_spec,
    )
    .expect("cold compile post_norm_residual");
    let cached = compile_for_device(
        RESIDUAL_SOURCE,
        "post_norm_residual",
        &spec_a,
        PrecisionContract::Exact,
        device_spec,
    )
    .expect("cached compile post_norm_residual");

    let m_cold = cold
        .dispatch_layout()
        .manifest
        .as_ref()
        .expect("cold DispatchLayout must carry ExecutableManifest");
    let m_cached = cached
        .dispatch_layout()
        .manifest
        .as_ref()
        .expect("cached DispatchLayout must carry ExecutableManifest");
    assert_eq!(m_cold, m_cached, "cold and cached manifests must match");
    assert!(
        !m_cold.origin_manifests.is_empty(),
        "origin_manifests must record realized launches"
    );

    // Three digests must be strictly distinct from one another.
    assert_ne!(
        m_cold.compile_equiv_digest, m_cold.graph_compat_digest,
        "compile_equiv_digest and graph_compat_digest must be distinct"
    );
    assert_ne!(
        m_cold.fingerprint, m_cold.compile_equiv_digest,
        "fingerprint must combine more than compile_equiv_digest alone"
    );
    assert_ne!(
        m_cold.fingerprint, m_cold.graph_compat_digest,
        "fingerprint must combine more than graph_compat_digest alone"
    );

    // Changing known_dims changes compile_equiv_digest and fingerprint.
    let with_known = compile_for_device(
        RESIDUAL_SOURCE,
        "post_norm_residual",
        &spec_b,
        PrecisionContract::Exact,
        device_spec,
    )
    .expect("compile post_norm_residual with known_dims");
    let m_known = with_known
        .dispatch_layout()
        .manifest
        .as_ref()
        .expect("manifest present");
    assert_ne!(
        m_cold.compile_equiv_digest, m_known.compile_equiv_digest,
        "known_dims must alter compile_equiv_digest"
    );
    assert_ne!(
        m_cold.fingerprint, m_known.fingerprint,
        "known_dims must alter artifact fingerprint"
    );

    // Changing static DispatchLayout topology/patch slots changes graph_compat_digest
    // and fingerprint WITHOUT altering compile_equiv_digest.
    let layout = cold.dispatch_layout();
    let alt_graph_compat = compute_graph_compat_digest(
        &layout.step_ops,
        cold.artifact().step_graph().edges(),
        &layout.tensor_params,
        &layout.scalar_params,
        &layout.explicit_dim_params,
        &layout.elided_dim_vals,
        &layout.all_tensor_extents,
        &layout.slab_rows_words,
        &layout.param_words,
        layout.buffer_count + 1,
        layout.word_count,
        layout.scratch_workspace.as_ref(),
        &layout.dedicated_scratch_buffers,
        layout.check_status_ordinal,
        &layout.launches,
    )
    .expect("compute alt graph_compat_digest");
    assert_ne!(
        m_cold.graph_compat_digest, alt_graph_compat,
        "changing buffer_count patch slot must alter graph_compat_digest"
    );
    let alt_fp = compute_artifact_fingerprint(
        m_cold.compile_equiv_digest,
        alt_graph_compat,
        &m_cold.origin_manifests,
    );
    assert_ne!(m_cold.fingerprint, alt_fp);

    // Changing realized origin_manifests changes fingerprint while leaving both
    // compile_equiv_digest and graph_compat_digest unchanged.
    let mut alt_origins = m_cold.origin_manifests.clone();
    alt_origins.push(OriginLaunchManifest {
        origin: "extra_origin".to_owned(),
        chosen_recipe: "alt_recipe".to_owned(),
        rejected_reasons: vec!["smem_exceeded".to_owned()],
        realized_kernels: vec![0],
        smem_bytes: 1024,
        barrier_count: seismic_schedule::planner::EventDemand::Exact(2),
        ..Default::default()
    });
    let alt_origin_fp = compute_artifact_fingerprint(
        m_cold.compile_equiv_digest,
        m_cold.graph_compat_digest,
        &alt_origins,
    );
    assert_ne!(m_cold.fingerprint, alt_origin_fp);

    // Live allocation generation changes (certificates) NEVER alter manifest digests.
    let (_device, charges) = open_cpu_device();
    let t1 = alloc_f32_tensor(&charges, &[4], &[1.0; 4]);
    let t2 = alloc_f32_tensor(&charges, &[4], &[2.0; 4]);
    assert!(!t1.shares_allocation(&t2));
    let recompiled = compile_for_device(
        RESIDUAL_SOURCE,
        "post_norm_residual",
        &spec_a,
        PrecisionContract::Exact,
        device_spec,
    )
    .expect("recompile");
    assert_eq!(
        recompiled
            .dispatch_layout()
            .manifest
            .as_ref()
            .unwrap()
            .fingerprint,
        m_cold.fingerprint,
        "live allocations must never affect manifest digests"
    );
}

#[test]
fn fail_closed_extent_at_most_and_dim_equal_pre_union_witnesses() {
    let cache = seismic_runtime::execution::ValidatedIndexCache::new();

    let m_lhs = ValId(0);
    let m_rhs = ValId(1);
    let t0 = TensorId(0);
    let t1 = TensorId(1);

    let manifest = empty_manifest(
        vec![
            ProofObligation::ExtentAtMost {
                origin: "attention_kv::w_cap".into(),
                expr: SymExpr::Param(m_lhs),
                max_cap: 128,
            },
            // Independent pre-union ABI witnesses: M vs M' (NOT tautological M == M).
            ProofObligation::DimEqual {
                origin: "region::m_match_param".into(),
                lhs: SymExpr::Param(m_lhs),
                rhs: SymExpr::Param(m_rhs),
            },
            ProofObligation::DimEqual {
                origin: "region::m_match_extent".into(),
                lhs: SymExpr::Extent {
                    tensor: t0,
                    axis: 0,
                },
                rhs: SymExpr::Extent {
                    tensor: t1,
                    axis: 0,
                },
            },
            ProofObligation::ExtentAtMost {
                origin: "attention_kv::decode".into(),
                expr: SymExpr::Add(
                    Box::new(SymExpr::Mul(Box::new(SymExpr::Const(2)), Box::new(SymExpr::Param(ValId(13))))),
                    Box::new(SymExpr::Param(ValId(14))),
                ),
                max_cap: 128,
            },
        ],
        vec![],
    );

    let empty_tensors = BoundManifestTensors {
        by_tensor_id: HashMap::new(),
        by_storage_id: HashMap::new(),
        planes_by_tensor_id: HashMap::new(),
        ordinal_by_tensor_id: HashMap::new(),
    };

    // Case 1: M = 7 == M' = 7, W = 128 <= 128 -> PASS.
    let val_ok = HashMap::from([(m_lhs, 7i64), (m_rhs, 7i64), (ValId(13), 32), (ValId(14), 64)]);
    let ext_ok = HashMap::from([((t0, 0), 7i64), ((t1, 0), 7i64)]);
    validate_manifest_obligations(
        &manifest,
        &empty_tensors,
        &BoundManifestScalars {
            val_env: &val_ok,
            tensor_extents_env: &ext_ok,
        },
        &cache,
    )
    .expect("matching M=7 == M'=7 and W=128 <= 128 must pass");

    // Case 2: M = 7 != M' = 8 (pre-union DimEqual param mismatch) -> FAIL CLOSED.
    let mut val_mismatch = val_ok.clone();
    val_mismatch.insert(m_rhs, 8);
    let err = validate_manifest_obligations(
        &manifest,
        &empty_tensors,
        &BoundManifestScalars {
            val_env: &val_mismatch,
            tensor_extents_env: &ext_ok,
        },
        &cache,
    )
    .expect_err("DimEqual must fail closed when M=7 != M'=8");
    let msg = err.to_string();
    assert!(
        msg.contains("DimEqual") && msg.contains("7") && msg.contains("8"),
        "expected DimEqual 7 != 8 error, got: {msg}"
    );

    // Case 3: Extent(t0, 0) = 7 != Extent(t1, 0) = 8 -> FAIL CLOSED.
    let ext_mismatch = HashMap::from([((t0, 0), 7i64), ((t1, 0), 8i64)]);
    let err = validate_manifest_obligations(
        &manifest,
        &empty_tensors,
        &BoundManifestScalars {
            val_env: &val_ok,
            tensor_extents_env: &ext_mismatch,
        },
        &cache,
    )
    .expect_err("DimEqual on independent tensor extents 7 != 8 must fail closed");
    assert!(err.to_string().contains("DimEqual"));

    // Case 4: ExtentAtMost violated (M = 129 > 128) -> FAIL CLOSED.
    let mut val_over = val_ok.clone();
    val_over.insert(m_lhs, 129);
    val_over.insert(m_rhs, 129);
    let err = validate_manifest_obligations(
        &manifest,
        &empty_tensors,
        &BoundManifestScalars {
            val_env: &val_over,
            tensor_extents_env: &ext_ok,
        },
        &cache,
    )
    .expect_err("ExtentAtMost must fail closed when 129 > 128");
    assert!(err.to_string().contains("ExtentAtMost"));

    // The launch binds P and S, never a synthetic "W" or formatted expression.
    let check_width = |env: &HashMap<ValId, i64>| {
        validate_manifest_obligations(
            &manifest,
            &empty_tensors,
            &BoundManifestScalars { val_env: env, tensor_extents_env: &ext_ok },
            &cache,
        )
    };
    let mut wider = val_ok;
    wider.insert(ValId(14), 65);
    let err = check_width(&wider).expect_err("2P + S above cap");
    assert!(err.to_string().contains("ExtentAtMost"));
    wider.remove(&ValId(14));
    check_width(&wider).expect_err("missing S");
}

#[test]
fn fail_closed_aligned_origin_and_two_distinct_tensors_aligned_stride() {
    let (device, charges) = open_cpu_device();
    let cache = device_index_cache(&device);

    let t0_id = TensorId(0);
    let t1_id = TensorId(1);

    // Aligned 2x4 f32 tensors: row stride = 4 * 4 = 16 bytes (multiple of 16).
    let aligned_a = alloc_f32_tensor(&charges, &[2, 4], &[1.0; 8]);
    let aligned_b = alloc_f32_tensor(&charges, &[2, 4], &[2.0; 8]);
    // Misaligned 2x3 f32 tensor: row stride = 3 * 4 = 12 bytes (NOT multiple of 16).
    let misaligned_stride = alloc_f32_tensor(&charges, &[2, 3], &[3.0; 6]);
    // Unaligned origin subview: byte_offset = 4 (1 f32 element into a [8] buffer).
    let base_1d = alloc_f32_tensor(&charges, &[8], &[0.0; 8]);
    let unaligned_origin = Arc::new(base_1d.slice_leading(1, 5).expect("slice at +4 bytes"));

    let empty_val = HashMap::new();
    let empty_ext = HashMap::new();
    let scalars = BoundManifestScalars {
        val_env: &empty_val,
        tensor_extents_env: &empty_ext,
    };

    // Two distinct tensors T0 and T1 BOTH requiring 16-byte AlignedStride on axis 0
    // (must NEVER be collapsed into a single requirement!).
    let stride_manifest = empty_manifest(
        vec![
            ProofObligation::AlignedStride {
                origin: "op::t0::plane0".into(),
                tensor: t0_id,
                axis: 0,
                align_bytes: 16,
            },
            ProofObligation::AlignedStride {
                origin: "op::t1::plane0".into(),
                tensor: t1_id,
                axis: 0,
                align_bytes: 16,
            },
        ],
        vec![],
    );

    // Both T0 and T1 aligned -> PASS.
    let mut bt_ok = BoundManifestTensors {
        by_tensor_id: HashMap::from([(t0_id, &aligned_a), (t1_id, &aligned_b)]),
        by_storage_id: HashMap::new(),
        planes_by_tensor_id: HashMap::from([
            (t0_id, vec![&aligned_a]),
            (t1_id, vec![&aligned_b]),
        ]),
        ordinal_by_tensor_id: HashMap::from([(t0_id, 0), (t1_id, 1)]),
    };
    validate_manifest_obligations(&stride_manifest, &bt_ok, &scalars, &cache)
        .expect("both T0 and T1 with 16-byte aligned row strides must pass");

    // Plane 1 belongs to the requested tensor. Neither its primary plane
    // nor another tensor's auxiliary plane can discharge this requirement.
    let auxiliary = empty_manifest(vec![], vec![TensorBindRequirement {
        tensor: t1_id,
        requirement: BindRequirement::AlignedStride { plane_index: 1, align_bytes: 16 },
    }]);
    bt_ok.planes_by_tensor_id.get_mut(&t0_id).unwrap().push(&aligned_a);
    let missing = validate_manifest_obligations(&auxiliary, &bt_ok, &scalars, &cache)
        .expect_err("T0's aligned auxiliary cannot stand in for missing T1 plane 1");
    assert!(missing.to_string().contains("plane 1"));
    bt_ok.planes_by_tensor_id.get_mut(&t1_id).unwrap().push(&misaligned_stride);
    let misaligned = validate_manifest_obligations(&auxiliary, &bt_ok, &scalars, &cache)
        .expect_err("the aligned primary cannot prove auxiliary alignment");
    assert!(misaligned.to_string().contains("AlignedStride"));
    let shifted_aux = Arc::new(unaligned_origin.reshape(&[1, 4]).unwrap());
    bt_ok.planes_by_tensor_id.get_mut(&t1_id).unwrap()[1] = &shifted_aux;
    let shifted = validate_manifest_obligations(&auxiliary, &bt_ok, &scalars, &cache)
        .expect_err("a 16-byte row pitch cannot authorize the auxiliary's +4 byte origin");
    assert!(shifted.to_string().contains("AlignedOrigin"));
    bt_ok.planes_by_tensor_id.get_mut(&t0_id).unwrap()[1] = &misaligned_stride;
    bt_ok.planes_by_tensor_id.get_mut(&t1_id).unwrap()[1] = &aligned_b;
    validate_manifest_obligations(&auxiliary, &bt_ok, &scalars, &cache)
        .expect("T0's unrelated auxiliary imposes no condition on T1");

    // T0 aligned, T1 misaligned (12-byte stride) -> FAIL CLOSED on T1!
    let bt_bad_t1 = BoundManifestTensors {
        by_tensor_id: HashMap::from([(t0_id, &aligned_a), (t1_id, &misaligned_stride)]),
        by_storage_id: HashMap::new(),
        planes_by_tensor_id: HashMap::from([
            (t0_id, vec![&aligned_a]),
            (t1_id, vec![&misaligned_stride]),
        ]),
        ordinal_by_tensor_id: HashMap::from([(t0_id, 0), (t1_id, 1)]),
    };
    let err = validate_manifest_obligations(&stride_manifest, &bt_bad_t1, &scalars, &cache)
        .expect_err("T1 misaligned stride must fail closed even when T0 is aligned");
    assert!(
        err.to_string().contains("AlignedStride") && err.to_string().contains("t1"),
        "expected AlignedStride failure on t1, got: {err}"
    );

    // T0 misaligned, T1 aligned -> FAIL CLOSED on T0!
    let bt_bad_t0 = BoundManifestTensors {
        by_tensor_id: HashMap::from([(t0_id, &misaligned_stride), (t1_id, &aligned_b)]),
        by_storage_id: HashMap::new(),
        planes_by_tensor_id: HashMap::from([
            (t0_id, vec![&misaligned_stride]),
            (t1_id, vec![&aligned_b]),
        ]),
        ordinal_by_tensor_id: HashMap::from([(t0_id, 0), (t1_id, 1)]),
    };
    let err = validate_manifest_obligations(&stride_manifest, &bt_bad_t0, &scalars, &cache)
        .expect_err("T0 misaligned stride must fail closed even when T1 is aligned");
    assert!(
        err.to_string().contains("AlignedStride") && err.to_string().contains("t0"),
        "expected AlignedStride failure on t0, got: {err}"
    );

    // AlignedOrigin: aligned passes, +4 byte offset fails closed for 16-byte alignment.
    let origin_manifest = empty_manifest(
        vec![ProofObligation::AlignedOrigin {
            origin: "op::origin_16b".into(),
            tensor: t0_id,
            align_bytes: 16,
        }],
        vec![],
    );
    validate_manifest_obligations(
        &origin_manifest,
        &BoundManifestTensors {
            by_tensor_id: HashMap::from([(t0_id, &aligned_a)]),
            by_storage_id: HashMap::new(),
            planes_by_tensor_id: HashMap::new(),
            ordinal_by_tensor_id: HashMap::from([(t0_id, 0)]),
        },
        &scalars,
        &cache,
    )
    .expect("0-offset tensor must satisfy 16-byte AlignedOrigin");

    let err = validate_manifest_obligations(
        &origin_manifest,
        &BoundManifestTensors {
            by_tensor_id: HashMap::from([(t0_id, &unaligned_origin)]),
            by_storage_id: HashMap::new(),
            planes_by_tensor_id: HashMap::new(),
            ordinal_by_tensor_id: HashMap::from([(t0_id, 0)]),
        },
        &scalars,
        &cache,
    )
    .expect_err("+4 byte subview must fail closed on 16-byte AlignedOrigin");
    assert!(err.to_string().contains("AlignedOrigin"));
}

#[test]
fn fail_closed_decoded_weight_fits_f16_and_no_alias() {
    let (device, charges) = open_cpu_device();
    let cache = device_index_cache(&device);

    let empty_val = HashMap::new();
    let empty_ext = HashMap::new();
    let scalars = BoundManifestScalars {
        val_env: &empty_val,
        tensor_extents_env: &empty_ext,
    };

    // 1. DecodedWeightFitsF16: safe q8_0 passes, overflowing q8_0 fails closed.
    //    0x3c00 = 1.0_f16; 0x63d0 = 1000.0_f16 (1000 * 127 = 127_000 > 65504).
    let w_tid = TensorId(0);
    let safe_q8 = alloc_q8_0_tensor(&charges, 0x3c00, 127);
    let overflow_q8 = alloc_q8_0_tensor(&charges, 0x63d0, 127);

    let f16_manifest = empty_manifest(
        vec![ProofObligation::DecodedWeightFitsF16 {
            origin: "project_rows::weight".into(),
            tensor: w_tid,
        }],
        vec![TensorBindRequirement {
            tensor: w_tid,
            requirement: BindRequirement::DecodedWeightFitsF16,
        }],
    );

    validate_manifest_obligations(
        &f16_manifest,
        &BoundManifestTensors {
            by_tensor_id: HashMap::from([(w_tid, &safe_q8)]),
            by_storage_id: HashMap::new(),
            planes_by_tensor_id: HashMap::new(),
            ordinal_by_tensor_id: HashMap::from([(w_tid, 0)]),
        },
        &scalars,
        &cache,
    )
    .expect("safe q8_0 weight within F16 range must pass DecodedWeightFitsF16");

    let err = validate_manifest_obligations(
        &f16_manifest,
        &BoundManifestTensors {
            by_tensor_id: HashMap::from([(w_tid, &overflow_q8)]),
            by_storage_id: HashMap::new(),
            planes_by_tensor_id: HashMap::new(),
            ordinal_by_tensor_id: HashMap::from([(w_tid, 0)]),
        },
        &scalars,
        &cache,
    )
    .expect_err("overflowing q8_0 weight (>65504) must fail closed on DecodedWeightFitsF16");
    assert!(err.to_string().contains("DecodedWeightFitsF16"));

    // 2. NoAlias: distinct allocations pass, disjoint subviews pass, overlapping
    //    subviews of the same allocation fail closed, identical StorageId fails closed.
    let base = alloc_f32_tensor(&charges, &[16], &[1.0; 16]);
    let distinct = alloc_f32_tensor(&charges, &[16], &[2.0; 16]);
    let sub_lo = Arc::new(base.slice_leading(0, 8).expect("lo subview"));
    let sub_hi = Arc::new(base.slice_leading(8, 16).expect("hi subview"));
    let sub_overlap = Arc::new(base.slice_leading(4, 12).expect("overlap subview"));

    let no_alias_manifest = empty_manifest(
        vec![ProofObligation::NoAlias {
            origin: "op::no_alias_ab".into(),
            a: StorageId(0),
            b: StorageId(1),
        }],
        vec![],
    );

    // Distinct allocations -> PASS.
    validate_manifest_obligations(
        &no_alias_manifest,
        &BoundManifestTensors {
            by_tensor_id: HashMap::new(),
            by_storage_id: HashMap::from([
                (StorageId(0), vec![&base]),
                (StorageId(1), vec![&distinct]),
            ]),
            planes_by_tensor_id: HashMap::new(),
            ordinal_by_tensor_id: HashMap::new(),
        },
        &scalars,
        &cache,
    )
    .expect("distinct allocations must satisfy NoAlias");

    // Disjoint byte ranges in the same allocation -> PASS.
    validate_manifest_obligations(
        &no_alias_manifest,
        &BoundManifestTensors {
            by_tensor_id: HashMap::new(),
            by_storage_id: HashMap::from([
                (StorageId(0), vec![&sub_lo]),
                (StorageId(1), vec![&sub_hi]),
            ]),
            planes_by_tensor_id: HashMap::new(),
            ordinal_by_tensor_id: HashMap::new(),
        },
        &scalars,
        &cache,
    )
    .expect("disjoint subviews of same allocation must satisfy NoAlias");

    // Overlapping byte ranges in the same allocation -> FAIL CLOSED.
    let err = validate_manifest_obligations(
        &no_alias_manifest,
        &BoundManifestTensors {
            by_tensor_id: HashMap::new(),
            by_storage_id: HashMap::from([
                (StorageId(0), vec![&sub_lo]),
                (StorageId(1), vec![&sub_overlap]),
            ]),
            planes_by_tensor_id: HashMap::new(),
            ordinal_by_tensor_id: HashMap::new(),
        },
        &scalars,
        &cache,
    )
    .expect_err("overlapping subviews must fail closed on NoAlias");
    assert!(
        err.to_string().contains("op::no_alias_ab"),
        "expected NoAlias failure citing origin, got: {err}"
    );
}

#[test]
fn cold_cache_and_replay_paths_enforce_manifest_identically() {
    let (device, charges) = open_cpu_device();
    let spec = post_norm_bindings();

    // 1. Cold compile + form + direct bind/enqueue.
    let formed_cold = form_for_device(
        &device,
        RESIDUAL_SOURCE,
        "post_norm_residual",
        &spec,
        PrecisionContract::Exact,
    )
    .expect("cold form post_norm_residual");
    let m_cold = formed_cold
        .prepared()
        .dispatch_layout()
        .manifest
        .as_ref()
        .expect("formed cold kernel must carry ExecutableManifest");

    // 2. Cache hit compile + form.
    let formed_cached = form_for_device(
        &device,
        RESIDUAL_SOURCE,
        "post_norm_residual",
        &spec,
        PrecisionContract::Exact,
    )
    .expect("cached form post_norm_residual");
    let m_cached = formed_cached
        .prepared()
        .dispatch_layout()
        .manifest
        .as_ref()
        .expect("formed cached kernel must carry ExecutableManifest");
    assert_eq!(m_cold.fingerprint, m_cached.fingerprint);

    let (m, o, d) = (3usize, 2usize, 8usize);
    let residual = alloc_f32_tensor(&charges, &[m as u64, d as u64], &vec![1.0f32; m * d]);
    let projected = alloc_f32_tensor(&charges, &[o as u64, d as u64], &vec![0.5f32; o * d]);
    let norm = alloc_f32_tensor(&charges, &[d as u64], &vec![1.0f32; d]);
    let out_rows = alloc_u32_tensor(&charges, &[o as u64], &[2, 0]);
    let out = alloc_f32_tensor(&charges, &[o as u64, d as u64], &vec![0.0f32; o * d]);

    let make_args = || DispatchArgs {
        params: vec![
            (
                "residual",
                BoundArg::Tensor {
                    tensor: &residual,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "projected",
                BoundArg::Tensor {
                    tensor: &projected,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "norm",
                BoundArg::Tensor {
                    tensor: &norm,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "out_rows",
                BoundArg::Tensor {
                    tensor: &out_rows,
                    cert: None,
                    mutable: false,
                },
            ),
            ("eps", BoundArg::Scalar(ScalarArg::F32(1e-5))),
            ("scale", BoundArg::Scalar(ScalarArg::F32(1.0))),
            (
                "out",
                BoundArg::Tensor {
                    tensor: &out,
                    cert: None,
                    mutable: true,
                },
            ),
        ],
        outputs: vec![],
    };

    // Cold & cached direct prepare/enqueue both run unified manifest validation.
    prepare_launch(&device, &formed_cold, &make_args(), None)
        .expect("cold prepare_launch must pass");
    enqueue_formed(&device, &formed_cached, &make_args())
        .expect("cached enqueue_formed must pass")
        .wait()
        .expect("wait cached enqueue");

    // 3. Step graph execution + replay through CompiledStepPlan.
    let mut b = ComposedStepGraphBuilder::new();
    let n0 = StepNodeId(0);
    b.add_node(StepLaunchNode {
        id: n0,
        name: "post_norm_residual".into(),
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
    .expect("add node");
    let graph = b.finalize().expect("build step graph");
    let mut plan = CompiledStepPlan::compile_with_charges(
        graph,
        Arc::clone(&device),
        dummy_entry_id(1),
        charges,
    );
    let no_failures: HashMap<StepNodeId, String> = HashMap::new();

    for expected_replay in 1u64..=2 {
        let run = plan
            .rebind_and_revalidate(
                None,
                BindingGenerations::new(expected_replay),
                &no_failures,
                None,
            )
            .expect("rebind_and_revalidate must succeed");
        let mut actions = HashMap::new();
        actions.insert(
            n0,
            StepNodeAction::FormedKernel {
                formed: &formed_cached,
                args: make_args(),
                indirect_count_tensor: None,
            },
        );
        let receipt = plan
            .execute_revalidated(run, actions, None)
            .expect("step graph execute/replay must validate manifest and succeed");
        assert_eq!(receipt.execution_index, expected_replay);
    }
}

#[test]
fn multi_entry_region_preserves_per_entry_known_dims_without_cross_entry_leakage() {
    let make_entry = |dims: &[(&str, u32)]| -> RegionEntrySourceSpec {
        let mut bindings = StagedBindings::default();
        for &(k, v) in dims {
            bindings.known_dims.insert(k.to_owned(), v);
        }
        RegionEntrySourceSpec {
            source: "",
            entry_name: "entry".into(),
            bindings,
            precision: PrecisionContract::default_fidelity_margin(),
            port_wires: vec![],
            barrier_flags: OpBarrierFlags::default(),
            shared_input_key: None,
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        }
    };

    // Region A: entry 0 has W=128, G=4; entry 1 has no known_dims.
    let entries_a = vec![make_entry(&[("W", 128), ("G", 4)]), make_entry(&[])];
    let scoped_a = ScopedRegionKnownDims::from_region_entries(&entries_a, &[0, 1]);
    assert_eq!(scoped_a.known_dim_for_entry(0, "W"), Some(128));
    assert_eq!(scoped_a.known_dim_for_entry(0, "G"), Some(4));
    assert_eq!(
        scoped_a.known_dim_for_entry(1, "W"),
        None,
        "entry 0's W must NEVER leak onto entry 1"
    );
    assert_eq!(
        scoped_a.known_dim_for_entry(1, "G"),
        None,
        "entry 0's G must NEVER leak onto entry 1"
    );

    // Region B: entry 0 has W=128, G=4; entry 1 has its own W=64.
    let entries_b = vec![
        make_entry(&[("W", 128), ("G", 4)]),
        make_entry(&[("W", 64)]),
    ];
    let scoped_b = ScopedRegionKnownDims::from_region_entries(&entries_b, &[0, 1]);
    assert_eq!(scoped_b.known_dim_for_entry(0, "W"), Some(128));
    assert_eq!(scoped_b.known_dim_for_entry(1, "W"), Some(64));

    // Region C: swapped — entry 0 has none; entry 1 has W=128, G=4.
    let entries_c = vec![make_entry(&[]), make_entry(&[("W", 128), ("G", 4)])];
    let scoped_c = ScopedRegionKnownDims::from_region_entries(&entries_c, &[0, 1]);
    assert_eq!(scoped_c.known_dim_for_entry(0, "W"), None);
    assert_eq!(scoped_c.known_dim_for_entry(1, "W"), Some(128));

    // All three per-entry known_dims configs MUST produce distinct compile_equiv_digests.
    let (device, _charges) = open_cpu_device();
    let device_spec = device.device_spec().as_ref();
    let options = ScheduleProgramOptions::for_device(device_spec);
    let precision = PrecisionContract::default_fidelity_margin();
    let wiring = [0x42u8; 32];

    let d_a = compute_compile_equiv_digest(
        wiring,
        &scoped_a.per_entry,
        &[],
        &[],
        &precision,
        device_spec,
        64,
        &options,
    )
    .expect("digest A");
    let d_b = compute_compile_equiv_digest(
        wiring,
        &scoped_b.per_entry,
        &[],
        &[],
        &precision,
        device_spec,
        64,
        &options,
    )
    .expect("digest B");
    let d_c = compute_compile_equiv_digest(
        wiring,
        &scoped_c.per_entry,
        &[],
        &[],
        &precision,
        device_spec,
        64,
        &options,
    )
    .expect("digest C");
    let d_empty = compute_compile_equiv_digest(
        wiring,
        &[],
        &[],
        &[],
        &precision,
        device_spec,
        64,
        &options,
    )
    .expect("digest empty");

    assert_ne!(
        d_a, d_empty,
        "per-entry known_dims must enter compile_equiv_digest"
    );
    assert_ne!(d_a, d_b, "entry 1's W=64 must distinguish digest B from A");
    assert_ne!(
        d_a, d_c,
        "entry 0 vs entry 1 scoping must distinguish digest A from C"
    );
    assert_ne!(d_b, d_c);
}

#[test]
fn lfm3_scratch_intermediate_no_alias_and_alignment_bind_cleanly_while_external_no_alias_stays_strict()
{
    use seismic_runtime::execution::step_graph::builder::{
        build_formed_regions_for_device, FormedRegionCompileCache, RegionEntrySourceSpec,
    };
    use seismic_runtime::execution::{prepare_launch, RowRegime, ScalarArg};
    use seismic_schedule::planning::{EntryResourceEstimate, OpBarrierFlags, ParallelDomainSummary};

    const SHORT_CONV_SRC: &str =
        include_str!("../../../engine/kernels/computations/short_conv.seismic");
    const ATTENTION_SRC: &str =
        include_str!("../../../engine/kernels/computations/attention.seismic");

    let (device, charges) = open_cpu_device();
    let f32_id = representation("f32").expect("f32");
    let f16_id = representation("f16").expect("f16");

    // 1. Real LFM3 `short_conv_project` (has internal `TensorRole::Scratch` `x_norm: [M, H] A`
    //    fed into 3 contractions `b_weight`, `c_weight`, `x_weight` -> `out`).
    let mut sc_bindings = StagedBindings::default();
    for ty in ["A", "NW", "BW", "CW", "XW"] {
        sc_bindings.reprs.insert(ty.into(), f32_id);
    }
    for opt in ["b_scale", "c_scale", "x_scale"] {
        sc_bindings.optional_ports.insert(opt.into(), false);
    }

    // 1a. Single-entry path: form + prepare_launch.
    let formed_single = form_for_device(
        &device,
        SHORT_CONV_SRC,
        "short_conv_project",
        &sc_bindings,
        PrecisionContract::Exact,
    )
    .expect("form_for_device short_conv_project");

    // 1b. Composed-region path (same pipeline as `TargetProgram`): build + form + prepare_launch.
    let mut region_cache = FormedRegionCompileCache::new();
    let sc_plan = build_formed_regions_for_device(
        &device,
        &[RegionEntrySourceSpec {
            source: SHORT_CONV_SRC,
            entry_name: "short_conv_project".into(),
            bindings: sc_bindings.clone(),
            precision: PrecisionContract::Exact,
            port_wires: vec![],
            barrier_flags: OpBarrierFlags::default(),
            shared_input_key: None,
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        }],
        RowRegime::Decode,
        1,
        &PrecisionContract::Exact,
        &mut region_cache,
    )
    .expect("build_formed_regions_for_device short_conv_project");
    assert_eq!(sc_plan.regions.len(), 1);
    let formed_region = &sc_plan.regions[0].formed;

    let (m, h, ch) = (1usize, 64usize, 64usize);
    let residual = alloc_f32_tensor(&charges, &[m as u64, h as u64], &vec![1.0f32; m * h]);
    let norm = alloc_f32_tensor(&charges, &[h as u64], &vec![1.0f32; h]);
    let b_weight = alloc_f32_tensor(&charges, &[ch as u64, h as u64], &vec![0.1f32; ch * h]);
    let c_weight = alloc_f32_tensor(&charges, &[ch as u64, h as u64], &vec![0.1f32; ch * h]);
    let x_weight = alloc_f32_tensor(&charges, &[ch as u64, h as u64], &vec![0.1f32; ch * h]);
    let out = alloc_f32_tensor(
        &charges,
        &[m as u64, (2 * ch) as u64],
        &vec![0.0f32; m * 2 * ch],
    );

    let sc_args = DispatchArgs {
        params: vec![
            (
                "residual",
                BoundArg::Tensor {
                    tensor: &residual,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "norm",
                BoundArg::Tensor {
                    tensor: &norm,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "b_weight",
                BoundArg::Tensor {
                    tensor: &b_weight,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "c_weight",
                BoundArg::Tensor {
                    tensor: &c_weight,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "x_weight",
                BoundArg::Tensor {
                    tensor: &x_weight,
                    cert: None,
                    mutable: false,
                },
            ),
            ("eps", BoundArg::Scalar(ScalarArg::F32(1e-5))),
            (
                "out",
                BoundArg::Tensor {
                    tensor: &out,
                    cert: None,
                    mutable: true,
                },
            ),
        ],
        outputs: vec![],
    };

    prepare_launch(&device, &formed_single, &sc_args, None)
        .expect("single-entry short_conv_project must bind cleanly without scratch NoAlias/AlignedStride MissingArg");
    prepare_launch(&device, formed_region, &sc_args, None)
        .expect("composed-region short_conv_project must bind cleanly without scratch NoAlias/AlignedStride MissingArg");

    // Verify internal scratch layout is recorded on DispatchLayout.
    assert!(
        !formed_region
            .prepared()
            .dispatch_layout()
            .scratch_tensor_layouts
            .is_empty(),
        "short_conv_project must record internal scratch tensor layout"
    );

    // 2. Real LFM3 `attention_project` (internal scratch `x: [M, D] A` + elided optional ports).
    let mut ap_bindings = StagedBindings::default();
    ap_bindings.consts.insert(
        "MODE".into(),
        seismic_lang::program::ConstValue::EnumVariant {
            enum_name: "ProjectMode".into(),
            ordinal: 0,
        },
    );
    for ty in ["A", "NW", "Y", "IY", "QW", "GW", "KW", "VW", "IQW", "IKW"] {
        ap_bindings.reprs.insert(ty.into(), f16_id);
    }
    for opt in [
        "input_norm",
        "query_weight",
        "key_weight",
        "value_weight",
        "query_out",
        "key_out",
        "value_out",
    ] {
        ap_bindings.optional_ports.insert(opt.into(), true);
    }
    for opt in [
        "gate_weight",
        "indexer_query_weight",
        "indexer_key_weight",
        "query_scale",
        "gate_scale",
        "key_scale",
        "value_scale",
        "query_bound",
        "gate_bound",
        "key_bound",
        "value_bound",
        "gate_out",
        "indexer_query_out",
        "indexer_key_out",
    ] {
        ap_bindings.optional_ports.insert(opt.into(), false);
    }

    let ap_plan = build_formed_regions_for_device(
        &device,
        &[RegionEntrySourceSpec {
            source: ATTENTION_SRC,
            entry_name: "attention_project".into(),
            bindings: ap_bindings,
            precision: PrecisionContract::Exact,
            port_wires: vec![],
            barrier_flags: OpBarrierFlags::default(),
            shared_input_key: None,
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        }],
        RowRegime::Decode,
        1,
        &PrecisionContract::Exact,
        &mut region_cache,
    )
    .expect("build_formed_regions_for_device attention_project");
    assert_eq!(ap_plan.regions.len(), 1);
    let ap_formed = &ap_plan.regions[0].formed;

    let hidden = alloc_f32_tensor(&charges, &[1, 64], &vec![1.0f32; 64]);
    let input_norm = Arc::new(TensorInner::zeros(&charges, f16_id, &[64]).unwrap());
    let qw = Arc::new(TensorInner::zeros(&charges, f16_id, &[64, 64]).unwrap());
    let kw = Arc::new(TensorInner::zeros(&charges, f16_id, &[32, 64]).unwrap());
    let vw = Arc::new(TensorInner::zeros(&charges, f16_id, &[32, 64]).unwrap());
    let qo = Arc::new(TensorInner::zeros(&charges, f16_id, &[1, 64]).unwrap());
    let ko = Arc::new(TensorInner::zeros(&charges, f16_id, &[1, 32]).unwrap());
    let vo = Arc::new(TensorInner::zeros(&charges, f16_id, &[1, 32]).unwrap());

    let ap_args = DispatchArgs {
        params: vec![
            (
                "hidden",
                BoundArg::Tensor {
                    tensor: &hidden,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "input_norm",
                BoundArg::Tensor {
                    tensor: &input_norm,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "query_weight",
                BoundArg::Tensor {
                    tensor: &qw,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "key_weight",
                BoundArg::Tensor {
                    tensor: &kw,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "value_weight",
                BoundArg::Tensor {
                    tensor: &vw,
                    cert: None,
                    mutable: false,
                },
            ),
            ("eps", BoundArg::Scalar(ScalarArg::F32(1e-5))),
            (
                "query_out",
                BoundArg::Tensor {
                    tensor: &qo,
                    cert: None,
                    mutable: true,
                },
            ),
            (
                "key_out",
                BoundArg::Tensor {
                    tensor: &ko,
                    cert: None,
                    mutable: true,
                },
            ),
            (
                "value_out",
                BoundArg::Tensor {
                    tensor: &vo,
                    cert: None,
                    mutable: true,
                },
            ),
        ],
        outputs: vec![],
    };

    prepare_launch(&device, ap_formed, &ap_args, None)
        .expect("composed-region attention_project must bind cleanly without scratch/elided-port MissingArg");

    // 3. Real LFM3 `post_norm_residual` (`residual.seismic`): external `residual` + `projected` -> `out`
    //    must bind cleanly when disjoint and MUST still fail closed on `NoAlias` when external
    //    `residual` aliases external `out`!
    let pnr_plan = build_formed_regions_for_device(
        &device,
        &[RegionEntrySourceSpec {
            source: RESIDUAL_SOURCE,
            entry_name: "post_norm_residual".into(),
            bindings: post_norm_bindings(),
            precision: PrecisionContract::Exact,
            port_wires: vec![],
            barrier_flags: OpBarrierFlags::default(),
            shared_input_key: None,
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        }],
        RowRegime::Decode,
        1,
        &PrecisionContract::Exact,
        &mut region_cache,
    )
    .expect("build_formed_regions_for_device post_norm_residual");
    let pnr_formed = &pnr_plan.regions[0].formed;

    let pnr_res = alloc_f32_tensor(&charges, &[2, 8], &vec![1.0f32; 16]);
    let pnr_proj = alloc_f32_tensor(&charges, &[2, 8], &vec![0.5f32; 16]);
    let pnr_norm = alloc_f32_tensor(&charges, &[8], &vec![1.0f32; 8]);
    let pnr_rows = alloc_u32_tensor(&charges, &[2], &[0, 1]);
    let pnr_out = alloc_f32_tensor(&charges, &[2, 8], &vec![0.0f32; 16]);
    let pnr_ok_args = DispatchArgs {
        params: vec![
            (
                "residual",
                BoundArg::Tensor {
                    tensor: &pnr_res,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "projected",
                BoundArg::Tensor {
                    tensor: &pnr_proj,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "norm",
                BoundArg::Tensor {
                    tensor: &pnr_norm,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "out_rows",
                BoundArg::Tensor {
                    tensor: &pnr_rows,
                    cert: None,
                    mutable: false,
                },
            ),
            ("eps", BoundArg::Scalar(ScalarArg::F32(1e-5))),
            ("scale", BoundArg::Scalar(ScalarArg::F32(1.0))),
            (
                "out",
                BoundArg::Tensor {
                    tensor: &pnr_out,
                    cert: None,
                    mutable: true,
                },
            ),
        ],
        outputs: vec![],
    };
    prepare_launch(&device, pnr_formed, &pnr_ok_args, None)
        .expect("disjoint post_norm_residual must bind cleanly");

    let pnr_aliased_args = DispatchArgs {
        params: vec![
            (
                "residual",
                BoundArg::Tensor {
                    tensor: &pnr_res,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "projected",
                BoundArg::Tensor {
                    tensor: &pnr_proj,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "norm",
                BoundArg::Tensor {
                    tensor: &pnr_norm,
                    cert: None,
                    mutable: false,
                },
            ),
            (
                "out_rows",
                BoundArg::Tensor {
                    tensor: &pnr_rows,
                    cert: None,
                    mutable: false,
                },
            ),
            ("eps", BoundArg::Scalar(ScalarArg::F32(1e-5))),
            ("scale", BoundArg::Scalar(ScalarArg::F32(1.0))),
            (
                "out",
                BoundArg::Tensor {
                    tensor: &pnr_res,
                    cert: None,
                    mutable: true,
                },
            ),
        ],
        outputs: vec![],
    };
    let pnr_alias_err = prepare_launch(&device, pnr_formed, &pnr_aliased_args, None)
        .err()
        .expect("external residual aliasing out in post_norm_residual must still fail closed on NoAlias");
    let pnr_alias_msg = pnr_alias_err.to_string();
    assert!(
        pnr_alias_msg.contains("overlap")
            || pnr_alias_msg.contains("disjoint")
            || pnr_alias_msg.contains("NoAlias"),
        "expected external NoAlias overlap rejection, got: {pnr_alias_msg}"
    );
}

#[test]
fn scratch_alignment_and_no_alias_fail_closed_on_shared_external_shifted_origin_and_unknown_counterpart()
{
    use seismic_runtime::execution::dispatch::{
        validate_manifest_obligations_with_scratch, DispatchScratchTensorLayout,
    };
    use seismic_runtime::execution::ValidatedIndexCache;

    let (_device, charges) = open_cpu_device();
    let cache = ValidatedIndexCache::new();
    let ext_buf = alloc_f32_tensor(&charges, &[64], &vec![0.0f32; 64]);
    // Slice starting at element 1 => byte_offset = 4 (misaligned for 16B AlignedOrigin).
    let ext_shifted = Arc::new(ext_buf.slice_leading(1, 17).expect("shifted external view"));
    let val_env = HashMap::new();
    let extents_env = HashMap::new();
    let scalars = BoundManifestScalars {
        val_env: &val_env,
        tensor_extents_env: &extents_env,
    };

    // 1. Shifted origin (effective_byte_offset = 4 in a 256B arena) MUST be rejected for 16B AlignedOrigin,
    //    whereas effective_byte_offset = 16 passes.
    let align16_manifest = empty_manifest(
        vec![ProofObligation::AlignedOrigin {
            origin: "op::scratch_origin_16".into(),
            tensor: TensorId(4),
            align_bytes: 16,
        }],
        vec![],
    );
    let empty_bt = BoundManifestTensors {
        by_tensor_id: HashMap::new(),
        by_storage_id: HashMap::new(),
        planes_by_tensor_id: HashMap::new(),
        ordinal_by_tensor_id: HashMap::new(),
    };
    let shifted_scratch = vec![DispatchScratchTensorLayout {
        tensor_id: TensorId(4),
        storage_id: StorageId(4),
        buffer_ordinal: Some(2),
        elem_bytes: 4,
        effective_byte_offset: SymExpr::Const(4),
        byte_len: SymExpr::Const(64),
        strides: vec![SymExpr::Const(1)],
    }];
    let err = validate_manifest_obligations_with_scratch(
        &align16_manifest,
        &empty_bt,
        &scalars,
        &shifted_scratch,
        &cache,
    )
    .expect_err("offset-4 scratch view in a 256B arena must fail closed for 16B AlignedOrigin");
    assert!(
        err.to_string().contains("effective byte offset 4"),
        "expected shifted effective byte offset failure, got: {err}"
    );

    let aligned_scratch = vec![DispatchScratchTensorLayout {
        tensor_id: TensorId(4),
        storage_id: StorageId(4),
        buffer_ordinal: Some(2),
        elem_bytes: 4,
        effective_byte_offset: SymExpr::Const(16),
        byte_len: SymExpr::Const(64),
        strides: vec![SymExpr::Const(1)],
    }];
    validate_manifest_obligations_with_scratch(
        &align16_manifest,
        &empty_bt,
        &scalars,
        &aligned_scratch,
        &cache,
    )
    .expect("offset-16 scratch view in a 256B arena must satisfy 16B AlignedOrigin");

    // 2. Internal view sharing external storage is NOT in `scratch_tensor_layouts`:
    //    when unbound -> MissingArg; when bound to a misaligned external view (offset 4) -> rejected!
    let err_unbound = validate_manifest_obligations_with_scratch(
        &align16_manifest,
        &empty_bt,
        &scalars,
        &[],
        &cache,
    )
    .expect_err("internal view sharing external storage must not be discharged without binding");
    assert!(
        err_unbound.to_string().contains("missing required argument"),
        "expected MissingArg for unbound shared-external view, got: {err_unbound}"
    );
    let bt_shifted = BoundManifestTensors {
        by_tensor_id: HashMap::from([(TensorId(4), &ext_shifted)]),
        by_storage_id: HashMap::from([(StorageId(4), vec![&ext_shifted])]),
        planes_by_tensor_id: HashMap::new(),
        ordinal_by_tensor_id: HashMap::from([(TensorId(4), 0)]),
    };
    let err_ext_misaligned = validate_manifest_obligations_with_scratch(
        &align16_manifest,
        &bt_shifted,
        &scalars,
        &[],
        &cache,
    )
    .expect_err("shared-external view at offset 4 must fail closed for 16B AlignedOrigin");
    assert!(
        err_ext_misaligned.to_string().contains("byte_offset 4"),
        "expected external byte_offset 4 misalignment error, got: {err_ext_misaligned}"
    );

    // 3. Scratch vs UNKNOWN counterpart in NoAlias MUST fail closed (never drop via 'either side scratch')!
    let no_alias_unknown = empty_manifest(
        vec![ProofObligation::NoAlias {
            origin: "op::scratch_vs_unknown".into(),
            a: StorageId(4),
            b: StorageId(99),
        }],
        vec![],
    );
    let err_unknown = validate_manifest_obligations_with_scratch(
        &no_alias_unknown,
        &empty_bt,
        &scalars,
        &aligned_scratch,
        &cache,
    )
    .expect_err("scratch vs unknown StorageId(99) must fail closed with MissingArg");
    assert!(
        err_unknown.to_string().contains("StorageId(99)"),
        "expected MissingArg citing unknown StorageId(99), got: {err_unknown}"
    );

    // 4. Scratch vs KNOWN bound external storage passes; two scratch storages in the SAME
    //    workspace ordinal fail closed if their byte ranges overlap and pass if disjoint.
    let bt_ext = BoundManifestTensors {
        by_tensor_id: HashMap::from([(TensorId(99), &ext_buf)]),
        by_storage_id: HashMap::from([(StorageId(99), vec![&ext_buf])]),
        planes_by_tensor_id: HashMap::new(),
        ordinal_by_tensor_id: HashMap::from([(TensorId(99), 0)]),
    };
    validate_manifest_obligations_with_scratch(
        &no_alias_unknown,
        &bt_ext,
        &scalars,
        &aligned_scratch,
        &cache,
    )
    .expect("known scratch vs known bound external buffer must satisfy NoAlias");

    let no_alias_two_scratch = empty_manifest(
        vec![ProofObligation::NoAlias {
            origin: "op::scratch_pair".into(),
            a: StorageId(4),
            b: StorageId(5),
        }],
        vec![],
    );
    let overlapping_scratches = vec![
        DispatchScratchTensorLayout {
            tensor_id: TensorId(4),
            storage_id: StorageId(4),
            buffer_ordinal: Some(2),
            elem_bytes: 4,
            effective_byte_offset: SymExpr::Const(0),
            byte_len: SymExpr::Const(256),
            strides: vec![SymExpr::Const(1)],
        },
        DispatchScratchTensorLayout {
            tensor_id: TensorId(5),
            storage_id: StorageId(5),
            buffer_ordinal: Some(2),
            elem_bytes: 4,
            effective_byte_offset: SymExpr::Const(128),
            byte_len: SymExpr::Const(256),
            strides: vec![SymExpr::Const(1)],
        },
    ];
    let err_overlap = validate_manifest_obligations_with_scratch(
        &no_alias_two_scratch,
        &empty_bt,
        &scalars,
        &overlapping_scratches,
        &cache,
    )
    .expect_err("overlapping scratch ranges in the same workspace ordinal must fail closed");
    assert!(
        err_overlap.to_string().contains("overlaps"),
        "expected workspace overlap error, got: {err_overlap}"
    );

    let disjoint_scratches = vec![
        overlapping_scratches[0].clone(),
        DispatchScratchTensorLayout {
            effective_byte_offset: SymExpr::Const(256),
            ..overlapping_scratches[1].clone()
        },
    ];
    validate_manifest_obligations_with_scratch(
        &no_alias_two_scratch,
        &empty_bt,
        &scalars,
        &disjoint_scratches,
        &cache,
    )
    .expect("disjoint scratch ranges in the same workspace ordinal must satisfy NoAlias");
}

#[test]
fn shared_scratch_external_storage_preserves_no_alias_through_plan_graph_contract_map_and_bind() {
    use seismic_lang::precision::{DeclaredProvenance, ObservableTarget};
    use seismic_lang::types::DType;
    use seismic_lang::program::{ExactFloorSet, TractableLayout, WriteGranularity};
    use seismic_loop_ir::compute::{
        ComputationBlock, ContractAxis, ContractEpilogue, ContractOperand, ContractSpec, Computation,
        Statement, ViewDecl,
    };
    use seismic_loop_ir::{
        AxisId, ControlScopeId, PhysicalView, PureExpr, RegionParam, RegionValue, StmtId,
        StorageAccess, TensorRole, WorkDomainId, WorkDomainKind, WorkDomainRecord,
        WorkDomainStatus,
    };
    use seismic_operand::views::NarrowingRangeProof;
    use seismic_schedule::planning::plan_graph::build_plan_graph_for_device_spec;
    use seismic_schedule::planning::providers::contract_map::{
        propose_contract_frontier_for_device_spec, ContractProviderRequest,
    };
    use seismic_schedule::planning::providers::ProviderPlanContext;

    let (device, charges) = open_cpu_device();
    let device_spec = device.device_spec().as_ref();
    let f32_repr = representation("f32").expect("f32 repr");
    let precision = PrecisionContract::Exact;

    let make_view = |id: TensorId, storage: StorageId, role: TensorRole| ViewDecl::Physical {
        id,
        view: PhysicalView {
            storage,
            repr: f32_repr,
            decoded_dtype: DType::F32,
            extents: vec![SymExpr::Const(16), SymExpr::Const(16)],
            strides: vec![SymExpr::Const(16), SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: match role {
                TensorRole::Input => StorageAccess::DeviceRead,
                _ => StorageAccess::DeviceReadWrite,
            },
            slab: None,
        },
        layout: TractableLayout {
            modes: Vec::new(),
            is_canonical_contiguous: true,
            min_origin_align_bytes: 16,
        },
        granularity: WriteGranularity {
            data_word_elems: 1,
            data_word_bytes: 4,
            scale_block_elems: None,
            scale_block_bytes: None,
            packed_axis: None,
        },
        role,
    };

    // T0 (S0, Input): external LHS
    // T1 (S1, Input): external RHS
    // T2 (S2, Output): external output
    // T3 (S0, Scratch): shares StorageId(0) with external input T0!
    // T4 (S4, Scratch): exclusively scratch storage (positive control)
    let views = vec![
        make_view(TensorId(0), StorageId(0), TensorRole::Input),
        make_view(TensorId(1), StorageId(1), TensorRole::Input),
        make_view(TensorId(2), StorageId(2), TensorRole::Output),
        make_view(TensorId(3), StorageId(0), TensorRole::Scratch),
        make_view(TensorId(4), StorageId(4), TensorRole::Scratch),
    ];

    let contract_spec = ContractSpec {
        domain: WorkDomainId(1),
        batch_axes: Vec::new(),
        m_axes: vec![ContractAxis {
            axis: AxisId(0),
            extent: SymExpr::Const(16),
        }],
        n_axes: vec![ContractAxis {
            axis: AxisId(1),
            extent: SymExpr::Const(16),
        }],
        k_axes: vec![ContractAxis {
            axis: AxisId(2),
            extent: SymExpr::Const(16),
        }],
        lhs: ContractOperand {
            tensor: TensorId(0),
            access_map: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
            use_repr: f32_repr,
            input_transform: None,
            exact_floor: false,
            aux_planes: Vec::new(),
        },
        rhs: ContractOperand {
            tensor: TensorId(1),
            access_map: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
            use_repr: f32_repr,
            input_transform: None,
            exact_floor: false,
            aux_planes: Vec::new(),
        },
        accum_dtype: DType::F32,
        outputs: vec![(ValId(0), DType::F32)],
        epilogue: Some(ContractEpilogue {
            accum_val: ValId(0),
            output_tensor: Some(TensorId(2)),
            body: ComputationBlock {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: Vec::new(),
                local_scratches: Vec::new(),
                stmts: vec![(
                    StmtId(11),
                    Statement::Store {
                        scope: ControlScopeId(1),
                        tensor: TensorId(2),
                        indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(1))],
                        value: PureExpr::Val(ValId(0)),
                    },
                )],
                yields: Vec::new(),
            },
        }),
        exact_floor: false,
        precision_target: Some(ObservableTarget::result(0)),
    };

    let program = Computation {
        dim_facts: Default::default(),
        extent_bounds: Vec::new(),
        source_hash: 0x7777_u64,
        params: vec![
            RegionParam::Tensor(TensorId(0)),
            RegionParam::Tensor(TensorId(1)),
            RegionParam::Tensor(TensorId(2)),
        ],
        views,
        rings: Vec::new(),
        lease_params: Vec::new(),
        lease_returns: Vec::new(),
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
        body: ComputationBlock {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            local_scratches: vec![TensorId(3), TensorId(4)],
            stmts: vec![(StmtId(10), Statement::Contract(contract_spec.clone()))],
            yields: Vec::new(),
        },
        result: RegionValue::Tuple(Vec::new()),
        use_edges: Vec::new(),
        precision: precision.clone(),
        exact_floors: ExactFloorSet::default(),
        provenance: DeclaredProvenance::default(),
    };

    // 1. PlanGraph MUST NOT mark mixed StorageId(0) as proven_no_alias with external storages,
    //    while exclusively-scratch StorageId(4) remains proven_no_alias.
    let plan = build_plan_graph_for_device_spec(&program, device_spec, &precision, Some(16), None)
        .expect("build_plan_graph should succeed");
    assert!(
        !plan.val_equiv.proven_no_alias(StorageId(0), StorageId(2)),
        "shared scratch+external StorageId(0) must NOT be proven_no_alias with StorageId(2)"
    );
    assert!(
        !plan.val_equiv.proven_no_alias(StorageId(0), StorageId(1)),
        "shared scratch+external StorageId(0) must NOT be proven_no_alias with StorageId(1)"
    );
    assert!(
        plan.val_equiv.proven_no_alias(StorageId(4), StorageId(0)),
        "exclusively-scratch StorageId(4) must remain proven_no_alias with StorageId(0)"
    );
    assert!(
        plan.val_equiv.proven_no_alias(StorageId(4), StorageId(2)),
        "exclusively-scratch StorageId(4) must remain proven_no_alias with StorageId(2)"
    );

    // 2. Provider (contract_map) consuming PlanGraph's `val_equiv` MUST STILL emit
    //    `ProofObligation::NoAlias` between external StorageId(0) and StorageId(2).
    let ctx = ProviderPlanContext {
        device: device_spec,
        val_equiv: &plan.val_equiv,
        is_prefill: true,
        exact_precision: true,
    };
    let exact_floors = ExactFloorSet::default();
    let provenance = DeclaredProvenance::default();
    let frontier_res = propose_contract_frontier_for_device_spec(
        &ctx,
        device_spec,
        None,
        &ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "mixed_scratch_contract",
            spec: &contract_spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: Some(StorageId(0)),
            rhs_storage: Some(StorageId(1)),
            output: Some((StorageId(2), seismic_lang::registry::dense(seismic_lang::types::DType::F32))),
        },
    )
    .expect("contract_map frontier should succeed");

    let (_, alt) = frontier_res
        .frontier
        .iter()
        .next()
        .expect("contract_map must produce at least one feasible alternative");
    assert!(
        alt.alternative.proof_obligations.iter().any(|o| matches!(
            o,
            ProofObligation::NoAlias { a, b, .. }
                if (*a == StorageId(0) && *b == StorageId(2))
                    || (*a == StorageId(2) && *b == StorageId(0))
        )),
        "contract_map must emit ProofObligation::NoAlias between StorageId(0) and StorageId(2); got: {:?}",
        alt.alternative.proof_obligations
    );

    // 3. Manifest -> runtime bind using the ACTUAL provider-emitted obligations MUST fail closed
    //    when external StorageId(0) and StorageId(2) alias the same buffer, and pass when distinct.
    let manifest = empty_manifest(
        alt.alternative.proof_obligations.clone(),
        alt.alternative.bind_requirements.clone(),
    );
    let buf_a = alloc_f32_tensor(&charges, &[16, 16], &[1.0; 256]);
    let buf_b = alloc_f32_tensor(&charges, &[16, 16], &[2.0; 256]);
    let buf_c = alloc_f32_tensor(&charges, &[16, 16], &[0.0; 256]);
    let empty_vals = HashMap::new();
    let empty_extents = HashMap::new();
    let scalars = BoundManifestScalars {
        val_env: &empty_vals,
        tensor_extents_env: &empty_extents,
    };
    let cache = device_index_cache(&device);

    // Aliased external buffers: StorageId(0) and StorageId(2) both bound to `buf_a` -> MUST fail!
    let bt_aliased = BoundManifestTensors {
        by_tensor_id: HashMap::from([
            (TensorId(0), &buf_a),
            (TensorId(1), &buf_b),
            (TensorId(2), &buf_a),
        ]),
        by_storage_id: HashMap::from([
            (StorageId(0), vec![&buf_a]),
            (StorageId(1), vec![&buf_b]),
            (StorageId(2), vec![&buf_a]),
        ]),
        planes_by_tensor_id: HashMap::new(),
        ordinal_by_tensor_id: HashMap::from([
            (TensorId(0), 0),
            (TensorId(1), 1),
            (TensorId(2), 2),
        ]),
    };
    let err = validate_manifest_obligations(&manifest, &bt_aliased, &scalars, &cache)
        .expect_err("runtime bind must fail closed when StorageId(0) and StorageId(2) alias");
    assert!(
        err.to_string().contains("buffers overlap"),
        "expected NoAlias buffer-overlap bind failure, got: {err}"
    );

    // Distinct external buffers -> MUST succeed!
    let bt_distinct = BoundManifestTensors {
        by_tensor_id: HashMap::from([
            (TensorId(0), &buf_a),
            (TensorId(1), &buf_b),
            (TensorId(2), &buf_c),
        ]),
        by_storage_id: HashMap::from([
            (StorageId(0), vec![&buf_a]),
            (StorageId(1), vec![&buf_b]),
            (StorageId(2), vec![&buf_c]),
        ]),
        planes_by_tensor_id: HashMap::new(),
        ordinal_by_tensor_id: HashMap::from([
            (TensorId(0), 0),
            (TensorId(1), 1),
            (TensorId(2), 2),
        ]),
    };
    validate_manifest_obligations(&manifest, &bt_distinct, &scalars, &cache)
        .expect("distinct external buffers must satisfy provider-emitted NoAlias obligation");
}
