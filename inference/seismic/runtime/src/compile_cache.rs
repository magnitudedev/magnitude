//! Compiler identity and execution digests.

use std::collections::BTreeMap;
use seismic_lang::types::DType;
use seismic_loop_ir::{AxisId, SymExpr, ValId};
use seismic_operand::DeviceSpec;
use seismic_schedule::{DispatchGrid, ScheduleProgramOptions, ServedRowRange, SlotRingLayout, StepEdge, StepEdgeKind};
use sha2::{Digest, Sha256};

/// `ArtifactStore` namespace storing persistent natively compiled CPU shared
/// library artifacts (`.so`/`.dylib`) hydrated via `dlopen` without invoking `cc`.
pub const SEISMIC_CPU_BIN_NAMESPACE: &str = "seismic-cpu-bin";

/// Compiler ABI & cache-record schema version. Bump whenever any Seismic
/// lowering, schedule ABI, or record serialization format changes.
pub const SEISMIC_COMPILER_ABI_VERSION: u32 = 21;

/// Compile-time build identity of the Seismic compiler dependency closure
/// (`<pkg-version>+src.<digest>`). Every program cache key includes this
/// digest so changes to the scheduler, operand model or emitters invalidate
/// previously formed programs.
pub const SEISMIC_COMPILER_BUILD_ID: &str = env!("SEISMIC_COMPILER_BUILD");

pub(crate) fn hash_str(h: &mut Sha256, s: &str) {
    h.update((s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

pub(crate) fn hash_sym_expr(h: &mut Sha256, expr: &SymExpr) {
    match expr {
        SymExpr::Const(v) => {
            h.update([0u8]);
            h.update(v.to_le_bytes());
        }
        SymExpr::Axis(AxisId(id)) => {
            h.update([1u8]);
            h.update(id.to_le_bytes());
        }
        SymExpr::Extent { tensor, axis } => {
            h.update([2u8]);
            h.update(tensor.0.to_le_bytes());
            h.update((*axis as u64).to_le_bytes());
        }
        SymExpr::Param(ValId(id)) => {
            h.update([3u8]);
            h.update(id.to_le_bytes());
        }
        SymExpr::Add(a, b) => {
            h.update([4u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
        SymExpr::Sub(a, b) => {
            h.update([5u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
        SymExpr::Mul(a, b) => {
            h.update([6u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
        SymExpr::FloorDiv(a, b) => {
            h.update([7u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
        SymExpr::CeilDiv(a, b) => {
            h.update([8u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
        SymExpr::Min(a, b) => {
            h.update([9u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
        SymExpr::Max(a, b) => {
            h.update([10u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
    }
}

pub(crate) fn hash_dtype(h: &mut Sha256, dtype: DType) {
    let tag: u8 = match dtype {
        DType::F32 => 1,
        DType::BF16 => 2,
        DType::F16 => 3,
        DType::I32 => 4,
        DType::U32 => 5,
        DType::Bool => 6,
        DType::U64 => 7,
    };
    h.update([tag]);
}

pub fn hash_device_spec_legality(spec: &seismic_operand::DeviceSpec) -> [u8; 32] {
    Sha256::digest(spec.legality_digest_bytes()).into()
}

use seismic_lang::precision::hash_precision_contract;

pub fn hash_schedule_flags(options: &ScheduleProgramOptions) -> [u8; 32] {
    // Exhaustive destructuring guarantees any new field added to
    // `ScheduleProgramOptions` or `SlotRingLayout` is a compile error until
    // explicitly hashed (EP3: correct by construction).
    let ScheduleProgramOptions {
        min_ctas_per_sm,
        slot_ring_layout,
        page_lookahead_depth,
        row_range,
        admit_quantized_act_i8,
        precision,
        known_head_dim_w,
        known_group_heads_g,
    } = options;

    let mut h = Sha256::new();
    h.update(b"schedule-flags-v10");
    h.update(min_ctas_per_sm.to_le_bytes());
    match slot_ring_layout {
        None => h.update([0u8]),
        Some(ring) => {
            let SlotRingLayout {
                flight_slots,
                slot_stride_bytes,
                req_offset_bytes,
                ans_offset_bytes,
            } = *ring;
            h.update([1u8]);
            h.update(flight_slots.to_le_bytes());
            h.update(slot_stride_bytes.to_le_bytes());
            h.update(req_offset_bytes.to_le_bytes());
            h.update(ans_offset_bytes.to_le_bytes());
        }
    }
    h.update(page_lookahead_depth.to_le_bytes());
    match row_range {
        None => h.update([0u8]),
        Some(ServedRowRange { min_rows, max_rows }) => {
            h.update([1u8]);
            h.update(min_rows.to_le_bytes());
            match max_rows {
                None => h.update([0u8]),
                Some(max_rows) => {
                    h.update([1u8]);
                    h.update(max_rows.to_le_bytes());
                }
            }
        }
    }
    h.update([u8::from(*admit_quantized_act_i8)]);
    hash_precision_contract(&mut h, precision);
    match known_head_dim_w {
        None => h.update([0u8]),
        Some(w) => {
            h.update([1u8]);
            h.update(w.to_le_bytes());
        }
    }
    match known_group_heads_g {
        None => h.update([0u8]),
        Some(g) => {
            h.update([1u8]);
            h.update(g.to_le_bytes());
        }
    }
    h.finalize().into()
}

// ---------------------------------------------------------------------------
// Seismic Single-Owner Manifest Digests
//
// Explicitly separates:
//   1. `compile_equiv_digest`: source + canonical wiring + per-entry known_dims
//      + consumed ProofObligations + BindRequirements + precision contract
//      + target profile + compiler ABI.
//   2. `graph_compat_digest`: concrete topology + ABI layout + legal patch slots.
//   3. `fingerprint`: single deterministic artifact fingerprint combining both
//      + realized launch manifest (`origin_manifests`).
//
// Live allocation IDs, device pointers, and write generations NEVER enter any
// of these digests (they belong strictly to live certificates).
// ---------------------------------------------------------------------------

pub fn hash_proof_obligation(
    h: &mut Sha256,
    ob: &seismic_schedule::planning::region_compose::ProofObligation,
) {
    use seismic_schedule::planning::region_compose::ProofObligation;
    match ob {
        ProofObligation::ExtentAtMost {
            origin,
            expr,
            max_cap,
        } => {
            h.update([0u8]);
            hash_str(h, origin);
            hash_sym_expr(h, expr);
            h.update(max_cap.to_le_bytes());
        }
        ProofObligation::DimEqual { origin, lhs, rhs } => {
            h.update([1u8]);
            hash_str(h, origin);
            hash_sym_expr(h, lhs);
            hash_sym_expr(h, rhs);
        }
        ProofObligation::AlignedOrigin {
            origin,
            tensor,
            align_bytes,
        } => {
            h.update([2u8]);
            hash_str(h, origin);
            h.update(tensor.0.to_le_bytes());
            h.update(align_bytes.to_le_bytes());
        }
        ProofObligation::AlignedStride {
            origin,
            tensor,
            axis,
            align_bytes,
        } => {
            h.update([3u8]);
            hash_str(h, origin);
            h.update(tensor.0.to_le_bytes());
            h.update((*axis as u64).to_le_bytes());
            h.update(align_bytes.to_le_bytes());
        }
        ProofObligation::DecodedWeightFitsF16 { origin, tensor } => {
            h.update([4u8]);
            hash_str(h, origin);
            h.update(tensor.0.to_le_bytes());
        }
        ProofObligation::NoAlias { origin, a, b } => {
            h.update([5u8]);
            hash_str(h, origin);
            h.update(a.0.to_le_bytes());
            h.update(b.0.to_le_bytes());
        }
    }
}

pub fn hash_bind_requirement(h: &mut Sha256, req: &seismic_schedule::TensorBindRequirement) {
    use seismic_operand::BindRequirement;
    let seismic_schedule::TensorBindRequirement { tensor, requirement } = req;
    h.update(tensor.0.to_le_bytes());
    match requirement {
        BindRequirement::NvFp4ScaleBit7Clear => h.update([0u8]),
        BindRequirement::AlignedPageBytes(bytes) => {
            h.update([1u8]);
            h.update(bytes.to_le_bytes());
        }
        BindRequirement::MlaHalfStagingAllowed => h.update([2u8]),
        BindRequirement::G2CertifiedPartnerBounds => h.update([3u8]),
        BindRequirement::VulkanCoopMatScope { subgroup_size } => {
            h.update([4u8]);
            h.update(subgroup_size.to_le_bytes());
        }
        BindRequirement::CpuSme2StreamingActive => h.update([5u8]),
        BindRequirement::ContiguousLayout => h.update([6u8]),
        BindRequirement::DecodedWeightFitsF16 => h.update([7u8]),
        BindRequirement::RingSlotLayout {
            align_bytes,
            contiguous,
            min_bytes,
        } => {
            h.update([8u8]);
            h.update(align_bytes.to_le_bytes());
            h.update([u8::from(*contiguous)]);
            h.update(min_bytes.to_le_bytes());
        }
        BindRequirement::AlignedStride {
            plane_index,
            align_bytes,
        } => {
            h.update([10u8]);
            h.update([*plane_index]);
            h.update(align_bytes.to_le_bytes());
        }
    }
}

pub fn hash_origin_launch_manifest(
    h: &mut Sha256,
    m: &crate::execution::dispatch::OriginLaunchManifest,
) {
    let crate::execution::dispatch::OriginLaunchManifest {
        origin,
        node_idx,
        region_idx,
        chosen_recipe,
        rejected_reasons,
        realized_kernels,
        smem_bytes,
        barrier_count,
        bytes_by_tier,
        critical_path_ns,
    } = m;
    hash_str(h, origin);
    h.update((*node_idx as u64).to_le_bytes());
    h.update((*region_idx as u64).to_le_bytes());
    hash_str(h, chosen_recipe);
    h.update((rejected_reasons.len() as u64).to_le_bytes());
    for reason in rejected_reasons {
        hash_str(h, reason);
    }
    h.update((realized_kernels.len() as u64).to_le_bytes());
    for &k in realized_kernels {
        h.update((k as u64).to_le_bytes());
    }
    h.update(smem_bytes.to_le_bytes());
    use seismic_schedule::planner::EventDemand;
    match barrier_count {
        EventDemand::Unresolved => h.update([0]),
        EventDemand::Exact(n) => { h.update([1]); h.update(n.to_le_bytes()); }
        EventDemand::Conditional(n) => { h.update([2]); h.update(n.to_le_bytes()); }
        EventDemand::Inapplicable => h.update([3]),
        EventDemand::IfDeviceLocal(n) => { h.update([4]); h.update(n.to_le_bytes()); }
    }
    h.update(bytes_by_tier.global_bytes.to_le_bytes());
    h.update(bytes_by_tier.l2_bytes.to_le_bytes());
    h.update(bytes_by_tier.working_set_bytes.to_le_bytes());
    h.update(bytes_by_tier.smem_bytes.to_le_bytes());
    h.update(bytes_by_tier.elided_dram_bytes.to_le_bytes());
    h.update(critical_path_ns.to_le_bytes());
}

fn hash_dispatch_grid(h: &mut Sha256, grid: &DispatchGrid) {
    match grid {
        DispatchGrid::Direct(dims) => {
            h.update([0u8]);
            for d in dims {
                hash_sym_expr(h, d);
            }
        }
        DispatchGrid::Indirect {
            command_tensor,
            producer_step,
            max_grid,
        } => {
            h.update([1u8]);
            h.update(command_tensor.0.to_le_bytes());
            h.update((producer_step.0 as u64).to_le_bytes());
            for d in max_grid {
                hash_sym_expr(h, d);
            }
        }
    }
}

/// Compute `ExecutableManifest::compile_equiv_digest`:
/// source + canonical wiring + per-entry `known_dims` + consumed
/// `ProofObligation`s + `TensorBindRequirement`s + precision contract + single-owner
/// [`DeviceSpec`] legality (`hash_device_spec_legality`) + `batch_m` + compiler ABI.
#[allow(clippy::too_many_arguments)]
pub fn compute_compile_equiv_digest(
    source_or_wiring_digest: [u8; 32],
    per_entry_known_dims: &[(usize, BTreeMap<String, u32>)],
    proof_obligations: &[seismic_schedule::planning::region_compose::ProofObligation],
    bind_requirements: &[seismic_schedule::TensorBindRequirement],
    precision: &seismic_lang::precision::PrecisionContract,
    device: &DeviceSpec,
    batch_m: u32,
    options: &ScheduleProgramOptions,
) -> Result<[u8; 32], String> {
    let mut h = Sha256::new();
    h.update(b"seismic.compiler.compile-equiv\0");
    hash_str(&mut h, SEISMIC_COMPILER_BUILD_ID);
    h.update(SEISMIC_COMPILER_ABI_VERSION.to_le_bytes());
    h.update(source_or_wiring_digest);
    h.update((per_entry_known_dims.len() as u64).to_le_bytes());
    for (local_idx, dims) in per_entry_known_dims {
        h.update((*local_idx as u64).to_le_bytes());
        h.update((dims.len() as u64).to_le_bytes());
        for (name, val) in dims {
            hash_str(&mut h, name);
            h.update(val.to_le_bytes());
        }
    }
    h.update((proof_obligations.len() as u64).to_le_bytes());
    for ob in proof_obligations {
        hash_proof_obligation(&mut h, ob);
    }
    h.update((bind_requirements.len() as u64).to_le_bytes());
    for req in bind_requirements {
        hash_bind_requirement(&mut h, req);
    }
    hash_precision_contract(&mut h, precision);
    h.update(hash_schedule_flags(options));
    h.update(hash_device_spec_legality(device));
    h.update(batch_m.to_le_bytes());
    Ok(h.finalize().into())
}

/// Compute `ExecutableManifest::graph_compat_digest`:
/// static `DispatchLayout` component (concrete step topology, ABI buffer/word
/// layout, and legal patch slots) feeding the final physical topology/layout/patch
/// compatibility key (`GraphCompatDigest`).
///
/// Strictly independent of live allocation identities, device pointers, and
/// write generations (those belong to live certificates). Fails closed with
/// `Err` if any protocol/page node fails deterministic serialization.
#[allow(clippy::too_many_arguments)]
pub fn compute_graph_compat_digest(
    step_ops: &[crate::execution::dispatch::DispatchStepOp],
    step_edges: &[StepEdge],
    tensor_params: &[crate::execution::dispatch::DispatchTensorParam],
    scalar_params: &[crate::execution::dispatch::DispatchScalarParam],
    explicit_dim_params: &[crate::execution::dispatch::DispatchDimParam],
    elided_dim_vals: &[ValId],
    all_tensor_extents: &[crate::execution::dispatch::DispatchTensorExtent],
    slab_rows_words: &[crate::execution::dispatch::DispatchSlabWord],
    param_words: &[(ValId, DType, usize)],
    buffer_count: usize,
    word_count: usize,
    scratch_workspace: Option<&(usize, SymExpr)>,
    dedicated_scratch_buffers: &[crate::execution::dispatch::DedicatedScratchBuffer],
    check_status_ordinal: Option<usize>,
    launches: &[crate::execution::dispatch::DispatchLaunch],
) -> Result<[u8; 32], String> {
    use crate::execution::dispatch::DispatchStepOp;

    let mut h = Sha256::new();
    h.update(b"seismic-graph-compat-v2\0");

    // 1. Concrete step topology (ops + edges).
    h.update((step_ops.len() as u64).to_le_bytes());
    for op in step_ops {
        match op {
            DispatchStepOp::Kernel {
                step_node,
                launch_index,
            } => {
                h.update([0u8]);
                h.update((step_node.0 as u64).to_le_bytes());
                h.update((*launch_index as u64).to_le_bytes());
            }
            DispatchStepOp::HostWait {
                step_node,
                protocol,
            } => {
                h.update([1u8]);
                h.update((step_node.0 as u64).to_le_bytes());
                let bytes = postcard::to_stdvec(protocol).map_err(|e| {
                    format!("failed to serialize HostWait ProtocolNode for graph_compat_digest: {e}")
                })?;
                h.update((bytes.len() as u64).to_le_bytes());
                h.update(&bytes);
            }
            DispatchStepOp::HostPublish {
                step_node,
                protocol,
            } => {
                h.update([2u8]);
                h.update((step_node.0 as u64).to_le_bytes());
                let bytes = postcard::to_stdvec(protocol).map_err(|e| {
                    format!("failed to serialize HostPublish ProtocolNode for graph_compat_digest: {e}")
                })?;
                h.update((bytes.len() as u64).to_le_bytes());
                h.update(&bytes);
            }
            DispatchStepOp::RequestPages { step_node, page } => {
                h.update([3u8]);
                h.update((step_node.0 as u64).to_le_bytes());
                let bytes = postcard::to_stdvec(page).map_err(|e| {
                    format!("failed to serialize RequestPages PageProtocolNode for graph_compat_digest: {e}")
                })?;
                h.update((bytes.len() as u64).to_le_bytes());
                h.update(&bytes);
            }
            DispatchStepOp::AwaitPages { step_node, page } => {
                h.update([4u8]);
                h.update((step_node.0 as u64).to_le_bytes());
                let bytes = postcard::to_stdvec(page).map_err(|e| {
                    format!("failed to serialize AwaitPages PageProtocolNode for graph_compat_digest: {e}")
                })?;
                h.update((bytes.len() as u64).to_le_bytes());
                h.update(&bytes);
            }
        }
    }
    h.update((step_edges.len() as u64).to_le_bytes());
    for edge in step_edges {
        h.update((edge.from.0 as u64).to_le_bytes());
        h.update((edge.to.0 as u64).to_le_bytes());
        let kind_tag: u8 = match edge.kind {
            StepEdgeKind::Data => 0,
            StepEdgeKind::PublishToWait => 1,
            StepEdgeKind::RequestToAwait => 2,
            StepEdgeKind::SplitAtPublication => 3,
            StepEdgeKind::PdlOverlap => 4,
        };
        h.update([kind_tag]);
    }

    // 2. Concrete ABI buffer & word layout.
    h.update((buffer_count as u64).to_le_bytes());
    h.update((word_count as u64).to_le_bytes());
    h.update((tensor_params.len() as u64).to_le_bytes());
    for tp in tensor_params {
        hash_str(&mut h, &tp.name);
        let source = postcard::to_stdvec(&tp.source)
            .map_err(|e| format!("cannot hash dispatch tensor source: {e}"))?;
        h.update((source.len() as u64).to_le_bytes());
        h.update(source);
        h.update(tp.tensor_id.0.to_le_bytes());
        h.update(tp.storage_id.0.to_le_bytes());
        h.update((tp.buffer_ordinal as u64).to_le_bytes());
        h.update((tp.aux_planes.len() as u64).to_le_bytes());
        for aux in &tp.aux_planes {
            h.update(aux.repr.key().to_le_bytes());
            match aux.tensor_id {
                None => h.update([0u8]),
                Some(tid) => {
                    h.update([1u8]);
                    h.update(tid.0.to_le_bytes());
                }
            }
            match aux.storage_id {
                None => h.update([0u8]),
                Some(sid) => {
                    h.update([1u8]);
                    h.update(sid.0.to_le_bytes());
                }
            }
            h.update((aux.buffer_ordinal as u64).to_le_bytes());
        }
        match tp.multi_plane {
            None => h.update([0u8]),
            Some(mp) => {
                h.update([1u8]);
                h.update(mp.codes_elems_per_u32.to_le_bytes());
                h.update(mp.group.to_le_bytes());
                h.update(mp.coeffs_per_group.to_le_bytes());
            }
        }
        h.update((tp.extents.len() as u64).to_le_bytes());
        for ext in &tp.extents {
            hash_sym_expr(&mut h, ext);
        }
        h.update([u8::from(tp.is_slab)]);
    }
    h.update((scalar_params.len() as u64).to_le_bytes());
    for sp in scalar_params {
        hash_str(&mut h, &sp.name);
        let source = postcard::to_stdvec(&sp.source)
            .map_err(|e| format!("cannot hash dispatch scalar source: {e}"))?;
        h.update((source.len() as u64).to_le_bytes());
        h.update(source);
        h.update(sp.val_id.0.to_le_bytes());
        hash_dtype(&mut h, sp.dtype);
    }
    h.update((explicit_dim_params.len() as u64).to_le_bytes());
    for dp in explicit_dim_params {
        hash_str(&mut h, &dp.name);
        h.update(dp.val_id.0.to_le_bytes());
    }
    h.update((elided_dim_vals.len() as u64).to_le_bytes());
    for vid in elided_dim_vals {
        h.update(vid.0.to_le_bytes());
    }
    h.update((all_tensor_extents.len() as u64).to_le_bytes());
    for ext in all_tensor_extents {
        h.update(ext.tensor_id.0.to_le_bytes());
        h.update((ext.axis as u64).to_le_bytes());
        hash_sym_expr(&mut h, &ext.expr);
        h.update((ext.word_offset as u64).to_le_bytes());
    }
    h.update((slab_rows_words.len() as u64).to_le_bytes());
    for sw in slab_rows_words {
        h.update(sw.tensor_id.0.to_le_bytes());
        h.update((sw.word_offset as u64).to_le_bytes());
        match sw.rows_param_val {
            None => h.update([0u8]),
            Some(vid) => {
                h.update([1u8]);
                h.update(vid.0.to_le_bytes());
            }
        }
    }
    h.update((param_words.len() as u64).to_le_bytes());
    for &(vid, dtype, word_offset) in param_words {
        h.update(vid.0.to_le_bytes());
        hash_dtype(&mut h, dtype);
        h.update((word_offset as u64).to_le_bytes());
    }

    // 3. Legal patch slots (scratch workspace, dedicated scratch, launch descriptors).
    match scratch_workspace {
        None => h.update([0u8]),
        Some((ord, expr)) => {
            h.update([1u8]);
            h.update((*ord as u64).to_le_bytes());
            hash_sym_expr(&mut h, expr);
        }
    }
    h.update((dedicated_scratch_buffers.len() as u64).to_le_bytes());
    for ded in dedicated_scratch_buffers {
        h.update(ded.tensor_id.0.to_le_bytes());
        h.update((ded.buffer_ordinal as u64).to_le_bytes());
        hash_sym_expr(&mut h, &ded.byte_size);
        h.update([u8::from(ded.is_indirect_command)]);
    }
    // Private status storage is part of the physical ABI. A check-free
    // neighbor may share its source text but cannot inherit the binding.
    match check_status_ordinal {
        None => h.update([0]),
        Some(ordinal) => {
            h.update([1]);
            h.update((ordinal as u64).to_le_bytes());
        }
    }
    h.update((launches.len() as u64).to_le_bytes());
    for launch in launches {
        h.update([u8::from(launch.checked), u8::from(launch.independent_simt_attention)]);
        hash_dispatch_grid(&mut h, &launch.grid);
        h.update((launch.ring_actions.len() as u64).to_le_bytes());
        for action in &launch.ring_actions {
            use crate::execution::dispatch::RingActionKind;
            h.update([match action.kind {
                RingActionKind::Signal => 0,
                RingActionKind::Wait => 1,
                RingActionKind::Peek => 2,
                RingActionKind::Retire => 3,
            }]);
            h.update((action.buffer_ordinal as u64).to_le_bytes());
            hash_sym_expr(&mut h, &action.record);
            hash_sym_expr(&mut h, &action.epoch);
        }
        for b in launch.block {
            h.update(b.to_le_bytes());
        }
        h.update(launch.dynamic_smem_bytes.to_le_bytes());
        match launch.indirect_command_ordinal {
            None => h.update([0u8]),
            Some(ord) => {
                h.update([1u8]);
                h.update((ord as u64).to_le_bytes());
            }
        }
    }

    Ok(h.finalize().into())
}

/// Compute `ExecutableManifest::fingerprint`:
/// single deterministic artifact fingerprint combining `compile_equiv_digest`,
/// `graph_compat_digest`, and realized `origin_manifests`.
pub fn compute_artifact_fingerprint(
    compile_equiv_digest: [u8; 32],
    graph_compat_digest: [u8; 32],
    origin_manifests: &[crate::execution::dispatch::OriginLaunchManifest],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"seismic-artifact-fingerprint-v1\0");
    h.update(compile_equiv_digest);
    h.update(graph_compat_digest);
    h.update((origin_manifests.len() as u64).to_le_bytes());
    for m in origin_manifests {
        hash_origin_launch_manifest(&mut h, m);
    }
    h.finalize().into()
}

#[cfg(test)]
mod tests {
    use seismic_operand::recipe::{MatrixElem, SubgroupContract};
    use super::*;
    #[test]
    fn cache_identity_includes_entry_scope_and_every_precision_bound() {
        use seismic_lang::precision::{ObservableTarget, PrecisionBound, PrecisionContract};
        let digest = |scope, tolerance| {
            let target = ObservableTarget::scoped(scope, Some(&ObservableTarget::result(0)));
            let limits = vec![
                PrecisionBound::fidelity_margin(1.85, 0.001660).unwrap(),
                PrecisionBound::relative_rms(tolerance).unwrap(),
            ];
            let policy = PrecisionContract::try_per_observable(PrecisionBound::Exact, [(target, limits)]).unwrap();
            hash_schedule_flags(&ScheduleProgramOptions::for_tests().with_precision(policy))
        };
        let first = digest(0, 0.001);
        assert_eq!(first, digest(0, 0.001));
        assert_ne!(first, digest(1, 0.001));
        assert_ne!(first, digest(0, 0.002));
    }

    #[test]
    fn compile_equiv_digest_distinguishes_bind_owner_plane_and_proof() {
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((12, 0)));
        let options = ScheduleProgramOptions::for_tests();
        let precision = seismic_lang::precision::PrecisionContract::default_fidelity_margin();
        let digest = |owner, plane_index, align_bytes| {
            let bind = seismic_schedule::TensorBindRequirement {
                tensor: seismic_loop_ir::TensorId(owner),
                requirement: seismic_operand::BindRequirement::AlignedStride { plane_index, align_bytes },
            };
            compute_compile_equiv_digest(
                [0; 32], &[], &[], &[bind], &precision, &device, 64, &options,
            ).unwrap()
        };
        let base = digest(0, 0, 16);
        assert_ne!(base, digest(1, 0, 16));
        assert_ne!(base, digest(0, 1, 16));
        assert_ne!(base, digest(0, 0, 32));
    }

    #[test]
    fn compile_equiv_digest_hashes_all_device_spec_legality_fields() {
        let base_device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((12, 0)));
        let options = ScheduleProgramOptions::for_tests();
        let precision = seismic_lang::precision::PrecisionContract::default_fidelity_margin();
        let wiring = [0xabu8; 32];

        let digest_for = |d: &DeviceSpec| {
            compute_compile_equiv_digest(
                wiring,
                &[],
                &[],
                &[],
                &precision,
                d,
                64,
                &options,
            )
            .expect("digest")
        };

        let d_base = digest_for(&base_device);

        let (_, caps, limits, floor, hierarchy) = base_device.clone().into_parts();
        let renamed = DeviceSpec::try_new(
            seismic_operand::PhysicalIdentity::Registry(999),
            caps.clone(),
            limits.clone(),
            floor,
            hierarchy.clone(),
        )
        .expect("renamed device_id");
        assert_eq!(
            d_base,
            digest_for(&renamed),
            "DeviceSpec::device_id must remain identity-invariant"
        );

        let mut diff_regs_limits = limits.clone();
        diff_regs_limits.residency.reported_mut().unwrap().max_regs_per_thread = limits.residency.reported().unwrap().max_regs_per_thread.saturating_sub(32);
        let diff_regs = DeviceSpec::try_new(
            base_device.device_id().clone(),
            caps.clone(),
            diff_regs_limits,
            floor,
            hierarchy.clone(),
        )
        .expect("diff regs");
        assert_ne!(d_base, digest_for(&diff_regs), "max_regs_per_thread must enter digest");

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
        assert_ne!(d_base, digest_for(&diff_u16), "workgroup_16bit must enter digest");

        let mut diff_grid_limits = limits;
        diff_grid_limits.max_grid_dim = [65535, 65535, 1];
        let diff_grid = DeviceSpec::try_new(
            base_device.device_id().clone(),
            caps,
            diff_grid_limits,
            floor,
            hierarchy,
        )
        .expect("diff grid");
        assert_ne!(d_base, digest_for(&diff_grid), "max_grid_dim must enter digest");
    }

    #[test]
    fn hash_device_spec_legality_invariance_and_sensitivity() {
        use seismic_operand::{
            DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits, HostNode,
            MatrixAddressMapping, MatrixAtomScope, MatrixAtomSpec, MatrixLayoutTransparency,
            MatrixOperandLoaderConstraint, MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec,
            OnChipHierarchySpec, PhysicalIdentity, StorageCapabilities, SubgroupOps,
        };

        let make_spec = || {
            DeviceSpec::try_new(
                PhysicalIdentity::Uuid([0x11; 16]),
                DeviceCapabilities {
                    subgroup: SubgroupContract::GuaranteedFixed(32),
                    subgroup_ops: SubgroupOps::FULL,
                    matrix_atoms: vec![MatrixAtomSpec {
                        m: 16,
                        n: 8,
                        k: 16,
                        a: MatrixElem::F16,
                        b: MatrixElem::F16,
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
                    packed_dots: Vec::new(),
                    storage: StorageCapabilities::default(),
                    float_controls: seismic_operand::FloatControlCapabilities::default(),
                    execution_mode_edges: Vec::new(),
                },
                HardExecutionLimits {
                    max_threads_per_cta: 1024,
                    max_local_size: [1024, 1024, 64],
                    residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                        max_ctas_per_sm: 16,
                        max_warps_per_sm: 48,
                        max_regs_per_thread: 255,
                        max_regs_per_sm: 65_536,
                        reg_alloc_granularity: 256,
                    }),
                    max_smem_bytes_per_cta: 48 * 1024,
                    max_static_smem_bytes_per_cta: 48 * 1024,
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [2_147_483_647, 65_535, 65_535],
                    min_buffer_alignment_bytes: 256,
                    supports_in_dispatch_host_poll: true,
                    max_subgroups_per_cta: None,
                },
                DialectVersionFloor::CudaPtx {
                    sm_arch: 89,
                    ptx_major: 8,
                    ptx_minor: 4,
                },
                OnChipHierarchySpec {
                    memory_levels: vec![MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Workgroup,
                        level_name: "smem".to_string(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: Some(100 * 1024),
                        shared_pool_id: None,
                    }],
                    shared_pools: Vec::new(),
                    host_numa_node: HostNode::Node(0),
                    execution_domain_ids: vec![0],
                },
            )
            .expect("valid base DeviceSpec")
        };

        let base = make_spec();
        let base_hash = hash_device_spec_legality(&base);
        let expected: [u8; 32] = Sha256::digest(base.legality_digest_bytes()).into();
        assert_eq!(
            base_hash, expected,
            "hash_device_spec_legality must delegate directly to SHA-256(spec.legality_digest_bytes())"
        );

        // 1. Invariant to hierarchy changes (diagnostic names, static capacities).
        let mut alt_hierarchy = base.hierarchy().clone();
        alt_hierarchy.memory_levels[0].level_name = "renamed_diagnostic_sram".to_string();
        alt_hierarchy.memory_levels[0].capacity_bytes = Some(256 * 1024);
        let perturbed_hierarchy = base
            .clone()
            .with_hierarchy(alt_hierarchy)
            .expect("valid perturbed hierarchy");
        assert_eq!(
            base_hash,
            hash_device_spec_legality(&perturbed_hierarchy),
            "hash_device_spec_legality must be invariant to hierarchy capacities and diagnostic names"
        );

        // A winner memoized before search must distinguish changed pricing
        // even when the exact same machine code remains legal on both targets.
        let options = seismic_schedule::ScheduleProgramOptions::for_device(&base);
        let selection_key = |device| crate::execution::compile::compile_cache_key(
            "fn sample() {}", "sample", &Default::default(),
            &seismic_lang::precision::PrecisionContract::Exact, device, &options,
        );
        assert_ne!(selection_key(&base), selection_key(&perturbed_hierarchy));
        assert_eq!(selection_key(&base), selection_key(&base.clone()));

        // 2. Sensitive to `max_local_size[2]`.
        let (id, caps, mut limits_z, floor, hierarchy) = base.clone().into_parts();
        limits_z.max_local_size[2] = 32;
        let spec_z = DeviceSpec::try_new(id, caps, limits_z, floor, hierarchy).unwrap();
        assert_ne!(
            base_hash,
            hash_device_spec_legality(&spec_z),
            "hash_device_spec_legality must be sensitive to max_local_size[2]"
        );

        // 3. Sensitive to `max_param_bytes`.
        let (id, caps, mut limits_p, floor, hierarchy) = base.clone().into_parts();
        limits_p.max_param_bytes = 2048;
        let spec_p = DeviceSpec::try_new(id, caps, limits_p, floor, hierarchy).unwrap();
        assert_ne!(
            base_hash,
            hash_device_spec_legality(&spec_p),
            "hash_device_spec_legality must be sensitive to max_param_bytes"
        );

        // 4. Sensitive to `loader_a` and `loader_b`.
        let strict_loader = MatrixOperandLoaderConstraint {
            min_align_bytes: 32,
            pitch_multiple_bytes: 32,
            allowed_mappings: vec![MatrixAddressMapping::SwizzledTile],
        };
        let (id, mut caps_a, limits, floor, hierarchy) = base.clone().into_parts();
        caps_a.matrix_atoms[0].loader_a = Some(strict_loader.clone());
        let spec_a = DeviceSpec::try_new(id, caps_a, limits, floor, hierarchy).unwrap();
        let hash_a = hash_device_spec_legality(&spec_a);
        assert_ne!(
            base_hash, hash_a,
            "hash_device_spec_legality must be sensitive to loader_a"
        );

        let (id, mut caps_b, limits, floor, hierarchy) = base.into_parts();
        caps_b.matrix_atoms[0].loader_b = Some(strict_loader);
        let spec_b = DeviceSpec::try_new(id, caps_b, limits, floor, hierarchy).unwrap();
        let hash_b = hash_device_spec_legality(&spec_b);
        assert_ne!(
            base_hash, hash_b,
            "hash_device_spec_legality must be sensitive to loader_b"
        );
        assert_ne!(
            hash_a, hash_b,
            "hash_device_spec_legality must distinguish loader_a vs loader_b"
        );
    }
}
