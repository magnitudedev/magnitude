//! Physics-derived dynamic row-regime partitioning (`derive_regime_cuts`).
//!
//! Replaces hardcoded canonical row cuts (`[2, 9, 129]`) with a deterministic
//! two-phase partition derived from the single-owner physics, roofline,
//! register-budget, recurrence, and grid-limit authorities in `seismic-schedule`:
//!
//! 1. **Phase 1 (`collect_candidate_cuts`)**: Structural scan of the
//!    [`LoopProgram`] to extract physical candidate `M`-knees:
//!    - Non-contraction / non-recurrence ops take an O(1) fast path emitting
//!      zero cuts (1 range `[served]`), unless `served` crosses `max_grid_dim[1]`.
//!    - Contractions emit decode vs multi-row (`2`), roofline matrix-unit
//!      crossover (`M_cross + 1`), `Layout::Mma16` tile-M saturation (`33`, `49`),
//!      MRW register `tile_m` step-ups (`4`, `6`, `8` up to target budget),
//!      grid-Y limit (`max_grid_dim[1] + 1`).
//!    - Linear recurrences emit decode (`2`) and the analytical chunking
//!      crossover (`m_chunk_crossover`).
//! 2. **Phase 2 (Schedule-Equivalence Coalescing)**: Lightweight CPU IR
//!    scheduling (`schedule_program_with_options`) on each candidate sub-range,
//!    coalescing adjacent ranges whose resulting schedules (`step_graph`,
//!    `dag_scratch_plans`, `bind_requirements`) are structurally identical.
//!    Every returned regime therefore corresponds to a genuinely distinct
//!    compiled kernel.

use std::collections::HashSet;

use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::registry::RepresentationKind;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AdmitContract, Block, LoopProgram, Stmt, SymExpr, TensorId, TensorRole, WorkDomainId,
    WorkDomainKind,
};
use seismic_operand::{BackendTarget, OperandFormat, TargetCapabilities};

use crate::participant::max_grid_dim_for_backend;
use crate::physics::{select_recurrence_strategy, RecurrenceAlgebra, RecurrenceProblem};
use crate::planner::{
    format_matches_mma, format_weight_bytes_per_elem, target_has_matrix_unit, ContractionRoofline,
    CpuContractionFormatProfile, CpuRegBudgetOutcome, CpuVectorRegBudget,
};
use crate::{CompiledArtifact, TargetContext};

use super::launch::solve_mrw_tile_m;
use super::{
    schedule_program_with_options, ScheduleError, ScheduleProgramOptions, ServedRowRange,
};

/// One coalesced row-count regime with its already-scheduled [`CompiledArtifact`].
#[derive(Clone, Debug, PartialEq)]
pub struct DerivedRegime {
    pub range: ServedRowRange,
    pub artifact: CompiledArtifact,
}

/// Structural equivalence predicate over every codegen-visible field of a
/// [`CompiledArtifact`]. Two artifacts satisfying this predicate lower to
/// identical backend kernels, so their adjacent row ranges coalesce cleanly.
///
/// For non-MMA kernels (`tile_pipeline().is_none()`), `ScheduledNodeKind::Contract::tile_m`
/// is an informational `StreamingVector` row-tile hint unused by codegen (which
/// reads `MultiRowWarpMapping::tile_m` for MRW and `TilePipelineSpec` for MMA),
/// so it is normalized out to avoid spurious splits across identical MRW schedules.
pub fn artifacts_schedule_equivalent(a: &CompiledArtifact, b: &CompiledArtifact) -> bool {
    if a.dag_scratch_plans() != b.dag_scratch_plans()
        || a.bind_requirements() != b.bind_requirements()
        || a.step_graph().edges() != b.step_graph().edges()
        || a.step_graph().nodes().len() != b.step_graph().nodes().len()
    {
        return false;
    }
    a.step_graph()
        .nodes()
        .iter()
        .zip(b.step_graph().nodes().iter())
        .all(|(na, nb)| step_nodes_schedule_equivalent(na, nb))
}

fn step_nodes_schedule_equivalent(a: &crate::StepNode, b: &crate::StepNode) -> bool {
    match (a, b) {
        (crate::StepNode::Kernel(ka), crate::StepNode::Kernel(kb)) => {
            if ka.grid() != kb.grid()
                || ka.block() != kb.block()
                || ka.budget() != kb.budget()
                || ka.bind_requirements() != kb.bind_requirements()
                || ka.in_dispatch_wait() != kb.in_dispatch_wait()
                || ka.sync_protocol() != kb.sync_protocol()
                || ka.multi_row_warp_mapping() != kb.multi_row_warp_mapping()
                || ka.coordinate_map() != kb.coordinate_map()
                || ka.tile_pipeline() != kb.tile_pipeline()
                || ka.online_softmax_split() != kb.online_softmax_split()
                || ka.prequant_acts() != kb.prequant_acts()
            {
                return false;
            }
            let has_mma = ka.tile_pipeline().is_some();
            let na = &ka.graph().nodes;
            let nb = &kb.graph().nodes;
            if na.len() != nb.len() {
                return false;
            }
            na.iter().zip(nb.iter()).all(|(x, y)| {
                x.work_domains == y.work_domains
                    && x.mapping == y.mapping
                    && x.outputs == y.outputs
                    && scheduled_node_kinds_equivalent(&x.kind, &y.kind, has_mma)
            })
        }
        _ => a == b,
    }
}

fn scheduled_node_kinds_equivalent(
    a: &crate::ScheduledNodeKind,
    b: &crate::ScheduledNodeKind,
    has_mma: bool,
) -> bool {
    if has_mma {
        return a == b;
    }
    match (a, b) {
        (
            crate::ScheduledNodeKind::Contract {
                stmts: sa,
                recipes: ra,
                tile_m: _,
                tile_n: tna,
                tile_k: tka,
                stages: sta,
                use_cp_async: cpa,
                streaming_loads: sla,
                smem_swizzle: swa,
            },
            crate::ScheduledNodeKind::Contract {
                stmts: sb,
                recipes: rb,
                tile_m: _,
                tile_n: tnb,
                tile_k: tkb,
                stages: stb,
                use_cp_async: cpb,
                streaming_loads: slb,
                smem_swizzle: swb,
            },
        ) => {
            sa == sb
                && ra == rb
                && tna == tnb
                && tka == tkb
                && sta == stb
                && cpa == cpb
                && sla == slb
                && swa == swb
        }
        _ => a == b,
    }
}

/// Collect candidate contraction driving [`OperandFormat`]s from `program`'s
/// input/in-out tensors (rank >= 2), ordered tightest-bytes-per-element first.
fn collect_program_contraction_formats(program: &LoopProgram) -> Vec<OperandFormat> {
    let mut formats: Vec<(f64, bool, OperandFormat)> = Vec::new();
    for decl in &program.tensors {
        if !matches!(decl.role, TensorRole::Input | TensorRole::InOut) {
            continue;
        }
        if decl.view.extents.len() < 2 {
            continue;
        }
        let info = seismic_lang::registry::representation_info(decl.view.repr);
        let (is_packed, fmt) = match &info.kind {
            RepresentationKind::Dense(dtype @ (DType::F16 | DType::BF16 | DType::F32)) => {
                (false, OperandFormat::dense(decl.view.repr, *dtype))
            }
            RepresentationKind::Dense(_) => continue,
            RepresentationKind::Packed(_)
            | RepresentationKind::PackedRows(_)
            | RepresentationKind::External(_) => match OperandFormat::from_registry_name(info.name)
            {
                Ok(fmt) => (true, fmt),
                Err(_) => continue,
            },
        };
        if formats.iter().any(|(_, _, existing)| existing == &fmt) {
            continue;
        }
        let bpe = format_weight_bytes_per_elem(&fmt);
        formats.push((bpe, is_packed, fmt));
    }
    formats.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| b.1.cmp(&a.1))
    });
    // Keep the driving format (lowest bytes/elem, preferring packed) plus any
    // distinct quantized formats if a program mixes multiple weight formats.
    let mut result = Vec::new();
    for (idx, (_, is_packed, fmt)) in formats.into_iter().enumerate() {
        if idx == 0 || is_packed {
            result.push(fmt);
        }
    }
    result
}

/// Collect tensor IDs read and written inside `block` (recursing into nested blocks).
fn collect_block_tensor_rw(
    block: &Block,
    reads: &mut HashSet<TensorId>,
    writes: &mut HashSet<TensorId>,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Load { tensor, .. } => {
                reads.insert(*tensor);
            }
            Stmt::Store { tensor, .. } => {
                writes.insert(*tensor);
            }
            Stmt::Repack { src, dst, .. } => {
                reads.insert(*src);
                writes.insert(*dst);
            }
            Stmt::Atomic { tensor, op, .. } => match op {
                AtomicOp::LoadAcquireU64 => {
                    reads.insert(*tensor);
                }
                AtomicOp::StoreReleaseU64 => {
                    writes.insert(*tensor);
                }
                AtomicOp::AwaitSlot | AtomicOp::Add | AtomicOp::Max | AtomicOp::Min => {
                    reads.insert(*tensor);
                    writes.insert(*tensor);
                }
            },
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_block_tensor_rw(then_block, reads, writes);
                collect_block_tensor_rw(else_block, reads, writes);
            }
            Stmt::For { body, .. } => {
                collect_block_tensor_rw(body, reads, writes);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_block_tensor_rw(cond_block, reads, writes);
                collect_block_tensor_rw(body, reads, writes);
            }
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {}
        }
    }
}

/// Collect proven recurrence state-carry tensor IDs: tensors that are BOTH read
/// and written inside a sequential recurrence loop (`WorkDomainKind::SequentialCarry`
/// or non-parallel `Stmt::For` / `Stmt::While`).
fn collect_sequential_carry_tensors(
    block: &Block,
    seq_domains: &HashSet<WorkDomainId>,
    out: &mut HashSet<TensorId>,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For {
                domain,
                parallel,
                body,
                ..
            } => {
                if !*parallel && (seq_domains.is_empty() || seq_domains.contains(domain)) {
                    let mut reads = HashSet::new();
                    let mut writes = HashSet::new();
                    collect_block_tensor_rw(body, &mut reads, &mut writes);
                    for tid in reads.intersection(&writes) {
                        out.insert(*tid);
                    }
                }
                collect_sequential_carry_tensors(body, seq_domains, out);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                let mut reads = HashSet::new();
                let mut writes = HashSet::new();
                collect_block_tensor_rw(cond_block, &mut reads, &mut writes);
                collect_block_tensor_rw(body, &mut reads, &mut writes);
                for tid in reads.intersection(&writes) {
                    out.insert(*tid);
                }
                collect_sequential_carry_tensors(cond_block, seq_domains, out);
                collect_sequential_carry_tensors(body, seq_domains, out);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_sequential_carry_tensors(then_block, seq_domains, out);
                collect_sequential_carry_tensors(else_block, seq_domains, out);
            }
            _ => {}
        }
    }
}

/// Extract `(num_v_heads, head_dim_v, head_dim_k, elem_bytes)` from the proven
/// state-carry tensor (read-and-written inside a sequential recurrence loop),
/// ranked deterministically by state geometry (never by parameter order) so
/// parameter reordering preserves regime cuts.
fn find_recurrence_state_carry_dims(program: &LoopProgram) -> Option<(u32, u32, u32, u32)> {
    let seq_domains: HashSet<WorkDomainId> = program
        .work_domains
        .iter()
        .filter(|d| d.kind == WorkDomainKind::SequentialCarry)
        .map(|d| d.id)
        .collect();
    let mut carry_tensors = HashSet::new();
    collect_sequential_carry_tensors(&program.body, &seq_domains, &mut carry_tensors);

    let mut best: Option<((u64, u32, u32, u32), (u32, u32, u32, u32))> = None;
    for decl in &program.tensors {
        if !carry_tensors.contains(&decl.id) {
            continue;
        }
        if !matches!(
            decl.role,
            TensorRole::InOut | TensorRole::Output | TensorRole::Scratch
        ) {
            continue;
        }
        let exts = &decl.view.extents;
        if exts.len() < 3 {
            continue;
        }
        let n = exts.len();
        let (SymExpr::Const(hv), SymExpr::Const(dv), SymExpr::Const(dk)) = (
            exts[n - 3].simplify(),
            exts[n - 2].simplify(),
            exts[n - 1].simplify(),
        ) else {
            continue;
        };
        if hv > 0 && dv > 0 && dk > 0 {
            let hv_u = hv as u32;
            let dv_u = dv as u32;
            let dk_u = dk as u32;
            let elem_b = decl.view.decoded_dtype.bytes().max(1) as u32;
            let volume = u64::from(hv_u)
                .saturating_mul(u64::from(dv_u))
                .saturating_mul(u64::from(dk_u));
            let key = (volume, hv_u, dv_u, dk_u);
            if best.is_none_or(|(bk, _)| key > bk) {
                best = Some((key, (hv_u, dv_u, dk_u, elem_b)));
            }
        }
    }
    best.map(|(_, dims)| dims)
}

/// Phase 1: Extract sorted, deduplicated candidate row-count cut points strictly
/// inside `(served.min_rows, served_hi_excl)` from the program's structure and
/// target physics/capabilities.
pub(crate) fn collect_candidate_cuts(
    program: &LoopProgram,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    served: ServedRowRange,
) -> Vec<u64> {
    let max_grid_dim = target
        .max_grid_dim
        .unwrap_or_else(|| max_grid_dim_for_backend(caps.backend));
    let served_hi_excl = served.max_rows.map_or(u64::MAX, |m| m.saturating_add(1));

    let mut has_contraction = false;
    let mut has_recurrence = false;
    let mut has_fusible_prologue = program
        .tensors
        .iter()
        .any(|t| matches!(t.role, TensorRole::Scratch));
    let mut contraction_count: u32 = 0;

    for rec in &program.work_domains {
        match rec.kind {
            WorkDomainKind::Contraction => {
                has_contraction = true;
                contraction_count = contraction_count.saturating_add(1);
            }
            WorkDomainKind::SequentialCarry => {
                has_recurrence = true;
            }
            WorkDomainKind::AssociativeReduce => {
                has_fusible_prologue = true;
            }
            _ => {}
        }
    }

    let mut cuts: Vec<u64> = Vec::new();

    // K7: Hardware grid-Y ceiling (CUDA/Vulkan 65535; Metal/CPU u32::MAX never triggers).
    if max_grid_dim[1] < u32::MAX {
        let grid_y_cut = u64::from(max_grid_dim[1]).saturating_add(1);
        if served.max_rows.map_or(true, |m| m > u64::from(max_grid_dim[1])) {
            cuts.push(grid_y_cut);
        }
    }

    // O(1) fast path for row-invariant ops (RMSNorm, RoPE, SiLU, Add, Embed,
    // Argmax, KV scatter, Repack): zero cuts unless crossing max_grid_dim[1].
    if !has_contraction && !has_recurrence {
        cuts.retain(|&c| c > served.min_rows && c < served_hi_excl);
        cuts.sort_unstable();
        cuts.dedup();
        return cuts;
    }

    if has_contraction {
        // K1: Decode (M == 1) vs multi-row (M >= 2).
        cuts.push(2);

        let formats = collect_program_contraction_formats(program);
        let has_mma_unit = target_has_matrix_unit(target, caps.backend);
        let is_cpu = matches!(caps.backend, BackendTarget::Cpu { .. });
        let contract_count_clamped = contraction_count.clamp(1, 2);

        let effective_exact = options.effective_admit(program.admit) == AdmitContract::Exact
            || options.effective_precision(program.admit).is_exact();
        let admit_i8 = options.effective_admit_quantized_act_i8(program.admit);

        for fmt in &formats {
            let roofline = ContractionRoofline::from_physics(&options.physics, fmt);
            let m_cross = roofline.m_crossover();
            let has_compat_mma = has_mma_unit
                && target
                    .supported_mmas
                    .iter()
                    .any(|&spec| format_matches_mma(fmt, spec));

            if has_compat_mma {
                // K4: Roofline StreamingVector -> MatrixUnit crossover.
                cuts.push(u64::from(m_cross).saturating_add(1));
                let prequant_for_m = |probe_m: u32| -> bool {
                    let est_n_tiles = 32u64.saturating_mul(u64::from(contract_count_clamped));
                    super::launch::should_hoist_gpu_prequant_for_contraction(
                        u64::from(probe_m),
                        fmt,
                        None,
                        u32::from(contract_count_clamped),
                        est_n_tiles,
                        2048,
                        admit_i8,
                        effective_exact,
                        target,
                        caps,
                        &options.physics,
                    )
                };
                // K5: Derive MMA tile_m step cuts directly from `plan_contraction`
                // instead of hardcoding Mma16 cut numbers.
                let base_m = m_cross.saturating_add(1);
                if let Ok(base_plan) = crate::planner::plan_contraction_for_backend_with_prequant(
                    base_m,
                    fmt,
                    roofline,
                    has_mma_unit,
                    target,
                    Some(caps.backend),
                    None,
                    prequant_for_m(base_m),
                ) {
                    if let crate::ContractionStrategy::MatrixUnit { mma, tile_m, .. } =
                        base_plan.strategy
                    {
                        let step = mma.m.max(1);
                        let mut prev_tm = tile_m;
                        let mut probe_m = tile_m.saturating_add(1);
                        while probe_m <= target.max_threads_per_cta {
                            let Ok(next_plan) =
                                crate::planner::plan_contraction_for_backend_with_prequant(
                                    probe_m,
                                    fmt,
                                    roofline,
                                    has_mma_unit,
                                    target,
                                    Some(caps.backend),
                                    None,
                                    prequant_for_m(probe_m),
                                )
                            else {
                                break;
                            };
                            let crate::ContractionStrategy::MatrixUnit {
                                tile_m: next_tm, ..
                            } = next_plan.strategy
                            else {
                                break;
                            };
                            if next_tm > prev_tm {
                                cuts.push(u64::from(probe_m));
                                prev_tm = next_tm;
                                probe_m = next_tm.saturating_add(1);
                            } else {
                                break;
                            }
                            if step == 0 {
                                break;
                            }
                        }
                    }
                }
            }

            // K2: MRW register tile_m cap below m_cross (or when no MMA).
            let mrw_ceiling = if has_compat_mma { m_cross } else { u32::MAX };
            if is_cpu {
                let profile = CpuContractionFormatProfile::from_format(fmt);
                let budget = CpuVectorRegBudget::for_target(caps.backend, profile);
                let max_tm = match budget.solve_tile_m(contract_count_clamped, 1) {
                    CpuRegBudgetOutcome::SpillFree { max_tile_m, .. } => max_tile_m,
                    CpuRegBudgetOutcome::OverBudget { .. } => 1,
                };
                for tm in [2u32, 4, 6, 8] {
                    if tm <= max_tm && tm <= mrw_ceiling {
                        cuts.push(u64::from(tm));
                    }
                }
            } else {
                let dummy_m = SymExpr::Param(seismic_loop_ir::ValId(0));
                let cap_rpw2 = solve_mrw_tile_m(
                    mrw_ceiling.min(64),
                    &dummy_m,
                    2,
                    contract_count_clamped,
                    target,
                    &options.physics,
                );
                let cap_rpw1 = solve_mrw_tile_m(
                    mrw_ceiling.min(64),
                    &dummy_m,
                    1,
                    contract_count_clamped,
                    target,
                    &options.physics,
                );
                let max_tm = cap_rpw2.max(cap_rpw1);
                if max_tm > 2 && max_tm <= mrw_ceiling {
                    cuts.push(u64::from(max_tm));
                }
            }
        }
        let _ = has_fusible_prologue;
    }

    // K6: Linear-recurrence chunking crossover derived from the proven
    // state-carry tensor (a tensor both read and written inside a sequential
    // recurrence loop, e.g. `delta` in `gated_delta`) rather than parameter
    // order, so parameter reordering preserves regime cuts.
    if has_recurrence {
        cuts.push(2);
        let phys = &options.physics;
        if let Some((num_v_heads, head_dim_v, head_dim_k, elem_b)) =
            find_recurrence_state_carry_dims(program)
        {
            let prob = RecurrenceProblem {
                algebra: RecurrenceAlgebra::ScalarGatedHouseholder,
                seq_len_m: served.max_rows.and_then(|m| u32::try_from(m).ok()).unwrap_or(256).max(1),
                head_dim_k,
                head_dim_v,
                num_v_heads,
                model_dim: num_v_heads.saturating_mul(head_dim_v),
                operand_elem_bytes: elem_b.min(2).max(1),
                requires_step_exact_stop: false,
                output_proj_liveness_disjoint: false,
            };
            if let Ok(sel) = select_recurrence_strategy(&prob, target, phys) {
                if sel.m_chunk_crossover > 1 && sel.m_chunk_crossover < u32::MAX {
                    cuts.push(u64::from(sel.m_chunk_crossover));
                }
            }
        }
    }

    cuts.retain(|&c| c > served.min_rows && c < served_hi_excl);
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

/// Partition `served` along sorted, strictly-interior `cuts` into contiguous
/// non-empty [`ServedRowRange`]s.
fn partition_served_by_cuts(served: ServedRowRange, cuts: &[u64]) -> Vec<ServedRowRange> {
    let served_hi_excl = served.max_rows.map_or(u64::MAX, |m| m.saturating_add(1));
    let mut ranges = Vec::with_capacity(cuts.len() + 1);
    let mut start = served.min_rows;
    for &cut in cuts {
        if start < cut && cut < served_hi_excl {
            ranges.push(ServedRowRange {
                min_rows: start,
                max_rows: Some(cut - 1),
            });
            start = cut;
        }
    }
    ranges.push(ServedRowRange {
        min_rows: start,
        max_rows: served.max_rows,
    });
    ranges
}

/// Derive the minimal, physics-accurate row-count regimes partitioning `served`
/// for `(program, target, caps, options)`, returning each coalesced range
/// paired with its already-scheduled [`CompiledArtifact`].
pub fn derive_regime_cuts(
    program: &LoopProgram,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    served: ServedRowRange,
) -> Result<Vec<DerivedRegime>, ScheduleError> {
    served
        .validate()
        .map_err(|detail| ScheduleError::InvalidOption { detail })?;

    let cuts = collect_candidate_cuts(program, target, caps, options, served);
    let candidates = partition_served_by_cuts(served, &cuts);

    let mut coalesced: Vec<DerivedRegime> = Vec::with_capacity(candidates.len());
    for range in candidates {
        let mut opts = options.clone();
        opts.row_range = Some(range);
        let mut range_caps = caps;
        range_caps.batch_m = range.representative_batch_m();
        let artifact = schedule_program_with_options(program, target, range_caps, &opts)?;

        if let Some(prev) = coalesced.last_mut() {
            if artifacts_schedule_equivalent(&prev.artifact, &artifact) {
                prev.range.max_rows = range.max_rows;
                continue;
            }
        }
        coalesced.push(DerivedRegime { range, artifact });
    }
    Ok(coalesced)
}

/// Lightweight wrapper over [`derive_regime_cuts`] returning only the coalesced
/// [`ServedRowRange`] partition.
///
/// Takes an O(1) zero-schedule fast path when Phase 1 produces zero candidate
/// cuts (all row-invariant non-contraction / non-recurrence ops whose served
/// range does not cross `max_grid_dim[1]`).
pub fn derive_regime_ranges(
    program: &LoopProgram,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    served: ServedRowRange,
) -> Result<Vec<ServedRowRange>, ScheduleError> {
    served
        .validate()
        .map_err(|detail| ScheduleError::InvalidOption { detail })?;

    let cuts = collect_candidate_cuts(program, target, caps, options, served);
    if cuts.is_empty() {
        return Ok(vec![served]);
    }
    let regimes = derive_regime_cuts(program, target, caps, options, served)?;
    Ok(regimes.into_iter().map(|r| r.range).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::checked::{check_source, SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_loop_ir::AdmitContract;
    use seismic_operand::{MmaElem, MmaSpec};
    use crate::TargetPhysics;

    fn lift_source(src: &str, name: &str) -> LoopProgram {
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: format!("{name}.seismic"),
            text: src.into(),
        }]))
        .expect("check source");
        let entry = checked
            .entry(checked.entry_named(name).expect("entry"), &ElementBindings::new())
            .expect("specialize");
        seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard)
    }

    fn make_physics(
        num_sms: u32,
        l2_bytes: u64,
        stream_bw_gb_s: f64,
        vec_fp32_tflops: f64,
        tc_tflops: f64,
        launch_overhead_us: f64,
        dynamic_caching_union_tax: bool,
    ) -> TargetPhysics {
        TargetPhysics {
            num_sms,
            l2_bytes,
            stream_bw_gb_s,
            vec_fp32_tflops,
            tc_tflops,
            tc_fma_ops_per_clk: 512.0,
            sfu_ops_per_clk: 16.0,
            clock_ghz: 2.4,
            launch_overhead_us,
            has_pdl: false,
            dynamic_caching_union_tax,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 2,
            mem_latency_ns: 200.0,
            l2_bw_gb_s: stream_bw_gb_s * 2.5,
            max_warps_per_sm: 48,
            max_load_vector_bytes: 16,
        }
    }

    fn cuda_sm120_target() -> (TargetContext, TargetCapabilities, TargetPhysics) {
        let target = TargetContext {
            name: "cuda-sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 96 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![
                MmaSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
                MmaSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MmaElem::BF16,
                    b: MmaElem::BF16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
            ],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: Some([i32::MAX as u32, 65_535, 65_535]),
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let phys = make_physics(170, 96 * 1024 * 1024, 1792.0, 105.2, 419.0, 3.0, false);
        (target, caps, phys)
    }

    fn metal_m5_target() -> (TargetContext, TargetCapabilities, TargetPhysics) {
        let target = TargetContext {
            name: "metal-m5".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![
                MmaSpec {
                    m: 32,
                    n: 32,
                    k: 32,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
                MmaSpec {
                    m: 32,
                    n: 32,
                    k: 32,
                    a: MmaElem::BF16,
                    b: MmaElem::BF16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
            ],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: Some([u32::MAX, u32::MAX, u32::MAX]),
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let phys = make_physics(20, 24 * 1024 * 1024, 273.0, 8.04, 32.0, 4.0, true);
        (target, caps, phys)
    }

    fn vulkan_rdna3_target() -> (TargetContext, TargetCapabilities, TargetPhysics) {
        let target = TargetContext {
            name: "vulkan-rdna3".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 64],
            supported_mmas: vec![
                MmaSpec {
                    m: 16,
                    n: 16,
                    k: 16,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
                MmaSpec {
                    m: 16,
                    n: 16,
                    k: 16,
                    a: MmaElem::BF16,
                    b: MmaElem::BF16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
            ],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: Some([65_535, 65_535, 65_535]),
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: false,
                has_int_dot: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let phys = make_physics(60, 64 * 1024 * 1024, 960.0, 61.4, 122.8, 5.0, false);
        (target, caps, phys)
    }

    fn cpu_avx512_target() -> (TargetContext, TargetCapabilities, TargetPhysics) {
        let target = TargetContext {
            name: "cpu-avx512".into(),
            max_threads_per_cta: 16,
            max_ctas_per_sm: 8,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 16384,
            reg_alloc_granularity: 1,
            supported_subgroup_sizes: [16, 16],
            supported_mmas: Vec::new(),
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: false,
                has_avx512_vnni: true,
            },
            batch_m: 1,
        };
        let phys = make_physics(16, 16 * 1024 * 1024, 90.0, 1.2, 1.2, 0.5, false);
        (target, caps, phys)
    }

    #[test]
    fn derive_regime_cuts_collapses_non_contraction_to_single_range() {
        let src = r#"
fn add_residual[M](
    x: &tensor[M, 2048] f32,
    r: &tensor[M, 2048] f32,
    y: &mut tensor[M, 2048] f32,
):
    for m in 0..M:
        for d in 0..2048:
            y[m, d] = x[m, d] + r[m, d]
"#;
        let prog = lift_source(src, "add_residual");
        let served = ServedRowRange {
            min_rows: 1,
            max_rows: Some(4096),
        };

        for (label, (target, caps, phys)) in [
            ("cuda", cuda_sm120_target()),
            ("metal", metal_m5_target()),
            ("vulkan", vulkan_rdna3_target()),
            ("cpu", cpu_avx512_target()),
        ] {
            let opts = ScheduleProgramOptions::for_physics(phys);
            let ranges = derive_regime_ranges(&prog, &target, caps, &opts, served)
                .expect("derive ranges");
            assert_eq!(
                ranges,
                vec![served],
                "{label}: non-contraction must collapse to 1 range"
            );
            let regimes = derive_regime_cuts(&prog, &target, caps, &opts, served)
                .expect("derive regimes");
            assert_eq!(regimes.len(), 1, "{label}: expected 1 compiled regime");
            assert_eq!(regimes[0].range, served);
        }
    }

    #[test]
    fn derive_regime_cuts_emits_chip_accurate_knees_across_backends() {
        let src = r#"
fn linear_f16[M](
    x: &tensor[M, 2048] f16,
    w: &tensor[2048, 2048] f16,
    y: &mut tensor[M, 2048] f32,
):
    for m in 0..M:
        for n in 0..2048:
            let mut acc = 0.0
            for k in 0..2048:
                acc = acc + f32(x[m, k]) * f32(w[n, k])
            y[m, n] = acc
"#;
        let prog = lift_source(src, "linear_f16");
        let served = ServedRowRange {
            min_rows: 1,
            max_rows: Some(4096),
        };

        // CUDA sm_120: AI_ridge = 58.7, F16 (2.0 B/elem) -> M_cross = 59 -> MMA starts at 60.
        let (cuda_target, cuda_caps, cuda_phys) = cuda_sm120_target();
        let cuda_opts = ScheduleProgramOptions::for_physics(cuda_phys);
        let cuda_regimes = derive_regime_cuts(&prog, &cuda_target, cuda_caps, &cuda_opts, served)
            .expect("cuda regimes");
        let cuda_starts: Vec<u64> = cuda_regimes.iter().map(|r| r.range.min_rows).collect();
        assert_eq!(cuda_starts[0], 1);
        assert!(
            cuda_starts.contains(&60),
            "CUDA sm_120 F16 must cut at roofline M_cross+1=60: {cuda_starts:?}"
        );
        assert!(
            !cuda_starts.contains(&129),
            "CUDA sm_120 must not emit arbitrary 129 cut: {cuda_starts:?}"
        );

        // Metal M5 Pro NAX: AI_ridge = 29.5, F16 -> M_cross = 30 -> MMA starts at 31.
        let (metal_target, metal_caps, metal_phys) = metal_m5_target();
        let metal_opts = ScheduleProgramOptions::for_physics(metal_phys);
        let metal_regimes =
            derive_regime_cuts(&prog, &metal_target, metal_caps, &metal_opts, served)
                .expect("metal regimes");
        let metal_starts: Vec<u64> = metal_regimes.iter().map(|r| r.range.min_rows).collect();
        assert_eq!(metal_starts[0], 1);
        assert!(
            metal_starts.contains(&31),
            "Metal M5 F16 must cut at roofline M_cross+1=31: {metal_starts:?}"
        );
        assert!(
            !metal_starts.contains(&129),
            "Metal M5 must not emit arbitrary 129 cut: {metal_starts:?}"
        );

        // Vulkan RDNA3 WMMA: AI_ridge = 64.0, F16 -> M_cross = 64 -> MMA starts at 65.
        let (vk_target, vk_caps, vk_phys) = vulkan_rdna3_target();
        let vk_opts = ScheduleProgramOptions::for_physics(vk_phys);
        let vk_regimes = derive_regime_cuts(&prog, &vk_target, vk_caps, &vk_opts, served)
            .expect("vulkan regimes");
        let vk_starts: Vec<u64> = vk_regimes.iter().map(|r| r.range.min_rows).collect();
        assert_eq!(vk_starts[0], 1);
        assert!(
            vk_starts.contains(&65),
            "Vulkan RDNA3 F16 must cut at roofline M_cross+1=65: {vk_starts:?}"
        );
        assert!(
            !vk_starts.contains(&129),
            "Vulkan RDNA3 must not emit arbitrary 129 cut: {vk_starts:?}"
        );

        // CPU AVX-512 VNNI: no matrix unit, no 129 cut, records actual 2/4/6/8 tile transitions.
        let (cpu_target, cpu_caps, cpu_phys) = cpu_avx512_target();
        let cpu_opts = ScheduleProgramOptions::for_physics(cpu_phys);
        let cpu_regimes = derive_regime_cuts(&prog, &cpu_target, cpu_caps, &cpu_opts, served)
            .expect("cpu regimes");
        let cpu_starts: Vec<u64> = cpu_regimes.iter().map(|r| r.range.min_rows).collect();
        assert_eq!(
            cpu_starts,
            vec![1, 2, 4, 6, 8],
            "CPU AVX-512 without MMA must record actual 2/4/6/8 tile transitions, got {cpu_starts:?}"
        );
    }

    #[test]
    fn recurrence_regime_cuts_invariant_to_tensor_parameter_reordering() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        // Program A: state-carry tensor `state` declared BEFORE write-only rank-3 `out`.
        let src_a = r#"
fn rec_a[M](
    x: &tensor[M, 16, 64] f32,
    state: &mut tensor[16, 64, 64] f32,
    out: &mut tensor[M, 16, 64] f32,
):
    for t in 0..M:
        for h in 0..16:
            for v in 0..64:
                let mut acc = 0.0
                for k in 0..64:
                    let s = state[h, v, k] * 0.9 + x[t, h, k]
                    state[h, v, k] = s
                    acc = acc + s
                out[t, h, v] = acc
"#;
        // Program B: write-only rank-3 `out` (different dims `[M, 16, 64]` or `[4, 16, 64]`)
        // declared BEFORE state-carry tensor `state`.
        let src_b = r#"
fn rec_b[M](
    out: &mut tensor[4, 16, 64] f32,
    x: &tensor[M, 16, 64] f32,
    state: &mut tensor[16, 64, 64] f32,
):
    for t in 0..M:
        for h in 0..16:
            for v in 0..64:
                let mut acc = 0.0
                for k in 0..64:
                    let s = state[h, v, k] * 0.9 + x[t, h, k]
                    state[h, v, k] = s
                    acc = acc + s
                out[0, h, v] = acc
"#;
        let lift = |name: &str, text: &str| {
            let checked = check_source(SourceSet::new(vec![SourceFile {
                path: format!("{name}.seismic"),
                text: text.into(),
            }]))
            .expect("check");
            let entry = checked
                .entry(checked.entry_named(name).expect("entry"), &ElementBindings::new())
                .expect("instantiate");
            seismic_loop_ir::lift_entry(&entry, seismic_loop_ir::AdmitContract::Standard)
        };
        let prog_a = lift("rec_a", src_a);
        let prog_b = lift("rec_b", src_b);

        assert_eq!(
            find_recurrence_state_carry_dims(&prog_a),
            Some((16, 64, 64, 4)),
            "must bind to proven state-carry tensor `state[16, 64, 64]`"
        );
        assert_eq!(
            find_recurrence_state_carry_dims(&prog_a),
            find_recurrence_state_carry_dims(&prog_b),
            "reordering parameters must bind to the exact same state-carry tensor"
        );

        let (target, caps, phys) = cuda_sm120_target();
        let opts = ScheduleProgramOptions::for_physics(phys);
        let served = ServedRowRange::from_half_open(1..513).expect("served range");
        let cuts_a = collect_candidate_cuts(&prog_a, &target, caps, &opts, served);
        let cuts_b = collect_candidate_cuts(&prog_b, &target, caps, &opts, served);
        assert_eq!(
            cuts_a, cuts_b,
            "parameter reordering must preserve recurrence regime cuts"
        );
    }
}
