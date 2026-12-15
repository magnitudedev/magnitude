//! Seismic direct reduction scheduling (`Statement::Reduce(CertifiedLaw)` -> `ScheduledReduce`).
//!
//! Zero AST reverse-engineering: consumes `CertifiedLaw`, `PruneCert`, `PvContractDesc`,
//! `PrecisionContract`, and `ExactFloorSet` directly.

use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::types::DType;
use seismic_lang::program::{ExactFloorSet, TieBreakLaw};
use seismic_loop_ir::compute::{
    CertifiedLaw, IterationDomain, PruneCert, PvContractDesc, ReduceOutput, ScatterMonoidOp,
    SoftmaxHomomorphism, SoftmaxSummaryKind, Statement,
};
use seismic_loop_ir::{SymExpr, TensorId, WorkDomainId};
use seismic_operand::recipe::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixScaleSupport,
};
use seismic_operand::views::{
    evaluate_narrowing_admission_with_floors, NarrowingRangeProof, NarrowingTarget,
};
use seismic_operand::DeviceSpec;

/// Schedule selection for a first-class `Statement::Reduce`.
#[derive(Clone, Debug, PartialEq)]
pub enum ReduceScheduleKind {
    /// Strict source-ordered serial reduction (required under `Exact` or `ExactFloorSet`).
    SerialReduce { preserve_order: bool },
    /// Tiled 2D online-softmax reduction consuming `PvContractDesc` & `summary_maps`.
    FlashAttentionTiled {
        q_tile: u32,
        kv_tile: u32,
        pv_contract: Option<PvContractDesc>,
        summary_maps: Vec<SoftmaxSummaryKind>,
        homomorphism: SoftmaxHomomorphism,
        mma_spec: Option<MatrixAtomSpec>,
        /// P can legally narrow to F16 for an explicitly staged SIMT product.
        simt_f16: bool,
        /// Single-entry width specialization, also carried through realization.
        head_dim_w: Option<u32>,
    },
    /// Decode shape facts. The provider owns split count and launch geometry.
    SplitKvReduce {
        head_dim_w: Option<u32>,
        group_heads: Option<u32>,
        homomorphism: SoftmaxHomomorphism,
        summary_maps: Vec<SoftmaxSummaryKind>,
        has_sink: bool,
    },
    /// Warp/subgroup shuffle + CTA SMEM reduction tree (for `Sum`, `Max`, `Min`,
    /// `ArgMax`, `ArgMin`, `TopK`, `ProductMonoid`, etc.), preserving `pre_prune_body`
    /// unconditionally before any `PruneCert` gate.
    SubgroupAndCtaTree {
        block_threads: u32,
        subgroup_size: u32,
        has_pre_prune: bool,
        prune: Option<PruneCert>,
    },
    /// Scatter-reduction into indirect destination (`use_atomics = !index_certified_unique`).
    ScatterReduceLowered {
        op: ScatterMonoidOp,
        dst: TensorId,
        use_atomics: bool,
    },
}

/// Directly scheduled reduction metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledReduce {
    pub domain: WorkDomainId,
    pub iter_domain: IterationDomain,
    pub law: CertifiedLaw,
    pub kind: ReduceScheduleKind,
    pub outputs: Vec<ReduceOutput>,
    pub has_pre_prune_body: bool,
    pub exact_required: bool,
}

/// Error returned when a reduction statement violates scheduling invariants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReduceScheduleError {
    ExpectedReduceStmt,
    /// `TieBreakLaw::AnyTyingIndex` is forbidden under `Exact` or an active `exact` floor.
    AnyTyingIndexForbiddenUnderExact,
}

fn law_uses_any_tying_index(law: &CertifiedLaw) -> bool {
    match law {
        CertifiedLaw::ArgMax { tie, .. }
        | CertifiedLaw::ArgMin { tie, .. }
        | CertifiedLaw::TopK { tie, .. } => matches!(tie, TieBreakLaw::AnyTyingIndex),
        CertifiedLaw::ProductMonoid { components } => {
            components.iter().any(law_uses_any_tying_index)
        }
        _ => false,
    }
}

/// Returns `true` iff `law` is strictly bit-exact associative and commutative
/// under IEEE-754 / two's-complement arithmetic, so parallel tree reduction
/// (subgroup/CTA and multi-CTA split-reduce) produces the bit-for-bit identical
/// result to serial source-order execution even under `exact fn` / `PrecisionContract::Exact`.
pub fn is_bit_exact_associative_law(law: &CertifiedLaw) -> bool {
    match law {
        CertifiedLaw::Sum { dtype } | CertifiedLaw::Prod { dtype } => {
            matches!(dtype, DType::I32 | DType::U32 | DType::U64 | DType::Bool)
        }
        CertifiedLaw::Max { .. }
        | CertifiedLaw::Min { .. }
        | CertifiedLaw::BitAnd { .. }
        | CertifiedLaw::BitOr { .. }
        | CertifiedLaw::BitXor { .. }
        | CertifiedLaw::FirstMatch { .. } => true,
        CertifiedLaw::ArgMax {
            tie: TieBreakLaw::LowestIndex,
            ..
        } => true,
        CertifiedLaw::ProductMonoid { components } => {
            !components.is_empty() && components.iter().all(is_bit_exact_associative_law)
        }
        CertifiedLaw::ArgMax { .. }
        | CertifiedLaw::ArgMin { .. }
        | CertifiedLaw::TopK { .. }
        | CertifiedLaw::OnlineSoftmaxMerge { .. }
        | CertifiedLaw::ScatterReduce { .. } => false,
    }
}

/// Hardware and problem context for hardware-grounded reduction scheduling.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReduceScheduleContext {
    /// Representative batch row count `M` (from served row range or `TargetCapabilities`).
    pub batch_rows: Option<u32>,
    /// Head width specialized by the caller for a single entry.
    pub head_dim_w: Option<u32>,
    /// Query heads per KV group (`G`) when statically proven.
    pub group_heads: Option<u32>,
    /// Static/known KV work bound (tokens); `None` when dynamic/symbolic.
    pub kv_work_bound: Option<u32>,
    /// Whether the target backend is CPU (`BackendTarget::Cpu`).
    pub is_cpu: bool,
    /// Whether the KV iteration domain is statically proven independent of the query row axis
    /// (required to admit cross-query `FlashAttentionTiled` KV tile sharing).
    pub has_proven_common_kv: bool,
}

fn static_iter_extent(iter_domain: &IterationDomain) -> Option<u32> {
    match iter_domain {
        IterationDomain::Range {
            start, end, step, ..
        } => match (start.simplify(), end.simplify(), step.simplify()) {
            (SymExpr::Const(s), SymExpr::Const(e), SymExpr::Const(st)) if e > s && st > 0 => {
                u32::try_from((e - s + st - 1) / st).ok()
            }
            (SymExpr::Const(s), SymExpr::Const(e), SymExpr::Const(st)) if e <= s && st > 0 => {
                Some(0)
            }
            _ => None,
        },
        IterationDomain::Chained { segments, .. } if !segments.is_empty() => {
            let mut sum = 0u32;
            for seg in segments {
                sum = sum.checked_add(static_iter_extent(seg)?)?;
            }
            Some(sum)
        }
        _ => None,
    }
}

fn static_head_dim(
    value_extents: &[SymExpr],
    pv_value_map: Option<&PvContractDesc>,
) -> u32 {
    let sym = pv_value_map
        .map(|p| &p.head_dim)
        .or_else(|| value_extents.last());
    match sym.map(|e| e.simplify()) {
        Some(SymExpr::Const(w)) if w > 0 => u32::try_from(w).unwrap_or(128),
        _ => 128,
    }
}

/// Machine-checked narrowing proof for FlashAttention-2 (`Q @ K^T`, softmax
/// probabilities `P`, `P @ V`) before admitting `F32 -> F16/BF16` or
/// cross-16-bit (`BF16 <-> F16`) narrowing.
///
/// - Softmax probabilities `P = exp(s - m) ∈ [0, 1]` carry a genuine finite
///   range proof (`0 <= P <= 1 <= 65504.0`), but still require full
///   `PrecisionContract` / `ExactFloorSet` / alias-provenance admission.
/// - `Q`, `K`, `V` operands of wider exponent (`F32` or `BF16` into `F16`)
///   require BOTH full `PrecisionContract` admission AND an explicit
///   [`NarrowingRangeProof`] proving finite no-overflow / no-underflow range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fa2NarrowingProof {
    pub target: NarrowingTarget,
    pub probabilities_range_proven: bool,
    pub qkv_src_dtype: Option<DType>,
    pub qkv_range_proof: NarrowingRangeProof,
}

/// Prove whether FlashAttention-2 may legally narrow softmax probabilities `P`
/// (`F32 -> target`) and (when `qkv_src_dtype` is `Some`) `Q`/`K`/`V` operands
/// (`qkv_src_dtype -> target`) under the full `PrecisionContract`, `ExactFloorSet`,
/// `DeclaredProvenance`, and explicit [`NarrowingRangeProof`].
#[allow(clippy::too_many_arguments)]
pub fn prove_fa2_narrowing(
    target: NarrowingTarget,
    qkv_src_dtype: Option<DType>,
    qkv_range_proof: NarrowingRangeProof,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    site_exact_floor: bool,
    precision_target: Option<&ObservableTarget>,
    provenance: &DeclaredProvenance,
    hardware_capable: bool,
) -> Result<Fa2NarrowingProof, String> {
    if !matches!(target, NarrowingTarget::F16 | NarrowingTarget::Bf16) {
        return Err(format!(
            "FA2 narrowing target must be F16 or Bf16, got {target:?}"
        ));
    }
    if !hardware_capable {
        return Err(format!("target hardware does not support FA2 {target:?} path"));
    }

    // 1. Softmax probabilities P = exp(s - m) ∈ [0, 1] have a genuine finite
    //    range proof (bounded in [0, 1], free of F16 overflow 65504.0), while
    //    still requiring full PrecisionContract / ExactFloorSet admission.
    let p_range = NarrowingRangeProof {
        weight_fits_f16: true,
        activation_range_proven: true,
    };
    let p_report = evaluate_narrowing_admission_with_floors(
        DType::F32,
        target,
        precision,
        exact_floors,
        site_exact_floor,
        precision_target,
        provenance,
        hardware_capable,
        p_range.is_proven_for(DType::F32, target),
        None,
    );
    if !p_report.numerically_admissible {
        return Err(format!(
            "FA2 softmax probability narrowing F32 -> {target:?} rejected by precision contract / exact floor"
        ));
    }

    // 2. Q / K / V operand narrowing (when wider or incomparable source dtype).
    if let Some(src_dt) = qkv_src_dtype {
        let is_identity = matches!(
            (src_dt, target),
            (DType::F16, NarrowingTarget::F16) | (DType::BF16, NarrowingTarget::Bf16)
        );
        if !is_identity {
            let range_proven = qkv_range_proof.is_proven_for(src_dt, target);
            let qkv_report = evaluate_narrowing_admission_with_floors(
                src_dt,
                target,
                precision,
                exact_floors,
                site_exact_floor,
                precision_target,
                provenance,
                hardware_capable,
                range_proven,
                None,
            );
            if !qkv_report.numerically_admissible {
                return Err(format!(
                    "FA2 Q/K/V narrowing {src_dt:?} -> {target:?} rejected (range_proof_required={}, range_proven={range_proven})",
                    qkv_report.range_proof_required
                ));
            }
        }
    }

    Ok(Fa2NarrowingProof {
        target,
        probabilities_range_proven: true,
        qkv_src_dtype,
        qkv_range_proof,
    })
}

/// Select a hardware-supported F16/BF16 -> F32 [`MatrixAtomSpec`] for two-contract
/// (`Q @ K^T` + `P @ V`) FlashAttention-2 when [`prove_fa2_narrowing`] proves
/// narrowing softmax probabilities `P` (`F32 -> F16/BF16`) under `precision`
/// and `head_dim_w` tiles cleanly.
fn select_flash_attention_matrix_atom<'a>(
    head_dim_w: u32,
    exact_required: bool,
    exact_floor: bool,
    precision_target: Option<&ObservableTarget>,
    device: &'a DeviceSpec,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
) -> Option<&'a MatrixAtomSpec> {
    if exact_required || head_dim_w == 0 {
        return None;
    }
    let limits = device.limits();
    let max_threads = limits.max_threads_per_cta.max(1);
    let mut best: Option<&'a MatrixAtomSpec> = None;
    for handle in device.matrix_atom_handles() {
        let atom = handle.spec();
        let scope_legal = match atom.scope {
            MatrixAtomScope::Subgroup => handle.is_subgroup_legal(),
            MatrixAtomScope::Threadgroup { simdgroups } => {
                let sg = atom
                    .required_subgroup_size
                    .or_else(|| device.capabilities().subgroup.preferred_fixed_width());
                handle.is_subgroup_legal()
                    && seismic_operand::recipe::matrix_atom_scope_legal_for_dialect(
                        atom,
                        device.dialect_floor(),
                    )
                    && u32::from(simdgroups.get()).is_power_of_two()
                    && sg.is_some_and(|w| {
                        u32::from(simdgroups.get()).saturating_mul(w) <= max_threads
                    })
            }
            MatrixAtomScope::Thread
            | MatrixAtomScope::Warpgroup { .. }
            | MatrixAtomScope::CtaGroup { .. } => false,
        };
        if !scope_legal
            || !matches!(atom.scale_support, MatrixScaleSupport::None)
            || atom.acc != MatrixElem::F32
            || atom.a != atom.b
            || atom.m < 8
            || atom.n < 8
            || atom.k < 8
            || head_dim_w % atom.k != 0
            || head_dim_w % atom.n != 0
        {
            continue;
        }
        let elem_dt = match atom.a {
            MatrixElem::F16 => NarrowingTarget::F16,
            MatrixElem::BF16 => NarrowingTarget::Bf16,
            _ => continue,
        };
        if prove_fa2_narrowing(
            elem_dt,
            None,
            NarrowingRangeProof::default(),
            precision,
            exact_floors,
            exact_floor,
            precision_target,
            provenance,
            true,
        )
        .is_err()
        {
            continue;
        }
        // Prefer larger cooperative/subgroup MMA throughput (m*n*k), breaking ties
        // by F16 (10-bit mantissa) over BF16 (7-bit mantissa) for softmax probabilities.
        let rank = |a: &MatrixAtomSpec| {
            (
                u64::from(a.m)
                    .saturating_mul(u64::from(a.n))
                    .saturating_mul(u64::from(a.k)),
                usize::from(a.a == MatrixElem::F16),
            )
        };
        if best.is_none_or(|prev| rank(atom) > rank(prev)) {
            best = Some(atom);
        }
    }
    best
}

/// Select the largest hardware-feasible `(q_tile, kv_tile, matrix_atom)` for `FlashAttentionTiled`
/// respecting `batch_m`, `group_heads` (GQA packing `q_tile_eff = q_tile * G`),
/// optional `kv_bound`, `head_dim_w`, subgroup size, CTA thread limit, register budget, and
/// CTA SMEM capacity. Returns `None` only when hardware tile resources cannot fit (never an
/// arbitrary batch-size cutoff; `DevicePhysics` decides between FlashAttention and Split-KV).
fn select_feasible_flash_attention_tile<'a>(
    batch_m: u32,
    group_heads: u32,
    kv_bound: Option<u32>,
    head_dim_w: u32,
    device: &'a DeviceSpec,
    preferred_atom: Option<&'a MatrixAtomSpec>,
) -> Option<(u32, u32, Option<&'a MatrixAtomSpec>)> {
    let limits = device.limits();
    let sg = preferred_atom
        .and_then(|atom| atom.required_subgroup_size)
        .or_else(|| device.capabilities().subgroup.preferred_fixed_width())?;
    let max_threads = limits.max_threads_per_cta;
    if sg > max_threads {
        return None;
    }
    let smem_budget = limits
        .max_smem_bytes_per_cta
        .saturating_sub(limits.reserved_smem_bytes_per_cta.max(1024));
    let max_regs = limits.residency.reported().map(|r| r.max_regs_per_thread);
    let g = group_heads.max(1);

    let max_q = batch_m.next_power_of_two().min(64);
    let max_kv = kv_bound
        .map(|k| k.next_power_of_two().clamp(16, 64))
        .unwrap_or(64);

    // 1. Try hardware two-MMA (`Q @ K^T` + `P @ V`) tile geometry first with GQA packing
    //    (`q_tile_eff = (q_tile * G).next_multiple_of(atom.m)`, `kv_tile` aligned to `atom.n` & `atom.k`).
    if let Some(atom) = preferred_atom {
        let q_candidates: &[u32] = if g > 1 {
            &[16, 8, 4, 2]
        } else {
            &[32, 16, 8, 4, 2]
        };
        for &q_tile in q_candidates {
            if q_tile > max_q {
                continue;
            }
            let q_rows_active = q_tile.saturating_mul(g);
            if q_rows_active > 64 {
                continue;
            }
            let q_eff = q_rows_active.next_multiple_of(atom.m);
            if q_eff > 64 {
                continue;
            }
            for &kv_tile in &[64u32, 32, 16] {
                if kv_tile > max_kv
                    || kv_tile < atom.n
                    || kv_tile < atom.k
                    || kv_tile % atom.n != 0
                    || kv_tile % atom.k != 0
                {
                    continue;
                }
                // Check SMEM with resident O first, then non-resident (`resident_w = 0`,
                // `w_tile = lcm(atom.k, atom.n)`) so cooperative Apple10 NAX 32x32x32
                // tiles fit 32 KiB threadgroup memory.
                let q_smem = u64::from(q_eff)
                    .saturating_mul(u64::from(head_dim_w))
                    .saturating_mul(2);
                let kv_smem = 2u64
                    .saturating_mul(u64::from(kv_tile))
                    .saturating_mul(u64::from(head_dim_w))
                    .saturating_mul(2);
                let sp_smem = u64::from(q_eff)
                    .saturating_mul(u64::from(kv_tile))
                    .saturating_mul(6);
                let o_smem = u64::from(q_eff)
                    .saturating_mul(u64::from(head_dim_w))
                    .saturating_mul(4);
                let stats_smem = u64::from(q_eff).saturating_mul(12);
                let resident_total = q_smem
                    .saturating_add(kv_smem)
                    .saturating_add(sp_smem)
                    .saturating_add(o_smem)
                    .saturating_add(stats_smem);
                if resident_total <= u64::from(smem_budget) {
                    return Some((q_tile, kv_tile, Some(atom)));
                }
                // Non-resident (`resident_w = 0`) streams one `w_tile` panel at a time.
                let gcd = {
                    let (mut a, mut b) = (atom.k, atom.n);
                    while b != 0 {
                        let t = a % b;
                        a = b;
                        b = t;
                    }
                    a.max(1)
                };
                let w_tile = (atom.k / gcd).saturating_mul(atom.n);
                if w_tile > 0 && head_dim_w % w_tile == 0 {
                    let streaming_q = u64::from(q_eff)
                        .saturating_mul(u64::from(w_tile))
                        .saturating_mul(2);
                    let streaming_kv = 2u64
                        .saturating_mul(u64::from(kv_tile))
                        .saturating_mul(u64::from(w_tile))
                        .saturating_mul(2);
                    let streaming_spv = (u64::from(q_eff) * u64::from(w_tile) * 4)
                        .max(u64::from(q_eff) * u64::from(kv_tile) * 4);
                    let streaming_p = (u64::from(q_eff) * u64::from(kv_tile) * 2)
                        .max(u64::from(atom.m) * u64::from(atom.n) * 4);
                    let streaming_total = streaming_q
                        .saturating_add(streaming_kv)
                        .saturating_add(streaming_spv)
                        .saturating_add(streaming_p)
                        .saturating_add(stats_smem);
                    if streaming_total <= u64::from(smem_budget) {
                        return Some((q_tile, kv_tile, Some(atom)));
                    }
                }
            }
        }
    }

    // 2. Non-MMA tiled fallback (when target has no compatible MMA or tight SMEM).
    for &q_tile in &[64u32, 32, 16, 8, 4, 2] {
        if q_tile > max_q {
            continue;
        }
        for &kv_tile in &[64u32, 32, 16] {
            if kv_tile > max_kv {
                continue;
            }
            // SMEM: K[kv_tile, W] + V[kv_tile, W] (2B/elem staged) + S[q_tile, kv_tile] (4B/elem).
            let kv_smem = 2u64
                .saturating_mul(u64::from(kv_tile))
                .saturating_mul(u64::from(head_dim_w))
                .saturating_mul(2);
            let s_smem = u64::from(q_tile)
                .saturating_mul(u64::from(kv_tile))
                .saturating_mul(4);
            if kv_smem.saturating_add(s_smem) > u64::from(smem_budget) {
                continue;
            }
            // Register pressure per thread for Q/O accumulators + tile scores.
            let cta_threads = q_tile
                .saturating_mul(sg)
                .min(max_threads)
                .max(sg);
            let acc_regs = q_tile
                .saturating_mul(head_dim_w)
                .div_ceil(cta_threads);
            let score_regs = q_tile
                .saturating_mul(kv_tile)
                .div_ceil(cta_threads);
            if max_regs.is_some_and(|limit| acc_regs.saturating_add(score_regs).saturating_add(32) > limit) {
                continue;
            }
            return Some((q_tile, kv_tile, None));
        }
    }
    None
}

/// Directly schedule a `Statement::Reduce` into [`ScheduledReduce`] using only
/// [`DeviceSpec`], `PrecisionContract`, `ExactFloorSet`, and optional batch row count.
pub fn schedule_reduce_for_device_spec(
    stmt: &Statement,
    device: &DeviceSpec,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
    batch_rows: Option<u32>,
) -> Result<ScheduledReduce, ReduceScheduleError> {
    let has_proven_common_kv = match stmt {
        Statement::Reduce { iter_domain, .. } => matches!(iter_domain, IterationDomain::Range { .. }),
        _ => false,
    };
    let is_cpu = super::device_is_cpu(device);
    let ctx = ReduceScheduleContext {
        batch_rows,
        is_cpu,
        has_proven_common_kv,
        ..Default::default()
    };
    schedule_reduce_with_context_for_device_spec(
        stmt,
        device,
        precision,
        exact_floors,
        provenance,
        &ctx,
    )
}

/// Directly schedule a `Statement::Reduce` into [`ScheduledReduce`] with full hardware
/// and enclosing-loop context (`M`, `KV`, `G`, `is_cpu`, KV work bound)
/// directly against [`DeviceSpec`].
pub fn schedule_reduce_with_context_for_device_spec(
    stmt: &Statement,
    device: &DeviceSpec,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
    ctx: &ReduceScheduleContext,
) -> Result<ScheduledReduce, ReduceScheduleError> {
    let Statement::Reduce {
        domain,
        iter_domain,
        law,
        pre_prune_body,
        prune,
        outputs,
        exact_floor,
        precision_target,
        ..
    } = stmt
    else {
        return Err(ReduceScheduleError::ExpectedReduceStmt);
    };

    schedule_reduce_fields_with_context_for_device_spec(
        *domain,
        iter_domain,
        law,
        pre_prune_body.is_some(),
        prune.as_ref(),
        outputs,
        *exact_floor,
        precision_target.as_ref(),
        device,
        precision,
        exact_floors,
        provenance,
        ctx,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn schedule_reduce_fields_for_device_spec(
    domain: WorkDomainId,
    iter_domain: &IterationDomain,
    law: &CertifiedLaw,
    has_pre_prune_body: bool,
    prune: Option<&PruneCert>,
    outputs: &[ReduceOutput],
    exact_floor: bool,
    precision_target: Option<&ObservableTarget>,
    device: &DeviceSpec,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
    batch_rows: Option<u32>,
) -> Result<ScheduledReduce, ReduceScheduleError> {
    let is_cpu = super::device_is_cpu(device);
    let ctx = ReduceScheduleContext {
        batch_rows,
        is_cpu,
        has_proven_common_kv: matches!(iter_domain, IterationDomain::Range { .. }),
        ..Default::default()
    };
    schedule_reduce_fields_with_context_for_device_spec(
        domain,
        iter_domain,
        law,
        has_pre_prune_body,
        prune,
        outputs,
        exact_floor,
        precision_target,
        device,
        precision,
        exact_floors,
        provenance,
        &ctx,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn schedule_reduce_fields_with_context_for_device_spec(
    domain: WorkDomainId,
    iter_domain: &IterationDomain,
    law: &CertifiedLaw,
    has_pre_prune_body: bool,
    prune: Option<&PruneCert>,
    outputs: &[ReduceOutput],
    exact_floor: bool,
    precision_target: Option<&ObservableTarget>,
    device: &DeviceSpec,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
    ctx: &ReduceScheduleContext,
) -> Result<ScheduledReduce, ReduceScheduleError> {
    let limits = device.limits();
    let exact_required =
        exact_floors.requires_exact(precision, exact_floor, precision_target, provenance);

    if exact_required && law_uses_any_tying_index(law) {
        return Err(ReduceScheduleError::AnyTyingIndexForbiddenUnderExact);
    }

    let caps = device.capabilities();
    let reduction_width = caps.subgroup.full_widths().find(|&w| {
        w <= limits.max_threads_per_cta && caps.subgroup_ops.supports_reduction()
    });
    let kind = match law {
        // ScatterReduce MUST always preserve `dst`, `op`, and `use_atomics` even under `Exact`!
        CertifiedLaw::ScatterReduce {
            op,
            dst,
            index_certified_unique,
            ..
        } => ReduceScheduleKind::ScatterReduceLowered {
            op: *op,
            dst: *dst,
            use_atomics: !*index_certified_unique,
        },
        _ if exact_required && !is_bit_exact_associative_law(law) => {
            ReduceScheduleKind::SerialReduce {
                preserve_order: true,
            }
        }
        CertifiedLaw::OnlineSoftmaxMerge {
            homomorphism,
            value_extents,
            pv_value_map,
            summary_maps,
            sink,
            ..
        } => {
            let has_workgroup_parallelism = limits.max_smem_bytes_per_cta > 0
                && limits.max_threads_per_cta > 1
                && reduction_width.is_some()
                && !ctx.is_cpu;
            if !has_workgroup_parallelism {
                // Targets without CTA workgroup SMEM + multi-lane subgroups use the
                // direct serial online-softmax realization (never GPU SMEM FlashAttention
                // tiling or multi-CTA Split-KV).
                ReduceScheduleKind::SerialReduce {
                    preserve_order: false,
                }
            } else {
                let batch_m = ctx.batch_rows.unwrap_or(1).max(1);
                let group_heads = ctx.group_heads.unwrap_or(1).max(1);
                let kv_bound = ctx.kv_work_bound.or_else(|| static_iter_extent(iter_domain));
                let head_dim_w = ctx.head_dim_w
                    .unwrap_or_else(|| static_head_dim(value_extents, pv_value_map.as_ref()));

                // ONLY emit `FlashAttentionTiled` when the KV source is statically proven
                // row-invariant (`ctx.has_proven_common_kv`, covering both static `Range` and
                // production `Chained(visible[row, ..], fresh[row])` with row-invariant K/V
                // backing loads) and hardware tile resources admit cross-query reuse.
                // Row-dependent page tables (`page_table[row, t]`) fail closed to direct / Split-KV.
                // Zero arbitrary batch-size cutoffs: any `M >= 2` whose tile fits hardware
                // resources is admitted so `DevicePhysics` picks between FlashAttention and Split-KV.
                if ctx.has_proven_common_kv && pv_value_map.is_some() {
                    let preferred_atom = select_flash_attention_matrix_atom(
                        head_dim_w,
                        exact_required,
                        exact_floor,
                        precision_target,
                        device,
                        precision,
                        exact_floors,
                        provenance,
                    );
                    let max_q = batch_m.next_power_of_two().min(64);
                    let is_vulkan = matches!(
                        device.dialect_floor(),
                        seismic_operand::DialectVersionFloor::VulkanSpirv { .. }
                    );
                    let simt_f16 = !exact_required
                        && prove_fa2_narrowing(
                            NarrowingTarget::F16,
                            None,
                            NarrowingRangeProof::default(),
                            precision,
                            exact_floors,
                            exact_floor,
                            precision_target,
                            provenance,
                            is_vulkan,
                        )
                        .is_ok();
                    let simt = simt_f16.then(|| {
                        device.capabilities().subgroup.full_widths().find_map(|sg| {
                            super::providers::reduce_attention::simt_layouts(
                                device, sg, head_dim_w, 1, group_heads > 1,
                            )
                            .find(|l| l.q_tile <= max_q)
                        })
                    }).flatten();
                    // The reduction needs a feasibility witness only. The
                    // provider resolves all layouts against proven dimensions.
                    let feasible = simt.map(|l| (l.q_tile, l.kv_tile, preferred_atom))
                        .or_else(|| select_feasible_flash_attention_tile(
                            batch_m, group_heads, kv_bound, head_dim_w,
                            device, preferred_atom,
                        ));
                    if let Some((q_tile, kv_tile, atom)) = feasible {
                        return Ok(ScheduledReduce {
                            domain,
                            iter_domain: iter_domain.clone(),
                            law: law.clone(),
                            kind: ReduceScheduleKind::FlashAttentionTiled {
                                q_tile,
                                kv_tile,
                                pv_contract: pv_value_map.clone(),
                                summary_maps: summary_maps.clone(),
                                homomorphism: *homomorphism,
                                mma_spec: atom.cloned(),
                                simt_f16: simt.is_some(),
                                head_dim_w: ctx.head_dim_w,
                            },
                            outputs: outputs.to_vec(),
                            has_pre_prune_body,
                            exact_required,
                        });
                    }
                }

                ReduceScheduleKind::SplitKvReduce {
                    head_dim_w: ctx.head_dim_w,
                    group_heads: ctx.group_heads,
                    homomorphism: *homomorphism,
                    summary_maps: summary_maps.clone(),
                    has_sink: sink.is_some(),
                }
            }
        }
        _ => match reduction_width {
            Some(sg) => {
                // Shuffles require complete subgroups, including the final wave.
                let block_threads = (limits.max_threads_per_cta.min(256) / sg).max(1) * sg;
                ReduceScheduleKind::SubgroupAndCtaTree {
                    block_threads,
                    subgroup_size: sg,
                    has_pre_prune: has_pre_prune_body,
                    prune: prune.cloned(),
                }
            }
            None => ReduceScheduleKind::SerialReduce { preserve_order: true },
        },
    };

    Ok(ScheduledReduce {
        domain,
        iter_domain: iter_domain.clone(),
        law: law.clone(),
        kind,
        outputs: outputs.to_vec(),
        has_pre_prune_body,
        exact_required,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_devices::{build_device_spec, TestDeviceParams};
    use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
    use seismic_lang::program::{ExactFloorSet, NanPolicy};
    use seismic_loop_ir::compute::{
        ComputationBlock, PvContractDesc, SoftmaxHomomorphism, SoftmaxSummaryKind,
    };
    use seismic_loop_ir::{AxisId, ControlScopeId, TensorId, ValId};
    use seismic_operand::{
        DeviceSpec, DialectVersionFloor, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
        MatrixLayoutTransparency, MatrixScaleSupport,
    };

    fn test_gpu_spec(dialect: DialectVersionFloor, atoms: Vec<MatrixAtomSpec>, smem: u32) -> DeviceSpec {
        build_device_spec(TestDeviceParams {
            dialect_floor: dialect,
            matrix_atoms: atoms,
            max_smem_bytes_per_cta: smem,
            subgroup_sizes: [32, 32],
            ..Default::default()
        })
    }

    fn softmax_stmt(iter_domain: IterationDomain, head_dim: i64) -> Statement {
        Statement::Reduce {
            domain: WorkDomainId(0),
            iter_domain,
            law: CertifiedLaw::OnlineSoftmaxMerge {
                pivot_dtype: DType::F32,
                accum_dtype: DType::F32,
                homomorphism: SoftmaxHomomorphism::Exp2,
                value_extents: vec![SymExpr::Const(head_dim)],
                pv_value_map: Some(PvContractDesc {
                    history_kv: None,
                    value_tensor: TensorId(3),
                    aux_planes: vec![],
                    value_access_map: vec![],
                    head_dim: SymExpr::Const(head_dim),
                }),
                summary_maps: vec![
                    SoftmaxSummaryKind::MaxScore,
                    SoftmaxSummaryKind::SumExp,
                    SoftmaxSummaryKind::ValidBit,
                ],
                sink: None,
                nan: NanPolicy::Propagate,
            },
            pre_prune_body: None,
            prune: None,
            element_body: ComputationBlock {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
            outputs: vec![ReduceOutput::Scalar {
                dst: ValId(0),
                dtype: DType::F32,
            }],
            exact_floor: false,
            precision_target: Some(ObservableTarget::result(0)),
        }
    }

    #[test]
    fn phase2b_prefill_attention_admits_short_batch_without_16_8_cutoff() {
        let mma16 = MatrixAtomSpec {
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
        };
        let cuda = test_gpu_spec(
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            vec![mma16],
            96 * 1024,
        );
        let range = IterationDomain::Range {
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(256),
            step: SymExpr::Const(1),
        };
        let chained = IterationDomain::Chained {
            ordinal_axis: AxisId(0),
            elem_axis: AxisId(1),
            source_tag_val: ValId(99),
            segments: vec![range.clone()],
        };
        let prec = PrecisionContract::default_fidelity_margin();
        let floors = ExactFloorSet::default();
        let prov = DeclaredProvenance::default();

        // M=4 G=4 (previously blocked by hardcoded min_batch_m=8) -> FlashAttentionTiled.
        let verify_ctx = ReduceScheduleContext {
            batch_rows: Some(4),
            group_heads: Some(4),
            kv_work_bound: Some(256),
            is_cpu: false,
            has_proven_common_kv: true,
            head_dim_w: Some(64),
        };
        let sched_m4 = schedule_reduce_with_context_for_device_spec(
            &softmax_stmt(range.clone(), 64),
            &cuda,
            &prec,
            &floors,
            &prov,
            &verify_ctx,
        )
        .unwrap();
        assert!(
            matches!(sched_m4.kind, ReduceScheduleKind::FlashAttentionTiled { .. }),
            "M=4 G=4 must be admitted to FlashAttentionTiled without 16/8 cutoff, got {:?}",
            sched_m4.kind
        );

        // M=12 Chained (previously blocked by hardcoded min_batch_m=16) -> FlashAttentionTiled.
        let chained_ctx = ReduceScheduleContext {
            batch_rows: Some(12),
            group_heads: Some(2),
            kv_work_bound: Some(256),
            is_cpu: false,
            has_proven_common_kv: true,
            head_dim_w: Some(64),
        };
        let sched_m12 = schedule_reduce_with_context_for_device_spec(
            &softmax_stmt(chained, 64),
            &cuda,
            &prec,
            &floors,
            &prov,
            &chained_ctx,
        )
        .unwrap();
        assert!(
            matches!(sched_m12.kind, ReduceScheduleKind::FlashAttentionTiled { .. }),
            "M=12 Chained must be admitted without 16 cutoff, got {:?}",
            sched_m12.kind
        );

        // M=1 G=1 decode still cleanly routes to SplitKvReduce; Exact still SerialReduce.
        let decode_ctx = ReduceScheduleContext {
            batch_rows: Some(1),
            group_heads: Some(1),
            kv_work_bound: Some(256),
            is_cpu: false,
            has_proven_common_kv: true,
            head_dim_w: Some(64),
        };
        let sched_m1 = schedule_reduce_with_context_for_device_spec(
            &softmax_stmt(range.clone(), 64),
            &cuda,
            &prec,
            &floors,
            &prov,
            &decode_ctx,
        )
        .unwrap();
        assert!(matches!(sched_m1.kind, ReduceScheduleKind::SplitKvReduce { .. }));

        let sched_exact = schedule_reduce_with_context_for_device_spec(
            &softmax_stmt(range, 64),
            &cuda,
            &PrecisionContract::Exact,
            &floors,
            &prov,
            &verify_ctx,
        )
        .unwrap();
        assert!(matches!(sched_exact.kind, ReduceScheduleKind::SerialReduce { preserve_order: true }));
    }

    #[test]
    fn phase2b_apple10_nax_threadgroup_atom_admitted_in_reduce() {
        let nax32 = MatrixAtomSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Threadgroup {
                simdgroups: std::num::NonZeroU8::new(4).unwrap(),
            },
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let apple10 = test_gpu_spec(
            DialectVersionFloor::MetalMsl {
                gpu_family: 10,
                msl_major: 4,
                msl_minor: 0,
            },
            vec![nax32.clone()],
            32 * 1024,
        );
        let range = IterationDomain::Range {
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(512),
            step: SymExpr::Const(1),
        };
        let ctx = ReduceScheduleContext {
            batch_rows: Some(32),
            group_heads: Some(4),
            kv_work_bound: Some(512),
            is_cpu: false,
            has_proven_common_kv: true,
            head_dim_w: Some(64),
        };
        let sched = schedule_reduce_with_context_for_device_spec(
            &softmax_stmt(range, 64),
            &apple10,
            &PrecisionContract::default_fidelity_margin(),
            &ExactFloorSet::default(),
            &DeclaredProvenance::default(),
            &ctx,
        )
        .unwrap();
        match sched.kind {
            ReduceScheduleKind::FlashAttentionTiled { mma_spec: Some(atom), .. } => {
                assert_eq!(atom.scope, nax32.scope);
                assert_eq!((atom.m, atom.n, atom.k), (32, 32, 32));
            }
            other => panic!("expected Apple10 NAX cooperative FlashAttentionTiled, got {other:?}"),
        }
    }

    #[test]
    fn fa2_narrowing_range_proof_enforces_precision_contract_and_qkv_range() {
        let prov = DeclaredProvenance::default();
        let floors = ExactFloorSet::default();
        let target0 = ObservableTarget::result(0);
        let fm = PrecisionContract::default_fidelity_margin();
        let tight = PrecisionContract::relative_rms(1.0e-5).unwrap();
        let f16_only_rms = PrecisionContract::relative_rms(5.0e-4).unwrap();
        let no_range = NarrowingRangeProof::default();
        let full_range = NarrowingRangeProof {
            weight_fits_f16: true,
            activation_range_proven: true,
        };

        // 1. Bounded softmax P in [0, 1] is admitted under FidelityMargin, rejected under Exact & tight RelativeRms.
        assert!(prove_fa2_narrowing(
            NarrowingTarget::F16, None, no_range, &fm, &floors, false, Some(&target0), &prov, true
        ).is_ok());
        assert!(prove_fa2_narrowing(
            NarrowingTarget::F16, None, no_range, &PrecisionContract::Exact, &floors, false, Some(&target0), &prov, true
        ).is_err());
        assert!(prove_fa2_narrowing(
            NarrowingTarget::F16, None, no_range, &tight, &floors, false, Some(&target0), &prov, true
        ).is_err());

        // 2. RelativeRms(5e-4) admits F16 (2.5e-4 floor) for bounded P, rejects BF16 (1.6e-3 floor).
        assert!(prove_fa2_narrowing(
            NarrowingTarget::F16, None, no_range, &f16_only_rms, &floors, false, Some(&target0), &prov, true
        ).is_ok());
        assert!(prove_fa2_narrowing(
            NarrowingTarget::Bf16, None, no_range, &f16_only_rms, &floors, false, Some(&target0), &prov, true
        ).is_err());

        // 3. Unproved F32 -> F16 or BF16 -> F16 narrowing on Q/K/V MUST BE REJECTED even under FidelityMargin!
        assert!(prove_fa2_narrowing(
            NarrowingTarget::F16, Some(DType::F32), no_range, &fm, &floors, false, Some(&target0), &prov, true
        ).is_err());
        assert!(prove_fa2_narrowing(
            NarrowingTarget::F16, Some(DType::BF16), no_range, &fm, &floors, false, Some(&target0), &prov, true
        ).is_err());
        // Weight-only range proof is insufficient for wider-exponent activation narrowing!
        let weight_only = NarrowingRangeProof {
            weight_fits_f16: true,
            activation_range_proven: false,
        };
        assert!(prove_fa2_narrowing(
            NarrowingTarget::F16, Some(DType::F32), weight_only, &fm, &floors, false, Some(&target0), &prov, true
        ).is_err());

        // 4. Explicit NarrowingRangeProof admits F32 -> F16 / BF16 -> F16 under FidelityMargin,
        //    but STILL fails closed under Exact or active ExactFloorSet!
        assert!(prove_fa2_narrowing(
            NarrowingTarget::F16, Some(DType::F32), full_range, &fm, &floors, false, Some(&target0), &prov, true
        ).is_ok());
        assert!(prove_fa2_narrowing(
            NarrowingTarget::F16, Some(DType::F32), full_range, &PrecisionContract::Exact, &floors, false, Some(&target0), &prov, true
        ).is_err());
        assert!(prove_fa2_narrowing(
            NarrowingTarget::F16, Some(DType::F32), full_range, &fm, &floors, true, Some(&target0), &prov, true
        ).is_err());
    }
}
