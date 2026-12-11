//! Seismic v2 direct reduction scheduling (`StmtV2::Reduce(CertifiedLaw)` -> `ScheduledReduceV2`).
//!
//! Zero AST reverse-engineering: consumes `CertifiedLaw`, `PruneCert`, `PvContractDesc`,
//! `PrecisionContract`, and `ExactFloorSet` directly.

use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::v2::{ExactFloorSet, TieBreakLaw};
use seismic_loop_ir::v2::{
    CertifiedLaw, IterationDomain, PruneCert, PvContractDesc, ReduceOutput, ScatterMonoidOp,
    SoftmaxHomomorphism, SoftmaxSummaryKind, StmtV2,
};
use seismic_loop_ir::{SymExpr, TensorId, WorkDomainId};
use seismic_operand::v2::is_exact_floor_active;

use crate::TargetContext;

/// Schedule selection for a first-class `StmtV2::Reduce`.
#[derive(Clone, Debug, PartialEq)]
pub enum ReduceScheduleKindV2 {
    /// Strict source-ordered serial reduction (required under `Exact` or `ExactFloorSet`).
    SerialReduce { preserve_order: bool },
    /// Tiled 2D online-softmax reduction consuming `PvContractDesc` & `summary_maps`.
    FlashAttentionTiled {
        q_tile: u32,
        kv_tile: u32,
        pv_contract: Option<PvContractDesc>,
        summary_maps: Vec<SoftmaxSummaryKind>,
        homomorphism: SoftmaxHomomorphism,
    },
    /// Split-axis parallel online-softmax reduction (for single-row / small-row batches).
    SplitKvReduce {
        split_count: u32,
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

/// Directly scheduled v2 reduction metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledReduceV2 {
    pub domain: WorkDomainId,
    pub iter_domain: IterationDomain,
    pub law: CertifiedLaw,
    pub kind: ReduceScheduleKindV2,
    pub outputs: Vec<ReduceOutput>,
    pub has_pre_prune_body: bool,
    pub exact_required: bool,
}

/// Error returned when a reduction statement violates v2 scheduling invariants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReduceScheduleErrorV2 {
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

fn static_iter_extent(iter_domain: &IterationDomain) -> Option<u32> {
    match iter_domain {
        IterationDomain::Range {
            start, end, step, ..
        } => match (start.simplify(), end.simplify(), step.simplify()) {
            (SymExpr::Const(s), SymExpr::Const(e), SymExpr::Const(st)) if e > s && st > 0 => {
                u32::try_from((e - s + st - 1) / st).ok()
            }
            _ => None,
        },
        _ => None,
    }
}

/// Directly schedule a `StmtV2::Reduce` into [`ScheduledReduceV2`] using only
/// `TargetContext`, `PrecisionContract`, `ExactFloorSet`, and optional batch row count.
pub fn schedule_reduce_v2(
    stmt: &StmtV2,
    target: &TargetContext,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
    batch_rows: Option<u32>,
) -> Result<ScheduledReduceV2, ReduceScheduleErrorV2> {
    let StmtV2::Reduce {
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
        return Err(ReduceScheduleErrorV2::ExpectedReduceStmt);
    };

    schedule_reduce_fields_v2(
        *domain,
        iter_domain,
        law,
        pre_prune_body.is_some(),
        prune.as_ref(),
        outputs,
        *exact_floor,
        precision_target.as_ref(),
        target,
        precision,
        exact_floors,
        provenance,
        batch_rows,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn schedule_reduce_fields_v2(
    domain: WorkDomainId,
    iter_domain: &IterationDomain,
    law: &CertifiedLaw,
    has_pre_prune_body: bool,
    prune: Option<&PruneCert>,
    outputs: &[ReduceOutput],
    exact_floor: bool,
    precision_target: Option<&ObservableTarget>,
    target: &TargetContext,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
    batch_rows: Option<u32>,
) -> Result<ScheduledReduceV2, ReduceScheduleErrorV2> {
    let floor_active = is_exact_floor_active(exact_floors, exact_floor, precision_target);
    let contract_exact = precision.is_exact()
        || precision_target.is_some_and(|obs| {
            precision
                .effective_bounds_for(obs, provenance)
                .iter()
                .any(|b| b.is_exact())
        });
    let exact_required = floor_active || contract_exact;

    if exact_required && law_uses_any_tying_index(law) {
        return Err(ReduceScheduleErrorV2::AnyTyingIndexForbiddenUnderExact);
    }

    let kind = match law {
        // ScatterReduce MUST always preserve `dst`, `op`, and `use_atomics` even under `Exact`!
        CertifiedLaw::ScatterReduce {
            op,
            dst,
            index_certified_unique,
            ..
        } => ReduceScheduleKindV2::ScatterReduceLowered {
            op: *op,
            dst: *dst,
            use_atomics: !*index_certified_unique,
        },
        _ if exact_required => ReduceScheduleKindV2::SerialReduce {
            preserve_order: true,
        },
        CertifiedLaw::OnlineSoftmaxMerge {
            homomorphism,
            pv_value_map,
            summary_maps,
            sink,
            ..
        } => {
            if matches!(batch_rows, Some(1)) {
                let kv_len = static_iter_extent(iter_domain).unwrap_or(1024);
                let split_count = if kv_len >= 1024 {
                    (kv_len / 256).clamp(2, 16)
                } else if kv_len >= 256 {
                    4
                } else {
                    1
                };
                ReduceScheduleKindV2::SplitKvReduce {
                    split_count,
                    homomorphism: *homomorphism,
                    summary_maps: summary_maps.clone(),
                    has_sink: sink.is_some(),
                }
            } else {
                ReduceScheduleKindV2::FlashAttentionTiled {
                    q_tile: 64,
                    kv_tile: 64,
                    pv_contract: pv_value_map.clone(),
                    summary_maps: summary_maps.clone(),
                    homomorphism: *homomorphism,
                }
            }
        }
        _ => {
            let sg = target.supported_subgroup_sizes[0].max(1);
            // Round CTA thread count down to a non-zero exact multiple of `subgroup_size`
            // so subgroup shuffles never deadlock on a partial warp.
            let max_aligned = (target.max_threads_per_cta.max(sg) / sg).max(1) * sg;
            let default_aligned = (256u32.min(max_aligned) / sg).max(1) * sg;
            ReduceScheduleKindV2::SubgroupAndCtaTree {
                block_threads: default_aligned,
                subgroup_size: sg,
                has_pre_prune: has_pre_prune_body,
                prune: prune.cloned(),
            }
        }
    };

    Ok(ScheduledReduceV2 {
        domain,
        iter_domain: iter_domain.clone(),
        law: law.clone(),
        kind,
        outputs: outputs.to_vec(),
        has_pre_prune_body,
        exact_required,
    })
}
