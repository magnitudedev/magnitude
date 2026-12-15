//! Optional horizontal launch alternatives for independent terminal products.
//! The group order is also the order of the segment table consumed by emission.
//! Each segment owns whole CTAs, including its partial last tile.

use super::*;
use crate::SegmentedContractSlice;
use crate::planning::plan_graph::ControlGuard;
use crate::planning::providers::contract_map::{
    check_contract_launch_limits, compute_packed_abi_param_bytes,
};
use crate::planning::providers::{
    ContractMapPayload, ContractMrwRealization, Extent, score_alternative_locally,
};
use crate::planning::region_compose::ProofObligation;
use seismic_loop_ir::compute::ContractSpec;
use std::ops::Range;

/// One direct write. The injectivity proof lifts separation of logical column
/// intervals to separation of physical elements across *all* rows.
struct Product<'a> {
    index: usize,
    op: &'a ScheduledOp,
    spec: &'a ContractSpec,
    output: TensorId,
    storage: StorageId,
    columns: Range<u64>,
}

impl<'a> Product<'a> {
    fn new(index: usize, graph: &'a PlanGraph, program: &'a Computation) -> Option<Self> {
        let op = &graph.ops[index];
        if !matches!(op.kind, ScheduledOpKind::Contract { .. })
            || op
                .guards
                .iter()
                .any(|g| !matches!(g, ControlGuard::ParFor { .. }))
        {
            return None;
        }
        let spec = find_contract_spec_in_block(&program.body, op.stmt_id)?;
        let ([row], [col], []) = (
            spec.m_axes.as_slice(),
            spec.n_axes.as_slice(),
            spec.batch_axes.as_slice(),
        ) else {
            return None;
        };
        let ep = spec.epilogue.as_ref()?;
        let output = ep.output_tensor?;
        let view = find_physical_view(program, output)?;
        if view.repr != seismic_lang::registry::dense(view.decoded_dtype)
            || view.slab.is_some()
            || !physical_view_participant_dims_injective(view, &[true, true])
            || spec.output_axis(row.axis) != Some(0)
            || !matches!(op.effects.writes.as_slice(), [w] if w.tensor == output && w.storage == Some(view.storage))
            || op
                .effects
                .reads
                .iter()
                .any(|r| r.storage.is_none() || r.storage == Some(view.storage))
        {
            return None;
        }
        let start = u64::from(ep.direct_column_base(col, view)?);
        let width = Extent::from_sym_expr(&col.extent, &graph.val_equiv).upper()?;
        let end = start.checked_add(width)?;
        if end > u64::from(u32::MAX) {
            return None;
        }
        Some(Self {
            index,
            op,
            spec,
            output,
            storage: view.storage,
            columns: start..end,
        })
    }

    /// A coarse tensor WAW edge may disappear only between distinct element
    /// sets. RAW, WAR, intervening barriers and materialized SSA stay ordered.
    fn independent(&self, other: &Self, ssa: &[(usize, usize)]) -> bool {
        self.op.effects.barrier_epoch == other.op.effects.barrier_epoch
            && !ssa.iter().any(|&(a, b)| {
                (a == self.index && b == other.index) || (a == other.index && b == self.index)
            })
            && !self
                .op
                .effects
                .reads
                .iter()
                .any(|r| r.storage == Some(other.storage))
            && !other
                .op
                .effects
                .reads
                .iter()
                .any(|r| r.storage == Some(self.storage))
            && (self.storage != other.storage
                || (self.output == other.output
                    && (self.columns.end <= other.columns.start
                        || other.columns.end <= self.columns.start)))
    }
}

fn direct(record: &FrontierAlternative) -> Option<&ContractMrwRealization> {
    let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
        realization,
        ..
    }) = &record.alternative.payload
    else {
        return None;
    };
    (realization.split.is_none()
        && realization.mrw_mapping.segments.is_empty()
        && record
            .alternative
            .local_temps
            .iter()
            .all(|t| t.participant == ParticipantKind::LaneSsa))
    .then_some(realization)
}

/// Extend one compatible geometry. The existing coupled-group merge owns
/// obligations, resource sums, layout and input/output lifetime composition.
/// A segmented launch differs in its X grid and aggregate service price.
fn extend(
    prefix: &CoupledGroupAlternative,
    next: &CoupledGroupAlternative,
    device: &DeviceSpec,
    param_bytes: u32,
) -> Option<CoupledGroupAlternative> {
    let first = &prefix.member_records[0];
    let [last] = next.member_records.as_slice() else {
        return None;
    };
    let base = direct(&first.record)?;
    let rhs = direct(&last.record)?;
    let mut shape = (*rhs.mrw_mapping).clone();
    shape.logical_n = base.mrw_mapping.logical_n.clone();
    if shape != *base.mrw_mapping
        || rhs.mapping != base.mapping
        || rhs.symbolic_grid[1..] != base.symbolic_grid[1..]
    {
        return None;
    }
    let geometry = CoupledGeometry::member(first.origin, &prefix.merged, 1, None)[0]
        .extend(
            first.origin,
            last.origin,
            &CoupledGeometry::member(last.origin, &next.merged, 1, None)[0],
            CoupledLifetimeRelation::ConcurrentOverlap,
            device,
        )
        .ok()?;
    let mut merged = (*prefix.merged).clone();
    append_member_work(
        &mut merged,
        &next.merged,
        &[0],
        std::slice::from_ref(&geometry),
    );
    CoupledGeometry::apply_to(&[geometry], &mut merged);
    let alternative = &mut merged.alternative;
    let launch = &mut alternative.physical_spec;
    let extra = &next.merged.alternative.physical_spec;
    launch.estimated_grid[0] = launch.estimated_grid[0]
        .checked_add(extra.estimated_grid[0])?
        .min(u64::from(device.limits().max_grid_dim[0]));
    launch.union_tax_extra_regs = launch.union_tax_extra_regs.max(extra.union_tax_extra_regs);
    check_contract_launch_limits(
        device,
        [launch.block_threads, 1, 1],
        launch.smem_bytes,
        0,
        param_bytes,
        launch.regs_per_thread,
        launch
            .estimated_grid
            .map(|d| u32::try_from(d).expect("legalized grid")),
    )
    .ok()?;
    launch.id.push('+');
    launch.id.push_str(&extra.id);
    alternative.diagnostic_label = "segmented_multi_row_warp";
    alternative.eligibility = merged.continuation.eligibility.clone();
    merged.local_cost_ns = score_alternative_locally(alternative, device).ok()?;
    let mut member_records = prefix.member_records.clone();
    member_records.push(last.clone());
    Some(CoupledGroupAlternative {
        merged: Arc::new(merged),
        member_records,
    })
}

/// Commit the table once, before the group enters search. All origin payloads
/// project that same launch geometry and retain their own operands and maps.
fn commit(
    mut group: CoupledGroupAlternative,
    graph: &PlanGraph,
    products: &[&Product<'_>],
) -> Option<CoupledGroupAlternative> {
    let mut segments = Vec::with_capacity(products.len());
    let mut total = SymExpr::Const(0);
    for member in &group.member_records {
        let real = direct(&member.record)?;
        let count = real.symbolic_grid[0].clone();
        segments.push(SegmentedContractSlice {
            logical_n: real.mrw_mapping.logical_n.clone(),
            cta_count: count.clone(),
            cta_base: total.clone(),
        });
        total = SymExpr::Add(Box::new(total), Box::new(count)).simplify();
    }
    // Segment start/end expressions are evaluated in unsigned CTA coordinates.
    let mapping = &direct(&group.member_records[0].record)?.mrw_mapping;
    let padded = SymExpr::Mul(
        Box::new(total.clone()),
        Box::new(SymExpr::Const(i64::from(mapping.tile_n))),
    )
    .simplify();
    if Extent::from_sym_expr(&padded, &graph.val_equiv).upper()? > u64::from(u32::MAX) {
        return None;
    }
    let shared = std::sync::Arc::new(crate::MultiRowWarpMapping {
        logical_n: padded,
        segments,
        ..(**mapping).clone()
    });
    for record in std::iter::once(&mut group.merged)
        .chain(group.member_records.iter_mut().map(|m| &mut m.record))
    {
        let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            realization,
            ..
        }) = &mut Arc::make_mut(record).alternative.payload
        else {
            unreachable!("only direct MRW records can be segmented")
        };
        realization.symbolic_grid[0] = total.clone();
        realization.mrw_mapping = shared.clone();
    }

    // Two distinct storage IDs may still alias at bind time. Retain required
    // cross-origin separations alongside each product's own obligations.
    let obligations = &mut Arc::make_mut(&mut group.merged).alternative.proof_obligations;
    for product in products {
        for other in products {
            if product.storage == other.storage {
                continue;
            }
            for b in std::iter::once(other.storage)
                .chain(other.op.effects.reads.iter().filter_map(|r| r.storage))
            {
                let a = product.storage;
                if !graph.val_equiv.proven_no_alias(a, b) && !obligations.iter().any(|ob| {
                    matches!(ob, ProofObligation::NoAlias { a: l, b: r, .. } if (*l == a && *r == b) || (*l == b && *r == a))
                }) {
                    obligations.push(ProofObligation::NoAlias {
                        origin: format!("e{}_s{}", product.op.origin.entry_instance.0, product.op.origin.stmt_id.0),
                        a, b,
                    });
                }
            }
        }
    }
    Some(group)
}

/// Every eligible contiguous span is an optional edge of the mandatory-group
/// search. Preserve all individual launches, including split-K and MMA.
pub(super) fn propose(
    graph: &PlanGraph,
    program: &Computation,
    groups: &[(Vec<SourceOrigin>, Vec<CoupledGroupAlternative>)],
    device: &DeviceSpec,
    materialized_ssa_edges: &[(usize, usize)],
) -> Vec<(Range<usize>, CoupledGroupAlternative)> {
    if groups.len() < 2 {
        return Vec::new();
    }
    let indices: HashMap<_, _> = graph
        .ops
        .iter()
        .enumerate()
        .map(|(i, op)| (op.origin, i))
        .collect();
    let products: Vec<_> = groups
        .iter()
        .map(|(origins, choices)| {
            let [origin] = origins.as_slice() else {
                return None;
            };
            if !choices.iter().any(|c| direct(&c.merged).is_some()) {
                return None;
            }
            Product::new(*indices.get(origin)?, graph, program)
        })
        .collect();
    let mut out = Vec::new();
    for start in 0..groups.len() - 1 {
        let Some(first) = &products[start] else {
            continue;
        };
        let mut span = vec![first];
        let mut prefixes: Vec<_> = groups[start]
            .1
            .iter()
            .filter(|c| direct(&c.merged).is_some())
            .cloned()
            .collect();
        for end in start + 1..groups.len() {
            let Some(product) = &products[end] else {
                break;
            };
            if !span
                .iter()
                .all(|p| product.independent(p, materialized_ssa_edges))
            {
                break;
            }
            span.push(product);
            let param_bytes = compute_packed_abi_param_bytes(span.iter().map(|p| p.spec));
            let mut extended = Vec::new();
            for prefix in &prefixes {
                for next in &groups[end].1 {
                    if let Some(choice) = extend(prefix, next, device, param_bytes) {
                        if let Some(selected) = commit(choice.clone(), graph, &span) {
                            out.push((start..end + 1, selected));
                        }
                        extended.push(choice);
                    }
                }
            }
            if extended.is_empty() {
                break;
            }
            prefixes = extended;
        }
    }
    out
}
