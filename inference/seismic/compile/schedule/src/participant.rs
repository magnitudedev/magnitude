//! Unified single-owner participant mapping, cooperative reduction domain,
//! and target-parameterized grid legalizer (`seismic-schedule`).
//!
//! Replaces the 11 competing `LaunchGridMode` variants, `ScheduledCoordinateMap::derive_default`,
//! duplicate `(start, step)` coordinate derivations, duplicate cooperative-reduction SMEM
//! calculations, and scattered `65535` grid-limit checks with ONE structured
//! [`LogicalParticipantMap`] that atomically owns:
//!
//! 1. [`DispatchGrid`] + `block: [u32; 3]`
//! 2. [`ScheduledCoordinateMap`] (preserving exact `start + idx * step` for every axis)
//! 3. [`ActiveAxisPredicate`] (`idx < trip_count` for every bound logical axis)
//! 4. [`CoopReductionDomain`] (single owner of CTA-cooperative reduction SMEM)
//! 5. [`LogicalParticipantMap::legalize_grid`] (single target-parameterized `max_grid_dim` legalizer)

use std::collections::{HashMap, HashSet};

use seismic_lang::types::DType;
use seismic_loop_ir::{AxisId, Block, LoopProgram, Stmt, StmtId, SymExpr, TensorDecl, TensorId, TensorRole};

use crate::{
    AxisBinding, CtaGridStrideDomain, DispatchGrid, GpuAxisDim, MultiRowWarpMapping,
    RootExecutionMode, ScheduleProgramOptions, ScheduledCoordinateMap, ScheduledGraph,
    ScheduledNodeKind,
};

/// Specialization-domain bounds used by [`LogicalParticipantMap::legalize_grid`]
/// and candidate grid checks to prove whether a symbolic dimension fits inside
/// a target hardware grid limit `max_grid_dim[dim]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GridSpecializationBounds {
    /// Canonical program batch/row extent (leading symbolic dimension of the
    /// first external `Input`/`InOut` tensor when also shared as a leading
    /// dimension of an external `Output`/`InOut` tensor).
    pub batch_row_extent: Option<SymExpr>,
    /// Proven upper bound on `batch_row_extent` (from `options.row_range.max_rows`
    /// or `caps.batch_m`). `None` means unbounded.
    pub max_batch_rows: Option<u64>,
}

impl GridSpecializationBounds {
    /// Derive specialization bounds from the program, options, and workload `batch_m`.
    pub fn from_program(
        program: &LoopProgram,
        tensor_map: &HashMap<TensorId, &TensorDecl>,
        options: &ScheduleProgramOptions,
        batch_m: u32,
    ) -> Self {
        let batch_row_extent = canonical_batch_row_extent(program, tensor_map);
        let max_batch_rows = match options.row_range {
            Some(range) => range.max_rows,
            None => Some(u64::from(batch_m)),
        };
        Self {
            batch_row_extent,
            max_batch_rows,
        }
    }

    /// True iff `expr` is the program's canonical batch/row extent.
    pub fn is_batch_row_extent(&self, expr: &SymExpr) -> bool {
        self.batch_row_extent
            .as_ref()
            .is_some_and(|b| *b == expr.simplify())
    }

    /// Single-owner proof that `ceil(expr / divisor) <= limit`.
    ///
    /// - Always enforces the real 32-bit dispatch ABI limit (`u32::MAX`) even on
    ///   Metal/CPU: a flattened product `G0 * G1` (e.g. `65536 * 65536 = 2^32`)
    ///   or a symbolic `Mul` product is NEVER blindly assumed to fit in `u32`.
    /// - Single runtime tensor extents / entry params (`SymExpr::Extent`,
    ///   `SymExpr::Param`) are guaranteed `<= u32::MAX` by the dispatch ABI, so
    ///   on Metal/CPU (`limit == u32::MAX`) a single unflattened dynamic axis
    ///   fits without unnecessary linearization.
    /// - On CUDA/Vulkan (`limit == 65535`), only constants `<= 65535` or the
    ///   canonical `batch_row_extent` bounded by `max_batch_rows` are proven.
    pub fn dim_proven_within_limit(&self, expr: &SymExpr, divisor: u32, limit: u32) -> bool {
        let div = u64::from(divisor.max(1));
        let limit_u64 = u64::from(limit);
        let simp = expr.simplify();
        match &simp {
            SymExpr::Const(v) => *v <= 0 || (*v as u64).div_ceil(div) <= limit_u64,
            SymExpr::CeilDiv(num, den) => {
                if let SymExpr::Const(d) = den.as_ref() {
                    if *d > 0 {
                        let combined = div.saturating_mul(*d as u64);
                        return self.dim_proven_within_limit_u64(num, combined, limit_u64);
                    }
                }
                if limit == u32::MAX {
                    return self.dim_proven_within_limit_u64(num, div, limit_u64);
                }
                false
            }
            SymExpr::FloorDiv(num, den) => {
                if let SymExpr::Const(d) = den.as_ref() {
                    if *d > 0 {
                        let combined = div.saturating_mul(*d as u64);
                        return self.dim_proven_within_limit_u64(num, combined, limit_u64);
                    }
                }
                if limit == u32::MAX {
                    return self.dim_proven_within_limit_u64(num, div, limit_u64);
                }
                false
            }
            SymExpr::Extent { .. } | SymExpr::Param(_) => {
                if u64::from(u32::MAX).div_ceil(div) <= limit_u64 {
                    // Single runtime extent or entry scalar param fits in u32 dispatch ABI,
                    // so dividing by `div` is provably `<= limit`.
                    true
                } else if self.is_batch_row_extent(&simp) {
                    self.max_batch_rows
                        .is_some_and(|max_m| max_m.div_ceil(div) <= limit_u64)
                } else {
                    false
                }
            }
            SymExpr::Mul(a, b) => {
                // Check static upper bound of product if both factors have known upper bounds.
                if let (Some(ua), Some(ub)) = (self.upper_bound(a), self.upper_bound(b)) {
                    ua.checked_mul(ub)
                        .is_some_and(|prod| prod.div_ceil(div) <= limit_u64)
                } else {
                    false
                }
            }
            SymExpr::Min(a, b) => {
                self.dim_proven_within_limit_u64(a, div, limit_u64)
                    || self.dim_proven_within_limit_u64(b, div, limit_u64)
            }
            SymExpr::Max(a, b) => {
                self.dim_proven_within_limit_u64(a, div, limit_u64)
                    && self.dim_proven_within_limit_u64(b, div, limit_u64)
            }
            SymExpr::Add(_, _) | SymExpr::Sub(_, _) | SymExpr::Axis(_) => {
                self.upper_bound(&simp)
                    .is_some_and(|ub| ub.div_ceil(div) <= limit_u64)
            }
        }
    }

    fn dim_proven_within_limit_u64(&self, expr: &SymExpr, div: u64, limit_u64: u64) -> bool {
        let simp = expr.simplify();
        match &simp {
            SymExpr::Const(v) => *v <= 0 || (*v as u64).div_ceil(div.max(1)) <= limit_u64,
            SymExpr::Extent { .. } | SymExpr::Param(_) => {
                if u64::from(u32::MAX).div_ceil(div.max(1)) <= limit_u64 {
                    true
                } else if self.is_batch_row_extent(&simp) {
                    self.max_batch_rows
                        .is_some_and(|max_m| max_m.div_ceil(div.max(1)) <= limit_u64)
                } else {
                    false
                }
            }
            _ => self
                .upper_bound(&simp)
                .is_some_and(|ub| ub.div_ceil(div.max(1)) <= limit_u64),
        }
    }

    pub(crate) fn upper_bound(&self, expr: &SymExpr) -> Option<u64> {
        let simp = expr.simplify();
        match &simp {
            SymExpr::Const(v) => Some(if *v <= 0 { 0 } else { *v as u64 }),
            SymExpr::Extent { .. } | SymExpr::Param(_) if self.is_batch_row_extent(&simp) => {
                self.max_batch_rows
            }
            SymExpr::CeilDiv(a, b) => {
                if let SymExpr::Const(d) = b.as_ref() {
                    if *d > 0 {
                        return Some(self.upper_bound(a)?.div_ceil(*d as u64));
                    }
                }
                None
            }
            SymExpr::FloorDiv(a, b) => {
                if let SymExpr::Const(d) = b.as_ref() {
                    if *d > 0 {
                        return Some(self.upper_bound(a)? / (*d as u64));
                    }
                }
                None
            }
            SymExpr::Mul(a, b) => self.upper_bound(a)?.checked_mul(self.upper_bound(b)?),
            SymExpr::Add(a, b) => self.upper_bound(a)?.checked_add(self.upper_bound(b)?),
            SymExpr::Min(a, b) => match (self.upper_bound(a), self.upper_bound(b)) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            },
            SymExpr::Max(a, b) => Some(self.upper_bound(a)?.max(self.upper_bound(b)?)),
            _ => None,
        }
    }
}

/// Canonical program batch/row extent: leading symbolic dimension of the first
/// external `Input`/`InOut` tensor when also shared as a leading dimension of
/// an external `Output`/`InOut` tensor.
fn canonical_batch_row_extent(
    program: &LoopProgram,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> Option<SymExpr> {
    let first_input_leading = program
        .tensors
        .iter()
        .find(|t| matches!(t.role, TensorRole::Input | TensorRole::InOut))
        .and_then(|first| {
            let e = first.view.extents.first()?.simplify();
            (!matches!(e, SymExpr::Const(_))).then_some(e)
        });
    if let Some(batch_row) = first_input_leading {
        let is_non_scratch_row = match &batch_row {
            SymExpr::Extent { tensor, axis: 0 } => tensor_map
                .get(tensor)
                .is_some_and(|decl| decl.role != TensorRole::Scratch),
            SymExpr::Param(_) => true,
            _ => false,
        };
        if is_non_scratch_row {
            let shared_with_output = program
                .tensors
                .iter()
                .filter(|t| matches!(t.role, TensorRole::Output | TensorRole::InOut))
                .any(|out| {
                    out.view
                        .extents
                        .first()
                        .is_some_and(|e| e.simplify() == batch_row)
                });
            if shared_with_output {
                return Some(batch_row);
            }
        }
    }
    // Fallback for gather-indexed row kernels (e.g. `residual[M, H]` +
    // `out_rows[O] i32` -> `result[O, F]`): when the first input's leading
    // extent does not match any output, a unique non-constant leading extent
    // shared by a 1D integer row-index Input and an Output tensor is the
    // served row extent.
    let mut shared: Option<SymExpr> = None;
    for out in program
        .tensors
        .iter()
        .filter(|t| matches!(t.role, TensorRole::Output | TensorRole::InOut))
    {
        let Some(e) = out.view.extents.first().map(|e| e.simplify()) else {
            continue;
        };
        if matches!(e, SymExpr::Const(_)) {
            continue;
        }
        let is_non_scratch_row = match &e {
            SymExpr::Extent { tensor, axis: 0 } => tensor_map
                .get(tensor)
                .is_some_and(|decl| decl.role != TensorRole::Scratch),
            SymExpr::Param(_) => true,
            _ => false,
        };
        if !is_non_scratch_row {
            continue;
        }
        let has_matching_row_index_input = program.tensors.iter().any(|inp| {
            inp.role == TensorRole::Input
                && inp.view.extents.len() == 1
                && matches!(
                    inp.view.decoded_dtype,
                    seismic_lang::types::DType::I32 | seismic_lang::types::DType::U32
                )
                && inp.view.extents[0].simplify() == e
        });
        if !has_matching_row_index_input {
            continue;
        }
        match &shared {
            None => shared = Some(e),
            Some(prev) if *prev == e => {}
            Some(_) => return None,
        }
    }
    shared
}

/// Single-owner CTA-cooperative reduction domain and SMEM requirement.
/// Eliminates all duplicate `num_warps * 4` coop-SMEM computations across `launch.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoopReductionDomain {
    pub block_x: u32,
    pub subgroup_size: u32,
    pub num_warps: u32,
    pub smem_bytes: u32,
}

impl CoopReductionDomain {
    /// Compute the cooperative reduction domain for a CTA with `block_x` threads
    /// and hardware subgroup size `subgroup_size`.
    pub const fn for_block(block_x: u32, subgroup_size: u32) -> Self {
        if subgroup_size > 0 && block_x > subgroup_size {
            let num_warps = block_x.div_ceil(subgroup_size);
            let smem_bytes = num_warps.saturating_mul(4);
            Self {
                block_x,
                subgroup_size,
                num_warps,
                smem_bytes,
            }
        } else {
            Self {
                block_x,
                subgroup_size,
                num_warps: 1,
                smem_bytes: 0,
            }
        }
    }
}

/// Physical participant binding for a single logical loop axis inside
/// [`LogicalParticipantMap`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParticipantBinding {
    /// 1 CTA per logical ordinal along `dim` (`ctaid.{dim}`).
    /// Lowering to [`AxisBinding`] automatically preserves nonzero `start` and
    /// nonunit `step` via `AxisBinding::CtaLinearized` with `stride = 1, is_outermost = true`.
    CtaDirect { dim: GpuAxisDim },
    /// Unpacked from linearized `ctaid.{dim}`: `ordinal = (ctaid.{dim} / stride) % extent`.
    CtaLinearized {
        dim: GpuAxisDim,
        stride: SymExpr,
        is_outermost: bool,
    },
    /// Tiled across `ctaid.{dim}` with `tile_size` items per CTA.
    CtaTiled { dim: GpuAxisDim, tile_size: u32 },
    /// Grid-strided CTA loop along `dim` capped at `grid_limit` CTAs.
    CtaGridStrided { dim: GpuAxisDim, grid_limit: u32 },
    /// Bound to subgroup/warp index within CTA (`tid_x / subgroup_size`).
    WarpTiled {
        subgroup_size: u32,
        items_per_warp: u32,
    },
    /// Bound to lane index within subgroup (`tid_x % subgroup_size`).
    LaneStrided { subgroup_size: u32, vec_width: u32 },
    /// Block-strided across `tid_x` with stride `block_x`.
    ThreadStrided { block_x: u32 },
    /// Partitioned across `num_splits` CTAs along `dim`.
    SplitPartition {
        dim: GpuAxisDim,
        num_splits: SymExpr,
        min_elems_per_split: u32,
    },
    /// Executed sequentially inside each thread/CTA in tiles of `tile_size`.
    SequentialTiled { tile_size: u32 },
    /// Executed sequentially inside each thread/CTA (exact order, stride 1).
    SequentialExact,
}

/// One logical loop axis and its complete `(extent, start, step, binding)` record
/// inside [`LogicalParticipantMap`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParticipantAxis {
    pub axis: AxisId,
    pub extent: SymExpr,
    pub start: SymExpr,
    pub step: SymExpr,
    pub binding: ParticipantBinding,
}

impl ParticipantAxis {
    /// Construct a zero-start, unit-step participant axis.
    pub fn unit(axis: AxisId, extent: SymExpr, binding: ParticipantBinding) -> Self {
        Self {
            axis,
            extent,
            start: SymExpr::Const(0),
            step: SymExpr::Const(1),
            binding,
        }
    }

    /// Single-owner derivation of [`AxisBinding`] preserving exact `start + idx * step`
    /// for EVERY binding kind (never dropping `start != 0` or `step != 1`).
    pub fn to_axis_binding(&self) -> AxisBinding {
        match &self.binding {
            ParticipantBinding::CtaDirect { dim } => {
                if self.start.simplify() == SymExpr::Const(0)
                    && self.step.simplify() == SymExpr::Const(1)
                {
                    AxisBinding::CtaDirect {
                        dim: *dim,
                        extent: self.extent.clone(),
                    }
                } else {
                    AxisBinding::CtaLinearized {
                        dim: *dim,
                        stride: SymExpr::Const(1),
                        extent: self.extent.clone(),
                        start: self.start.clone(),
                        step: self.step.clone(),
                        is_outermost: true,
                    }
                }
            }
            ParticipantBinding::CtaLinearized {
                dim,
                stride,
                is_outermost,
            } => AxisBinding::CtaLinearized {
                dim: *dim,
                stride: stride.clone(),
                extent: self.extent.clone(),
                start: self.start.clone(),
                step: self.step.clone(),
                is_outermost: *is_outermost,
            },
            ParticipantBinding::CtaTiled { dim, tile_size } => AxisBinding::CtaTiled {
                dim: *dim,
                extent: self.extent.clone(),
                tile_size: *tile_size,
                start: self.start.clone(),
                step: self.step.clone(),
            },
            ParticipantBinding::CtaGridStrided { dim, grid_limit } => AxisBinding::CtaGridStrided {
                dim: *dim,
                extent: self.extent.clone(),
                grid_limit: *grid_limit,
                start: self.start.clone(),
                step: self.step.clone(),
            },
            ParticipantBinding::WarpTiled {
                subgroup_size,
                items_per_warp,
            } => AxisBinding::WarpTiled {
                subgroup_size: *subgroup_size,
                items_per_warp: *items_per_warp,
                extent: self.extent.clone(),
            },
            ParticipantBinding::LaneStrided {
                subgroup_size,
                vec_width,
            } => AxisBinding::LaneStrided {
                subgroup_size: *subgroup_size,
                vec_width: *vec_width,
                extent: self.extent.clone(),
            },
            ParticipantBinding::ThreadStrided { block_x } => AxisBinding::ThreadStrided {
                block_x: *block_x,
                extent: self.extent.clone(),
            },
            ParticipantBinding::SplitPartition {
                dim,
                num_splits,
                min_elems_per_split,
            } => AxisBinding::SplitPartition {
                dim: *dim,
                num_splits: num_splits.clone(),
                min_elems_per_split: *min_elems_per_split,
                extent: self.extent.clone(),
            },
            ParticipantBinding::SequentialTiled { tile_size } => AxisBinding::SequentialTiled {
                tile_size: *tile_size,
                extent: self.extent.clone(),
            },
            ParticipantBinding::SequentialExact => AxisBinding::SequentialExact {
                extent: self.extent.clone(),
            },
        }
    }

    /// CTA hardware dimension if this axis is bound directly or linearized onto a CTA grid dim.
    fn cta_grid_dim(&self) -> Option<GpuAxisDim> {
        match self.binding {
            ParticipantBinding::CtaDirect { dim }
            | ParticipantBinding::CtaLinearized { dim, .. }
            | ParticipantBinding::CtaTiled { dim, .. }
            | ParticipantBinding::CtaGridStrided { dim, .. } => Some(dim),
            ParticipantBinding::WarpTiled { .. } => Some(GpuAxisDim::X),
            _ => None,
        }
    }
}

/// Active-participant predicate (`idx < trip_count`) for one bound logical axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveAxisPredicate {
    pub axis: AxisId,
    pub trip_count: SymExpr,
}

/// Single source of truth for a scheduled launch's hardware participant layout:
/// owns `DispatchGrid`, `block`, per-axis `(extent, start, step, binding)`,
/// cooperative reduction domain, active predicates, and target-grid legalization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogicalParticipantMap {
    pub root_mode: RootExecutionMode,
    pub grid: DispatchGrid,
    pub block: [u32; 3],
    pub subgroup_size: u32,
    pub axes: Vec<ParticipantAxis>,
    pub coop_reduction: Option<CoopReductionDomain>,
    pub multi_row_warp_mapping: Option<MultiRowWarpMapping>,
    /// True when an outer-2D CTA-cooperative launch is eligible for Split-KV /
    /// online-softmax Z-splitting.
    pub online_softmax_split_eligible: bool,
    /// Promoted inner parallel axes that should be appended to
    /// `ExactOrderedParallelOut::parallel_output_axes` when the node has fewer
    /// outer axes recorded than promoted CTA axes.
    pub promoted_output_axes: Vec<AxisId>,
    /// Explicit grid-stride domains `(dim, logical_extent, physical_cap)` for
    /// CTA dimensions capped below their logical extent by [`Self::legalize_grid`].
    pub grid_stride_domains: Vec<CtaGridStrideDomain>,
}

impl LogicalParticipantMap {
    /// Record (or replace) the explicit grid-stride cap for `domain.dim`.
    pub fn set_grid_stride_domain(&mut self, domain: CtaGridStrideDomain) {
        self.grid_stride_domains.retain(|d| d.dim != domain.dim);
        self.grid_stride_domains.push(domain);
    }

    /// Clear any explicit grid-stride cap on `dim`.
    pub fn clear_grid_stride_domain(&mut self, dim: GpuAxisDim) {
        self.grid_stride_domains.retain(|d| d.dim != dim);
    }
    /// Dispatch grid derived by this participant map.
    pub fn dispatch_grid(&self) -> &DispatchGrid {
        &self.grid
    }

    /// Block dimensions `[bx, by, bz]`.
    pub fn block(&self) -> [u32; 3] {
        self.block
    }

    /// Required cooperative-reduction SMEM bytes (0 when single-subgroup or non-cooperative).
    pub fn coop_reduction_smem_bytes(&self) -> u32 {
        self.coop_reduction.map_or(0, |c| c.smem_bytes)
    }

    /// Push a participant axis if its `AxisId` is valid (not `u32::MAX`) and not already bound.
    pub fn push_axis(&mut self, axis: ParticipantAxis) {
        if axis.axis.0 == u32::MAX {
            return;
        }
        if self.axes.iter().any(|existing| existing.axis == axis.axis) {
            return;
        }
        self.axes.push(axis);
    }

    /// Single canonical derivation of [`ScheduledCoordinateMap`] from this
    /// participant map (preserving exact `start + idx * step` for every axis).
    pub fn to_coordinate_map(&self) -> ScheduledCoordinateMap {
        let mut seen = HashSet::new();
        let mut bindings = Vec::with_capacity(self.axes.len());
        for ax in &self.axes {
            if ax.axis.0 == u32::MAX || !seen.insert(ax.axis) {
                continue;
            }
            bindings.push((ax.axis, ax.to_axis_binding()));
        }
        ScheduledCoordinateMap {
            root_mode: self.root_mode,
            subgroup_size: self.subgroup_size.max(1),
            bindings,
            grid_stride_domains: self.grid_stride_domains.clone(),
        }
    }

    /// Single canonical derivation of active-participant predicates (`idx < trip_count`)
    /// for every bound logical axis.
    pub fn active_predicates(&self) -> Vec<ActiveAxisPredicate> {
        self.axes
            .iter()
            .map(|ax| ActiveAxisPredicate {
                axis: ax.axis,
                trip_count: ax.extent.clone(),
            })
            .collect()
    }

    /// Construct a [`LogicalParticipantMap`] directly from a [`ScheduledGraph`],
    /// [`DispatchGrid`], `block`, `subgroup_size`, and optional [`MultiRowWarpMapping`],
    /// failing closed if two fused `ExactOrderedParallelOut` nodes assign contradictory
    /// participant bindings to the same [`AxisId`].
    pub fn try_from_scheduled_graph(
        graph: &ScheduledGraph,
        grid: DispatchGrid,
        block: [u32; 3],
        subgroup_size: u32,
        multi_row: Option<MultiRowWarpMapping>,
    ) -> Result<Self, String> {
        let has_cooperative = graph.nodes.iter().any(|n| {
            matches!(
                n.kind,
                ScheduledNodeKind::Contract { .. }
                    | ScheduledNodeKind::PartitionedReduce { .. }
                    | ScheduledNodeKind::ChunkedWy { .. }
                    | ScheduledNodeKind::MatrixChunkedWy { .. }
            )
        });
        let is_unit_direct_grid = matches!(
            &grid,
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)])
        );
        let node_axes: Vec<&[u32]> = graph
            .nodes
            .iter()
            .filter_map(|n| match &n.kind {
                ScheduledNodeKind::ExactOrderedParallelOut {
                    parallel_output_axes,
                    ..
                } => Some(parallel_output_axes.as_slice()),
                _ => None,
            })
            .collect();
        let has_any_axes = node_axes.iter().any(|axes| !axes.is_empty());

        let root_mode = if has_cooperative {
            RootExecutionMode::CooperativeTiled
        } else if is_unit_direct_grid && !has_any_axes {
            RootExecutionMode::SequentialSingleRoot
        } else {
            RootExecutionMode::ParallelGrid
        };

        let mut map = Self {
            root_mode,
            grid: grid.clone(),
            block,
            subgroup_size: subgroup_size.max(1),
            axes: Vec::new(),
            coop_reduction: None,
            multi_row_warp_mapping: multi_row.clone(),
            online_softmax_split_eligible: false,
            promoted_output_axes: Vec::new(),
            grid_stride_domains: Vec::new(),
        };

        // Determine how many non-trivial CTA grid dimensions exist uniformly from
        // the grid extents of BOTH `Direct` and `Indirect` dispatches so axes beyond
        // the active CTA grid rank bind to `ThreadStrided` instead of a degenerate
        // `Const(1)` `Y`/`Z` CTA dimension. Crucially, evaluate `slot` PER NODE
        // (never flattening across fused nodes) so every fused node's outermost
        // parallel axis (`slot == 0`) binds to the same primary CTA dimension (`X`).
        let grid_extents: &[SymExpr; 3] = match &grid {
            DispatchGrid::Direct(ext) | DispatchGrid::Indirect { max_grid: ext, .. } => ext,
        };
        let active_cta_dims: usize = if grid_extents[2] != SymExpr::Const(1) {
            3
        } else if grid_extents[1] != SymExpr::Const(1) || multi_row.is_some() {
            2
        } else {
            1
        };

        let mut assigned: std::collections::HashMap<AxisId, ParticipantBinding> =
            std::collections::HashMap::new();
        let dims = [GpuAxisDim::X, GpuAxisDim::Y, GpuAxisDim::Z];
        for (node_idx, axes) in node_axes.iter().enumerate() {
            for (slot, &ax) in axes.iter().enumerate() {
                if ax == u32::MAX {
                    continue;
                }
                let extent = if slot < active_cta_dims {
                    grid_extents[slot].clone()
                } else {
                    SymExpr::Const(1)
                };
                let p_axis = if slot == 0 {
                    if let Some(ref mr) = multi_row {
                        ParticipantAxis::unit(
                            AxisId(ax),
                            mr.logical_n.clone(),
                            ParticipantBinding::CtaTiled {
                                dim: GpuAxisDim::X,
                                tile_size: mr.tile_n,
                            },
                        )
                    } else {
                        ParticipantAxis::unit(
                            AxisId(ax),
                            extent,
                            ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
                        )
                    }
                } else if slot == 1 && active_cta_dims >= 2 {
                    if let Some(mr) = multi_row.as_ref().filter(|m| m.tile_m > 1) {
                        ParticipantAxis::unit(
                            AxisId(ax),
                            mr.logical_m.clone(),
                            ParticipantBinding::CtaTiled {
                                dim: GpuAxisDim::Y,
                                tile_size: mr.tile_m,
                            },
                        )
                    } else {
                        ParticipantAxis::unit(
                            AxisId(ax),
                            extent,
                            ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                        )
                    }
                } else if slot < active_cta_dims && slot < 3 {
                    ParticipantAxis::unit(
                        AxisId(ax),
                        extent,
                        ParticipantBinding::CtaDirect { dim: dims[slot] },
                    )
                } else {
                    ParticipantAxis::unit(
                        AxisId(ax),
                        SymExpr::Const(1),
                        ParticipantBinding::ThreadStrided {
                            block_x: block[0].max(1),
                        },
                    )
                };
                if let Some(prev_binding) = assigned.get(&p_axis.axis) {
                    if *prev_binding != p_axis.binding {
                        return Err(format!(
                            "contradictory participant binding for {:?}: previously assigned {:?}, but ExactOrderedParallelOut node {} slot {} requires {:?}",
                            p_axis.axis, prev_binding, node_idx, slot, p_axis.binding
                        ));
                    }
                    continue;
                }
                assigned.insert(p_axis.axis, p_axis.binding.clone());
                map.axes.push(p_axis);
            }
        }
        Ok(map)
    }

    /// Construct a [`LogicalParticipantMap`] directly from a [`ScheduledGraph`],
    /// [`DispatchGrid`], `block`, `subgroup_size`, and optional [`MultiRowWarpMapping`].
    ///
    /// Replaces `ScheduledCoordinateMap::derive_default` for `PlanBuilder::push_kernel*`
    /// and synthetic test kernels. Panics on contradictory per-node slot assignments;
    /// use [`Self::try_from_scheduled_graph`] when handling untrusted or fallible graphs.
    pub fn from_scheduled_graph(
        graph: &ScheduledGraph,
        grid: DispatchGrid,
        block: [u32; 3],
        subgroup_size: u32,
        multi_row: Option<MultiRowWarpMapping>,
    ) -> Self {
        Self::try_from_scheduled_graph(graph, grid, block, subgroup_size, multi_row)
            .expect("LogicalParticipantMap::from_scheduled_graph: contradictory per-node participant bindings")
    }

    /// Preserve each tile coordinate while limiting the physical grid. A
    /// folded dimension would change which output a contraction tile owns.
    pub(crate) fn legalize_tiled_grid(
        &mut self,
        max_grid_dim: [u32; 3],
        bounds: &GridSpecializationBounds,
    ) -> bool {
        let mut changed = false;
        let DispatchGrid::Direct(dims) = &self.grid else {
            return false;
        };
        let mut new_dims = dims.clone().map(|expr| expr.simplify());
        let gpu_dims = [GpuAxisDim::X, GpuAxisDim::Y, GpuAxisDim::Z];
        for d in 0..3 {
            if bounds.dim_proven_within_limit(&new_dims[d], 1, max_grid_dim[d]) {
                continue;
            }
            let dim = gpu_dims[d];
            let limit = max_grid_dim[d];
            let orig = new_dims[d].clone();
            let capped = SymExpr::Min(
                Box::new(orig.clone()),
                Box::new(SymExpr::Const(i64::from(limit))),
            )
            .simplify();
            // A contraction dispatches tiles directly even when there are no
            // separate scalar axes. Its logical tile ordinal still needs a loop.
            let mut has_non_direct_on_dim =
                !self.axes.iter().any(|ax| ax.cta_grid_dim() == Some(dim));
            for ax in &mut self.axes {
                if ax.cta_grid_dim() != Some(dim) {
                    continue;
                }
                match ax.binding {
                    ParticipantBinding::CtaDirect { .. } => {
                        ax.binding = ParticipantBinding::CtaGridStrided {
                            dim,
                            grid_limit: limit,
                        };
                    }
                    ParticipantBinding::CtaGridStrided {
                        ref mut grid_limit, ..
                    } => {
                        *grid_limit = (*grid_limit).min(limit);
                    }
                    ParticipantBinding::CtaTiled { .. }
                    | ParticipantBinding::WarpTiled { .. }
                    | ParticipantBinding::CtaLinearized { .. } => {
                        has_non_direct_on_dim = true;
                    }
                    _ => {}
                }
            }
            if has_non_direct_on_dim {
                let logical_extent = self
                    .grid_stride_domains
                    .iter()
                    .find(|existing| existing.dim == dim)
                    .map(|existing| existing.logical_extent.clone())
                    .unwrap_or(orig);
                self.set_grid_stride_domain(CtaGridStrideDomain {
                    dim,
                    logical_extent,
                    physical_cap: limit,
                });
            }
            new_dims[d] = capped;
            changed = true;
        }
        if changed {
            self.grid = DispatchGrid::Direct(new_dims);
        }
        changed
    }

    /// Single target-parameterized grid legalizer honoring `max_grid_dim: [max_x, max_y, max_z]`
    /// across ALL THREE grid dimensions `(X, Y, Z)`.
    ///
    /// Atomically updates BOTH `self.grid` AND `self.axes` so `DispatchGrid` and
    /// `ScheduledCoordinateMap` can never disagree:
    /// 1. Checks `grid.x`, `grid.y`, and `grid.z` against `max_grid_dim[0..3]`.
    /// 2. Fast path (Case A): when X does not overflow and overflowing Y/Z can fold
    ///    cleanly onto X within `max_grid_dim[0]`, folds Y/Z onto X via invertible
    ///    `CtaLinearized` bindings.
    /// 3. General rebalance (Case B): groups fused sibling `AxisId`s by physical slot
    ///    `(dim, orig_stride, extent)` BEFORE rebalancing so sibling axes always move
    ///    and receive identical `(dim, stride, is_outermost)` bindings together. Peels
    ///    overflowing slots onto another grid dim with headroom, converts a single
    ///    overflowing X slot into a grid-strided CTA loop (`CtaGridStrided`) capped at
    ///    `min(extent, max_grid_dim[0])`, or demotes excess slots to `SequentialExact`.
    ///
    /// Returns `true` if legalization modified the grid/bindings.
    pub fn legalize_grid(
        &mut self,
        max_grid_dim: [u32; 3],
        bounds: &GridSpecializationBounds,
    ) -> bool {
        let DispatchGrid::Direct([gx, gy, gz]) = &self.grid else {
            return false;
        };
        let gx_simp = gx.simplify();
        let gy_simp = gy.simplify();
        let gz_simp = gz.simplify();

        fn is_symbolic_product(expr: &SymExpr) -> bool {
            match expr {
                SymExpr::Mul(a, b) => {
                    !matches!(a.as_ref(), SymExpr::Const(_))
                        || !matches!(b.as_ref(), SymExpr::Const(_))
                }
                SymExpr::Add(a, b)
                | SymExpr::Sub(a, b)
                | SymExpr::Max(a, b)
                | SymExpr::Min(a, b) => is_symbolic_product(a) || is_symbolic_product(b),
                SymExpr::CeilDiv(a, _) | SymExpr::FloorDiv(a, _) => is_symbolic_product(a),
                _ => false,
            }
        }

        let dim_overflows = |expr: &SymExpr, limit: u32, is_x: bool| -> bool {
            if matches!(expr, SymExpr::Const(1)) {
                return false;
            }
            if is_x && limit >= i32::MAX as u32 {
                // Large 31/32-bit X limit (CUDA 2^31-1, Metal/CPU u32::MAX):
                // - A symbolic product (e.g. `M * N`, which can be `65536 * 65536 = 2^32`)
                //   is NOT guaranteed to fit unless explicitly proven `<= limit`.
                // - A single symbolic extent or constant overflows whenever its constant
                //   value or proven upper bound exceeds `limit`.
                if is_symbolic_product(expr) {
                    !bounds.dim_proven_within_limit(expr, 1, limit)
                } else {
                    matches!(expr, SymExpr::Const(v) if *v > i64::from(limit))
                        || bounds
                            .upper_bound(expr)
                            .is_some_and(|ub| ub > u64::from(limit))
                }
            } else {
                !bounds.dim_proven_within_limit(expr, 1, limit)
            }
        };

        let x_overflow = dim_overflows(&gx_simp, max_grid_dim[0], true);
        let y_overflow = dim_overflows(&gy_simp, max_grid_dim[1], false);
        let z_overflow = dim_overflows(&gz_simp, max_grid_dim[2], false);
        if !x_overflow && !y_overflow && !z_overflow {
            return false;
        }

        // When `CtaTiled` axes are present (e.g. innermost axis tiled across
        // `block_x` on `grid.x`), never fold/linearize Y/Z onto X (which would
        // scramble `CtaTiled` coordinate mapping). Instead, cap each overflowing
        // grid dimension independently via `CtaGridStrided` (for `CtaDirect`
        // axes) and `CtaGridStrideDomain` (for `CtaTiled` / `CtaLinearized`
        // dims) so `legalize_grid` remains the single owner of hardware
        // `max_grid_dim` legalization.
        let has_tiled_cta = self.axes.iter().any(|ax| {
            matches!(
                ax.binding,
                ParticipantBinding::CtaTiled { .. } | ParticipantBinding::WarpTiled { .. }
            )
        });
        if has_tiled_cta {
            return self.legalize_tiled_grid(max_grid_dim, bounds);
        }

        // Partition axes by their current CTA grid dimension (preserving relative order).
        let mut x_indices: Vec<usize> = Vec::new();
        let mut y_indices: Vec<usize> = Vec::new();
        let mut z_indices: Vec<usize> = Vec::new();
        for (i, ax) in self.axes.iter().enumerate() {
            match ax.cta_grid_dim() {
                Some(GpuAxisDim::X) => x_indices.push(i),
                Some(GpuAxisDim::Y) => y_indices.push(i),
                Some(GpuAxisDim::Z) => z_indices.push(i),
                None => {}
            }
        }
        if x_indices.is_empty() && y_indices.is_empty() && z_indices.is_empty() {
            return false;
        }

        // Case A: Standard fold of overflowing Y and/or Z onto X (fast path when
        // X itself does not overflow and the resulting grid.x does not overflow
        // `max_grid_dim[0]`).
        if !x_overflow {
            let mut folded_gx = gx_simp.clone();
            if y_overflow {
                folded_gx = SymExpr::Mul(Box::new(folded_gx), Box::new(gy_simp.clone())).simplify();
            }
            if z_overflow {
                folded_gx = SymExpr::Mul(Box::new(folded_gx), Box::new(gz_simp.clone())).simplify();
            }
            let folded_gx_fits = bounds.dim_proven_within_limit(&folded_gx, 1, max_grid_dim[0]);
            let folded_gx_known_overflow = matches!(&folded_gx, SymExpr::Const(v) if *v > i64::from(max_grid_dim[0]))
                || bounds
                    .upper_bound(&folded_gx)
                    .is_some_and(|ub| ub > u64::from(max_grid_dim[0]));
            let z_is_multi_axis_32bit_overflow = z_overflow
                && max_grid_dim[2] == u32::MAX
                && z_indices.len() >= 2
                && !folded_gx_fits;

            if !folded_gx_known_overflow && !z_is_multi_axis_32bit_overflow {
                let final_gx = if folded_gx_fits {
                    self.clear_grid_stride_domain(GpuAxisDim::X);
                    folded_gx
                } else {
                    self.set_grid_stride_domain(CtaGridStrideDomain {
                        dim: GpuAxisDim::X,
                        logical_extent: folded_gx.clone(),
                        physical_cap: max_grid_dim[0],
                    });
                    SymExpr::Min(
                        Box::new(folded_gx),
                        Box::new(SymExpr::Const(i64::from(max_grid_dim[0]))),
                    )
                    .simplify()
                };
                if y_overflow {
                    self.clear_grid_stride_domain(GpuAxisDim::Y);
                }
                if z_overflow {
                    self.clear_grid_stride_domain(GpuAxisDim::Z);
                }
                let new_gy = if y_overflow {
                    SymExpr::Const(1)
                } else {
                    gy_simp.clone()
                };
                let new_gz = if z_overflow {
                    SymExpr::Const(1)
                } else {
                    gz_simp.clone()
                };

                // Rewrite X axes (now inner to any folded Y/Z axes).
                for &idx in &x_indices {
                    let ax = &mut self.axes[idx];
                    let old_stride = match &ax.binding {
                        ParticipantBinding::CtaDirect { .. } => SymExpr::Const(1),
                        ParticipantBinding::CtaLinearized { stride, .. } => stride.clone(),
                        _ => SymExpr::Const(1),
                    };
                    ax.binding = ParticipantBinding::CtaLinearized {
                        dim: GpuAxisDim::X,
                        stride: old_stride,
                        is_outermost: false,
                    };
                }
                // Rewrite folded Y axes onto X with base stride = old_gx.
                if y_overflow {
                    let y_is_outermost_group = !z_overflow || z_indices.is_empty();
                    for &idx in &y_indices {
                        let ax = &mut self.axes[idx];
                        let (old_stride, was_outermost) = match &ax.binding {
                            ParticipantBinding::CtaDirect { .. } => (SymExpr::Const(1), true),
                            ParticipantBinding::CtaLinearized {
                                stride,
                                is_outermost,
                                ..
                            } => (stride.clone(), *is_outermost),
                            _ => (SymExpr::Const(1), true),
                        };
                        let new_stride =
                            SymExpr::Mul(Box::new(gx_simp.clone()), Box::new(old_stride))
                                .simplify();
                        ax.binding = ParticipantBinding::CtaLinearized {
                            dim: GpuAxisDim::X,
                            stride: new_stride,
                            is_outermost: y_is_outermost_group && was_outermost,
                        };
                    }
                }
                // Rewrite folded Z axes onto X with base stride = old_gx * (if y_overflow { old_gy } else { 1 }).
                if z_overflow {
                    let z_base_stride = if y_overflow {
                        SymExpr::Mul(Box::new(gx_simp.clone()), Box::new(gy_simp.clone()))
                            .simplify()
                    } else {
                        gx_simp.clone()
                    };
                    for &idx in &z_indices {
                        let ax = &mut self.axes[idx];
                        let (old_stride, was_outermost) = match &ax.binding {
                            ParticipantBinding::CtaDirect { .. } => (SymExpr::Const(1), true),
                            ParticipantBinding::CtaLinearized {
                                stride,
                                is_outermost,
                                ..
                            } => (stride.clone(), *is_outermost),
                            _ => (SymExpr::Const(1), true),
                        };
                        let new_stride =
                            SymExpr::Mul(Box::new(z_base_stride.clone()), Box::new(old_stride))
                                .simplify();
                        ax.binding = ParticipantBinding::CtaLinearized {
                            dim: GpuAxisDim::X,
                            stride: new_stride,
                            is_outermost: was_outermost,
                        };
                    }
                }

                self.grid = DispatchGrid::Direct([final_gx, new_gy, new_gz]);
                return true;
            }
        }

        // Case B: Physical-slot rebalance & grid-strided X legalization.
        // Group axes by physical slot `(dim, orig_stride, extent)` BEFORE
        // rebalancing so fused sibling `AxisId`s sharing a physical grid slot
        // always move together and receive identical `(dim, stride, is_outermost)`.
        #[derive(Clone, Debug)]
        struct PhysicalSlot {
            orig_stride: SymExpr,
            extent: SymExpr,
            member_indices: Vec<usize>,
        }

        let build_slots = |indices: &[usize], axes: &[ParticipantAxis]| -> Vec<PhysicalSlot> {
            let mut slots: Vec<PhysicalSlot> = Vec::new();
            for &idx in indices {
                let ax = &axes[idx];
                let orig_stride = match &ax.binding {
                    ParticipantBinding::CtaDirect { .. }
                    | ParticipantBinding::CtaGridStrided { .. } => SymExpr::Const(1),
                    ParticipantBinding::CtaLinearized { stride, .. } => stride.simplify(),
                    _ => SymExpr::Const(1),
                };
                let extent = ax.extent.simplify();
                if let Some(existing) = slots
                    .iter_mut()
                    .find(|s| s.orig_stride == orig_stride && s.extent == extent)
                {
                    existing.member_indices.push(idx);
                } else {
                    slots.push(PhysicalSlot {
                        orig_stride,
                        extent,
                        member_indices: vec![idx],
                    });
                }
            }
            slots
        };

        let slot_product = |slots: &[PhysicalSlot]| -> SymExpr {
            let mut acc = SymExpr::Const(1);
            for slot in slots {
                acc = SymExpr::Mul(Box::new(acc), Box::new(slot.extent.clone())).simplify();
            }
            acc
        };

        let mut dim_slots: [Vec<PhysicalSlot>; 3] = [
            build_slots(&x_indices, &self.axes),
            build_slots(&y_indices, &self.axes),
            build_slots(&z_indices, &self.axes),
        ];
        let mut cur_extents: [SymExpr; 3] = [
            if dim_slots[0].is_empty() {
                gx_simp.clone()
            } else {
                slot_product(&dim_slots[0])
            },
            if dim_slots[1].is_empty() {
                gy_simp.clone()
            } else {
                slot_product(&dim_slots[1])
            },
            if dim_slots[2].is_empty() {
                gz_simp.clone()
            } else {
                slot_product(&dim_slots[2])
            },
        ];

        // Peel physical slots off any overflowing dimension (starting from Z, then Y, then X).
        let mut demoted_slots: Vec<PhysicalSlot> = Vec::new();
        let mut grid_strided_x = false;
        for src_dim in [2usize, 1, 0] {
            while !dim_slots[src_dim].is_empty()
                && dim_overflows(&cur_extents[src_dim], max_grid_dim[src_dim], src_dim == 0)
            {
                if src_dim == 0 && dim_slots[0].len() == 1 {
                    // Single remaining X slot still exceeds `max_grid_dim[0]`:
                    // first check if Y or Z can absorb it directly; otherwise
                    // convert it into a grid-strided CTA loop capped at
                    // `min(extent, max_grid_dim[0])`.
                    let slot_ext = dim_slots[0][0].extent.clone();
                    let mut moved_to_yz = false;
                    for &dst_dim in &[1usize, 2usize] {
                        let cand_ext = SymExpr::Mul(
                            Box::new(cur_extents[dst_dim].clone()),
                            Box::new(slot_ext.clone()),
                        )
                        .simplify();
                        if bounds.dim_proven_within_limit(&cand_ext, 1, max_grid_dim[dst_dim]) {
                            let moved_slot = dim_slots[0].pop().unwrap();
                            dim_slots[dst_dim].insert(0, moved_slot);
                            cur_extents[dst_dim] = cand_ext;
                            cur_extents[0] = SymExpr::Const(1);
                            moved_to_yz = true;
                            break;
                        }
                    }
                    if !moved_to_yz {
                        cur_extents[0] = SymExpr::Min(
                            Box::new(slot_ext),
                            Box::new(SymExpr::Const(i64::from(max_grid_dim[0]))),
                        )
                        .simplify();
                        grid_strided_x = true;
                    }
                    break;
                }

                // Pop the innermost physical slot from `src_dim`.
                let moved_slot = dim_slots[src_dim].pop().unwrap();
                let moved_ext = moved_slot.extent.clone();
                let target_order: &[usize] = match src_dim {
                    2 => &[1, 0],
                    1 => &[0, 2],
                    _ => &[1, 2],
                };
                let mut placed = false;
                for &dst_dim in target_order {
                    let cand_ext = SymExpr::Mul(
                        Box::new(cur_extents[dst_dim].clone()),
                        Box::new(moved_ext.clone()),
                    )
                    .simplify();
                    if bounds.dim_proven_within_limit(&cand_ext, 1, max_grid_dim[dst_dim]) {
                        dim_slots[dst_dim].insert(0, moved_slot.clone());
                        cur_extents[dst_dim] = cand_ext;
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    if src_dim != 0
                        && dim_slots[0].is_empty()
                        && matches!(cur_extents[0], SymExpr::Const(1))
                    {
                        // Move onto empty X so the X pass can cap it as a
                        // grid-strided CTA loop rather than collapsing to 1 CTA.
                        dim_slots[0].push(moved_slot);
                        cur_extents[0] = slot_product(&dim_slots[0]);
                    } else {
                        demoted_slots.push(moved_slot);
                    }
                }
                cur_extents[src_dim] = slot_product(&dim_slots[src_dim]);
            }
        }

        // Re-assign clean bindings for every physical slot, applying each slot's
        // new binding identically to ALL fused sibling `AxisId`s in that slot.
        let gpu_dims = [GpuAxisDim::X, GpuAxisDim::Y, GpuAxisDim::Z];
        for (d, slots) in dim_slots.iter().enumerate() {
            if slots.len() == 1 {
                let binding = if d == 0 && grid_strided_x {
                    ParticipantBinding::CtaGridStrided {
                        dim: GpuAxisDim::X,
                        grid_limit: max_grid_dim[0],
                    }
                } else {
                    ParticipantBinding::CtaDirect { dim: gpu_dims[d] }
                };
                for &idx in &slots[0].member_indices {
                    self.axes[idx].binding = binding.clone();
                }
            } else if slots.len() >= 2 {
                // Row-major packing over physical slots: slots[0] is outermost,
                // slots[len-1] is innermost (stride 1).
                let mut running_stride = SymExpr::Const(1);
                for (pos, slot) in slots.iter().enumerate().rev() {
                    let binding = ParticipantBinding::CtaLinearized {
                        dim: gpu_dims[d],
                        stride: running_stride.clone(),
                        is_outermost: pos == 0,
                    };
                    for &idx in &slot.member_indices {
                        self.axes[idx].binding = binding.clone();
                    }
                    running_stride =
                        SymExpr::Mul(Box::new(running_stride), Box::new(slot.extent.clone()))
                            .simplify();
                }
            }
        }
        for slot in demoted_slots {
            for &idx in &slot.member_indices {
                self.axes[idx].binding = ParticipantBinding::SequentialExact;
            }
        }

        self.grid_stride_domains.clear();
        if grid_strided_x && dim_slots[0].len() == 1 {
            self.set_grid_stride_domain(CtaGridStrideDomain {
                dim: GpuAxisDim::X,
                logical_extent: dim_slots[0][0].extent.clone(),
                physical_cap: max_grid_dim[0],
            });
        }
        self.grid = DispatchGrid::Direct(cur_extents);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn participant_axis_cta_direct_preserves_nonzero_start_and_nonunit_step() {
        let ax_nonzero_start = ParticipantAxis {
            axis: AxisId(7),
            extent: SymExpr::Const(16),
            start: SymExpr::Const(4),
            step: SymExpr::Const(1),
            binding: ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
        };
        assert_eq!(
            ax_nonzero_start.to_axis_binding(),
            AxisBinding::CtaLinearized {
                dim: GpuAxisDim::Y,
                stride: SymExpr::Const(1),
                extent: SymExpr::Const(16),
                start: SymExpr::Const(4),
                step: SymExpr::Const(1),
                is_outermost: true,
            }
        );

        let ax_unit = ParticipantAxis::unit(
            AxisId(8),
            SymExpr::Const(16),
            ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
        );
        assert_eq!(
            ax_unit.to_axis_binding(),
            AxisBinding::CtaDirect {
                dim: GpuAxisDim::X,
                extent: SymExpr::Const(16),
            }
        );
    }

    #[test]
    fn capped_tile_grid_preserves_each_implicit_coordinate_and_logical_extent() {
        let logical = [SymExpr::Const(7), SymExpr::Const(5), SymExpr::Const(3)];
        let mut map = LogicalParticipantMap::from_scheduled_graph(
            &ScheduledGraph { nodes: Vec::new() },
            DispatchGrid::Direct(logical.clone()),
            [32, 1, 1],
            32,
            None,
        );
        let limits = [3, 2, 2];
        let bounds = GridSpecializationBounds::default();
        assert!(map.legalize_tiled_grid(limits, &bounds));
        assert_eq!(
            map.grid,
            DispatchGrid::Direct(limits.map(|d| SymExpr::Const(i64::from(d))))
        );
        assert_eq!(map.grid_stride_domains.len(), 3);
        for (i, dim) in [GpuAxisDim::X, GpuAxisDim::Y, GpuAxisDim::Z]
            .into_iter()
            .enumerate()
        {
            let domain = &map.grid_stride_domains[i];
            assert_eq!(domain.dim, dim);
            assert_eq!(domain.logical_extent, logical[i]);
            assert_eq!(domain.physical_cap, limits[i]);
        }
        assert!(!map.legalize_tiled_grid(limits, &bounds));
        map.to_coordinate_map()
            .validate(&map.grid, map.block)
            .unwrap();
    }

    #[test]
    fn legalize_grid_metal_rebalances_u32_overflow_product_65536_x_65536() {
        // Astra m6tzyt #4 witness: G0 = 65536, G1 = 65536 => flattened grid.z = 2^32 > u32::MAX.
        // On Metal/CPU (`max_grid_dim = [u32::MAX; 3]`), legalize_grid must rebalance so
        // NO grid dimension exceeds `u32::MAX`.
        let metal_limits = [u32::MAX, u32::MAX, u32::MAX];
        let bounds = GridSpecializationBounds::default();
        let mut pmap = LogicalParticipantMap {
            root_mode: RootExecutionMode::CooperativeTiled,
            grid: DispatchGrid::Direct([
                SymExpr::Const(64),
                SymExpr::Const(1),
                SymExpr::Const(65_536 * 65_536),
            ]),
            block: [128, 1, 1],
            subgroup_size: 32,
            axes: vec![
                ParticipantAxis::unit(
                    AxisId(0),
                    SymExpr::Const(65_536),
                    ParticipantBinding::CtaLinearized {
                        dim: GpuAxisDim::Z,
                        stride: SymExpr::Const(65_536),
                        is_outermost: true,
                    },
                ),
                ParticipantAxis::unit(
                    AxisId(1),
                    SymExpr::Const(65_536),
                    ParticipantBinding::CtaLinearized {
                        dim: GpuAxisDim::Z,
                        stride: SymExpr::Const(1),
                        is_outermost: false,
                    },
                ),
                ParticipantAxis::unit(
                    AxisId(2),
                    SymExpr::Const(1),
                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                ),
                ParticipantAxis::unit(
                    AxisId(3),
                    SymExpr::Const(64),
                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
                ),
            ],
            coop_reduction: None,
            multi_row_warp_mapping: None,
            online_softmax_split_eligible: false,
            promoted_output_axes: Vec::new(),
            grid_stride_domains: Vec::new(),
        };

        let changed = pmap.legalize_grid(metal_limits, &bounds);
        assert!(
            changed,
            "m6tzyt #4: 65536 * 65536 = 2^32 exceeds u32::MAX and must be legalized on Metal"
        );
        let DispatchGrid::Direct([gx, gy, gz]) = pmap.dispatch_grid() else {
            panic!("expected Direct grid");
        };
        assert!(
            bounds.dim_proven_within_limit(gx, 1, metal_limits[0]),
            "grid.x must fit in u32::MAX, got {gx:?}"
        );
        assert!(
            bounds.dim_proven_within_limit(gy, 1, metal_limits[1]),
            "grid.y must fit in u32::MAX, got {gy:?}"
        );
        assert!(
            bounds.dim_proven_within_limit(gz, 1, metal_limits[2]),
            "grid.z must fit in u32::MAX, got {gz:?}"
        );
        assert_eq!(pmap.to_coordinate_map().bindings.len(), 4);
    }

    #[test]
    fn legalize_grid_cuda_demotes_when_total_product_exceeds_31bit_x() {
        // On CUDA (`[2^31-1, 65535, 65535]`), G0 = 65536, G1 = 65536, N = 64 cannot fit
        // on Y/Z (both > 65535) AND their product 2^38 exceeds 2^31-1 on X.
        let cuda_limits = [
            i32::MAX as u32,
            65_535,
            65_535,
        ];
        let bounds = GridSpecializationBounds::default();
        let mut pmap = LogicalParticipantMap {
            root_mode: RootExecutionMode::CooperativeTiled,
            grid: DispatchGrid::Direct([
                SymExpr::Const(64),
                SymExpr::Const(1),
                SymExpr::Const(65_536 * 65_536),
            ]),
            block: [128, 1, 1],
            subgroup_size: 32,
            axes: vec![
                ParticipantAxis::unit(
                    AxisId(0),
                    SymExpr::Const(65_536),
                    ParticipantBinding::CtaLinearized {
                        dim: GpuAxisDim::Z,
                        stride: SymExpr::Const(65_536),
                        is_outermost: true,
                    },
                ),
                ParticipantAxis::unit(
                    AxisId(1),
                    SymExpr::Const(65_536),
                    ParticipantBinding::CtaLinearized {
                        dim: GpuAxisDim::Z,
                        stride: SymExpr::Const(1),
                        is_outermost: false,
                    },
                ),
                ParticipantAxis::unit(
                    AxisId(2),
                    SymExpr::Const(1),
                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                ),
                ParticipantAxis::unit(
                    AxisId(3),
                    SymExpr::Const(64),
                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
                ),
            ],
            coop_reduction: None,
            multi_row_warp_mapping: None,
            online_softmax_split_eligible: false,
            promoted_output_axes: Vec::new(),
            grid_stride_domains: Vec::new(),
        };

        assert!(pmap.legalize_grid(cuda_limits, &bounds));
        let DispatchGrid::Direct([gx, gy, gz]) = pmap.dispatch_grid() else {
            panic!("expected Direct grid");
        };
        assert!(bounds.dim_proven_within_limit(gx, 1, cuda_limits[0]));
        assert!(bounds.dim_proven_within_limit(gy, 1, cuda_limits[1]));
        assert!(bounds.dim_proven_within_limit(gz, 1, cuda_limits[2]));
    }

    #[test]
    fn coop_reduction_domain_single_owner() {
        let single_warp = CoopReductionDomain::for_block(32, 32);
        assert_eq!(single_warp.num_warps, 1);
        assert_eq!(single_warp.smem_bytes, 0);

        let four_warps = CoopReductionDomain::for_block(128, 32);
        assert_eq!(four_warps.num_warps, 4);
        assert_eq!(four_warps.smem_bytes, 16);
    }

    #[test]
    fn legalize_grid_rank4_256_eopo_on_x_is_legalized_within_max_grid_dim_x() {
        // mnye5s #1 witness: rank-4 [256, 256, 256, 256] EOPO flattened onto X
        // produces product 2^32, which exceeds both Metal/CPU u32::MAX and
        // CUDA/Vulkan limits. legalize_grid MUST legalize X so grid.x never
        // emits 2^32, and must also enforce a custom [65535, 65535, 65535] limit on X.
        let bounds = GridSpecializationBounds::default();
        let make_rank4_x = || LogicalParticipantMap {
            root_mode: RootExecutionMode::ParallelGrid,
            grid: DispatchGrid::Direct([
                SymExpr::Const(256i64 * 256 * 256 * 256),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            block: [1, 1, 1],
            subgroup_size: 32,
            axes: vec![
                ParticipantAxis::unit(
                    AxisId(0),
                    SymExpr::Const(256),
                    ParticipantBinding::CtaLinearized {
                        dim: GpuAxisDim::X,
                        stride: SymExpr::Const(256 * 256 * 256),
                        is_outermost: true,
                    },
                ),
                ParticipantAxis::unit(
                    AxisId(1),
                    SymExpr::Const(256),
                    ParticipantBinding::CtaLinearized {
                        dim: GpuAxisDim::X,
                        stride: SymExpr::Const(256 * 256),
                        is_outermost: false,
                    },
                ),
                ParticipantAxis::unit(
                    AxisId(2),
                    SymExpr::Const(256),
                    ParticipantBinding::CtaLinearized {
                        dim: GpuAxisDim::X,
                        stride: SymExpr::Const(256),
                        is_outermost: false,
                    },
                ),
                ParticipantAxis::unit(
                    AxisId(3),
                    SymExpr::Const(256),
                    ParticipantBinding::CtaLinearized {
                        dim: GpuAxisDim::X,
                        stride: SymExpr::Const(1),
                        is_outermost: false,
                    },
                ),
            ],
            coop_reduction: None,
            multi_row_warp_mapping: None,
            online_softmax_split_eligible: false,
            promoted_output_axes: Vec::new(),
            grid_stride_domains: Vec::new(),
        };

        // 1. Metal [u32::MAX; 3]: product 2^32 must be legalized within u32::MAX.
        let metal_limits = [u32::MAX, u32::MAX, u32::MAX];
        let mut pmap_metal = make_rank4_x();
        assert!(
            pmap_metal.legalize_grid(metal_limits, &bounds),
            "mnye5s #1: rank-4 256^4 = 2^32 on X must be legalized on Metal"
        );
        let DispatchGrid::Direct([gx, gy, gz]) = pmap_metal.dispatch_grid() else {
            panic!("expected Direct grid");
        };
        assert!(
            bounds.dim_proven_within_limit(gx, 1, metal_limits[0]),
            "Metal grid.x must fit in u32::MAX, got {gx:?}"
        );
        assert!(
            bounds.dim_proven_within_limit(gy, 1, metal_limits[1]),
            "Metal grid.y must fit in u32::MAX, got {gy:?}"
        );
        assert!(
            bounds.dim_proven_within_limit(gz, 1, metal_limits[2]),
            "Metal grid.z must fit in u32::MAX, got {gz:?}"
        );

        // 2. Custom device limit [65535, 65535, 65535]: enforced on X, Y, and Z.
        let custom_limits = [65_535u32, 65_535, 65_535];
        let mut pmap_custom = make_rank4_x();
        assert!(
            pmap_custom.legalize_grid(custom_limits, &bounds),
            "mnye5s #1: rank-4 256^4 on X must be legalized under custom [65535; 3]"
        );
        let DispatchGrid::Direct([gx, gy, gz]) = pmap_custom.dispatch_grid() else {
            panic!("expected Direct grid");
        };
        assert!(
            bounds.dim_proven_within_limit(gx, 1, custom_limits[0]),
            "custom grid.x must fit in 65535, got {gx:?}"
        );
        assert!(
            bounds.dim_proven_within_limit(gy, 1, custom_limits[1]),
            "custom grid.y must fit in 65535, got {gy:?}"
        );
        assert!(
            bounds.dim_proven_within_limit(gz, 1, custom_limits[2]),
            "custom grid.z must fit in 65535, got {gz:?}"
        );

        // 3. Single overflowing X axis (100_000 > 65_535) converts to grid-strided CTA loop
        //    capped at 65535.
        let mut pmap_single_x = LogicalParticipantMap {
            root_mode: RootExecutionMode::ParallelGrid,
            grid: DispatchGrid::Direct([
                SymExpr::Const(100_000),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            block: [1, 1, 1],
            subgroup_size: 32,
            axes: vec![ParticipantAxis::unit(
                AxisId(0),
                SymExpr::Const(100_000),
                ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
            )],
            coop_reduction: None,
            multi_row_warp_mapping: None,
            online_softmax_split_eligible: false,
            promoted_output_axes: Vec::new(),
            grid_stride_domains: Vec::new(),
        };
        assert!(
            pmap_single_x.legalize_grid(custom_limits, &bounds),
            "mnye5s #1: single X=100_000 must be legalized under custom [65535; 3]"
        );
        let DispatchGrid::Direct([gx, gy, gz]) = pmap_single_x.dispatch_grid() else {
            panic!("expected Direct grid");
        };
        assert_eq!(gx, &SymExpr::Const(65_535));
        assert_eq!(gy, &SymExpr::Const(1));
        assert_eq!(gz, &SymExpr::Const(1));
        assert_eq!(
            pmap_single_x.axes[0].binding,
            ParticipantBinding::CtaGridStrided {
                dim: GpuAxisDim::X,
                grid_limit: 65_535,
            }
        );
    }

    #[test]
    fn legalize_grid_case_b_preserves_fused_sibling_coordinate_identity() {
        // mnye5s #2 witness: 65536 x 65536 Z rebalance on CUDA ([2^31-1, 65535, 65535])
        // with TWO distinct fused sibling AxisIds (AxisId(3) and AxisId(4)) both bound
        // to direct X extent 64. Both siblings MUST remain in the same physical slot
        // and receive identical stride 1 (full 0..64 coverage).
        let cuda_limits = [
            i32::MAX as u32,
            65_535,
            65_535,
        ];
        let bounds = GridSpecializationBounds::default();
        let mut pmap = LogicalParticipantMap {
            root_mode: RootExecutionMode::CooperativeTiled,
            grid: DispatchGrid::Direct([
                SymExpr::Const(64),
                SymExpr::Const(1),
                SymExpr::Const(65_536 * 65_536),
            ]),
            block: [128, 1, 1],
            subgroup_size: 32,
            axes: vec![
                ParticipantAxis::unit(
                    AxisId(0),
                    SymExpr::Const(65_536),
                    ParticipantBinding::CtaLinearized {
                        dim: GpuAxisDim::Z,
                        stride: SymExpr::Const(65_536),
                        is_outermost: true,
                    },
                ),
                ParticipantAxis::unit(
                    AxisId(1),
                    SymExpr::Const(65_536),
                    ParticipantBinding::CtaLinearized {
                        dim: GpuAxisDim::Z,
                        stride: SymExpr::Const(1),
                        is_outermost: false,
                    },
                ),
                ParticipantAxis::unit(
                    AxisId(2),
                    SymExpr::Const(1),
                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                ),
                ParticipantAxis::unit(
                    AxisId(3),
                    SymExpr::Const(64),
                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
                ),
                ParticipantAxis::unit(
                    AxisId(4),
                    SymExpr::Const(64),
                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
                ),
            ],
            coop_reduction: None,
            multi_row_warp_mapping: None,
            online_softmax_split_eligible: false,
            promoted_output_axes: Vec::new(),
            grid_stride_domains: Vec::new(),
        };

        assert!(pmap.legalize_grid(cuda_limits, &bounds));
        let DispatchGrid::Direct([gx, gy, gz]) = pmap.dispatch_grid() else {
            panic!("expected Direct grid");
        };
        assert!(bounds.dim_proven_within_limit(gx, 1, cuda_limits[0]));
        assert!(bounds.dim_proven_within_limit(gy, 1, cuda_limits[1]));
        assert!(bounds.dim_proven_within_limit(gz, 1, cuda_limits[2]));

        let cmap = pmap.to_coordinate_map();
        let b3 = cmap
            .bindings
            .iter()
            .find(|(id, _)| *id == AxisId(3))
            .map(|(_, b)| b)
            .expect("AxisId(3) binding");
        let b4 = cmap
            .bindings
            .iter()
            .find(|(id, _)| *id == AxisId(4))
            .map(|(_, b)| b)
            .expect("AxisId(4) binding");
        assert_eq!(
            b3, b4,
            "mnye5s #2: fused sibling AxisId(3) and AxisId(4) must receive identical bindings"
        );
        assert!(
            matches!(
                b3,
                AxisBinding::CtaLinearized {
                    dim: GpuAxisDim::X,
                    stride: SymExpr::Const(1),
                    extent: SymExpr::Const(64),
                    is_outermost: false,
                    ..
                }
            ),
            "mnye5s #2: both fused siblings must have dim=X, stride=1, extent=64 (full 0..64 coverage), got {b3:?}"
        );
    }

    #[test]
    fn mv5e2s_3_unproven_symbolic_x_product_legalized_to_cta_grid_strided() {
        // mv5e2s #3 witness: an unproven symbolic X product `M * N` on CUDA/Metal
        // (no upper bound in `GridSpecializationBounds`, e.g. `65536 * 65536 = 2^32`)
        // MUST NOT be accepted as `CtaDirect`; it must legalize to `CtaGridStrided`
        // capped at `max_grid_dim[0]`.
        let m = SymExpr::Param(seismic_loop_ir::ValId(0));
        let n = SymExpr::Param(seismic_loop_ir::ValId(1));
        let prod = SymExpr::Mul(Box::new(m), Box::new(n));
        let empty_bounds = GridSpecializationBounds::default();

        for limits in [
            [
                i32::MAX as u32,
                65_535,
                65_535,
            ],
            [u32::MAX, u32::MAX, u32::MAX],
        ] {
            let mut pmap = LogicalParticipantMap {
                root_mode: RootExecutionMode::ParallelGrid,
                grid: DispatchGrid::Direct([prod.clone(), SymExpr::Const(1), SymExpr::Const(1)]),
                block: [1, 1, 1],
                subgroup_size: 32,
                axes: vec![ParticipantAxis::unit(
                    AxisId(0),
                    prod.clone(),
                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
                )],
                coop_reduction: None,
                multi_row_warp_mapping: None,
                online_softmax_split_eligible: false,
                promoted_output_axes: Vec::new(),
                grid_stride_domains: Vec::new(),
            };

            assert!(
                pmap.legalize_grid(limits, &empty_bounds),
                "mv5e2s #3: unproven symbolic X product must be legalized for limits {limits:?}"
            );
            assert_eq!(
                pmap.axes[0].binding,
                ParticipantBinding::CtaGridStrided {
                    dim: GpuAxisDim::X,
                    grid_limit: limits[0],
                },
                "mv5e2s #3: unproven symbolic X product must convert to CtaGridStrided"
            );
            let DispatchGrid::Direct([gx, gy, gz]) = pmap.dispatch_grid() else {
                panic!("expected Direct grid");
            };
            assert!(
                empty_bounds.dim_proven_within_limit(gx, 1, limits[0]),
                "mv5e2s #3: legalized grid.x must be proven <= limits[0], got {gx:?}"
            );
            assert_eq!(gy, &SymExpr::Const(1));
            assert_eq!(gz, &SymExpr::Const(1));
            // Idempotence: re-running legalize_grid on the capped grid is a no-op.
            assert!(
                !pmap.legalize_grid(limits, &empty_bounds),
                "mv5e2s #3: legalized CtaGridStrided grid must be idempotent"
            );
        }
    }

    #[test]
    fn mfk85w_1_legalize_grid_encodes_explicit_grid_stride_domain_for_folded_symbolic_product() {
        // mfk85w #1 witness: when Case A folds overflowing symbolic Y onto symbolic X
        // and the product `M * N` is not statically proven <= max_grid_dim[0],
        // legalize_grid must encode the explicit `CtaGridStrideDomain` on
        // `ScheduledCoordinateMap` so lowering never pattern-matches `Min(...)`.
        let m = SymExpr::Param(seismic_loop_ir::ValId(0));
        let n = SymExpr::Param(seismic_loop_ir::ValId(1));
        let cuda_limits = [
            i32::MAX as u32,
            65_535,
            65_535,
        ];
        let empty_bounds = GridSpecializationBounds::default();
        let mut pmap = LogicalParticipantMap {
            root_mode: RootExecutionMode::ParallelGrid,
            grid: DispatchGrid::Direct([m.clone(), n.clone(), SymExpr::Const(1)]),
            block: [32, 1, 1],
            subgroup_size: 32,
            axes: vec![
                ParticipantAxis::unit(
                    AxisId(0),
                    m.clone(),
                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
                ),
                ParticipantAxis::unit(
                    AxisId(1),
                    n.clone(),
                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                ),
            ],
            coop_reduction: None,
            multi_row_warp_mapping: None,
            online_softmax_split_eligible: false,
            promoted_output_axes: Vec::new(),
            grid_stride_domains: Vec::new(),
        };

        assert!(pmap.legalize_grid(cuda_limits, &empty_bounds));
        let cmap = pmap.to_coordinate_map();
        assert_eq!(
            cmap.grid_stride_domains,
            vec![CtaGridStrideDomain {
                dim: GpuAxisDim::X,
                logical_extent: SymExpr::Mul(Box::new(m.clone()), Box::new(n.clone())).simplify(),
                physical_cap: cuda_limits[0],
            }],
            "mfk85w #1: folded symbolic X*Y must encode explicit CtaGridStrideDomain"
        );
        assert!(
            cmap.validate(pmap.dispatch_grid(), pmap.block()).is_ok(),
            "valid CtaGridStrideDomain must pass ScheduledCoordinateMap::validate"
        );

        // Validation must reject physical_cap == 0 and duplicate dims.
        let mut bad_cap = cmap.clone();
        bad_cap.grid_stride_domains[0].physical_cap = 0;
        assert!(bad_cap.validate(pmap.dispatch_grid(), pmap.block()).is_err());

        let mut dup_dim = cmap.clone();
        dup_dim.grid_stride_domains.push(CtaGridStrideDomain {
            dim: GpuAxisDim::X,
            logical_extent: SymExpr::Const(100),
            physical_cap: 8,
        });
        assert!(dup_dim.validate(pmap.dispatch_grid(), pmap.block()).is_err());
    }

    #[test]
    fn from_scheduled_graph_binds_per_node_slots_on_multi_node_1d_row_coop_grid() {
        use crate::{ExecutionMapping, ScheduledNode};
        use seismic_loop_ir::WorkDomainId;

        let mapping = ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 1,
        };
        let graph = ScheduledGraph {
            nodes: vec![
                ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![0, 1],
                    },
                    mapping,
                    outputs: vec![],
                },
                ScheduledNode {
                    work_domains: vec![WorkDomainId(1)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![2],
                    },
                    mapping,
                    outputs: vec![],
                },
                ScheduledNode {
                    work_domains: vec![WorkDomainId(2)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![2, 4],
                    },
                    mapping,
                    outputs: vec![],
                },
            ],
        };
        let grid = DispatchGrid::Direct([
            SymExpr::Const(32),
            SymExpr::Const(1),
            SymExpr::Const(1),
        ]);
        let pmap = LogicalParticipantMap::from_scheduled_graph(&graph, grid, [512, 1, 1], 32, None);
        let cmap = pmap.to_coordinate_map();
        assert_eq!(
            cmap.bindings,
            vec![
                (
                    AxisId(0),
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::X,
                        extent: SymExpr::Const(32),
                    },
                ),
                (
                    AxisId(1),
                    AxisBinding::ThreadStrided {
                        block_x: 512,
                        extent: SymExpr::Const(1),
                    },
                ),
                (
                    AxisId(2),
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::X,
                        extent: SymExpr::Const(32),
                    },
                ),
                (
                    AxisId(4),
                    AxisBinding::ThreadStrided {
                        block_x: 512,
                        extent: SymExpr::Const(1),
                    },
                ),
            ],
            "every fused node's slot 0 must bind to CtaDirect(X) and slot 1 to ThreadStrided on a 1D row-coop grid"
        );
    }

    #[test]
    fn from_scheduled_graph_honors_2d_indirect_grid_extents() {
        use crate::{ExecutionMapping, ScheduledNode, StepNodeId};
        use seismic_loop_ir::{TensorId, WorkDomainId};

        let mapping = ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 1,
        };
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![],
                    parallel_output_axes: vec![10, 11],
                },
                mapping,
                outputs: vec![],
            }],
        };
        let grid = DispatchGrid::Indirect {
            command_tensor: TensorId(0),
            producer_step: StepNodeId(0),
            max_grid: [SymExpr::Const(4), SymExpr::Const(4), SymExpr::Const(1)],
        };
        let pmap = LogicalParticipantMap::try_from_scheduled_graph(
            &graph,
            grid,
            [1, 1, 1],
            32,
            None,
        )
        .expect("2D Indirect grid must bind both axes cleanly");
        let cmap = pmap.to_coordinate_map();
        assert_eq!(
            cmap.bindings,
            vec![
                (
                    AxisId(10),
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::X,
                        extent: SymExpr::Const(4),
                    },
                ),
                (
                    AxisId(11),
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::Y,
                        extent: SymExpr::Const(4),
                    },
                ),
            ],
            "Indirect [4, 4, 1] grid must bind EOPO [a, b] to (CtaDirect(X), CtaDirect(Y)), not ThreadStrided"
        );
    }

    #[test]
    fn try_from_scheduled_graph_rejects_contradictory_per_node_slots() {
        use crate::{ExecutionMapping, ScheduledNode};
        use seismic_loop_ir::WorkDomainId;

        let mapping = ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 1,
        };
        // Node 0 binds [a=0, b=1] -> (X, Y); Node 1 binds [b=1, c=2] -> (X, Y) — contradiction on b!
        let graph = ScheduledGraph {
            nodes: vec![
                ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![0, 1],
                    },
                    mapping,
                    outputs: vec![],
                },
                ScheduledNode {
                    work_domains: vec![WorkDomainId(1)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![1, 2],
                    },
                    mapping,
                    outputs: vec![],
                },
            ],
        };
        let grid = DispatchGrid::Direct([
            SymExpr::Const(4),
            SymExpr::Const(4),
            SymExpr::Const(1),
        ]);
        let err = LogicalParticipantMap::try_from_scheduled_graph(
            &graph,
            grid,
            [1, 1, 1],
            32,
            None,
        )
        .expect_err("contradictory [a, b] / [b, c] slots on 4x4 grid must be rejected");
        assert!(
            err.contains("contradictory participant binding") && err.contains("AxisId(1)"),
            "error must identify contradictory AxisId(1): {err}"
        );
    }
}

fn warp_tiled_body_has_nested_loop(block: &Block) -> bool {
    block.stmts.iter().any(|(_, s)| match s {
        Stmt::For { .. } | Stmt::While { .. } => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            warp_tiled_body_has_nested_loop(then_block)
                || warp_tiled_body_has_nested_loop(else_block)
        }
        _ => false,
    })
}

fn warp_tiled_body_is_flat_reduction(block: &Block) -> bool {
    if !block.local_scratches.is_empty() {
        return false;
    }
    block.stmts.iter().all(|(_, s)| match s {
        Stmt::Store { .. } | Stmt::While { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } => {
            false
        }
        Stmt::For {
            parallel,
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            // Reject nested parallel loops or dynamic nested F32 carry reductions
            // (e.g. attention's `for kv` containing `for d`); allow tiny
            // scalar integer bit-unpack loops (e.g. `for plane in 0..P`) and
            // leaf fixed-size group inner loops (e.g. `for within in 0..32`
            // inside a group-tiled `for g in 0..(D / 32)` contraction).
            let is_int_carry = carries
                .iter()
                .all(|(_, dt, _, _)| matches!(dt, DType::I32 | DType::U32));
            let is_small_const_group_f32 = matches!(
                (start.simplify(), end.simplify(), step.simplify()),
                (SymExpr::Const(0), SymExpr::Const(n), SymExpr::Const(1)) if (2..=64).contains(&n)
            ) && carries.len() == 1
                && carries[0].1 == DType::F32
                && !warp_tiled_body_has_nested_loop(body);
            !*parallel
                && (is_int_carry || is_small_const_group_f32)
                && warp_tiled_body_is_flat_reduction(body)
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            warp_tiled_body_is_flat_reduction(then_block)
                && warp_tiled_body_is_flat_reduction(else_block)
        }
        _ => true,
    })
}

fn scan_stmt_for_outer_2d_warp_tiled(
    stmt: &Stmt,
    outer_axes: &[AxisId],
    has_f32_carry_for: &mut bool,
    has_forbidden: &mut bool,
) {
    if *has_forbidden {
        return;
    }
    match stmt {
        Stmt::While { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } => {
            *has_forbidden = true;
        }
        Stmt::For {
            axis,
            end,
            parallel,
            carries,
            body,
            ..
        } => {
            if !body.local_scratches.is_empty() {
                *has_forbidden = true;
                return;
            }
            if outer_axes.contains(axis) {
                for (_, s) in &body.stmts {
                    scan_stmt_for_outer_2d_warp_tiled(
                        s,
                        outer_axes,
                        has_f32_carry_for,
                        has_forbidden,
                    );
                }
            } else {
                let is_flat_f32_reduce = !*parallel
                    && !carries.is_empty()
                    && !matches!(end, SymExpr::Const(1))
                    && carries.iter().any(|(_, dt, _, _)| *dt == DType::F32)
                    && carries
                        .iter()
                        .all(|(_, dt, _, _)| matches!(dt, DType::F32 | DType::I32 | DType::U32))
                    && warp_tiled_body_is_flat_reduction(body);
                if is_flat_f32_reduce {
                    *has_f32_carry_for = true;
                } else {
                    *has_forbidden = true;
                }
            }
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            if !then_block.local_scratches.is_empty() || !else_block.local_scratches.is_empty() {
                *has_forbidden = true;
                return;
            }
            for (_, s) in &then_block.stmts {
                scan_stmt_for_outer_2d_warp_tiled(s, outer_axes, has_f32_carry_for, has_forbidden);
            }
            for (_, s) in &else_block.stmts {
                scan_stmt_for_outer_2d_warp_tiled(s, outer_axes, has_f32_carry_for, has_forbidden);
            }
        }
        _ => {}
    }
}

fn collect_nested_stmt_ids_for_warp_tiled(stmt: &Stmt, nested: &mut HashSet<StmtId>) {
    match stmt {
        Stmt::For { body, .. } => {
            for (id, s) in &body.stmts {
                nested.insert(*id);
                collect_nested_stmt_ids_for_warp_tiled(s, nested);
            }
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            for (id, s) in &cond_block.stmts {
                nested.insert(*id);
                collect_nested_stmt_ids_for_warp_tiled(s, nested);
            }
            for (id, s) in &body.stmts {
                nested.insert(*id);
                collect_nested_stmt_ids_for_warp_tiled(s, nested);
            }
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            for (id, s) in &then_block.stmts {
                nested.insert(*id);
                collect_nested_stmt_ids_for_warp_tiled(s, nested);
            }
            for (id, s) in &else_block.stmts {
                nested.insert(*id);
                collect_nested_stmt_ids_for_warp_tiled(s, nested);
            }
        }
        _ => {}
    }
}

/// Single-owner eligibility predicate for `outer_2d_warp_tiled` lowering:
/// returns `true` iff `stmts` (with outer 2D parallel axes `outer_axes`) contain
/// at least one flat inner F32 carry-reduction (e.g. progressive readout bit-plane
/// dot products, wide-N GEMV reductions) and no forbidden constructs (nested
/// parallel/while/atomic/repack/loop-local scratch).
pub fn stmts_support_outer_2d_warp_tiled(stmts: &[(StmtId, Stmt)], outer_axes: &[AxisId]) -> bool {
    if outer_axes.len() != 2 {
        return false;
    }
    let mut nested = HashSet::new();
    for (_, stmt) in stmts {
        collect_nested_stmt_ids_for_warp_tiled(stmt, &mut nested);
    }
    let mut has_f32_carry_for = false;
    let mut has_forbidden = false;
    for (sid, stmt) in stmts {
        if nested.contains(sid) {
            continue;
        }
        scan_stmt_for_outer_2d_warp_tiled(stmt, outer_axes, &mut has_f32_carry_for, &mut has_forbidden);
        if has_forbidden {
            return false;
        }
    }
    has_f32_carry_for && !has_forbidden
}
