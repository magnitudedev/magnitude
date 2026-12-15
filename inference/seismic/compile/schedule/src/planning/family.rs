//! Compact parametric realization family representation (`O(1)` bytes per
//! `ContractSplit` / `DecodeSplitKv` family regardless of `max_partitions`).
//!
//! Replaces eager per-`S` expansion (`SplitPools`, `ContractSplitPoint`,
//! `DecodeSplitPoint`, `adjust_decode_split_point_for_coupled`) with closed-form
//! zero-allocation evaluation on stack-local scratch specs, O(1) endpoint
//! legality proofs for interval-closed predicates, exact discrete hole handling
//! via [`LegalParamDomain::Explicit`], and on-demand concrete witness
//! materialization.

use std::sync::Arc;

use seismic_operand::DevicePhysics;

use crate::identity::{BoundaryContract, CodeFamilyKey};
use crate::planner::{
    ComputeDemand, EventDemand, InstructionDemand, MissingServiceRates, PhysicalCandidateSpec,
    PrecomputedLaunchContext, WorkgroupTraffic,
};
use crate::planning::partition::CoupledGroupAlternative;
use crate::planning::providers::contract_map::{
    partial_grid, ContractRequests, ContractTraffic, DenseDots, SplitWorkModel,
};
use crate::planning::providers::reduce_attention::{DecodeAttentionConfig, DecodeExecution};
use crate::planning::providers::{
    ContractMapPayload, ContractSplit, FrontierAlternative, ReduceAttentionPayload, ResourceVector,
    TypedOpExecutionPayload,
};
use crate::{MultiRowWarpMapping, OnlineSoftmaxDecodePlan};

// ============================================================================
// ParamBinding & LegalParamDomain
// ============================================================================

/// Concrete parameter binding for one group realization.
///
/// Orders strictly as `Unit < Split(2) < Split(3) < ...`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ParamBinding {
    Unit,
    Split(u32),
}

/// Exact parameter domain — never forces non-interval discrete sets (such as
/// `{2, 4}` without `3`) into `(min, max, divisibility)`.
///
/// Invariant: `Interval { lo, hi }` always satisfies `lo <= hi` when constructed
/// through [`Self::interval`]; empty domains normalize to `Explicit(Arc::from([]))`.
/// `Explicit` slices are strictly sorted and deduplicated.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LegalParamDomain {
    /// Non-parametric unit domain (`ParamBinding::Unit`).
    Unit,
    /// Contiguous inclusive integer range `[lo, hi]` (`lo <= hi`).
    /// Valid ONLY for predicates proved interval-closed on `[lo, hi]`.
    Interval { lo: u32, hi: u32 },
    /// Exact sorted, deduplicated discrete split values (e.g. `DecodeSplitKv`
    /// counts, or an interval after refining out an interior hole).
    Explicit(Arc<[u32]>),
}

impl LegalParamDomain {
    /// Empty parameter domain containing zero legal bindings.
    pub fn empty() -> Self {
        Self::Explicit(Arc::from([] as [u32; 0]))
    }

    /// Construct an inclusive interval `[lo, hi]`, normalizing `lo > hi` to empty.
    pub fn interval(lo: u32, hi: u32) -> Self {
        if lo <= hi {
            Self::Interval { lo, hi }
        } else {
            Self::empty()
        }
    }

    /// Construct an exact discrete domain from arbitrary `u32` values (sorted & deduped).
    pub fn from_values(values: impl IntoIterator<Item = u32>) -> Self {
        let mut v: Vec<u32> = values.into_iter().collect();
        v.sort_unstable();
        v.dedup();
        Self::Explicit(Arc::from(v))
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Unit => false,
            Self::Interval { lo, hi } => lo > hi,
            Self::Explicit(vals) => vals.is_empty(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Unit => 1,
            Self::Interval { lo, hi } => {
                if lo <= hi {
                    (hi - lo) as usize + 1
                } else {
                    0
                }
            }
            Self::Explicit(vals) => vals.len(),
        }
    }

    /// Smallest split value in this domain (`None` for `Unit` or empty).
    #[inline]
    pub fn first(&self) -> Option<u32> {
        match self {
            Self::Unit => None,
            Self::Interval { lo, hi } => (lo <= hi).then_some(*lo),
            Self::Explicit(vals) => vals.first().copied(),
        }
    }

    /// Largest split value in this domain (`None` for `Unit` or empty).
    #[inline]
    pub fn last(&self) -> Option<u32> {
        match self {
            Self::Unit => None,
            Self::Interval { lo, hi } => (lo <= hi).then_some(*hi),
            Self::Explicit(vals) => vals.last().copied(),
        }
    }

    /// Least [`ParamBinding`] in canonical ascending order (`None` if empty).
    #[inline]
    pub fn first_binding(&self) -> Option<ParamBinding> {
        match self {
            Self::Unit => Some(ParamBinding::Unit),
            Self::Interval { lo, hi } => (lo <= hi).then_some(ParamBinding::Split(*lo)),
            Self::Explicit(vals) => vals.first().copied().map(ParamBinding::Split),
        }
    }

    /// Whether numeric split parameter `s` belongs to this domain.
    #[inline]
    pub fn contains(&self, s: u32) -> bool {
        match self {
            Self::Unit => false,
            Self::Interval { lo, hi } => lo <= hi && s >= *lo && s <= *hi,
            Self::Explicit(vals) => vals.binary_search(&s).is_ok(),
        }
    }

    /// Whether [`ParamBinding`] belongs to this domain.
    #[inline]
    pub fn contains_binding(&self, binding: ParamBinding) -> bool {
        match (self, binding) {
            (Self::Unit, ParamBinding::Unit) => true,
            (_, ParamBinding::Split(s)) => self.contains(s),
            _ => false,
        }
    }

    /// Iterate over numeric split values in ascending order (empty for `Unit`).
    pub fn iter(&self) -> LegalParamDomainIter<'_> {
        match self {
            Self::Unit => LegalParamDomainIter::Interval { next: 1, end: 0 },
            Self::Interval { lo, hi } => {
                if lo <= hi {
                    LegalParamDomainIter::Interval {
                        next: *lo,
                        end: *hi,
                    }
                } else {
                    LegalParamDomainIter::Interval { next: 1, end: 0 }
                }
            }
            Self::Explicit(vals) => LegalParamDomainIter::Explicit(vals.iter()),
        }
    }

    /// Exact intersection of two domains.
    pub fn intersect(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Unit, Self::Unit) => Self::Unit,
            (Self::Unit, _) | (_, Self::Unit) => Self::empty(),
            (
                Self::Interval { lo: a0, hi: a1 },
                Self::Interval { lo: b0, hi: b1 },
            ) => Self::interval((*a0).max(*b0), (*a1).min(*b1)),
            (Self::Interval { lo, hi }, Self::Explicit(vals))
            | (Self::Explicit(vals), Self::Interval { lo, hi }) => {
                if lo > hi || vals.is_empty() {
                    return Self::empty();
                }
                let start = vals.partition_point(|&v| v < *lo);
                let end = vals.partition_point(|&v| v <= *hi);
                Self::Explicit(Arc::from(&vals[start..end]))
            }
            (Self::Explicit(a), Self::Explicit(b)) => {
                let mut out = Vec::with_capacity(a.len().min(b.len()));
                let (mut i, mut j) = (0, 0);
                while i < a.len() && j < b.len() {
                    match a[i].cmp(&b[j]) {
                        std::cmp::Ordering::Less => i += 1,
                        std::cmp::Ordering::Greater => j += 1,
                        std::cmp::Ordering::Equal => {
                            out.push(a[i]);
                            i += 1;
                            j += 1;
                        }
                    }
                }
                Self::Explicit(Arc::from(out))
            }
        }
    }

    /// Refine this domain by removing a single split value `s`, preserving all
    /// legal siblings without collapsing into an over-approximation.
    ///
    /// - Removing an endpoint of `Interval { lo, hi }` returns a narrower `Interval` (or empty).
    /// - Removing an interior value of `Interval { lo, hi }` returns `Explicit` with `s` omitted
    ///   (e.g. `Interval { lo: 2, hi: 4 }.remove(3) == Explicit([2, 4])`).
    pub fn remove(&self, s: u32) -> Self {
        match self {
            Self::Unit => Self::Unit,
            Self::Interval { lo, hi } => {
                if lo > hi || s < *lo || s > *hi {
                    return self.clone();
                }
                if lo == hi {
                    Self::empty()
                } else if s == *lo {
                    Self::Interval {
                        lo: *lo + 1,
                        hi: *hi,
                    }
                } else if s == *hi {
                    Self::Interval {
                        lo: *lo,
                        hi: *hi - 1,
                    }
                } else {
                    let mut out = Vec::with_capacity((hi - lo) as usize);
                    out.extend(*lo..s);
                    out.extend((s + 1)..=*hi);
                    Self::Explicit(Arc::from(out))
                }
            }
            Self::Explicit(vals) => match vals.binary_search(&s) {
                Ok(idx) => {
                    let mut out = Vec::with_capacity(vals.len() - 1);
                    out.extend_from_slice(&vals[..idx]);
                    out.extend_from_slice(&vals[idx + 1..]);
                    Self::Explicit(Arc::from(out))
                }
                Err(_) => self.clone(),
            },
        }
    }
}

/// Ascending iterator over numeric split values in a [`LegalParamDomain`].
pub enum LegalParamDomainIter<'a> {
    Interval { next: u32, end: u32 },
    Explicit(std::slice::Iter<'a, u32>),
}

impl Iterator for LegalParamDomainIter<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Interval { next, end } => {
                if *next <= *end {
                    let v = *next;
                    if v == u32::MAX {
                        *end = 0;
                        *next = 1;
                    } else {
                        *next = v + 1;
                    }
                    Some(v)
                } else {
                    None
                }
            }
            Self::Explicit(it) => it.next().copied(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = match self {
            Self::Interval { next, end } => {
                if *next <= *end {
                    (*end - *next) as usize + 1
                } else {
                    0
                }
            }
            Self::Explicit(it) => it.len(),
        };
        (len, Some(len))
    }
}

impl ExactSizeIterator for LegalParamDomainIter<'_> {}

// ============================================================================
// CoupledMemberDelta (Constant Per-Member Delta Independent of S)
// ============================================================================

/// Constant per-launch delta from coupled non-`in_primary_body` prologue/epilogue
/// members attached to one local launch of a parametric split family.
#[derive(Clone, Debug, PartialEq)]
pub struct LaunchMemberDelta {
    pub has_members: bool,
    pub global_bytes: u64,
    pub l2_bytes: u64,
    pub repeated_read_bytes: u64,
    pub link_us: f64,
    pub compute: ComputeDemand,
    pub regs_per_thread_max: u32,
    pub dynamic_barriers_per_cta: EventDemand,
    pub instruction_demand: InstructionDemand,
    /// `Some((read_bytes, write_bytes))` if every coupled extra on this launch
    /// had known non-tree workgroup bytes; `None` if any extra had unresolved
    /// workgroup traffic.
    pub workgroup_traffic_bytes: Option<(u64, u64)>,
}

impl Default for LaunchMemberDelta {
    fn default() -> Self {
        Self {
            has_members: false,
            global_bytes: 0,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            link_us: 0.0,
            compute: ComputeDemand::zero(),
            regs_per_thread_max: 0,
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            instruction_demand: InstructionDemand::default(),
            workgroup_traffic_bytes: Some((0, 0)),
        }
    }
}

impl LaunchMemberDelta {
    /// Accumulate one coupled secondary member's launch spec onto this delta,
    /// matching `partition::add_coupled_member_work_to_spec(spec, extra, true)`.
    pub fn accumulate(&mut self, extra: &PhysicalCandidateSpec) {
        self.has_members = true;
        self.repeated_read_bytes = self
            .repeated_read_bytes
            .saturating_add(extra.repeated_read_bytes);
        self.instruction_demand = self.instruction_demand.combine(extra.instruction_demand);
        self.workgroup_traffic_bytes = self
            .workgroup_traffic_bytes
            .zip(extra.non_tree_bytes(extra.smem_bytes))
            .map(|((ar, aw), (br, bw))| (ar.saturating_add(br), aw.saturating_add(bw)));
        self.global_bytes = self.global_bytes.saturating_add(extra.global_bytes);
        self.l2_bytes = self.l2_bytes.saturating_add(extra.l2_bytes);
        self.link_us += extra.link_us;
        self.compute.merge_from(&extra.compute);
        self.regs_per_thread_max = self.regs_per_thread_max.max(extra.regs_per_thread);
        self.dynamic_barriers_per_cta = self
            .dynamic_barriers_per_cta
            .combine(extra.dynamic_barriers_per_cta);
    }

    /// Apply this constant delta onto a launch spec in-place (zero allocations
    /// when `self.compute` has <= 1 matrix atom).
    pub fn apply_to(&self, spec: &mut PhysicalCandidateSpec) {
        if !self.has_members {
            return;
        }
        spec.repeated_read_bytes = spec
            .repeated_read_bytes
            .saturating_add(self.repeated_read_bytes);
        spec.instruction_demand = spec.instruction_demand.combine(self.instruction_demand);
        spec.workgroup_traffic = spec
            .non_tree_bytes(spec.smem_bytes)
            .zip(self.workgroup_traffic_bytes)
            .map(|((ar, aw), (br, bw))| WorkgroupTraffic::Launch {
                read_bytes: ar.saturating_add(br),
                write_bytes: aw.saturating_add(bw),
            });
        spec.global_bytes = spec.global_bytes.saturating_add(self.global_bytes);
        spec.l2_bytes = spec.l2_bytes.saturating_add(self.l2_bytes);
        spec.link_us += self.link_us;
        spec.compute.merge_from(&self.compute);
        spec.regs_per_thread = spec.regs_per_thread.max(self.regs_per_thread_max);
        spec.dynamic_barriers_per_cta = spec
            .dynamic_barriers_per_cta
            .combine(self.dynamic_barriers_per_cta);
    }
}

/// Constant per-member work/bytes/smem/barriers/traffic delta independent of `S`
/// for coupled `DecodeSplitKv` prologue/epilogue members (replacing
/// `adjust_decode_split_point_for_coupled`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CoupledMemberDelta {
    pub partial: LaunchMemberDelta,
    pub merge: LaunchMemberDelta,
    pub summary: LaunchMemberDelta,
    pub extra_internal_global_bytes: u64,
    pub extra_local_cost_ns: f64,
}

// ============================================================================
// ContractSplitFamilySpec (O(1) Closed-Form Split-K Model)
// ============================================================================

/// Exact closed-form parameters for a Split-K `ContractMultiRowWarp` family
/// (matching `providers/contract_map.rs:1920-2140` bit-for-bit in O(1) memory).
#[derive(Clone, Debug, PartialEq)]
pub struct ContractSplitFamilySpec {
    pub dots: DenseDots,
    pub work_model: SplitWorkModel,
    pub output_bytes: u64,
    pub output_elements: u64,
    pub base_sectors_applicable: bool,
    pub base_global_load_sector_bytes: EventDemand,
    pub base_unresolved: MissingServiceRates,
    pub exact_shape: bool,
    pub base_global_bytes: u64,
    pub base_repeated_read_bytes: u64,
    pub base_estimated_grid: [u64; 3],
    pub base_flops: f64,
    pub mrw_mapping: Arc<MultiRowWarpMapping>,
    pub device_gpu_fma_width: u32,
    pub is_gpu: bool,
    /// Direct parent candidate ID used ONLY during on-demand [`ParametricSplitFamily::materialize`].
    pub base_id: String,
}

impl ContractSplitFamilySpec {
    /// Zero-allocation evaluation of split count `s >= 2` onto stack-local
    /// scratch `(partial, merge)` specs. Mutates ONLY numeric fields — NEVER
    /// touches `partial.id` or `merge.id`.
    ///
    /// Returns `Some(internal_global_bytes)` on success, or `None` if traffic
    /// or `grid_z * s` overflows `u64`.
    pub fn eval_specs_into(
        &self,
        s: u32,
        partial: &mut PhysicalCandidateSpec,
        merge: &mut PhysicalCandidateSpec,
    ) -> Option<u64> {
        if s < 2 {
            return None;
        }
        let partial_z = self.base_estimated_grid[2].checked_mul(u64::from(s))?;
        let bytes = self.output_elements.checked_mul(4 * u64::from(s))?;
        let partial_bytes = self
            .base_global_bytes
            .checked_sub(self.output_bytes)?
            .checked_add(bytes)?;
        let merge_bytes = bytes.checked_add(self.output_bytes)?;

        let base_requests = ContractRequests {
            global_bytes: self.base_global_bytes,
            repeated_read_bytes: self.base_repeated_read_bytes,
        };

        let (partial_load_sectors, merge_load_sectors) = if !self.base_sectors_applicable {
            (EventDemand::Inapplicable, EventDemand::Inapplicable)
        } else {
            let merge_sectors = match ContractTraffic::split_merge_sector_bytes(
                self.output_elements,
                s,
                self.mrw_mapping.subgroup_size,
                self.mrw_mapping.row_layout.is_lane_per_row(),
            ) {
                Some(b) if self.exact_shape => EventDemand::Exact(b),
                Some(b) => EventDemand::Conditional(b),
                None => EventDemand::Unresolved,
            };
            let partial_sectors = match (self.work_model, self.base_global_load_sector_bytes) {
                (
                    SplitWorkModel::Dense {
                        lhs_elem_bytes,
                        rhs_elem_bytes,
                        traffic,
                    },
                    EventDemand::Exact(_),
                ) => match traffic.split_vector_sector_bytes(
                    base_requests,
                    self.dots.k,
                    s,
                    lhs_elem_bytes,
                    rhs_elem_bytes,
                ) {
                    Some(b) => EventDemand::Exact(b),
                    None => EventDemand::Unresolved,
                },
                (
                    SplitWorkModel::Dense {
                        lhs_elem_bytes,
                        rhs_elem_bytes,
                        traffic,
                    },
                    EventDemand::Conditional(_),
                ) => match traffic.split_vector_sector_bytes(
                    base_requests,
                    self.dots.k,
                    s,
                    lhs_elem_bytes,
                    rhs_elem_bytes,
                ) {
                    Some(b) => EventDemand::Conditional(b),
                    None => EventDemand::Unresolved,
                },
                _ => EventDemand::Unresolved,
            };
            (partial_sectors, merge_sectors)
        };

        let partial_work = match self.work_model {
            SplitWorkModel::Dense { .. } => self.dots.work_with_fma_width(
                &self.mrw_mapping,
                s,
                self.is_gpu,
                self.device_gpu_fma_width,
            ),
            SplitWorkModel::Quantized => {
                let rows = u64::from(self.mrw_mapping.tile_m);
                let cols = u64::from(self.mrw_mapping.tile_n);
                self.dots
                    .batch
                    .checked_mul(self.dots.m.div_ceil(rows))
                    .and_then(|v| v.checked_mul(rows))
                    .and_then(|v| v.checked_mul(self.dots.n.div_ceil(cols)))
                    .and_then(|v| v.checked_mul(cols))
                    .map(|outputs| {
                        let extra_combines = if self.mrw_mapping.row_layout.is_lane_per_row() {
                            0.0
                        } else {
                            let width = self.mrw_mapping.subgroup_size;
                            f64::from(width) * f64::from(width.ilog2()) * f64::from(s - 1)
                        };
                        (
                            crate::planner::GpuFma::default(),
                            self.base_flops + outputs as f64 * extra_combines,
                        )
                    })
            }
        };

        partial.union_tax_extra_regs = 0;
        partial.estimated_grid = [
            self.base_estimated_grid[0],
            self.base_estimated_grid[1],
            partial_z,
        ];
        partial.global_bytes = partial_bytes;
        partial.instruction_demand.global_load_sector_bytes = partial_load_sectors;
        partial.instruction_demand.unresolved = self.base_unresolved;
        if let Some((work, flops)) = partial_work {
            partial.instruction_demand.gpu_fma = work;
            partial.compute = ComputeDemand::vector_fp32(flops);
        } else {
            partial.instruction_demand.gpu_fma = Default::default();
            partial.instruction_demand.unresolved |= MissingServiceRates::DEMAND_OVERFLOW;
        }

        merge.estimated_grid = self.base_estimated_grid;
        merge.compute = ComputeDemand::vector_fp32((bytes / 4) as f64);
        merge.global_bytes = merge_bytes;
        merge.instruction_demand.global_load_sector_bytes = merge_load_sectors;

        Some(bytes)
    }
}

// ============================================================================
// DecodeSplitFamilySpec (O(1) Closed-Form Decode Split-KV Model)
// ============================================================================

/// Exact closed-form parameters for a 2-launch `DecodeSplitKv` tile family
/// (`split_count >= 2`), matching `providers/reduce_attention.rs:4400-5300` +
/// coupled prologue/epilogue deltas in O(1) memory.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeSplitFamilySpec {
    pub rank_batch_m: u32,
    pub rank_num_kv_heads: u32,
    pub rank_group_heads: u32,
    pub w_extent: u64,
    pub rank_kv_seq_len: u64,
    pub kv_seq_len_priced: bool,
    pub group_heads_priced: bool,
    pub visits_issued: u64,
    pub kv_total_bytes: u64,
    pub kv_replay: u64,
    pub q_bytes: u64,
    pub o_bytes: u64,
    pub merge_extra_global_bytes: u64,
    pub cooperative: bool,
    pub g_blocks: u64,
    pub base_ctas: u64,
    pub num_sg: u32,
    pub sg_width: u32,
    pub block_threads: u32,
    /// `Some(w_cap)` iff `fast_plan` (`decode_plan.filter(|p| w_extent <= p.w_cap)`) is active.
    pub fast_plan_w_cap: Option<u32>,
    pub direct_kv_regs: bool,
    pub staged_workgroup_bytes: u64,
    /// `Some((aux_pro_r, aux_pro_w))` iff fast-plan workgroup traffic is statically known.
    pub aux_prologue_smem: Option<(u64, u64)>,
    pub partial_total_flops: f64,
    pub base_partial_regs_per_thread: u32,
    pub base_partial_barriers: EventDemand,
    pub base_partial_prologue_subgroup_barriers: EventDemand,
    pub base_partial_unresolved: MissingServiceRates,
    pub base_partial_cta_folds: u64,
    pub base_partial_possible_reuse_bytes: u64,
    pub base_merge_regs_per_thread: u32,
    pub base_merge_barriers: EventDemand,
    pub base_merge_subgroup_barriers: EventDemand,
    pub base_merge_workgroup_traffic: Option<WorkgroupTraffic>,
    pub base_merge_unresolved: MissingServiceRates,
    /// Diagnostic variant stem used ONLY during on-demand [`ParametricSplitFamily::materialize`].
    pub base_id_stem: String,
    pub coupled_delta: CoupledMemberDelta,
}

impl DecodeSplitFamilySpec {
    /// Zero-allocation evaluation of `split_count = s >= 2` onto stack-local
    /// scratch `(partial, merge)` specs. Mutates ONLY numeric fields — NEVER
    /// touches `partial.id` or `merge.id`.
    pub fn eval_specs_into(
        &self,
        s: u32,
        partial: &mut PhysicalCandidateSpec,
        merge: &mut PhysicalCandidateSpec,
    ) -> Option<u64> {
        if s < 2 {
            return None;
        }
        let p_bytes = u64::from(self.rank_batch_m)
            .saturating_mul(u64::from(self.rank_num_kv_heads))
            .saturating_mul(u64::from(self.rank_group_heads))
            .saturating_mul(u64::from(s))
            .saturating_mul(self.w_extent.saturating_add(2))
            .saturating_mul(4);

        let (mut partial_global_bytes, mut merge_global_bytes) = (
            self.kv_total_bytes
                .saturating_add(self.q_bytes)
                .saturating_add(p_bytes),
            p_bytes.saturating_add(self.o_bytes),
        );
        if self.cooperative {
            let state_traffic = p_bytes
                .saturating_div(u64::from(s) * u64::from(self.rank_batch_m))
                .saturating_mul(self.visits_issued)
                .saturating_mul(2);
            partial_global_bytes = partial_global_bytes.saturating_add(state_traffic);
            merge_global_bytes = merge_global_bytes.saturating_add(p_bytes);
        }
        merge_global_bytes = merge_global_bytes.saturating_add(self.merge_extra_global_bytes);

        let repeated_read_bytes = self
            .q_bytes
            .saturating_mul(u64::from(s.saturating_sub(1)))
            .checked_add(self.kv_replay)?;

        let partial_subgroup_barriers = if self.fast_plan_w_cap.is_some() {
            let kv_sg = if self.direct_kv_regs {
                EventDemand::Exact(0)
            } else {
                let tokens = self
                    .rank_kv_seq_len
                    .div_ceil(u64::from(s))
                    .div_ceil(u64::from(self.num_sg.max(1)));
                let edges = if self.kv_seq_len_priced {
                    if self.group_heads_priced {
                        EventDemand::Exact(2)
                    } else {
                        EventDemand::Conditional(2)
                    }
                } else {
                    EventDemand::Conditional(2)
                };
                edges.repeated(tokens).repeated(self.g_blocks)
            };
            kv_sg.combine(self.base_partial_prologue_subgroup_barriers)
        } else if self.cooperative {
            let tokens = self.rank_kv_seq_len.div_ceil(u64::from(s)).max(1);
            let per_tok = if self.kv_seq_len_priced {
                EventDemand::Exact(2)
            } else {
                EventDemand::Conditional(2)
            };
            per_tok.repeated(tokens).combine(EventDemand::Exact(2))
        } else {
            EventDemand::Unresolved
        };

        let partial_workgroup_traffic =
            if let (Some(w_cap), Some((aux_pro_r, aux_pro_w))) =
                (self.fast_plan_w_cap, self.aux_prologue_smem)
            {
                let warps = u64::from(self.num_sg);
                let heads = self
                    .base_ctas
                    .saturating_mul(u64::from(self.rank_group_heads))
                    .saturating_mul(u64::from(s));
                let q = heads.saturating_mul(self.w_extent).saturating_mul(4);
                let staged = self.staged_workgroup_bytes;
                let merge_cnt = if self.num_sg == 1 {
                    0
                } else {
                    heads.saturating_mul(warps)
                };
                let ml = merge_cnt.saturating_mul(8);
                let acc_read = merge_cnt.saturating_mul(self.w_extent).saturating_mul(4);
                let acc_write = if self.direct_kv_regs {
                    merge_cnt
                        .saturating_mul(u64::from(w_cap.div_ceil(self.sg_width.max(1))))
                        .saturating_mul(u64::from(self.sg_width))
                        .saturating_mul(4)
                } else {
                    acc_read
                };
                let ml_readers = if self.direct_kv_regs {
                    self.block_threads
                } else {
                    self.sg_width
                };
                Some(WorkgroupTraffic::Launch {
                    read_bytes: staged
                        .saturating_add(q.saturating_mul(warps))
                        .saturating_add(ml.saturating_mul(u64::from(ml_readers)))
                        .saturating_add(acc_read)
                        .saturating_add(heads.saturating_mul(aux_pro_r)),
                    write_bytes: staged
                        .saturating_add(q)
                        .saturating_add(ml)
                        .saturating_add(acc_write)
                        .saturating_add(heads.saturating_mul(aux_pro_w)),
                })
            } else if self.cooperative {
                Some(WorkgroupTraffic::Launch {
                    read_bytes: 0,
                    write_bytes: 0,
                })
            } else {
                None
            };

        let total_q_heads = u64::from(self.rank_batch_m)
            .saturating_mul(u64::from(self.rank_num_kv_heads))
            .saturating_mul(u64::from(self.rank_group_heads))
            .max(1);

        // Reset all base fields cleanly before applying constant coupled deltas.
        partial.estimated_grid = [
            u64::from(self.rank_num_kv_heads.max(1)),
            u64::from(self.rank_batch_m.max(1)),
            u64::from(s),
        ];
        partial.regs_per_thread = self.base_partial_regs_per_thread;
        partial.global_bytes = partial_global_bytes;
        partial.l2_bytes = 0;
        partial.link_us = 0.0;
        partial.repeated_read_bytes = repeated_read_bytes;
        partial.compute = ComputeDemand::vector_fp32(self.partial_total_flops);
        partial.workgroup_traffic = partial_workgroup_traffic;
        partial.dynamic_barriers_per_cta = self.base_partial_barriers;
        partial.instruction_demand = InstructionDemand {
            cta_folds: self.base_partial_cta_folds,
            subgroup_barriers: partial_subgroup_barriers,
            possible_reuse_bytes: self.base_partial_possible_reuse_bytes,
            unresolved: self.base_partial_unresolved,
            ..Default::default()
        };
        self.coupled_delta.partial.apply_to(partial);

        merge.regs_per_thread = self.base_merge_regs_per_thread;
        merge.global_bytes = merge_global_bytes;
        merge.l2_bytes = 0;
        merge.link_us = 0.0;
        merge.repeated_read_bytes = 0;
        merge.compute = ComputeDemand::vector_fp32(
            (total_q_heads as f64) * (s as f64) * (self.w_extent as f64) * 4.0,
        );
        merge.workgroup_traffic = self.base_merge_workgroup_traffic;
        merge.dynamic_barriers_per_cta = self.base_merge_barriers;
        merge.instruction_demand = InstructionDemand {
            subgroup_barriers: self.base_merge_subgroup_barriers,
            unresolved: self.base_merge_unresolved,
            ..Default::default()
        };
        self.coupled_delta.merge.apply_to(merge);

        Some(
            p_bytes.saturating_add(self.coupled_delta.extra_internal_global_bytes),
        )
    }

    /// Evaluate the combined summary spec for materialization at `split_count = s`.
    fn apply_summary_into(&self, s: u32, partial: &PhysicalCandidateSpec, merge: &PhysicalCandidateSpec, summary: &mut PhysicalCandidateSpec) {
        summary.estimated_grid = partial.estimated_grid;
        summary.global_bytes = partial.global_bytes.saturating_add(merge.global_bytes);
        summary.repeated_read_bytes = partial.repeated_read_bytes;
        summary.instruction_demand = partial.instruction_demand;
        summary.workgroup_traffic = partial.workgroup_traffic;
        summary.dynamic_barriers_per_cta = partial.dynamic_barriers_per_cta;
        summary.compute = partial.compute.clone();
        // Summary already absorbed coupled_delta.partial via partial; if summary had
        // any distinct merge-only delta, apply coupled_delta.summary onto raw base instead.
        if self.coupled_delta.summary.has_members {
            let raw_global = partial
                .global_bytes
                .saturating_sub(self.coupled_delta.partial.global_bytes)
                .saturating_add(merge.global_bytes.saturating_sub(self.coupled_delta.merge.global_bytes));
            summary.global_bytes = raw_global;
            summary.l2_bytes = 0;
            summary.link_us = 0.0;
            summary.regs_per_thread = self.base_partial_regs_per_thread;
            summary.compute = ComputeDemand::vector_fp32(self.partial_total_flops);
            summary.dynamic_barriers_per_cta = self.base_partial_barriers;
            summary.repeated_read_bytes = self
                .q_bytes
                .saturating_mul(u64::from(s.saturating_sub(1)))
                .saturating_add(self.kv_replay);
            summary.instruction_demand.unresolved = self.base_partial_unresolved;
            self.coupled_delta.summary.apply_to(summary);
        }
    }
}

// ============================================================================
// ParametricSplitFamily & RealizationFamily
// ============================================================================

/// Closed-form family law for a 2-launch parametric split realization.
#[derive(Clone, Debug, PartialEq)]
pub enum ParametricSplitKind {
    ContractSplit(ContractSplitFamilySpec),
    DecodeSplitKv(DecodeSplitFamilySpec),
}

/// Compact O(1)-memory parametric realization family covering an entire domain
/// of split counts sharing one [`CodeFamilyKey`] and [`BoundaryContract`].
#[derive(Clone, Debug)]
pub struct ParametricSplitFamily {
    pub base: Arc<CoupledGroupAlternative>,
    pub boundary: BoundaryContract,
    pub code_family: CodeFamilyKey,
    pub domain: LegalParamDomain,
    pub kind: ParametricSplitKind,
}

impl ParametricSplitFamily {
    /// Clone the base `(partial, merge)` launch specs once to serve as reusable
    /// stack-local scratch buffers across zero-alloc [`Self::eval_specs_into`] calls.
    pub fn scratch_specs(&self) -> (PhysicalCandidateSpec, PhysicalCandidateSpec) {
        let alt = &self.base.merged.alternative;
        let partial = alt
            .phases
            .first()
            .and_then(|p| p.launch_spec.clone())
            .unwrap_or_else(|| alt.physical_spec.clone());
        let merge = alt
            .phases
            .get(1)
            .and_then(|p| p.launch_spec.clone())
            .expect("ParametricSplitFamily base must have launch 1 (merge) spec");
        (partial, merge)
    }

    /// Zero-allocation evaluation of `s` onto scratch `(partial, merge)` specs.
    /// Mutates ONLY numeric fields; never touches `id: String`.
    #[inline]
    pub fn eval_specs_into(
        &self,
        s: u32,
        partial: &mut PhysicalCandidateSpec,
        merge: &mut PhysicalCandidateSpec,
    ) -> Option<u64> {
        match &self.kind {
            ParametricSplitKind::ContractSplit(spec) => spec.eval_specs_into(s, partial, merge),
            ParametricSplitKind::DecodeSplitKv(spec) => spec.eval_specs_into(s, partial, merge),
        }
    }

    /// Prove and return the exact legal subdomain of `self.domain` for a target.
    ///
    /// - Checks S-independent family invariants (`block_threads`, `subgroup_width`,
    ///   `smem_bytes`, residency, `matrix_atoms`) ONCE via `ctx_partial` & `ctx_merge`.
    /// - On [`LegalParamDomain::Interval`], checks interval-closed monotone
    ///   predicates (`grid_z * s <= max_grid_z`, monotone `global_bytes(s)` overflow
    ///   & first-touch window, finite monotone `flops(s)`) in O(1) via endpoints
    ///   (and O(log N) binary tightening only if an endpoint clips).
    /// - On [`LegalParamDomain::Explicit`], filters each discrete value exactly
    ///   (preserving arbitrary holes such as `{2, 4}` without `3`).
    pub fn legal_subrange_for_target(
        &self,
        ctx_partial: &PrecomputedLaunchContext<'_>,
        ctx_merge: &PrecomputedLaunchContext<'_>,
        physics: &DevicePhysics,
    ) -> LegalParamDomain {
        if self.domain.is_empty() {
            return LegalParamDomain::empty();
        }
        if matches!(self.domain, LegalParamDomain::Unit) {
            return LegalParamDomain::Unit;
        }

        let (mut partial, mut merge) = self.scratch_specs();
        // S-independent family invariants must hold on both launches.
        if ctx_partial.check_family_invariants(&partial, None).is_err()
            || ctx_merge.check_family_invariants(&merge, None).is_err()
        {
            return LegalParamDomain::empty();
        }

        let max_grid_z = u64::from(physics.spec().limits().max_grid_dim[2]);
        let check_s = |s: u32,
                       partial: &mut PhysicalCandidateSpec,
                       merge: &mut PhysicalCandidateSpec|
         -> bool {
            if self.eval_specs_into(s, partial, merge).is_none() {
                return false;
            }
            if max_grid_z > 0 && partial.estimated_grid[2] > max_grid_z {
                return false;
            }
            if partial.grid_ctas() == 0
                || partial.launch_count == 0
                || merge.grid_ctas() == 0
                || merge.launch_count == 0
            {
                return false;
            }
            // Monotone traffic non-overflow & first-touch window checks.
            if partial
                .global_bytes
                .checked_add(partial.repeated_read_bytes)
                .is_none()
                || merge
                    .global_bytes
                    .checked_add(merge.repeated_read_bytes)
                    .is_none()
            {
                return false;
            }
            let p_poss = partial.instruction_demand.possible_reuse_bytes;
            if p_poss != 0 && p_poss >= partial.global_bytes {
                return false;
            }
            let m_poss = merge.instruction_demand.possible_reuse_bytes;
            if m_poss != 0 && m_poss >= merge.global_bytes {
                return false;
            }
            // Monotone finite non-negative FLOPs checks.
            let p_flops = partial.compute.total_flops();
            let m_flops = merge.compute.total_flops();
            if !p_flops.is_finite() || p_flops < 0.0 || !m_flops.is_finite() || m_flops < 0.0 {
                return false;
            }
            true
        };

        match &self.domain {
            LegalParamDomain::Unit => LegalParamDomain::Unit,
            LegalParamDomain::Interval { lo, hi } => {
                if lo > hi {
                    return LegalParamDomain::empty();
                }
                // Closed-form O(1) upper bound from `grid_z(s) <= max_grid_z`.
                let step_z = match &self.kind {
                    ParametricSplitKind::ContractSplit(spec) => spec.base_estimated_grid[2],
                    ParametricSplitKind::DecodeSplitKv(_) => 1,
                };
                if step_z == 0 {
                    return LegalParamDomain::empty();
                }
                let grid_cap = if max_grid_z > 0 {
                    (max_grid_z / step_z).min(u64::from(u32::MAX)) as u32
                } else {
                    u32::MAX
                };
                let mut cur_lo = *lo;
                let mut cur_hi = (*hi).min(grid_cap);
                if cur_lo > cur_hi {
                    return LegalParamDomain::empty();
                }

                // O(1) endpoint fast path when both endpoints pass all monotone predicates.
                let lo_ok = check_s(cur_lo, &mut partial, &mut merge);
                let hi_ok = if cur_lo == cur_hi {
                    lo_ok
                } else {
                    check_s(cur_hi, &mut partial, &mut merge)
                };
                if lo_ok && hi_ok {
                    return LegalParamDomain::interval(cur_lo, cur_hi);
                }
                if !lo_ok && !hi_ok {
                    // Upper bound fails at cur_hi and lower bound fails at cur_lo:
                    // first check whether lower-bound first-touch could become true
                    // before upper-bound overflow triggers.
                    let first_touch_ok = |s: u32,
                                          p: &mut PhysicalCandidateSpec,
                                          m: &mut PhysicalCandidateSpec|
                     -> bool {
                        if self.eval_specs_into(s, p, m).is_none() {
                            return false;
                        }
                        let pp = p.instruction_demand.possible_reuse_bytes;
                        let mp = m.instruction_demand.possible_reuse_bytes;
                        (pp == 0 || pp < p.global_bytes) && (mp == 0 || mp < m.global_bytes)
                    };
                    // Find smallest s in [cur_lo, cur_hi] passing first-touch (monotone upward).
                    let (mut l, mut r) = (cur_lo, cur_hi);
                    while l < r {
                        let mid = l + (r - l) / 2;
                        if first_touch_ok(mid, &mut partial, &mut merge) {
                            r = mid;
                        } else {
                            l = mid + 1;
                        }
                    }
                    cur_lo = l;
                    if !check_s(cur_lo, &mut partial, &mut merge) {
                        return LegalParamDomain::empty();
                    }
                } else if !lo_ok {
                    // hi_ok is true, lo_ok is false -> binary search smallest legal s in (cur_lo, cur_hi].
                    let (mut l, mut r) = (cur_lo + 1, cur_hi);
                    while l < r {
                        let mid = l + (r - l) / 2;
                        if check_s(mid, &mut partial, &mut merge) {
                            r = mid;
                        } else {
                            l = mid + 1;
                        }
                    }
                    cur_lo = l;
                    return LegalParamDomain::interval(cur_lo, cur_hi);
                }

                // Here check_s(cur_lo) is true and check_s(cur_hi) is false ->
                // binary search largest legal s in [cur_lo, cur_hi - 1].
                let (mut l, mut r) = (cur_lo, cur_hi - 1);
                while l < r {
                    let mid = l + (r - l).div_ceil(2);
                    if check_s(mid, &mut partial, &mut merge) {
                        l = mid;
                    } else {
                        r = mid - 1;
                    }
                }
                cur_hi = l;
                LegalParamDomain::interval(cur_lo, cur_hi)
            }
            LegalParamDomain::Explicit(vals) => {
                let mut legal = Vec::with_capacity(vals.len());
                for &s in vals.iter() {
                    if check_s(s, &mut partial, &mut merge) {
                        legal.push(s);
                    }
                }
                LegalParamDomain::Explicit(Arc::from(legal))
            }
        }
    }

    /// On-demand concrete witness materialization for `param`.
    ///
    /// Lazily formats diagnostic `partial_id` / `merge_id` strings ONLY when
    /// constructing a concrete selected or observed witness.
    pub fn materialize(&self, param: ParamBinding) -> FrontierAlternative {
        let ParamBinding::Split(s) = param else {
            return (*self.base.merged).clone();
        };
        let mut record = (*self.base.merged).clone();
        match &self.kind {
            ParametricSplitKind::ContractSplit(spec) => {
                let alt = &mut record.alternative;
                let TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::ContractMultiRowWarp { realization, .. },
                ) = &mut alt.payload
                else {
                    unreachable!("ContractSplit family must wrap ContractMultiRowWarp");
                };
                let p_grid = partial_grid(realization.symbolic_grid.clone(), s);
                realization.split = Some(ContractSplit {
                    partitions: s,
                    partial_grid: p_grid,
                });
                let merge_spec = alt
                    .phases
                    .get_mut(1)
                    .and_then(|p| p.launch_spec.as_mut())
                    .expect("ContractSplit base must have merge launch spec");
                let bytes = spec
                    .eval_specs_into(s, &mut alt.physical_spec, merge_spec)
                    .expect("materialize called on out-of-domain ContractSplit S");
                alt.physical_spec.id = format!("{}_partial_{s}", spec.base_id);
                merge_spec.id = format!("{}_merge_{s}", spec.base_id);
                record.resources = ResourceVector::from_alternative(alt);
                record.internal_global_bytes = bytes;
            }
            ParametricSplitKind::DecodeSplitKv(spec) => {
                let alt = &mut record.alternative;
                let TypedOpExecutionPayload::ReduceAttention(
                    ReduceAttentionPayload::DecodeSplitKv(cfg),
                ) = &mut alt.payload
                else {
                    unreachable!("DecodeSplitKv family must wrap DecodeSplitKv");
                };
                *cfg = DecodeAttentionConfig {
                    split_count: s,
                    execution: match cfg.execution {
                        DecodeExecution::RegisterSplit(plan) => {
                            DecodeExecution::RegisterSplit(OnlineSoftmaxDecodePlan {
                                split_count: s,
                                ..plan
                            })
                        }
                        other => other,
                    },
                    ..*cfg
                };
                let (mut partial, mut merge) = self.scratch_specs();
                let bytes = spec
                    .eval_specs_into(s, &mut partial, &mut merge)
                    .expect("materialize called on out-of-domain DecodeSplitKv S");
                let summary_id = format!("{}_sp{s}", spec.base_id_stem);
                partial.id = format!("{summary_id}_partial");
                merge.id = format!("{summary_id}_merge");
                spec.apply_summary_into(s, &partial, &merge, &mut alt.physical_spec);
                alt.physical_spec.id = summary_id;
                if let Some(p0) = alt.phases.get_mut(0) {
                    p0.launch_spec = Some(partial);
                }
                if let Some(p1) = alt.phases.get_mut(1) {
                    p1.launch_spec = Some(merge);
                }
                record.resources = ResourceVector::from_alternative(alt);
                record.internal_global_bytes = bytes;
            }
        }
        record
    }

    /// Materialize a complete [`CoupledGroupAlternative`] at `param`, updating
    /// both `merged` and the primary member record in `member_records` while
    /// preserving every coupled secondary member intact.
    pub fn materialize_coupled(&self, param: ParamBinding) -> CoupledGroupAlternative {
        let ParamBinding::Split(s) = param else {
            return (*self.base).clone();
        };
        let merged = self.materialize(param);
        let launches = merged.alternative.launch_payloads().len().max(1);
        if self.base.member_records.len() == 1 {
            return CoupledGroupAlternative::direct(
                self.base.member_records[0].origin,
                launches,
                merged,
            );
        }
        let member_records = self
            .base
            .member_records
            .iter()
            .map(|m| {
                let is_primary = match &self.kind {
                    ParametricSplitKind::DecodeSplitKv(_) => matches!(
                        m.record.alternative.payload,
                        TypedOpExecutionPayload::ReduceAttention(
                            ReduceAttentionPayload::DecodeSplitKv(_)
                        )
                    ),
                    ParametricSplitKind::ContractSplit(_) => matches!(
                        m.record.alternative.payload,
                        TypedOpExecutionPayload::ContractMap(
                            ContractMapPayload::ContractMultiRowWarp { .. }
                        )
                    ),
                };
                if !is_primary {
                    return m.clone();
                }
                let mut primary_rec = (*m.record).clone();
                match &self.kind {
                    ParametricSplitKind::DecodeSplitKv(_) => {
                        let alt = &mut primary_rec.alternative;
                        if let TypedOpExecutionPayload::ReduceAttention(
                            ReduceAttentionPayload::DecodeSplitKv(cfg),
                        ) = &mut alt.payload
                        {
                            cfg.split_count = s;
                            if let DecodeExecution::RegisterSplit(plan) = &mut cfg.execution {
                                plan.split_count = s;
                            }
                        }
                        alt.physical_spec = merged.alternative.physical_spec.clone();
                        for (dst, src) in alt.phases.iter_mut().zip(&merged.alternative.phases) {
                            dst.launch_spec = src.launch_spec.clone();
                        }
                        primary_rec.resources = ResourceVector::from_alternative(alt);
                        primary_rec.internal_global_bytes = merged.internal_global_bytes;
                    }
                    ParametricSplitKind::ContractSplit(_) => {
                        primary_rec = merged.clone();
                    }
                }
                crate::planning::partition::CoupledMemberRecord {
                    origin: m.origin,
                    record: Arc::new(primary_rec),
                    local_launch_indices: m.local_launch_indices.clone(),
                    in_primary_body: m.in_primary_body,
                }
            })
            .collect();
        CoupledGroupAlternative {
            merged: Arc::new(merged),
            member_records,
        }
    }
}

/// Group-axis entry representing either a single concrete coupled realization
/// or a compact O(1) parametric split family.
#[derive(Clone, Debug)]
pub enum RealizationFamily {
    Singleton(Arc<CoupledGroupAlternative>),
    Parametric(Arc<ParametricSplitFamily>),
}

impl RealizationFamily {
    pub fn code_family(&self) -> CodeFamilyKey {
        match self {
            Self::Singleton(group) => CodeFamilyKey::from_coupled_group(group),
            Self::Parametric(fam) => fam.code_family,
        }
    }

    pub fn domain(&self) -> LegalParamDomain {
        match self {
            Self::Singleton(_) => LegalParamDomain::Unit,
            Self::Parametric(fam) => fam.domain.clone(),
        }
    }

    /// Materialize this family at `param` into a concrete [`CoupledGroupAlternative`]
    /// in O(1) without touching sibling split points.
    pub fn materialize_coupled(&self, param: ParamBinding) -> CoupledGroupAlternative {
        match self {
            Self::Singleton(group) => (**group).clone(),
            Self::Parametric(fam) => fam.materialize_coupled(param),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::{
        default_resource_graph_for_device, CandidateEligibility, GpuFma,
    };
    use crate::planning::providers::contract_map::ContractForm;
    use crate::planning::providers::{
        ContinuationSignature, ContractMrwRealization, EffectBarrierContract,
        ExecutableAlternative, ExecutionPhaseSpec,
    };
    use crate::scratch::{DerivedFenceScope, LaunchLocalSmemLayout};
    use crate::test_devices::{build_device_physics, TestDeviceParams};
    use crate::{AccessMode, CodeWordSchedule, ContractionMap, ExecutionMapping, WarpRowLayout};
    use seismic_lang::registry::representation;
    use seismic_lang::types::DType;
    use seismic_loop_ir::compute::{EntryInstanceId, SourceOrigin};
    use seismic_loop_ir::{StmtId, SymExpr, TensorId};
    use seismic_operand::{
        DecodePlacement, DialectVersionFloor, ExecutableOperandRecipe, MatrixElem, OperandFormat,
        OperandView,
    };

    #[test]
    fn legal_param_domain_handles_non_interval_holes_exact() {
        // Astra's counterexample: `{2, 4}` without `3` must NEVER collapse to Interval {2, 4}.
        let dom = LegalParamDomain::interval(2, 4);
        assert_eq!(dom.len(), 3);
        assert_eq!(dom.first(), Some(2));
        assert!(dom.contains(3));

        let refined = dom.remove(3);
        assert_eq!(refined, LegalParamDomain::from_values([2, 4]));
        assert!(!refined.is_empty());
        assert_eq!(refined.len(), 2);
        assert_eq!(refined.first(), Some(2));
        assert!(refined.contains(2));
        assert!(!refined.contains(3));
        assert!(refined.contains(4));
        assert_eq!(refined.iter().collect::<Vec<_>>(), vec![2, 4]);

        // Intersection with interval [3, 5] leaves exactly {4}.
        let inter = refined.intersect(&LegalParamDomain::interval(3, 5));
        assert_eq!(inter.iter().collect::<Vec<_>>(), vec![4]);
        assert_eq!(inter.len(), 1);
        assert_eq!(inter.first(), Some(4));

        // Removing endpoint from interval keeps Interval representation.
        assert_eq!(
            LegalParamDomain::interval(2, 5).remove(2),
            LegalParamDomain::Interval { lo: 3, hi: 5 }
        );
        assert_eq!(
            LegalParamDomain::interval(2, 5).remove(5),
            LegalParamDomain::Interval { lo: 2, hi: 4 }
        );
        assert!(LegalParamDomain::interval(2, 2).remove(2).is_empty());

        // ParamBinding canonical ordering: Unit < Split(2) < Split(4).
        assert!(ParamBinding::Unit < ParamBinding::Split(2));
        assert!(ParamBinding::Split(2) < ParamBinding::Split(4));
    }

    fn build_test_contract_pair(
        work_model: SplitWorkModel,
        base_global_load_sector_bytes: EventDemand,
        exact_shape: bool,
        base_id: &str,
    ) -> (ContractSplitFamilySpec, PhysicalCandidateSpec, PhysicalCandidateSpec, ParametricSplitFamily) {
        let mrw = Arc::new(MultiRowWarpMapping {
            logical_n: SymExpr::Const(32),
            tile_n: 4,
            rows_per_warp: 1,
            subgroup_size: 32,
            code_word_schedule: CodeWordSchedule::FullSubblockPreload,
            access_mode: AccessMode::Default,
            row_layout: WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: Vec::new(),
        });
        let dots = DenseDots {
            batch: 1,
            m: 1,
            n: 32,
            k: 2560,
        };
        let output_elements = dots.batch * dots.m * dots.n;
        let output_bytes = output_elements * 2;
        let base_global_bytes = 2560 * 2 + 32 * 2560 * 2 + output_bytes;
        let base_repeated_read_bytes = 2560 * 2 * 7;
        let base_estimated_grid = [8, 1, 1];
        let base_flops = (output_elements as f64) * 2.0 * (dots.k as f64);

        let base_partial = PhysicalCandidateSpec {
            id: base_id.to_string(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: base_estimated_grid,
            smem_bytes: 0,
            regs_per_thread: 40,
            union_tax_extra_regs: 4,
            compute: ComputeDemand::vector_fp32(base_flops),
            link_us: 0.0,
            global_bytes: base_global_bytes,
            l2_bytes: 0,
            repeated_read_bytes: base_repeated_read_bytes,
            instruction_demand: InstructionDemand {
                global_load_sector_bytes: base_global_load_sector_bytes,
                ..Default::default()
            },
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            launch_count: 1,
        };
        let mut base_merge = base_partial.clone();
        base_merge.l2_bytes = 0;
        base_merge.repeated_read_bytes = 0;
        base_merge.smem_bytes = 0;
        base_merge.workgroup_traffic = None;
        base_merge.dynamic_barriers_per_cta = EventDemand::Exact(0);
        base_merge.instruction_demand = InstructionDemand::default();

        let family_spec = ContractSplitFamilySpec {
            dots,
            work_model,
            output_bytes,
            output_elements,
            base_sectors_applicable: base_global_load_sector_bytes != EventDemand::Inapplicable,
            base_global_load_sector_bytes,
            base_unresolved: MissingServiceRates::default(),
            exact_shape,
            base_global_bytes,
            base_repeated_read_bytes,
            base_estimated_grid,
            base_flops,
            mrw_mapping: Arc::clone(&mrw),
            device_gpu_fma_width: 32,
            is_gpu: true,
            base_id: base_id.to_string(),
        };

        let fmt = OperandFormat::dense(representation("f16").unwrap(), DType::F16);
        let recipe = ExecutableOperandRecipe::try_new(
            fmt,
            OperandView::DirectNative(MatrixElem::F16),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            Vec::new(),
            false,
        )
        .unwrap();
        let realization = ContractMrwRealization {
            contract_map: ContractionMap {
                origins: None,
                output_body: None,
                logical_m: SymExpr::Const(1),
                logical_n: SymExpr::Const(32),
                logical_k: SymExpr::Const(2560),
                k_start: SymExpr::Const(0),
                k_step: SymExpr::Const(1),
                a_tensor: TensorId(0),
                a_physical_m: None,
                a_physical_k: None,
                a_is_reshaped_rank3: false,
                b_tensor: TensorId(1),
                b_physical_n: None,
                b_physical_n_axis: None,
                b_physical_k: None,
                batched_rank3: None,
            },
            a_recipe: recipe.clone(),
            b_recipe: recipe,
            tile_k: 64,
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 1,
                lane_axis: 2,
            },
            mrw_mapping: mrw,
            split: Some(ContractSplit {
                partitions: 2,
                partial_grid: [SymExpr::Const(8), SymExpr::Const(1), SymExpr::Const(2)],
            }),
            symbolic_grid: [SymExpr::Const(8), SymExpr::Const(1), SymExpr::Const(1)],
        };
        let elig = CandidateEligibility::generic();
        let alt = ExecutableAlternative {
            payload: TypedOpExecutionPayload::ContractMap(
                ContractMapPayload::ContractMultiRowWarp {
                    form: ContractForm::Dense2D,
                    rows_per_warp: 1,
                    warps_per_cta: 4,
                    block_threads: 128,
                    realization: Box::new(realization),
                },
            ),
            diagnostic_label: "contract_split_k",
            phases: vec![
                ExecutionPhaseSpec::single_launch(0, "partial"),
                ExecutionPhaseSpec::launch(1, "merge", base_merge.clone()),
            ],
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            eligibility: elig.clone(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            physical_spec: base_partial.clone(),
        };
        let frontier = FrontierAlternative::new(
            alt,
            LaunchLocalSmemLayout::default(),
            Vec::new(),
            ContinuationSignature::global_row_major(None, 16, &elig),
            EffectBarrierContract {
                max_fence_scope: Some(DerivedFenceScope::Threadgroup),
                preserves_exact_order: false,
                has_external_sync: false,
            },
            1.0,
        );
        let boundary = BoundaryContract::from_frontier(&frontier, None);
        let code_family = CodeFamilyKey::from_frontier(&frontier);
        let coupled = Arc::new(CoupledGroupAlternative::direct(
            SourceOrigin {
                entry_instance: EntryInstanceId(0),
                stmt_id: StmtId(0),
            },
            2,
            frontier,
        ));
        let family = ParametricSplitFamily {
            base: coupled,
            boundary,
            code_family,
            domain: LegalParamDomain::interval(2, 256),
            kind: ParametricSplitKind::ContractSplit(family_spec.clone()),
        };

        (family_spec, base_partial, base_merge, family)
    }

    #[test]
    fn contract_split_family_matches_contract_split_point_bit_for_bit_dense_and_quantized() {
        let cuda_physics = build_device_physics(TestDeviceParams {
            name: "cuda-sm120".into(),
            dialect_floor: DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            max_grid_dim: [65535, 65535, 100],
            ..Default::default()
        });
        let device = cuda_physics.spec().as_ref();

        let dense_traffic = ContractTraffic {
            batch: 1,
            m: 1,
            n: 32,
            a_row: 2560 * 2,
            b_row: 2560 * 2,
            first_reads: 2560 * 2 + 32 * 2560 * 2,
            stores: 32 * 2,
        };
        let cases = [
            (
                SplitWorkModel::Dense {
                    lhs_elem_bytes: 2,
                    rhs_elem_bytes: 2,
                    traffic: dense_traffic,
                },
                EventDemand::Exact(dense_traffic.first_reads),
                true,
                "dense_mrw",
            ),
            (
                SplitWorkModel::Quantized,
                EventDemand::Inapplicable,
                true,
                "quant_mrw",
            ),
        ];

        for (work_model, base_sectors, exact_shape, base_id) in cases {
            let (family_spec, base_partial, base_merge, family) =
                build_test_contract_pair(work_model, base_sectors, exact_shape, base_id);

            // Reuse ONE scratch pair across all S = 2..=256 (zero-alloc invariant!).
            let mut scratch_partial = base_partial.clone();
            let mut scratch_merge = base_merge.clone();
            scratch_partial.id = "UNTOUCHED_PARTIAL".to_string();
            scratch_merge.id = "UNTOUCHED_MERGE".to_string();

            let base_requests = ContractRequests {
                global_bytes: family_spec.base_global_bytes,
                repeated_read_bytes: family_spec.base_repeated_read_bytes,
            };

            for s in 2..=256u32 {
                // Reference legacy ContractSplitPoint construction + apply().
                let bytes = family_spec.output_elements * 4 * u64::from(s);
                let partial_bytes = family_spec.base_global_bytes - family_spec.output_bytes + bytes;
                let merge_bytes = bytes + family_spec.output_bytes;
                let (partial_load_sectors, merge_load_sectors) =
                    if !family_spec.base_sectors_applicable {
                        (EventDemand::Inapplicable, EventDemand::Inapplicable)
                    } else {
                        let merge_s = match ContractTraffic::split_merge_sector_bytes(
                            family_spec.output_elements,
                            s,
                            family_spec.mrw_mapping.subgroup_size,
                            family_spec.mrw_mapping.row_layout.is_lane_per_row(),
                        ) {
                            Some(b) if exact_shape => EventDemand::Exact(b),
                            Some(b) => EventDemand::Conditional(b),
                            None => EventDemand::Unresolved,
                        };
                        let partial_s = match (work_model, base_sectors) {
                            (
                                SplitWorkModel::Dense {
                                    lhs_elem_bytes,
                                    rhs_elem_bytes,
                                    traffic,
                                },
                                EventDemand::Exact(_),
                            ) => traffic
                                .split_vector_sector_bytes(
                                    base_requests,
                                    family_spec.dots.k,
                                    s,
                                    lhs_elem_bytes,
                                    rhs_elem_bytes,
                                )
                                .map_or(EventDemand::Unresolved, EventDemand::Exact),
                            _ => EventDemand::Unresolved,
                        };
                        (partial_s, merge_s)
                    };
                let partial_work = match work_model {
                    SplitWorkModel::Dense { .. } => {
                        family_spec.dots.work(&family_spec.mrw_mapping, s, device)
                    }
                    SplitWorkModel::Quantized => {
                        let outputs = 32u64;
                        let width = family_spec.mrw_mapping.subgroup_size;
                        let extra = f64::from(width) * f64::from(width.ilog2()) * f64::from(s - 1);
                        Some((GpuFma::default(), family_spec.base_flops + outputs as f64 * extra))
                    }
                };
                // Direct closed-form reference math for partial & merge specs.
                let mut ref_partial = base_partial.clone();
                let mut ref_merge = base_merge.clone();
                ref_partial.union_tax_extra_regs = 0;
                ref_partial.estimated_grid[2] = family_spec.base_estimated_grid[2] * u64::from(s);
                ref_partial.global_bytes = partial_bytes;
                ref_partial.instruction_demand.global_load_sector_bytes = partial_load_sectors;
                if let Some((work, flops)) = partial_work {
                    ref_partial.instruction_demand.gpu_fma = work;
                    ref_partial.compute = crate::planner::ComputeDemand::vector_fp32(flops);
                } else {
                    ref_partial.instruction_demand.unresolved |=
                        crate::planner::MissingServiceRates::DEMAND_OVERFLOW;
                }
                ref_merge.compute = crate::planner::ComputeDemand::vector_fp32((bytes / 4) as f64);
                ref_merge.global_bytes = merge_bytes;
                ref_merge.instruction_demand.global_load_sector_bytes = merge_load_sectors;

                let fam_bytes = family
                    .eval_specs_into(s, &mut scratch_partial, &mut scratch_merge)
                    .expect("eval_specs_into succeeds");
                assert_eq!(fam_bytes, bytes, "S={s} internal bytes mismatch");
                // IDs on scratch buffers must NEVER be touched by eval_specs_into!
                assert_eq!(scratch_partial.id, "UNTOUCHED_PARTIAL");
                assert_eq!(scratch_merge.id, "UNTOUCHED_MERGE");

                // Every numeric/demand field must match bit-for-bit!
                assert_eq!(scratch_partial.estimated_grid, ref_partial.estimated_grid, "S={s}");
                assert_eq!(scratch_partial.global_bytes, ref_partial.global_bytes, "S={s}");
                assert_eq!(
                    scratch_partial.instruction_demand, ref_partial.instruction_demand,
                    "S={s}"
                );
                assert_eq!(scratch_partial.compute, ref_partial.compute, "S={s}");
                assert_eq!(
                    scratch_partial.union_tax_extra_regs, ref_partial.union_tax_extra_regs,
                    "S={s}"
                );

                assert_eq!(scratch_merge.estimated_grid, ref_merge.estimated_grid, "S={s}");
                assert_eq!(scratch_merge.global_bytes, ref_merge.global_bytes, "S={s}");
                assert_eq!(
                    scratch_merge.instruction_demand, ref_merge.instruction_demand,
                    "S={s}"
                );
                assert_eq!(scratch_merge.compute, ref_merge.compute, "S={s}");
            }

            // O(1) legal_subrange_for_target respects max_grid_dim[2] = 100!
            let graph = default_resource_graph_for_device(&cuda_physics);
            let ctx = PrecomputedLaunchContext::new(&cuda_physics, &graph, 1).unwrap();
            let subrange = family.legal_subrange_for_target(&ctx, &ctx, &cuda_physics);
            assert_eq!(subrange, LegalParamDomain::Interval { lo: 2, hi: 100 });

            // On-demand materialize lazily formats partial_id / merge_id.
            let mat = family.materialize(ParamBinding::Split(16));
            assert_eq!(mat.alternative.physical_spec.id, format!("{base_id}_partial_16"));
            assert_eq!(
                mat.alternative.phases[1].launch_spec.as_ref().unwrap().id,
                format!("{base_id}_merge_16")
            );
            assert_eq!(mat.internal_global_bytes, family_spec.output_elements * 4 * 16);
        }
    }
}
