//! Vertical provider for Scan (scalar/vector/matrix `Rank1Affine` including
//! register-resident Matrix-State Chunked WY and single-token fused state update).
//!
//! Enforces strict soundness eligibility for Matrix-State Chunked WY:
//! - Eligible ONLY for scalar-decay untaped prefix `RecurrenceLaw::Rank1Affine`
//!   (`WyLawKind::ScalarDecayRank1Affine`, single 1D sequence output, zero taped
//!   suffix writes, zero `previous_tape` replay, zero checkpoints, zero segment
//!   resets, non-empty domain) on `!exact_precision` targets with CTA SMEM and
//!   fixed subgroup shuffles.
//! - Explicitly excludes `per_channel_decay` (Kimi), taped suffix writes,
//!   `previous_tape` replay, `Exact`, `OrderedStep`, `DiagonalAffine`, proven
//!   empty (`0`-step) scans, and `W > w_cap` — all of which cleanly select the
//!   guaranteed token-by-token fallback candidate.
//! - Never invents a served step count for symbolic or ragged domains: pricing
//!   consumes ONLY proven exact domains or an explicit caller-supplied
//!   [`ScanVisitProfile`] (uniform or per-segment lengths, including `0`-length
//!   and skewed segments). Unbound symbolic domains remain honestly unpriced.
//! - Requests all simultaneous aligned SMEM slices (`K_c`, `Q_c`, `V_c`, `d_c`,
//!   `b_c`, `D_c`, `gamma`, `M`, `A`, `W_wy`, `W_wy_q`, `U_wy`, `reduce_scratch`)
//!   as [`LocalTempRequest`]s solved strictly through [`solve_launch_local_layout`]
//!   and ranked by [`evaluate_physical_candidates`].

use seismic_lang::types::DType;
use seismic_loop_ir::compute::{IterationDomain, RecurrenceLaw, Statement};
use seismic_loop_ir::SymExpr;

use crate::planner::{CandidateEligibility, PhysicalCandidateSpec, WorkgroupTraffic};
use crate::scratch::{
    solve_launch_local_layout, DerivedFence, DerivedFenceScope, LaunchLocalSmemLayout,
    LocalTempRequest, ParticipantKind, ValueReplicationScope,
};
use crate::planning::plan_graph::ScheduledOpKind;
use crate::planning::providers::{
    score_alternative_locally, ContinuationSignature, Extent, ExtentProbe, EffectBarrierContract,
    ExecutableAlternative, ExecutionPhaseSpec, FeasibleFrontier, FrontierAlternative,
    ProviderPlanContext, ScanWyPayload, TypedOpExecutionPayload,
};
use crate::planning::region_compose::ProofObligation;
use crate::planning::scan::{ScanScheduleKind, ScheduledScan, WyLawKind};

/// Canonical SMEM slice identifiers shared between `scan_wy` planning and
/// `seismic_codegen::lower::wy::lower_matrix_rank1_chunked_wy`.
pub const SMEM_ID_K_C: &str = "K_c";
pub const SMEM_ID_Q_C: &str = "Q_c";
pub const SMEM_ID_V_C: &str = "V_c";
pub const SMEM_ID_D_C: &str = "d_c";
pub const SMEM_ID_B_C: &str = "b_c";
pub const SMEM_ID_CUM_D_C: &str = "D_c";
pub const SMEM_ID_GAMMA: &str = "gamma";
pub const SMEM_ID_M: &str = "M";
pub const SMEM_ID_A: &str = "A";
pub const SMEM_ID_W_WY: &str = "W_wy";
pub const SMEM_ID_W_WY_Q: &str = "W_wy_q";
pub const SMEM_ID_U_WY: &str = "U_wy";
pub const SMEM_ID_REDUCE: &str = "reduce_scratch";
pub const REG_ID_S_STATE: &str = "S_reg";

/// Served per-segment visit counts supplied from a real runtime binding or
/// observed workload history. Never fabricated from symbolic bounds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ScanVisitProfile {
    /// No explicit served visit counts: only a proven exact `IterationDomain`
    /// is priced; symbolic/ragged domains remain honestly unpriced.
    #[default]
    Unbound,
    /// Uniform served token count shared by every batch segment.
    Uniform(u64),
    /// Explicit per-segment token counts (supports skewed batches and `0`-token
    /// empty segments). Slice length is the served batch count `B`.
    PerSegment(Vec<u64>),
}

/// Physical tile parameters for one Matrix-State Chunked WY candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MatrixWyTileConfig {
    pub chunk_c: u32,
    pub bv: u32,
    pub w_cap: u32,
    pub block_threads: u32,
    pub subgroup_width: u32,
}

impl MatrixWyTileConfig {
    pub fn variant_id(&self) -> String {
        format!(
            "matrix_wy_c{}_bv{}_w{}_t{}_sg{}",
            self.chunk_c, self.bv, self.w_cap, self.block_threads, self.subgroup_width
        )
    }

    pub fn num_subgroups(&self) -> u32 {
        self.block_threads
            .div_ceil(self.subgroup_width.max(1))
            .max(1)
    }

    pub fn cols_per_thread(&self) -> u32 {
        self.w_cap.div_ceil(self.block_threads.max(1)).max(1)
    }

    /// Disjoint value rows owned by each subgroup (`br = sg_id + r_local * num_subgroups`).
    pub fn rows_per_warp(&self) -> u32 {
        self.bv.div_ceil(self.num_subgroups()).max(1)
    }

    /// Key columns owned by each lane within its subgroup (`c_col = lane + k_idx * sg`).
    pub fn cols_per_lane(&self) -> u32 {
        self.w_cap.div_ceil(self.subgroup_width.max(1)).max(1)
    }

    /// Register-resident FP32 state cells held per thread (`S_reg[rows_per_warp, cols_per_lane]`).
    pub fn s_regs_per_thread(&self) -> u32 {
        self.rows_per_warp().saturating_mul(self.cols_per_lane())
    }
}

/// Structured fission and recurrence facts for a `Rank1Affine` scan, owned by
/// `scan_wy` so eligibility and lowering consume one canonical source instead
/// of re-deriving or guessing facts downstream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixWyFissionFacts {
    /// True iff the scan resides in a proven fissioned `Rank1Affine` `ParFor` stage.
    pub in_fissioned_rank1_stage: bool,
    /// Resolved symbolic state dimension `W`.
    pub w_dim: SymExpr,
    /// Enclosing parallel (`ParFor`) loop extents (e.g. `[B, NV]`).
    pub outer_parallel_extents: Vec<SymExpr>,
    /// True iff `key_dim == value_dim`, `state_dtype == DType::F32`, and the
    /// recurrence is non-degenerate (`!(q == k && beta == decay)`).
    pub eligible_square_f32_state: bool,
    row: MatrixRow,
}

/// Value rows own CTAs. Key columns are cooperative work within each CTA.
#[derive(Clone, Debug, PartialEq, Eq)]
struct MatrixRow {
    keys: SymExpr,
    values: SymExpr,
    dtype: DType,
    replay: bool,
    per_channel_decay: bool,
    output: bool,
    taped: bool,
    in_place: bool,
    has_seed: bool,
    diagonal: bool,
}

impl MatrixWyFissionFacts {
    fn standalone_for_dims(w_dim: SymExpr) -> Self {
        Self {
            in_fissioned_rank1_stage: true,
            row: MatrixRow {
                keys: w_dim.clone(),
                values: w_dim.clone(),
                dtype: DType::F32,
                replay: false,
                per_channel_decay: false,
                output: true,
                taped: false,
                in_place: true,
                has_seed: true,
                diagonal: false,
            },
            w_dim,
            outer_parallel_extents: Vec::new(),
            eligible_square_f32_state: true,
        }
    }
}

/// Single-owner phase & fence schedule for lowering Matrix-State Chunked WY,
/// derived once in `scan_wy` from [`MatrixWyTileConfig`] and the solved
/// [`LaunchLocalSmemLayout`] so codegen (`wy.rs`) consumes it verbatim with
/// zero re-derivation of phase IDs, `d_c` aliasing, or barrier fences.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixWyPhasePlan {
    pub tile: MatrixWyTileConfig,
    /// Optional hardware matrix atom (`Metal 4.0 NAX`, `Metal 3.x simdgroup_matrix`,
    /// or `CUDA Tensor Core m16n8k16`) accelerating `K_c @ K_c^T` and `Q_c @ K_c^T`.
    /// `None` selects the zero-barrier warp-disjoint FP32 SIMT path.
    pub mma_atom: Option<seismic_operand::MatrixAtomSpec>,
    /// Physical capability index of `mma_atom` in `DeviceCapabilities::matrix_atoms`
    /// (used for `ComputeDemand::proposed_matrix` reconciliation).
    pub mma_atom_index: Option<usize>,
    /// Optional half-precision (`F16` / `BF16`) SMEM staging dtype for `K_c` and
    /// `Q_c` when `mma_atom` is `Some(...)`, halving `K_c + Q_c` from 32 KiB to
    /// 16 KiB while keeping `S_reg`, `D_c`, `gamma`, `M`, `A`, `W_wy`, `W_wy_q`,
    /// and `U_wy` in FP32.
    pub stage_dtype: Option<DType>,
    pub smem_bytes: u32,
    pub p_stage_d: u32,
    pub p_phase1a_read_d: u32,
    pub p_stage_long: u32,
    pub p_long_read: u32,
    pub p_phase1bc_write: u32,
    pub p_phase2_read: u32,
    pub p_phase3ab_write: u32,
    pub p_end: u32,
    pub d_c_has_alias: bool,
    pub reduce_phases: Vec<(u32, u32)>,
}

/// Number of lower-triangular output tiles `(tm, tn)` with `tn < tm + atom.m`
/// computed for a `[chunk_c, chunk_c]` Gram matrix (`M = K_c K_c^T` or `A = Q_c K_c^T`).
pub fn wy_mma_gram_tile_count(chunk_c: u32, atom: &seismic_operand::MatrixAtomSpec) -> u32 {
    if atom.m == 0 || atom.n == 0 {
        return 0;
    }
    let mut count = 0u32;
    let mut tm = 0u32;
    while tm < chunk_c {
        let mut tn = 0u32;
        while tn < chunk_c {
            if tn < tm.saturating_add(atom.m) {
                count = count.saturating_add(1);
            }
            tn = tn.saturating_add(atom.n);
        }
        tm = tm.saturating_add(atom.m);
    }
    count
}

/// Check whether `atom` is natively lowerable by `wy.rs::emit_wy_mma_gram` on
/// `device` at `(sg, block_threads, chunk_c, w_cap)`, returning the required
/// half-precision SMEM staging dtype for `K_c` and `Q_c`.
pub fn wy_eligible_mma_atom(
    device: &seismic_operand::DeviceSpec,
    atom: &seismic_operand::MatrixAtomSpec,
    sg: u32,
    block_threads: u32,
    chunk_c: u32,
    w_cap: u32,
) -> Option<DType> {
    use seismic_operand::{
        DialectVersionFloor, MatrixAtomScope, MatrixElem, MatrixLayoutTransparency,
        MatrixScaleSupport,
    };
    if atom.saturating_accumulation
        || !matches!(atom.scale_support, MatrixScaleSupport::None)
        || atom.a != atom.b
        || atom.acc != MatrixElem::F32
        || atom.m == 0
        || atom.n == 0
        || atom.k == 0
    {
        return None;
    }
    let stage_dtype = match atom.a {
        MatrixElem::F16 => DType::F16,
        MatrixElem::BF16 => DType::BF16,
        _ => return None,
    };
    if !atom.admits_subgroup(&device.capabilities().subgroup)
        || atom.required_subgroup_size.is_some_and(|req| req != sg)
    {
        return None;
    }
    if chunk_c % atom.m != 0 || chunk_c % atom.n != 0 || w_cap % atom.k != 0 {
        return None;
    }
    let row_stride_bytes = w_cap.saturating_mul(2);
    if row_stride_bytes < 32 || row_stride_bytes % 16 != 0 {
        return None;
    }
    if !device.capabilities().storage.workgroup_16bit {
        return None;
    }
    match device.dialect_floor() {
        DialectVersionFloor::CudaPtx { sm_arch, .. } => {
            if sm_arch < 80
                || sg != 32
                || atom.scope != MatrixAtomScope::Subgroup
                || (atom.m, atom.n, atom.k) != (16, 8, 16)
            {
                return None;
            }
            Some(stage_dtype)
        }
        DialectVersionFloor::MetalMsl {
            gpu_family,
            msl_major,
            msl_minor,
        } => {
            if sg != 32 {
                return None;
            }
            if msl_major >= 4 {
                if atom.layout == MatrixLayoutTransparency::ExplicitLaneMap {
                    return (atom.scope == MatrixAtomScope::Subgroup
                        && (atom.m, atom.n, atom.k) == (8, 8, 8))
                        .then_some(stage_dtype);
                }
                if gpu_family < 10
                    || atom.layout != MatrixLayoutTransparency::OpaqueCooperative
                {
                    return None;
                }
                let valid_shape = atom.m >= 8
                    && atom.n >= 8
                    && atom.k >= 16
                    && atom.m <= 128
                    && atom.n <= 128
                    && atom.k <= 128
                    && atom.m % 8 == 0
                    && atom.n % 8 == 0
                    && (atom.m % 16 == 0 || atom.n % 16 == 0)
                    && atom.k % 16 == 0;
                if !valid_shape {
                    return None;
                }
                let valid_scope = match atom.scope {
                    MatrixAtomScope::Subgroup => block_threads % 32 == 0,
                    MatrixAtomScope::Threadgroup { simdgroups } => {
                        atom.required_subgroup_size == Some(32)
                            && block_threads == 32u32.saturating_mul(u32::from(simdgroups.get()))
                    }
                    _ => false,
                };
                valid_scope.then_some(stage_dtype)
            } else if msl_major == 3 && msl_minor >= 1 {
                (atom.scope == MatrixAtomScope::Subgroup
                    && (atom.m, atom.n, atom.k) == (8, 8, 8))
                    .then_some(stage_dtype)
            } else {
                None
            }
        }
        _ => None,
    }
}

impl MatrixWyPhasePlan {
    /// True iff this plan is the direct single-token FP32 decode fast path
    /// (`chunk_c == 1`, zero MMA/WY Gram matrices, 2 CTA barriers/token, ~1.1 KiB SMEM).
    pub fn is_decode_token_scan(&self) -> bool {
        self.tile.chunk_c == 1 && self.mma_atom.is_none()
    }

    /// Bytes per staged element of `K_c` and `Q_c` (`2` for F16/BF16, `4` for FP32).
    pub fn stage_elem_bytes(&self) -> u32 {
        self.stage_dtype.map_or(4, DType::bytes)
    }

    /// Unique variant identifier distinguishing SIMT vs MMA atom shape, element type, and scope.
    pub fn variant_id(&self) -> String {
        if self.is_decode_token_scan() {
            return format!(
                "decode_token_scan_bv{}_w{}_t{}_sg{}",
                self.tile.bv,
                self.tile.w_cap,
                self.tile.block_threads,
                self.tile.subgroup_width
            );
        }
        let base = self.tile.variant_id();
        let Some(atom) = &self.mma_atom else {
            return base;
        };
        let elem = match atom.a {
            seismic_operand::MatrixElem::F16 => "f16",
            seismic_operand::MatrixElem::BF16 => "bf16",
            _ => "mma",
        };
        let scope = match atom.scope {
            seismic_operand::MatrixAtomScope::Threadgroup { simdgroups } => {
                format!("_tg{}", simdgroups.get())
            }
            _ => String::new(),
        };
        let layout = match atom.layout {
            seismic_operand::MatrixLayoutTransparency::ExplicitLaneMap => "_elm",
            _ => "",
        };
        format!("{base}_mma_{}x{}x{}_{elem}{scope}{layout}", atom.m, atom.n, atom.k)
    }

    /// Physical dependencies between chunk phases.
    /// - Single-token decode fast path (`is_decode_token_scan`): ONLY 2 CTA barriers
    ///   (`(p_stage_d -> p_phase1a_read_d)` stage handoff + `(p_phase1a_read_d -> p_end)` reuse).
    /// - Multi-token chunked WY (`C >= 4`): `6 + d_c_has_alias` phase-boundary SMEM handoffs,
    ///   zero intra-phase reduction barriers.
    pub fn handoffs(&self) -> impl Iterator<Item = (u32, u32, DerivedFenceScope)> + '_ {
        let edges: [Option<(u32, u32)>; 8] = if self.is_decode_token_scan() {
            [
                Some((self.p_stage_d, self.p_phase1a_read_d)),
                Some((self.p_phase1a_read_d, self.p_end)),
                None,
                None,
                None,
                None,
                None,
                None,
            ]
        } else {
            [
                Some((self.p_stage_d, self.p_phase1a_read_d)),
                Some((self.p_stage_long, self.p_long_read)),
                self.d_c_has_alias.then_some((self.p_phase1a_read_d, self.p_phase2_read)),
                Some((self.p_phase1bc_write, self.p_phase2_read)),
                Some((self.p_phase2_read, self.p_phase3ab_write)),
                Some((self.p_phase3ab_write, self.p_phase3ab_write)),
                Some((self.p_long_read, self.p_end)),
                Some((self.p_phase3ab_write, self.p_end)),
            ]
        };
        edges
            .into_iter()
            .flatten()
            .chain(self.reduce_phases.iter().flat_map(|&(write, next)| [(write, write), (write, next)]))
            .map(|(after, before)| (after, before, DerivedFenceScope::Threadgroup))
    }

    /// Per-head-instance traffic and compute metrics for a single segment of
    /// length `steps` (exact multi-chunk accounting including `steps == 0` and
    /// short tail chunks `steps % chunk_c`).
    ///
    /// Returns `(global_bytes, repeated_read_bytes, smem_read_bytes, smem_write_bytes, mma_ops, vec_ops)`.
    fn segment_metrics(&self, width: u64, steps: u64) -> (u128, u128, u128, u128, u128, u128) {
        let tile = self.tile;
        let t = u128::from(width.div_ceil(u64::from(tile.bv)));
        let w = u128::from(width);
        let n = u128::from(steps);
        let bv = u128::from(tile.bv);
        let cap = u128::from(tile.w_cap);
        let sg = u128::from(tile.subgroup_width.max(1));
        let groups = u128::from(tile.num_subgroups());
        let cols_per_lane = u128::from(tile.cols_per_lane());
        let k_span = sg * cols_per_lane;
        let f32_b = 4u128;

        // One FP32 state read and write per segment. Only V and output are partitioned.
        let global_bytes = f32_b * (2 * w * w + n * (4 * w + 2));
        let repeated_bytes = f32_b * ((t - 1) * n * (2 * w + 2));

        // Direct single-token FP32 decode fast path: stages only K, Q, V, d, b (0 Gram/WY SMEM).
        if self.is_decode_token_scan() {
            let sg_shfl_ops = sg * u128::from(tile.subgroup_width.max(1).ilog2());
            let write_bytes = t * n * (2 * cap + bv + 2) * f32_b;
            let read_bytes = t * n * (groups * (2 * cap + 2) + bv) * f32_b;
            // Per token per row: sk dot (3*k_span + shfl), u = b*(v - sk) (2 ops),
            // S' = fma(u, k, d*S) (3*k_span), y dot (2*k_span + shfl).
            let vec_ops = t * n * bv * (8 * k_span + 2 * sg_shfl_ops + 2);
            return (global_bytes, repeated_bytes, read_bytes, write_bytes, 0, vec_ops);
        }

        let chunk = u128::from(tile.chunk_c);
        let chunks = n.div_ceil(chunk);
        let tail = n % chunk;
        // The strict lower and inclusive triangles are evaluated independently
        // in each chunk. No work crosses the final short chunk boundary.
        let pairs = (n / chunk) * chunk * chunk + tail * tail;
        let strict = (pairs - n) / 2;
        let inclusive = strict + n;
        let threads = u128::from(tile.block_threads);
        let kq_b = u128::from(self.stage_elem_bytes());

        let mma_tiles_per_gram = self
            .mma_atom
            .as_ref()
            .map_or(0u128, |atom| u128::from(wy_mma_gram_tile_count(tile.chunk_c, atom)));
        let is_mma = u128::from(self.mma_atom.is_some());

        // Workgroup SMEM writes per value tile (bytes).
        // MMA mode zero-pads tail rows up to `chunks * chunk` for K_c and Q_c.
        let stage_kq_rows = if self.mma_atom.is_some() { chunks * chunk } else { n };
        let stage_write_b = 2 * stage_kq_rows * cap * kq_b + n * (bv + 2) * f32_b;
        let decay_write_b = (n + inclusive) * f32_b;
        let gram_write_b = if let Some(atom) = &self.mma_atom {
            2 * chunks * mma_tiles_per_gram * u128::from(atom.m) * u128::from(atom.n) * f32_b
        } else {
            pairs * f32_b
        };
        let state_proj_write_b = 2 * n * bv * f32_b;
        let innov_write_b = n * bv * f32_b;
        let write_bytes = t * (stage_write_b + decay_write_b + gram_write_b + state_proj_write_b + innov_write_b);

        // Workgroup SMEM reads per value tile (bytes).
        let decay_read_b = inclusive * f32_b;
        let gram_read_b = if let Some(atom) = &self.mma_atom {
            2 * chunks * mma_tiles_per_gram * (u128::from(atom.m) + u128::from(atom.n)) * cap * kq_b
        } else {
            // Warp-disjoint SIMT hoists K_t / Q_t once per row `t`, then streams K_j and gamma.
            (2 * n * cap + pairs * cap) * f32_b + pairs * f32_b
        };
        // Phase 1c + 3b: each subgroup loads K_t / Q_t once per step `t`.
        let state_proj_read_b = 2 * n * groups * cap * kq_b;
        // Phase 2: forward solve reads V_c, W_wy, D_c, b_c, M (plus gamma in MMA mode).
        let solve_read_b = bv * (4 * n + strict * (1 + is_mma)) * f32_b;
        // Phase 3c: live output rows read D_c, W_wy_q, A, U_wy (plus gamma in MMA mode).
        let output_read_b = w * (2 * n + inclusive * (2 + is_mma)) * f32_b;
        // Phase 4 (outer-j): loads d_end once/chunk, gamma & K_j once per warp per j,
        // and U_wy[j, br] once per row per j across subgroup lanes.
        let update_read_b = chunks * threads * f32_b
            + n * groups * (sg * f32_b + cap * kq_b)
            + n * bv * sg * f32_b;
        let read_bytes = t * (decay_read_b + gram_read_b + state_proj_read_b + solve_read_b + update_read_b)
            + output_read_b;

        // Compute ops (FMA counts as two):
        // - MMA ops cover `K_c @ K_c^T` and `Q_c @ K_c^T` when `mma_atom` is present.
        // - Vector FP32 ops cover decay, warp-only reductions, state projections, solve, output, and update.
        let sg_shfl_ops = sg * u128::from(tile.subgroup_width.max(1).ilog2());
        let (mma_ops, gram_vec_ops) = if let Some(atom) = &self.mma_atom {
            let per_tile = 2 * u128::from(atom.m) * u128::from(atom.n) * cap;
            (t * 2 * chunks * mma_tiles_per_gram * per_tile, 0u128)
        } else {
            (0u128, pairs * (2 * k_span + sg_shfl_ops + 1))
        };
        let state_proj_ops = 2 * n * bv * (2 * k_span + sg_shfl_ops);
        let solve_ops = bv * (4 * n + strict * (3 + is_mma));
        let update_ops = bv * (k_span * chunks + n * (1 + 2 * k_span));
        let output_ops = w * (n + inclusive * (2 + is_mma));
        let vec_ops = t * (inclusive + gram_vec_ops + state_proj_ops + solve_ops + update_ops) + output_ops;

        (global_bytes, repeated_bytes, read_bytes, write_bytes, mma_ops, vec_ops)
    }

    fn build_compute_demand(&self, mma_ops: u128, vec_ops: u128, instances: u128) -> crate::planner::ComputeDemand {
        let mut demand = crate::planner::ComputeDemand::vector_fp32(vec_ops as f64 * instances as f64);
        if let Some(atom_idx) = self.mma_atom_index {
            let total_mma = mma_ops as f64 * instances as f64;
            if total_mma > 0.0 {
                demand.add_matrix(crate::planner::MatrixInstruction::proposed(atom_idx), total_mma);
            }
        }
        demand
    }

    fn regs_per_thread(&self) -> u32 {
        self.tile.s_regs_per_thread() + 24 + if self.mma_atom.is_some() { 8 } else { 0 }
    }

    /// Price the pooled recurrence at the selected shape. The grid owns
    /// disjoint value rows, but *each* value tile stages Q, K, decay and beta.
    /// Requests count active lanes at the source of the access. Cache hits,
    /// multicast and instruction folding are not assumed by this projection.
    fn launch_spec(
        &self,
        width: u64,
        steps: u64,
        [heads, batch]: [u64; 2],
    ) -> Result<PhysicalCandidateSpec, String> {
        let tile = self.tile;
        let id = self.variant_id();
        let tiles = width.div_ceil(u64::from(tile.bv));
        let instances = u128::from(heads) * u128::from(batch);
        let scale_bytes = |bytes: u128| {
            bytes
                .checked_mul(instances)
                .and_then(|n| u64::try_from(n).ok())
                .ok_or_else(|| format!("{id} launch traffic exceeds u64"))
        };
        let (seg_global, seg_repeated, seg_read, seg_write, mma_ops, vec_ops) =
            self.segment_metrics(width, steps);

        let global_bytes = scale_bytes(seg_global)?;
        let repeated_read_bytes = scale_bytes(seg_repeated)?;
        let read_bytes = scale_bytes(seg_read)?;
        let write_bytes = scale_bytes(seg_write)?;

        // `MatrixChunkedWy` is only eligible for non-static-empty scans; even when
        // served `steps == 0`, the lowered loop still emits static CTA barriers
        // (`sites.workgroup > 0`), so report a positive conditional bound.
        let dynamic_barriers_per_cta = if steps == 0 {
            crate::planner::EventDemand::Conditional(self.dynamic_barriers_for_chunk(1))
        } else {
            self.dynamic_barriers_for_seq(steps)
        };

        Ok(PhysicalCandidateSpec {
            id,
            block_threads: tile.block_threads,
            subgroup_width: tile.subgroup_width,
            estimated_grid: [tiles, heads, batch],
            smem_bytes: self.smem_bytes,
            regs_per_thread: self.regs_per_thread(),
            union_tax_extra_regs: 0,
            compute: self.build_compute_demand(mma_ops, vec_ops, instances),
            link_us: 0.0,
            global_bytes,
            repeated_read_bytes,
            instruction_demand: Default::default(),
            l2_bytes: 0,
            workgroup_traffic: Some(WorkgroupTraffic::Launch { read_bytes, write_bytes }),
            dynamic_barriers_per_cta,
            launch_count: 1,
        })
    }

    /// Price the pooled recurrence across explicit per-segment lengths
    /// (supporting skewed batches and `0`-token empty segments). Traffic and
    /// FLOPs sum over every segment; per-CTA barrier demand tracks the longest
    /// segment (`Exact` when uniform, `Conditional` when skewed).
    fn launch_spec_for_segments(
        &self,
        width: u64,
        segment_lengths: &[u64],
        heads: u64,
    ) -> Result<PhysicalCandidateSpec, String> {
        let tile = self.tile;
        let id = self.variant_id();
        let tiles = width.div_ceil(u64::from(tile.bv));
        let batch = segment_lengths.len() as u64;
        let h = u128::from(heads);
        let scale_bytes = |bytes: u128| {
            bytes
                .checked_mul(h)
                .and_then(|n| u64::try_from(n).ok())
                .ok_or_else(|| format!("{id} launch traffic exceeds u64"))
        };

        let mut global_bytes_sum: u128 = 0;
        let mut repeated_bytes_sum: u128 = 0;
        let mut read_bytes_sum: u128 = 0;
        let mut write_bytes_sum: u128 = 0;
        let mut total_mma_ops: u128 = 0;
        let mut total_vec_ops: u128 = 0;
        let mut min_len = u64::MAX;
        let mut max_len = 0u64;

        for &seg_len in segment_lengths {
            min_len = min_len.min(seg_len);
            max_len = max_len.max(seg_len);
            let (gb, rb, wgr, wgw, mops, vops) = self.segment_metrics(width, seg_len);
            global_bytes_sum = global_bytes_sum
                .checked_add(gb)
                .ok_or_else(|| format!("{id} global bytes overflow"))?;
            repeated_bytes_sum = repeated_bytes_sum
                .checked_add(rb)
                .ok_or_else(|| format!("{id} repeated bytes overflow"))?;
            read_bytes_sum = read_bytes_sum
                .checked_add(wgr)
                .ok_or_else(|| format!("{id} smem read bytes overflow"))?;
            write_bytes_sum = write_bytes_sum
                .checked_add(wgw)
                .ok_or_else(|| format!("{id} smem write bytes overflow"))?;
            total_mma_ops = total_mma_ops
                .checked_add(mops)
                .ok_or_else(|| format!("{id} mma ops overflow"))?;
            total_vec_ops = total_vec_ops
                .checked_add(vops)
                .ok_or_else(|| format!("{id} vec ops overflow"))?;
        }

        let dynamic_barriers_per_cta = if max_len == 0 {
            // Runtime-bounded scan with served length 0 still emits static CTA
            // barrier sites inside the runtime chunk loop; report a positive
            // conditional bound so `BarrierSites::workgroup_demand` reconciles.
            crate::planner::EventDemand::Conditional(self.dynamic_barriers_for_chunk(1))
        } else {
            let max_barriers = self.dynamic_barriers_for_seq(max_len);
            if min_len == max_len {
                max_barriers
            } else {
                match max_barriers {
                    crate::planner::EventDemand::Exact(0) => {
                        crate::planner::EventDemand::Conditional(self.dynamic_barriers_for_chunk(1))
                    }
                    crate::planner::EventDemand::Exact(n) => {
                        crate::planner::EventDemand::Conditional(n)
                    }
                    other => other,
                }
            }
        };

        let global_bytes = scale_bytes(global_bytes_sum)?;
        let repeated_read_bytes = scale_bytes(repeated_bytes_sum)?;
        let workgroup_read_bytes = scale_bytes(read_bytes_sum)?;
        let workgroup_write_bytes = scale_bytes(write_bytes_sum)?;

        Ok(PhysicalCandidateSpec {
            id,
            block_threads: tile.block_threads,
            subgroup_width: tile.subgroup_width,
            estimated_grid: [tiles, heads, batch],
            smem_bytes: self.smem_bytes,
            regs_per_thread: self.regs_per_thread(),
            union_tax_extra_regs: 0,
            compute: self.build_compute_demand(total_mma_ops, total_vec_ops, h),
            link_us: 0.0,
            global_bytes,
            repeated_read_bytes,
            instruction_demand: Default::default(),
            l2_bytes: 0,
            workgroup_traffic: Some(WorkgroupTraffic::Launch {
                read_bytes: workgroup_read_bytes,
                write_bytes: workgroup_write_bytes,
            }),
            dynamic_barriers_per_cta,
            launch_count: 1,
        })
    }

    /// Exact dynamic CTA barriers executed in one chunk of length `chunk_len`
    /// by `lower_matrix_rank1_chunked_wy_with_arena`:
    /// - Single-token decode fast path (`is_decode_token_scan`): `2` fences
    ///   (stage handoff + backedge reuse).
    /// - Multi-token chunked WY: `6 + d_c_has_alias` stage handoff/reuse fences;
    ///   `0` intra-phase reduction barriers.
    pub fn dynamic_barriers_for_chunk(&self, chunk_len: u64) -> u64 {
        if chunk_len == 0 {
            return 0;
        }
        if self.is_decode_token_scan() {
            2
        } else {
            6u64 + u64::from(self.d_c_has_alias)
        }
    }

    /// Exact dynamic CTA barriers across a sequence of length `seq_len`,
    /// summing all full chunks of length `cfg.chunk_c` and any shorter final
    /// tail chunk `seq_len % cfg.chunk_c`.
    pub fn dynamic_barriers_for_seq(&self, seq_len: u64) -> crate::planner::EventDemand {
        let c = u64::from(self.tile.chunk_c);
        let full_chunks = seq_len / c;
        let tail_len = seq_len % c;
        use crate::planner::EventDemand;
        EventDemand::Exact(self.dynamic_barriers_for_chunk(c)).repeated(full_chunks)
            .combine(EventDemand::Exact(self.dynamic_barriers_for_chunk(tail_len)))
    }
}

/// Derive the canonical [`MatrixWyPhasePlan`] and complete [`DerivedFence`] list
/// for one FP32 SIMT [`MatrixWyTileConfig`] and pre-solved [`LaunchLocalSmemLayout`].
pub fn build_matrix_wy_phase_plan(
    cfg: &MatrixWyTileConfig,
    layout: &LaunchLocalSmemLayout,
    base_fences: &[DerivedFence],
) -> (MatrixWyPhasePlan, Vec<DerivedFence>) {
    build_matrix_wy_phase_plan_with_mma(cfg, None, None, None, layout, base_fences)
}

/// Derive the canonical [`MatrixWyPhasePlan`] and complete [`DerivedFence`] list
/// for one [`MatrixWyTileConfig`] with optional hardware MMA atom and half-precision
/// `K_c`/`Q_c` staging dtype.
pub fn build_matrix_wy_phase_plan_with_mma(
    cfg: &MatrixWyTileConfig,
    mma_atom: Option<seismic_operand::MatrixAtomSpec>,
    mma_atom_index: Option<usize>,
    stage_dtype: Option<DType>,
    layout: &LaunchLocalSmemLayout,
    base_fences: &[DerivedFence],
) -> (MatrixWyPhasePlan, Vec<DerivedFence>) {
    // Direct single-token FP32 decode fast path: 2 phases (stage -> exact FP32 update -> reuse).
    if cfg.chunk_c == 1 && mma_atom.is_none() {
        let plan = MatrixWyPhasePlan {
            tile: *cfg,
            mma_atom: None,
            mma_atom_index: None,
            stage_dtype: None,
            smem_bytes: layout.total_smem_bytes,
            p_stage_d: 0,
            p_phase1a_read_d: 1,
            p_stage_long: 0,
            p_long_read: 1,
            p_phase1bc_write: 1,
            p_phase2_read: 1,
            p_phase3ab_write: 1,
            p_end: 2,
            d_c_has_alias: false,
            reduce_phases: Vec::new(),
        };
        let mut fences: Vec<_> = plan
            .handoffs()
            .map(|(after_phase, before_phase, scope)| DerivedFence {
                after_phase,
                before_phase,
                scope,
                reason: format!("decode_token_scan_phase_{after_phase}_to_{before_phase}"),
            })
            .collect();
        for edge in base_fences {
            if let Some(physical) = fences
                .iter_mut()
                .find(|f| f.after_phase == edge.after_phase && f.before_phase == edge.before_phase)
            {
                assert_eq!(physical.scope, edge.scope);
                physical.reason.push_str(": ");
                physical.reason.push_str(&edge.reason);
            }
        }
        return (plan, fences);
    }

    let p_stage_d = 0u32;
    let p_phase1a_read_d = 1u32;
    let p_stage_long = 1u32;
    let p_long_read = 2u32;
    let p_phase1bc_write = 2u32;
    let p_phase2_read = 3u32;
    let p_phase3ab_write = 4u32;
    let p_end = 5u32;

    let d_c_has_alias = layout
        .allocations
        .iter()
        .find(|a| a.id == SMEM_ID_D_C)
        .is_some_and(|d_alloc| {
            let d_start = d_alloc.byte_offset;
            let d_end = d_start.saturating_add(d_alloc.byte_len);
            layout.allocations.iter().any(|other| {
                if other.id == SMEM_ID_D_C {
                    return false;
                }
                let o_start = other.byte_offset;
                let o_end = o_start.saturating_add(other.byte_len);
                d_start < o_end && o_start < d_end
            })
        });

    let plan = MatrixWyPhasePlan {
        tile: *cfg,
        mma_atom,
        mma_atom_index,
        stage_dtype,
        smem_bytes: layout.total_smem_bytes,
        p_stage_d,
        p_phase1a_read_d,
        p_stage_long,
        p_long_read,
        p_phase1bc_write,
        p_phase2_read,
        p_phase3ab_write,
        p_end,
        d_c_has_alias,
        reduce_phases: Vec::new(),
    };
    let mut fences: Vec<_> = plan.handoffs()
        .map(|(after_phase, before_phase, scope)| DerivedFence {
            after_phase,
            before_phase,
            scope,
            reason: format!("matrix_wy_phase_{after_phase}_to_{before_phase}"),
        })
        .collect();
    for edge in base_fences {
        let (after, before) = match (edge.after_phase, edge.before_phase) {
            (0, 1) => (p_stage_d, p_phase1a_read_d),
            (1, 2) => (p_phase1bc_write, p_phase2_read),
            (1, 3) if d_c_has_alias => (p_phase1a_read_d, p_phase2_read),
            (2, 3) => (p_phase2_read, p_phase3ab_write),
            _ => panic!("unexpected matrix WY layout dependency: {edge:?}"),
        };
        let physical = fences.iter_mut()
            .find(|fence| fence.after_phase == after && fence.before_phase == before)
            .expect("matrix WY layout dependency has a physical barrier");
        assert_eq!(physical.scope, edge.scope);
        physical.reason.push_str(": ");
        physical.reason.push_str(&edge.reason);
    }

    (plan, fences)
}

/// Build the complete set of typed [`LocalTempRequest`]s for an FP32 SIMT
/// Matrix-State Chunked WY candidate.
pub fn build_matrix_wy_local_temps(
    cfg: &MatrixWyTileConfig,
    owner_origin: &str,
) -> Vec<LocalTempRequest> {
    build_matrix_wy_local_temps_with_stage(cfg, None, owner_origin)
}

/// Build the complete set of typed [`LocalTempRequest`]s for a Matrix-State
/// Chunked WY candidate with optional half-precision (`F16`/`BF16`) SMEM
/// staging for `K_c` and `Q_c`.
///
/// Phase timeline within one chunk (`0..=4`):
/// - Phase 0: Stage `K_c[C, W]`, `Q_c[C, W]` (`stage_dtype` or FP32), `V_c[C, BV]`, `d_c[C]`, `b_c[C]`.
/// - Phase 1: Compute `D_c[C]`, `gamma[C, C]` (`O(C^2)` zero-decay-safe),
///   lower-triangular `M[C, C]` (MMA/NAX or warp-disjoint SIMT), and `W_wy[C, BV] = S_0 @ K_c^T`.
/// - Phase 2: Forward-substitution solve `(I + M) U_wy = b * (V_c - D_c * W_wy)` in FP32.
/// - Phase 3: Compute lower-triangular `A[C, C]` (reuses `M`) and `W_wy_q[C, BV] = S_0 @ Q_c^T`
///   (reuses `W_wy`/`V_c`), emit `y_t = D_t * W_wy_q + A @ U_wy` in FP32.
/// - Phase 4: Terminal state update `S_end = D_len * S_0 + sum gamma(len, j) * U_wy[j] * K_c[j]^T` in FP32.
pub fn build_matrix_wy_local_temps_with_stage(
    cfg: &MatrixWyTileConfig,
    stage_dtype: Option<DType>,
    owner_origin: &str,
) -> Vec<LocalTempRequest> {
    // K and Q use a physical row stride of w_cap, including narrow tails.
    let width = SymExpr::Const(i64::from(cfg.w_cap));
    let c = SymExpr::Const(i64::from(cfg.chunk_c));
    let bv = SymExpr::Const(i64::from(cfg.bv));
    let s_regs = SymExpr::Const(i64::from(cfg.s_regs_per_thread()));
    let kq_elem_bytes = stage_dtype.map_or(4, DType::bytes);

    let smem_typed = |id: &str, elem_bytes: u32, extents: Vec<SymExpr>, live: (u32, u32), deps: Vec<u32>| {
        LocalTempRequest {
            id: id.to_string(),
            owner_origin: owner_origin.to_string(),
            scope: ValueReplicationScope::Cta,
            elem_bytes,
            extents,
            align_bytes: 16,
            live_interval: live,
            participant: ParticipantKind::CrossLaneCollective,
            phase_deps: deps,
        }
    };
    let smem = |id: &str, extents: Vec<SymExpr>, live: (u32, u32), deps: Vec<u32>| {
        smem_typed(id, 4, extents, live, deps)
    };

    if cfg.chunk_c == 1 && stage_dtype.is_none() {
        // Slim single-token decode fast path: register-resident S_reg + staged
        // K_c, Q_c, V_c, d_c, b_c (~1.1-1.6 KiB SMEM, zero Gram/WY matrices).
        return vec![
            LocalTempRequest {
                id: REG_ID_S_STATE.to_string(),
                owner_origin: owner_origin.to_string(),
                scope: ValueReplicationScope::Lane,
                elem_bytes: 4,
                extents: vec![s_regs],
                align_bytes: 4,
                live_interval: (0, 1),
                participant: ParticipantKind::LaneSsa,
                phase_deps: vec![],
            },
            smem(SMEM_ID_K_C, vec![c.clone(), width.clone()], (0, 1), vec![]),
            smem(SMEM_ID_Q_C, vec![c.clone(), width], (0, 1), vec![]),
            smem(SMEM_ID_V_C, vec![c.clone(), bv], (0, 1), vec![]),
            smem(SMEM_ID_D_C, vec![c.clone()], (0, 1), vec![]),
            smem(SMEM_ID_B_C, vec![c], (0, 1), vec![]),
        ];
    }

    vec![
        // Register-resident S[BV, W] state slice (0 SMEM bytes, 0 fences).
        LocalTempRequest {
            id: REG_ID_S_STATE.to_string(),
            owner_origin: owner_origin.to_string(),
            scope: ValueReplicationScope::Lane,
            elem_bytes: 4,
            extents: vec![s_regs],
            align_bytes: 4,
            live_interval: (0, 4),
            participant: ParticipantKind::LaneSsa,
            phase_deps: vec![],
        },
        // Staged chunk inputs (`K_c`, `Q_c` use half-precision bytes in MMA mode).
        smem_typed(SMEM_ID_K_C, kq_elem_bytes, vec![c.clone(), width.clone()], (0, 4), vec![]),
        smem_typed(SMEM_ID_Q_C, kq_elem_bytes, vec![c.clone(), width.clone()], (0, 3), vec![]),
        smem(SMEM_ID_V_C, vec![c.clone(), bv.clone()], (0, 2), vec![]),
        smem(SMEM_ID_D_C, vec![c.clone()], (0, 1), vec![]),
        smem(SMEM_ID_B_C, vec![c.clone()], (0, 2), vec![]),
        // Phase 1: cumulative decay D_c, O(C^2) gamma, lower-triangular M, and S_0 @ K^T.
        smem(SMEM_ID_CUM_D_C, vec![c.clone()], (1, 4), vec![0]),
        smem(SMEM_ID_GAMMA, vec![c.clone(), c.clone()], (1, 4), vec![0]),
        smem(SMEM_ID_M, vec![c.clone(), c.clone()], (1, 2), vec![0]),
        smem(SMEM_ID_W_WY, vec![c.clone(), bv.clone()], (1, 2), vec![0]),
        // Phase 2: WY innovation matrix U_wy.
        smem(SMEM_ID_U_WY, vec![c.clone(), bv.clone()], (2, 4), vec![1]),
        // Phase 3: lower-triangular A (reuses M) and S_0 @ Q^T (reuses W_wy / V_c).
        smem(SMEM_ID_A, vec![c.clone(), c.clone()], (3, 3), vec![2]),
        smem(SMEM_ID_W_WY_Q, vec![c, bv], (3, 3), vec![2]),
    ]
}

/// Resolve an actual token count, including a nonzero start and lifted
/// scalar facts. A ragged segment with a runtime length remains unknown.
fn scan_steps(
    domain: &IterationDomain,
    facts: &crate::planning::region_compose::ValEquiv,
) -> Option<u64> {
    let exact = |expr| Extent::from_sym_expr(expr, facts).exact();
    let (start, end, step) = match domain {
        IterationDomain::Range { start, end, step, .. } => (
            exact(start)?,
            exact(end)?,
            exact(step)?,
        ),
        IterationDomain::RaggedRange { start, end, .. } => (
            exact(&Extent::pure_to_sym_with_facts(start, facts)?)?,
            exact(&Extent::pure_to_sym_with_facts(end, facts)?)?,
            1,
        ),
        _ => return None,
    };
    std::num::NonZeroU64::new(step).map(|stride| end.saturating_sub(start).div_ceil(stride.get()))
}

/// Derive a sound `[lo, hi]` [`Extent`] for a scan iteration domain from
/// `ValEquiv` constants and bounds without discarding symbolic intervals.
fn scan_steps_extent(
    domain: &IterationDomain,
    facts: &crate::planning::region_compose::ValEquiv,
) -> Extent {
    if let Some(exact) = scan_steps(domain, facts) {
        return Extent::exact_value(exact);
    }
    let (start_ext, end_ext, step_ext) = match domain {
        IterationDomain::Range { start, end, step, .. } => (
            Extent::from_sym_expr(start, facts),
            Extent::from_sym_expr(end, facts),
            Extent::from_sym_expr(step, facts),
        ),
        IterationDomain::RaggedRange { start, end, .. } => {
            let s = Extent::pure_to_sym_with_facts(start, facts)
                .map_or_else(Extent::unbounded, |e| Extent::from_sym_expr(&e, facts));
            let e = Extent::pure_to_sym_with_facts(end, facts)
                .map_or_else(Extent::unbounded, |e| Extent::from_sym_expr(&e, facts));
            (s, e, Extent::exact_value(1))
        }
        _ => return Extent::unbounded(),
    };
    let step_lo = step_ext.lower();
    if step_lo == 0 {
        return Extent::unbounded();
    }
    let lo = match (start_ext.upper(), step_ext.upper()) {
        (Some(s_hi), Some(st_hi)) if st_hi > 0 => {
            end_ext.lower().saturating_sub(s_hi).div_ceil(st_hi)
        }
        _ => 0,
    };
    let hi = end_ext
        .upper()
        .map(|e_hi| e_hi.saturating_sub(start_ext.lower()).div_ceil(step_lo));
    Extent::interval(lo, hi)
}

/// Check strict soundness eligibility for Matrix-State Chunked WY (covering
/// single-token, short-batch, and long-sequence untaped prefix scans without
/// arbitrary length cutoffs).
///
/// Returns `Ok(())` ONLY for scalar-decay untaped prefix `Rank1Affine` on
/// non-exact targets with CTA SMEM and fixed subgroup shuffles. Returns
/// `Err(reason)` for every excluded class (`Exact`, Kimi `per_channel_decay`,
/// taped suffix, `previous_tape` replay, checkpoints, segment resets,
/// `OrderedStep`, `DiagonalAffine`, proven empty `0`-step scans, or 0-SMEM
/// targets).
pub fn check_matrix_wy_eligibility(
    scan: &ScheduledScan,
    ctx: &ProviderPlanContext<'_>,
) -> Result<(), String> {
    if ctx.exact_precision || scan.exact_required {
        return Err("excluded: Exact precision forbids Chunked WY reassociation".to_string());
    }
    if crate::physics::device_avail_smem_per_cta(ctx.device) == 0 {
        return Err("excluded: target has no CTA SMEM for Matrix-State Chunked WY".to_string());
    }
    let caps = ctx.device.capabilities();
    if !caps.subgroup_ops.basic || !caps.subgroup_ops.shuffle
        || caps.subgroup.full_widths().next().is_none()
    {
        return Err("excluded: Matrix WY requires fixed subgroup shuffles".to_string());
    }
    match &scan.iter_domain {
        IterationDomain::Range { step, .. } if Extent::from_sym_expr(step, ctx.val_equiv).exact() == Some(1) => {}
        IterationDomain::RaggedRange { .. } => {}
        _ => return Err("excluded: Matrix WY needs a unit-stride token interval".to_string()),
    }
    let steps_extent = scan_steps_extent(&scan.iter_domain, ctx.val_equiv);
    if steps_extent.upper() == Some(0) {
        return Err("excluded: static sequence length 0 uses token-by-token scan".to_string());
    }

    match &scan.kind {
        ScanScheduleKind::SerialScan { reason, .. } => Err(format!(
            "excluded: upstream scheduled SerialScan ({reason:?})"
        )),
        ScanScheduleKind::SsdChunkedScan { .. } => {
            Err("excluded: DiagonalAffine SSD scan is not Rank1Affine Matrix WY".to_string())
        }
        ScanScheduleKind::WyChunkedScan {
            law_kind,
            has_segment_reset,
            tape_outputs,
            checkpoints,
            ..
        } => {
            if *law_kind == WyLawKind::PerChannelDecayRank1Affine {
                return Err(
                    "excluded: per_channel_decay (Kimi) is ineligible for scalar-decay Matrix WY"
                        .to_string(),
                );
            }
            if *has_segment_reset {
                return Err(
                    "excluded: segment_reset inside scan is ineligible for untaped Matrix WY"
                        .to_string(),
                );
            }
            if !checkpoints.is_empty() {
                return Err(
                    "excluded: periodic checkpoints inside scan are ineligible for untaped Matrix WY"
                        .to_string(),
                );
            }
            if tape_outputs.is_empty() {
                return Err(
                    "excluded: previous_tape replay (zero sequence tape_outputs) is ineligible for Matrix WY"
                        .to_string(),
                );
            }
            if tape_outputs.len() != 1 || tape_outputs[0].indices.len() != 1 || tape_outputs[0].dtype != DType::F32 {
                return Err(
                    "excluded: taped suffix write is ineligible for untaped prefix Matrix WY"
                        .to_string(),
                );
            }
            Ok(())
        }
    }
}

fn dedup_obligations(obligations: Vec<ProofObligation>) -> Vec<ProofObligation> {
    let mut out = Vec::with_capacity(obligations.len());
    for ob in obligations {
        if !out.contains(&ob) {
            out.push(ob);
        }
    }
    out
}

/// Internal solved candidate ready for critical-path ranking.
struct SolvedScanCandidate {
    alternative: ExecutableAlternative,
    local_layout: LaunchLocalSmemLayout,
    derived_fences: Vec<DerivedFence>,
}

/// Pooled recurrent scratch is [batch, heads, steps, width]. Its physical
/// grid is [width tiles, heads, batch], with missing outer axes set to one.
fn head_batch_extents(
    outer: &[SymExpr],
    facts: &crate::planning::region_compose::ValEquiv,
) -> [Extent; 2] {
    let mut axes = outer.iter().rev().map(|e| Extent::from_sym_expr(e, facts));
    [axes.next().unwrap_or(Extent::exact_value(1)), Extent::product(axes)]
}

#[allow(clippy::too_many_arguments)]
fn build_token_by_token_fallback(
    row: Option<&MatrixRow>,
    w_bound: Extent,
    w_est: u64,
    values: u64,
    ordered: bool,
    static_empty: bool,
    seq_len_est: u64,
    served_segments: Option<&[u64]>,
    outer_head_batch_est: [u64; 2],
    owner_origin: &str,
    ctx: &ProviderPlanContext<'_>,
) -> Result<SolvedScanCandidate, String> {
    let device = ctx.device;
    let avail_smem = crate::physics::device_avail_smem_per_cta(device);
    let sg = device.capabilities().subgroup.fixed_width_or_scalar();
    // A column owner uses whole subgroups. A partial final subgroup
    // cannot participate in a CTA tree that assumes full-lane shuffles.
    let groups = super::whole_subgroups_per_cta(device, sg);
    let block_threads = if sg <= 1 || groups == 0 {
        1
    } else {
        let columns = w_bound.upper().unwrap_or(u64::from(groups * sg));
        let active = columns.div_ceil(u64::from(sg)).clamp(1, u64::from(groups));
        active as u32 * sg
    };
    // Token steps use the generic CTA reduction, unlike the dedicated
    // matrix WY implementation. A single subgroup needs no shared partials.
    let replay = row.is_some_and(|r| r.replay);
    let is_diagonal = row.is_some_and(|r| r.diagonal);
    let output = u64::from(!replay && row.is_some_and(|r| r.output));
    let projection = u64::from(!replay && !is_diagonal);
    let reductions = projection + output;
    let block_threads = if reductions > 0 && crate::planner::cta_coop_reduce_smem_bytes(block_threads, sg) > avail_smem {
        sg
    } else {
        block_threads
    };

    let mut reqs = vec![LocalTempRequest {
        id: REG_ID_S_STATE.to_string(),
        owner_origin: owner_origin.to_string(),
        scope: ValueReplicationScope::Lane,
        elem_bytes: 4,
        extents: vec![SymExpr::Const(1)],
        align_bytes: 4,
        live_interval: (0, 1),
        participant: ParticipantKind::LaneSsa,
        phase_deps: vec![],
    }];
    let mut phases = vec![ExecutionPhaseSpec::single_launch(0, "scan_token_step")];
    if let Some(partials) = crate::scratch::cta_reduce_request(owner_origin, block_threads, sg)
        .filter(|_| reductions > 0)
    {
        reqs.push(partials);
        phases.push(ExecutionPhaseSpec::single_launch(1, "read_partials"));
    }

    let solved = solve_launch_local_layout(&reqs, avail_smem, &|_| None)?;

    let [heads, batch] = outer_head_batch_est;
    let instances = heads.checked_mul(batch).ok_or("scan head count overflow")?;
    let rows = instances.checked_mul(values).ok_or("scan row count overflow")?;
    let (total_batch_steps, max_seg_len) = match served_segments {
        Some(lens) => {
            let sum = lens
                .iter()
                .copied()
                .try_fold(0u64, u64::checked_add)
                .ok_or("scan step sum overflow")?;
            let max_l = lens.iter().copied().max().unwrap_or(0);
            (sum, max_l)
        }
        None => (
            batch.checked_mul(seq_len_est).ok_or("scan step count overflow")?,
            seq_len_est,
        ),
    };
    let head_values = heads.checked_mul(values).ok_or("scan head-row count overflow")?;
    let visits = head_values
        .checked_mul(total_batch_steps)
        .ok_or("scan step count overflow")?;

    // The row is a real loop tensor, allocated exactly once by the DAG scratch
    // planner. Its whole lifetime overlaps both reduction trees. For unbounded
    // key widths support one CTA-wide strip with a guarded global-state path.
    let elem_bytes = row.map_or(0, |r| r.dtype.bytes());
    let row_capacity = if let Some(r) = row.filter(|r| {
        block_threads > 1 && (device.capabilities().storage.workgroup_16bit
            || !matches!(r.dtype, DType::BF16 | DType::F16))
    }) {
        let partials = if reductions == 0 { 0 } else {
            crate::planner::aligned_cta_coop_reduce_smem_bytes(block_threads, sg)
        };
        let aligned = avail_smem.saturating_sub(partials) & !15;
        let available = aligned / crate::scratch::shared_scratch_elem_bytes(r.dtype);
        let span = w_bound.upper().unwrap_or(u64::from(block_threads));
        u32::try_from(span).ok().filter(|&n| n <= available).unwrap_or(0)
    } else {
        0
    };
    let resident = row_capacity != 0 && w_est <= u64::from(row_capacity);
    let cta_folds = if ordered { 0 } else {
        visits.checked_mul(reductions).ok_or("scan fold count overflow")?
    };
    // Projection (two multiplies + sum), innovation, rank-one update
    // (multiply + FMA), and optional readout (multiply + sum).
    let total_flops = visits as f64
        * (w_est as f64 * (3 + 3 * projection + 2 * output) as f64 + 2.0 * projection as f64);

    let (global_bytes, repeated_read_bytes, workgroup_traffic) = if let Some(r) = row {
        let bytes = |words: u128| u64::try_from(words).ok()
            .and_then(|n| n.checked_mul(u64::from(elem_bytes)))
            .ok_or("scan traffic overflow");
        let v = u128::from(values);
        let k = u128::from(w_est);
        let h = u128::from(heads);
        let p = u128::from(projection);
        let y = u128::from(output);
        let d = if r.per_channel_decay { k } else { 1 };
        let active_batches: u64 = match served_segments {
            Some(lens) => lens.iter().filter(|&&l| l > 0 || !r.in_place).count() as u64,
            None => if seq_len_est > 0 || !r.in_place { batch } else { 0 },
        };
        let active_rows = heads
            .checked_mul(active_batches)
            .and_then(|x| x.checked_mul(values))
            .ok_or("scan active row overflow")?;
        let active_cells = u128::from(active_rows.checked_mul(w_est).ok_or("scan matrix overflow")?);
        visits.checked_mul(w_est).ok_or("scan work overflow")?;
        // One read of every input and one output write. For replay v is
        // already the innovation. Every additional row reuses K, D, Q and
        // beta; the update also rereads K (and vector D) after projection.
        let common = k + d + y * k + p;
        let steps = if values == 0 { 0 } else { h * u128::from(total_batch_steps) };
        let input = bytes(steps * (common + v * (1 + y)))?;
        let reread = p * (k + if r.per_channel_decay { k } else { 0 });
        let repeated = bytes(steps * (v.saturating_sub(1) * common + v * reread))?;
        let transfer = if active_cells > 0 && (resident || !r.in_place) {
            bytes(active_cells * (1 + u128::from(r.has_seed)))?
        } else { 0 };
        let reads = bytes(u128::from(visits) * k * (1 + p + y))?;
        let writes = bytes(u128::from(visits) * k)?;
        let mut global = input.checked_add(transfer).ok_or("scan transfer overflow")?;
        let workgroup = if resident {
            let row_io = if active_cells > 0 { bytes(active_cells)? } else { 0 };
            WorkgroupTraffic::Launch {
                read_bytes: reads.checked_add(row_io).ok_or("scan row read overflow")?,
                write_bytes: writes.checked_add(row_io).ok_or("scan row write overflow")?,
            }
        } else {
            global = global.checked_add(reads).and_then(|x| x.checked_add(writes))
                .ok_or("scan state overflow")?;
            WorkgroupTraffic::StagedPerCta(0)
        };
        (global, repeated, Some(workgroup))
    } else {
        // No matrix-domain evidence for a scalar or diagonal scan.
        (0, 0, None)
    };
    let per_step = (solved.derived_fences.len() as u64 * reductions).max(if block_threads > 1 {
        2
    } else {
        0
    });
    let uniform_segments = served_segments.is_some_and(|s| s.iter().all(|&l| l == max_seg_len));
    let step_barriers = if per_step == 0 || (max_seg_len == 0 && static_empty) {
        crate::planner::EventDemand::Exact(0)
    } else if max_seg_len == 0 {
        // Runtime-bounded scan with served length 0 still emits static
        // coop barrier sites inside the runtime step loop; report a positive
        // conditional bound so `BarrierSites` reconciles cleanly.
        crate::planner::EventDemand::Conditional(per_step)
    } else if uniform_segments {
        crate::planner::EventDemand::Exact(per_step).repeated(max_seg_len)
    } else {
        crate::planner::EventDemand::Conditional(per_step).repeated(max_seg_len)
    };
    // Exact mirror of `lower::coop_primitives::coop_barrier`: single-warp CTAs
    // (`block_threads <= sg`) lower every `coop_barrier` to `subgroup_barrier`
    // (`bar.warp.sync`) rather than `bar.sync`.
    let (dynamic_barriers, subgroup_barriers) = if block_threads > 1 && sg > 0 && block_threads <= sg
    {
        (crate::planner::EventDemand::Exact(0), step_barriers)
    } else {
        (step_barriers, crate::planner::EventDemand::Inapplicable)
    };

    let spec = PhysicalCandidateSpec {
        id: "scan_token_by_token_fallback".to_string(),
        block_threads,
        subgroup_width: sg,
        estimated_grid: [rows.min(u64::from(device.limits().max_grid_dim[0])), 1, 1],
        smem_bytes: solved.layout.total_smem_bytes,
        regs_per_thread: 32,
        union_tax_extra_regs: 0,
        compute: crate::planner::ComputeDemand::vector_fp32(total_flops),
        link_us: 0.0,
        global_bytes,
        l2_bytes: 0,
        repeated_read_bytes,
        instruction_demand: crate::planner::InstructionDemand {
            cta_folds,
            subgroup_barriers,
            ..Default::default()
        },
        workgroup_traffic,
        dynamic_barriers_per_cta: dynamic_barriers,
        launch_count: 1,
    };

    Ok(SolvedScanCandidate {
        alternative: ExecutableAlternative {
            payload: TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken {
                block_threads,
                subgroup_width: sg,
                row_capacity,
            }),
            diagnostic_label: "scan_token_by_token_fallback",
            phases,
            selected_planes: Vec::new(),
            local_temps: reqs,
            eligibility: CandidateEligibility::generic(),
            proof_obligations: dedup_obligations(solved.proof_obligations),
            bind_requirements: Vec::new(),
            physical_spec: spec,
        },
        local_layout: solved.layout,
        derived_fences: solved.derived_fences,
    })
}

/// Check strict soundness eligibility for Matrix-State Chunked WY, requiring
/// complete proven [`MatrixWyFissionFacts`] (fail-closed when facts are absent,
/// non-fissioned, or non-square/non-F32).
pub fn check_matrix_wy_eligibility_with_facts(
    scan: &ScheduledScan,
    fission_facts: Option<&MatrixWyFissionFacts>,
    ctx: &ProviderPlanContext<'_>,
) -> Result<(), String> {
    let Some(facts) = fission_facts else {
        return Err(
            "excluded: missing MatrixWyFissionFacts; MatrixChunkedWy requires proven fissioned square F32 Rank1Affine facts"
                .to_string(),
        );
    };
    if !facts.in_fissioned_rank1_stage {
        return Err(
            "excluded: scan is not in a fissioned Rank1Affine ParFor stage for Matrix WY"
                .to_string(),
        );
    }
    if !facts.eligible_square_f32_state {
        return Err(
            "excluded: Matrix WY requires square F32 Rank1Affine state (key_dim == value_dim, non-degenerate)"
                .to_string(),
        );
    }
    check_matrix_wy_eligibility(scan, ctx)
}

/// Extract structured [`MatrixWyFissionFacts`] from a `Statement::Scan`.
pub fn extract_matrix_wy_fission_facts(
    stmt: &Statement,
    in_fissioned_rank1_stage: bool,
    outer_parallel_extents: Vec<SymExpr>,
) -> Option<MatrixWyFissionFacts> {
    let Statement::Scan { law, state_in, state_out, tape_outputs, .. } = stmt else {
        return None;
    };
    match law {
        RecurrenceLaw::Rank1Affine {
            key_dim,
            value_dim,
            state_dtype,
            q,
            k,
            decay,
            beta,
            per_channel_decay,
            ..
        } => {
            let kd = key_dim.simplify();
            let vd = value_dim.simplify();
            let square = kd == vd;
            let w_dim = if square {
                kd
            } else {
                SymExpr::Max(Box::new(kd), Box::new(vd)).simplify()
            };
            let eligible_square_f32_state =
                square && *state_dtype == DType::F32 && !(*q == *k && *beta == *decay);
            let seed = match state_in.first() {
                Some(seismic_loop_ir::RegionValue::Tensor(t)) => Some(*t),
                _ => None,
            };
            Some(MatrixWyFissionFacts {
                row: MatrixRow {
                    keys: key_dim.clone(),
                    values: value_dim.clone(),
                    dtype: *state_dtype,
                    replay: q == k && beta == decay,
                    per_channel_decay: *per_channel_decay,
                    output: !tape_outputs.is_empty(),
                    taped: tape_outputs.len() > 1,
                    in_place: matches!(state_out.first(),
                        Some(seismic_loop_ir::RegionParam::Tensor(t)) if Some(*t) == seed),
                    has_seed: seed.is_some(),
                    diagonal: false,
                },
                in_fissioned_rank1_stage,
                w_dim,
                outer_parallel_extents,
                eligible_square_f32_state,
            })
        }
        RecurrenceLaw::DiagonalAffine {
            state_dim,
            channel_dim,
            state_dtype,
            ..
        } => {
            let w_dim = state_dim.simplify();
            let seed = match state_in.first() {
                Some(seismic_loop_ir::RegionValue::Tensor(t)) => Some(*t),
                _ => None,
            };
            Some(MatrixWyFissionFacts {
                row: MatrixRow {
                    keys: state_dim.clone(),
                    values: channel_dim.clone(),
                    dtype: *state_dtype,
                    replay: tape_outputs.is_empty(),
                    per_channel_decay: false,
                    output: !tape_outputs.is_empty(),
                    taped: tape_outputs.len() > 1,
                    in_place: matches!(state_out.first(),
                        Some(seismic_loop_ir::RegionParam::Tensor(t)) if Some(*t) == seed),
                    has_seed: seed.is_some(),
                    diagonal: true,
                },
                in_fissioned_rank1_stage: false,
                w_dim,
                outer_parallel_extents,
                eligible_square_f32_state: false,
            })
        }
        _ => None,
    }
}

/// Extract the symbolic head/state dimension `W` from a `Statement::Scan`'s
/// `RecurrenceLaw::Rank1Affine { key_dim, value_dim, .. }`.
pub fn extract_scan_w_dim(stmt: &Statement) -> Option<SymExpr> {
    extract_matrix_wy_fission_facts(stmt, false, Vec::new()).map(|f| f.w_dim)
}

/// Propose the Pareto-feasible frontier for a [`ScheduledOpKind::Scan`]
/// operation using its resolved source [`Statement::Scan`], proven fission status,
/// and enclosing parallel extents.
///
/// Fails closed with `Err` if `stmt` is not a `Statement::Scan` (missing/mismatched
/// origin is an invariant violation and never fabricates `Param(ValId(0))`).
/// Non-`Rank1Affine` scans cleanly exclude `MatrixChunkedWy` and return the
/// legal `TokenByToken` frontier.
pub fn propose_scan_frontier_for_stmt_with_fission(
    op: &ScheduledOpKind,
    stmt: &Statement,
    in_fissioned_rank1_stage: bool,
    outer_parallel_extents: &[SymExpr],
    ctx: &ProviderPlanContext<'_>,
) -> Result<FeasibleFrontier, String> {
    propose_scan_frontier_for_stmt_with_visits(
        op,
        stmt,
        in_fissioned_rank1_stage,
        outer_parallel_extents,
        &ScanVisitProfile::Unbound,
        ctx,
    )
}

/// Propose the Pareto-feasible frontier for a [`ScheduledOpKind::Scan`]
/// operation with explicit served per-segment visits from a real runtime
/// binding or observed history.
pub fn propose_scan_frontier_for_stmt_with_visits(
    op: &ScheduledOpKind,
    stmt: &Statement,
    in_fissioned_rank1_stage: bool,
    outer_parallel_extents: &[SymExpr],
    visits: &ScanVisitProfile,
    ctx: &ProviderPlanContext<'_>,
) -> Result<FeasibleFrontier, String> {
    // A partition commits to one implementation for every legal binding.
    // A narrower candidate cannot be selected on the strength of its own guard.
    scan_frontier_for_stmt(
        op,
        stmt,
        in_fissioned_rank1_stage,
        outer_parallel_extents,
        visits,
        WidthCoverage::WholeDomain,
        ctx,
    )
}

#[derive(Clone, Copy)]
enum WidthCoverage {
    WholeDomain,
    GuardedAlternatives,
}

fn scan_frontier_for_stmt(
    op: &ScheduledOpKind,
    stmt: &Statement,
    in_fissioned_rank1_stage: bool,
    outer_parallel_extents: &[SymExpr],
    visits: &ScanVisitProfile,
    coverage: WidthCoverage,
    ctx: &ProviderPlanContext<'_>,
) -> Result<FeasibleFrontier, String> {
    let ScheduledOpKind::Scan(scan) = op else {
        return Err(format!(
            "scan_wy provider expects ScheduledOpKind::Scan, got {op:?}"
        ));
    };
    if !matches!(stmt, Statement::Scan { .. }) {
        return Err(format!(
            "scan_wy provider invariant violation: expected Statement::Scan for {:?}, got {stmt:?}",
            scan.domain
        ));
    }
    let fission_facts = extract_matrix_wy_fission_facts(
        stmt,
        in_fissioned_rank1_stage,
        outer_parallel_extents.to_vec(),
    );
    propose_scan_frontier_with_dims_and_facts(
        scan,
        fission_facts.as_ref().map(|f| &f.w_dim),
        visits,
        outer_parallel_extents,
        fission_facts.as_ref(),
        coverage,
        ctx,
    )
}

/// Propose the Pareto-feasible frontier for a [`ScheduledOpKind::Scan`]
/// operation using its source [`Statement::Scan`].
///
/// Fails closed if `stmt` is `None` (never fabricates placeholder `ValId(0)`).
pub fn propose_scan_frontier_for_stmt(
    op: &ScheduledOpKind,
    stmt: Option<&Statement>,
    ctx: &ProviderPlanContext<'_>,
) -> Result<FeasibleFrontier, String> {
    let Some(stmt) = stmt else {
        return Err(
            "scan_wy provider invariant violation: missing source Statement::Scan".to_string(),
        );
    };
    scan_frontier_for_stmt(
        op,
        stmt,
        true,
        &[],
        &ScanVisitProfile::Unbound,
        WidthCoverage::GuardedAlternatives,
        ctx,
    )
}

/// Propose the Pareto-feasible frontier for a [`ScheduledScan`] with an
/// explicit symbolic or static head/state dimension `w_dim` and optional
/// sequence-length hint `seq_len_hint`.
pub fn propose_scan_frontier_with_dims(
    scan: &ScheduledScan,
    w_dim: &SymExpr,
    seq_len_hint: Option<u64>,
    ctx: &ProviderPlanContext<'_>,
) -> Result<FeasibleFrontier, String> {
    let standalone_facts = MatrixWyFissionFacts::standalone_for_dims(w_dim.simplify());
    let visits = match seq_len_hint {
        Some(len) => ScanVisitProfile::Uniform(len),
        None => ScanVisitProfile::Unbound,
    };
    propose_scan_frontier_with_dims_and_facts(
        scan,
        Some(w_dim),
        &visits,
        &[],
        Some(&standalone_facts),
        WidthCoverage::GuardedAlternatives,
        ctx,
    )
}

fn propose_scan_frontier_with_dims_and_facts(
    scan: &ScheduledScan,
    w_dim: Option<&SymExpr>,
    visits: &ScanVisitProfile,
    outer_parallel_extents: &[SymExpr],
    fission_facts: Option<&MatrixWyFissionFacts>,
    coverage: WidthCoverage,
    ctx: &ProviderPlanContext<'_>,
) -> Result<FeasibleFrontier, String> {
    let device = ctx.device;
    device.validate().map_err(|e| e.to_string())?;
    let avail_smem = crate::physics::device_avail_smem_per_cta(device);

    let owner_origin = format!("scan_wy:{:?}", scan.domain);
    let steps_extent = scan_steps_extent(&scan.iter_domain, ctx.val_equiv);
    let width = w_dim.map_or_else(Extent::unbounded, |expr| {
        Extent::from_sym_expr(expr, ctx.val_equiv)
    }).probe(None);
    let outer_extents = head_batch_extents(outer_parallel_extents, ctx.val_equiv);
    let (steps, batch_probe, served_segments): (ExtentProbe, ExtentProbe, Option<&[u64]>) =
        match visits {
            ScanVisitProfile::Unbound => (
                steps_extent.probe(None),
                outer_extents[1].probe(None),
                None,
            ),
            ScanVisitProfile::Uniform(len) => {
                if !steps_extent.contains(*len) {
                    return Err(format!(
                        "{owner_origin}: served uniform step count {len} is outside proven step domain {steps_extent:?}"
                    ));
                }
                (
                    steps_extent.probe(Some(*len)),
                    outer_extents[1].probe(None),
                    None,
                )
            }
            ScanVisitProfile::PerSegment(lens) => {
                if lens.is_empty() {
                    return Err(format!(
                        "{owner_origin}: served PerSegment visit profile must be non-empty"
                    ));
                }
                let batch_len = lens.len() as u64;
                if !outer_extents[1].contains(batch_len) {
                    return Err(format!(
                        "{owner_origin}: served PerSegment batch count {batch_len} is outside proven batch domain {:?}",
                        outer_extents[1]
                    ));
                }
                for (idx, &len) in lens.iter().enumerate() {
                    if !steps_extent.contains(len) {
                        return Err(format!(
                            "{owner_origin}: served PerSegment[{idx}] length {len} is outside proven step domain {steps_extent:?}"
                        ));
                    }
                }
                let max_len = lens.iter().copied().max().unwrap_or(0);
                (
                    steps_extent.probe(Some(max_len)),
                    outer_extents[1].probe(Some(batch_len)),
                    Some(lens.as_slice()),
                )
            }
        };
    let outer = [outer_extents[0].probe(None), batch_probe];
    let row = fission_facts
        .filter(|f| f.in_fissioned_rank1_stage || f.row.diagonal)
        .map(|f| &f.row);
    let axis = |e: &SymExpr| Extent::from_sym_expr(e, ctx.val_equiv).probe(None);
    let keys = row.map_or(width, |r| axis(&r.keys));
    let values = row.map_or(width, |r| axis(&r.values));
    // Taped scans carry explicit state publication traffic + unique-owner guard
    // synchronization on every candidate spec; only genuinely unbound dimensions
    // remain unpriced (`SYMBOLIC_DOMAIN`).
    let priced = row.is_some()
        && [steps, keys, values, outer[0], outer[1]].iter().all(|p| p.priced().is_some());
    let taped_publication = row.filter(|r| r.taped).map(|r| {
        let state_slice_elems = if r.diagonal {
            keys.point().saturating_add(values.point()).saturating_add(1)
        } else {
            keys.point().saturating_mul(values.point())
        };
        let state_slice_bytes = state_slice_elems
            .saturating_mul(u64::from(super::contract_map::dtype_bytes(r.dtype)));
        let (eff_steps, eff_batch) = match served_segments {
            Some(lens) => (lens.iter().copied().sum(), 1u64),
            None => (steps.point(), outer[1].point()),
        };
        crate::planner::InstructionDemand::scan_wy_taped_publication(
            eff_steps,
            outer[0].point(),
            eff_batch,
            state_slice_bytes,
        )
    });
    let w_bound = width.extent();
    let static_w = w_bound.exact();
    let static_empty = steps_extent.upper() == Some(0);
    let w_est = width.point();
    let seq_len_est = steps.point();
    let outer_head_batch_est = outer.map(|axis| axis.point());

    let mut rejected_reasons: Vec<String> = Vec::new();
    let mut solved_candidates: Vec<SolvedScanCandidate> = Vec::new();

    // Always build the guaranteed unbounded token-by-token fallback candidate.
    let mut fallback = build_token_by_token_fallback(
        row,
        keys.extent(),
        keys.point(),
        values.point(),
        scan.exact_required || ctx.exact_precision,
        static_empty,
        seq_len_est,
        served_segments,
        outer_head_batch_est,
        &owner_origin,
        ctx,
    )?;
    if let Some((tape_instr, tape_store_bytes)) = taped_publication {
        fallback.alternative.physical_spec.global_bytes = fallback
            .alternative
            .physical_spec
            .global_bytes
            .saturating_add(tape_store_bytes);
        fallback.alternative.physical_spec.instruction_demand = fallback
            .alternative
            .physical_spec
            .instruction_demand
            .combine(tape_instr);
    }
    solved_candidates.push(fallback);

    match check_matrix_wy_eligibility_with_facts(scan, fission_facts, ctx) {
        Err(reason) => {
            rejected_reasons.push(format!("matrix_wy: {reason}"));
        }
        Ok(()) => {
            let w_dim_simplified = w_dim.expect("eligible scan has physical width").simplify();

            // Unified candidate sweep over all legal (chunk_c, bv, w_cap, block_threads)
            // tiles without arbitrary length or regime feasibility cuts; physical pricing
            // selects between single-token (C=1) and chunked (C=4..32) realizations
            // using their real multi-chunk traffic and barrier demand.
            let w_caps: &[u32] = &[128, 64];
            let chunk_cs: &[u32] = &[32, 16, 8, 4, 1];
            let chunked_bvs: &[u32] = &[32, 16, 8];
            let high_sm_gpu = device.hierarchy().execution_domain_ids.len() >= 100;

            for sg in device.capabilities().subgroup.full_widths() {
                let max_threads_per_cta = super::whole_subgroups_per_cta(device, sg) * sg;
                for &w_cap in w_caps {
                    let width_guard = CandidateEligibility {
                        max_extent: Some(u64::from(w_cap)),
                        ..CandidateEligibility::generic()
                    };
                    let eligible = match coverage {
                        WidthCoverage::WholeDomain => {
                            w_bound.lower() >= width_guard.min_extent && w_bound.upper().is_some_and(|hi| hi <= u64::from(w_cap))
                        }
                        WidthCoverage::GuardedAlternatives => w_bound.overlaps_eligibility(&width_guard),
                    };
                    if !eligible {
                        rejected_reasons.push(format!(
                            "matrix_wy_w{w_cap}: width cap {w_cap} does not cover the requested domain in {w_bound:?}"
                        ));
                        continue;
                    }
                    let full_w_threads = w_cap.div_ceil(sg).saturating_mul(sg);
                    let mut thread_candidates: Vec<u32> = Vec::with_capacity(3);
                    if sg > 0 && sg <= max_threads_per_cta {
                        thread_candidates.push(sg);
                    }
                    if full_w_threads > 0
                        && full_w_threads <= max_threads_per_cta
                        && !thread_candidates.contains(&full_w_threads)
                    {
                        thread_candidates.push(full_w_threads);
                    }
                    let double_w_threads = full_w_threads.saturating_mul(2);
                    if double_w_threads > 0
                        && double_w_threads <= max_threads_per_cta
                        && !thread_candidates.contains(&double_w_threads)
                    {
                        thread_candidates.push(double_w_threads);
                    }
                    if thread_candidates.is_empty() {
                        rejected_reasons.push(format!(
                            "matrix_wy_w{w_cap}: block_threads ({full_w_threads}) exceeds max_threads_per_cta ({max_threads_per_cta})"
                        ));
                        continue;
                    }

                    let has_nonzero_mma_work = w_est > 0
                        && outer_head_batch_est[0] > 0
                        && match served_segments {
                            Some(lens) => lens.iter().copied().sum::<u64>() > 0,
                            None => seq_len_est > 0 && outer_head_batch_est[1] > 0,
                        };

                    for &chunk_c in chunk_cs {
                        // Single-token decode (`C=1`) explores `BV` up to `w_cap`
                        // (e.g. `BV=W` on Metal 20-core Apple9/Apple10) and `BV=4` on
                        // wide-SM GPUs (>= 100 SMs such as RTX 5090 sm_120).
                        let decode_bvs: Vec<u32> = if chunk_c == 1 {
                            let mut v = vec![128, 64, 32, 16, 8];
                            if high_sm_gpu {
                                v.push(4);
                            }
                            v.into_iter().filter(|&b| b <= w_cap).collect()
                        } else {
                            chunked_bvs.to_vec()
                        };
                        for &block_threads in &thread_candidates {
                            // Keep 2*W threads strictly for wide-BV (`>= 64`) decode tiles
                            // where extra warps halve per-thread `s_reg` pressure.
                            if block_threads == double_w_threads && chunk_c != 1 {
                                continue;
                            }
                            for &bv in &decode_bvs {
                                if block_threads == double_w_threads && bv < 64 {
                                    continue;
                                }
                                let cfg = MatrixWyTileConfig {
                                    chunk_c,
                                    bv,
                                    w_cap,
                                    block_threads,
                                    subgroup_width: sg,
                                };

                                // Collect execution modes: always the zero-barrier warp-disjoint
                                // FP32 SIMT path, plus natively lowerable hardware MMA/NAX atoms
                                // when work is non-empty and `chunk_c > 1`.
                                // Precision guard: `K_c`/`Q_c` are FP32 normalized vectors; whenever
                                // an eligible 10-bit `F16` atom exists at this tile shape, exclude
                                // 7-bit `BF16` atoms so BF16 never wins an equal-cost tie-break
                                // and degrades recurrent KL divergence across 24 layers.
                                let mut mode_variants: Vec<(
                                    Option<seismic_operand::MatrixAtomSpec>,
                                    Option<usize>,
                                    Option<DType>,
                                )> = vec![(None, None, None)];
                                if has_nonzero_mma_work && chunk_c > 1 {
                                    let eligible_atoms: Vec<(usize, &seismic_operand::MatrixAtomSpec, DType)> =
                                        device
                                            .capabilities()
                                            .matrix_atoms
                                            .iter()
                                            .enumerate()
                                            .filter_map(|(atom_idx, atom)| {
                                                wy_eligible_mma_atom(
                                                    device,
                                                    atom,
                                                    sg,
                                                    block_threads,
                                                    chunk_c,
                                                    w_cap,
                                                )
                                                .map(|stage_dt| (atom_idx, atom, stage_dt))
                                            })
                                            .collect();
                                    let has_f16_atom =
                                        eligible_atoms.iter().any(|&(_, _, dt)| dt == DType::F16);
                                    let mut seen_mma_keys = std::collections::BTreeSet::new();
                                    for (atom_idx, atom, stage_dt) in eligible_atoms {
                                        if has_f16_atom && stage_dt == DType::BF16 {
                                            continue;
                                        }
                                        let dedup_key = (
                                            atom.m,
                                            atom.n,
                                            atom.k,
                                            atom.a,
                                            atom.scope,
                                            atom.layout,
                                        );
                                        if seen_mma_keys.insert(dedup_key) {
                                            mode_variants.push((
                                                Some(atom.clone()),
                                                Some(atom_idx),
                                                Some(stage_dt),
                                            ));
                                        }
                                    }
                                }

                                for (mma_atom, mma_atom_index, stage_dtype) in mode_variants {
                                    let reqs = build_matrix_wy_local_temps_with_stage(
                                        &cfg,
                                        stage_dtype,
                                        &owner_origin,
                                    );

                                    let solved = match solve_launch_local_layout(
                                        &reqs,
                                        avail_smem,
                                        &|_| None,
                                    ) {
                                        Ok(s) => s,
                                        Err(e) => {
                                            let label = if let Some(atom) = &mma_atom {
                                                format!(
                                                    "{}_mma_{}x{}x{}",
                                                    cfg.variant_id(),
                                                    atom.m,
                                                    atom.n,
                                                    atom.k
                                                )
                                            } else {
                                                cfg.variant_id()
                                            };
                                            rejected_reasons
                                                .push(format!("{label}: smem layout failed: {e}"));
                                            continue;
                                        }
                                    };

                                    let (phase_plan, phase_fences) =
                                        build_matrix_wy_phase_plan_with_mma(
                                            &cfg,
                                            mma_atom,
                                            mma_atom_index,
                                            stage_dtype,
                                            &solved.layout,
                                            &solved.derived_fences,
                                        );

                                    let eligibility = width_guard.clone();

                                    let mut obligations = solved.proof_obligations;
                                    if static_w.is_none() {
                                        obligations.push(ProofObligation::ExtentAtMost {
                                            origin: owner_origin.clone(),
                                            expr: w_dim_simplified.clone(),
                                            max_cap: u64::from(w_cap),
                                        });
                                    }

                                    // Dynamic candidates are conditional on W <= w_cap.
                                    let mut spec = match served_segments {
                                        Some(lens) => phase_plan.launch_spec_for_segments(
                                            w_est,
                                            lens,
                                            outer_head_batch_est[0],
                                        )?,
                                        None => phase_plan.launch_spec(
                                            w_est,
                                            seq_len_est,
                                            outer_head_batch_est,
                                        )?,
                                    };
                                    if let Some((tape_instr, tape_store_bytes)) = taped_publication
                                    {
                                        spec.global_bytes =
                                            spec.global_bytes.saturating_add(tape_store_bytes);
                                        spec.instruction_demand =
                                            spec.instruction_demand.combine(tape_instr);
                                    }

                                    solved_candidates.push(SolvedScanCandidate {
                                        alternative: ExecutableAlternative {
                                            payload: TypedOpExecutionPayload::ScanWy(
                                                ScanWyPayload::MatrixChunkedWy(Box::new(
                                                    phase_plan,
                                                )),
                                            ),
                                            diagnostic_label: "scan_matrix_chunked_wy",
                                            phases: vec![
                                                ExecutionPhaseSpec::single_launch(
                                                    0,
                                                    "wy_stage_chunk",
                                                ),
                                                ExecutionPhaseSpec::single_launch(
                                                    1,
                                                    "wy_decay_m_w",
                                                ),
                                                ExecutionPhaseSpec::single_launch(2, "wy_solve_u"),
                                                ExecutionPhaseSpec::single_launch(3, "wy_emit_y"),
                                                ExecutionPhaseSpec::single_launch(
                                                    4,
                                                    "wy_state_update",
                                                ),
                                            ],
                                            selected_planes: Vec::new(),
                                            local_temps: reqs,
                                            eligibility,
                                            proof_obligations: dedup_obligations(obligations),
                                            bind_requirements: Vec::new(),
                                            physical_spec: spec,
                                        },
                                        local_layout: solved.layout,
                                        derived_fences: phase_fences,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut frontier_candidates: Vec<FrontierAlternative> =
        Vec::with_capacity(solved_candidates.len());
    for cand in solved_candidates {
        let is_token_fallback = matches!(
            cand.alternative.payload,
            TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken { .. })
        );
        let score = if priced {
            score_alternative_locally(&cand.alternative, device)
        } else {
            Ok(f64::INFINITY)
        };
        match score {
            Ok(local_cost_ns) => {
                let continuation = ContinuationSignature::global_row_major(
                    None,
                    16,
                    &cand.alternative.eligibility,
                );
                let effects = EffectBarrierContract::from_fences(
                    &cand.derived_fences,
                    is_token_fallback && (ctx.exact_precision || scan.exact_required),
                    false,
                );
                frontier_candidates.push(FrontierAlternative::new(
                    cand.alternative,
                    cand.local_layout,
                    cand.derived_fences,
                    continuation,
                    effects,
                    local_cost_ns,
                ));
            }
            Err(err) => {
                rejected_reasons.push(format!("{}: {err}", cand.alternative.physical_spec.id));
            }
        }
    }

    if priced {
        FeasibleFrontier::from_candidates(frontier_candidates, rejected_reasons)
    } else {
        FeasibleFrontier::unpriced(frontier_candidates, rejected_reasons,
            format!("{owner_origin} unresolved scan domain: steps={steps:?} width={width:?} outer={outer:?}"))
    }
}

/// Physical configuration for the single-pass fused decode token scan
/// (`delta[src] -> delta[dst]` direct state update with inline `l2_norm` /
/// `g, beta` prep and optional fused `RMSNorm + SiLU` output).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FusedDecodeTokenScanConfig {
    pub bv: u32,
    pub w_cap: u32,
    pub block_threads: u32,
    pub subgroup_width: u32,
    /// When true (`bv == w_cap`, e.g. Apple9/Apple10 Metal), fuses the trailing
    /// `RMSNorm(y) * gate(z) -> out` directly into the recurrence kernel so the
    /// entire `gated_delta` layer runs in **2 launches** (`conv1d` + `FusedDecodeTokenScan`).
    /// When false (e.g. CUDA `sm_120` with `bv = 4/8`), writes L2-resident `y[M, NV, W]`
    /// for a tiny `[NV, B]` output norm launch (**3 launches/layer**).
    pub fuse_output_norm: bool,
}

impl FusedDecodeTokenScanConfig {
    pub fn variant_id(&self) -> String {
        format!(
            "fused_decode_token_scan_bv{}_w{}_t{}_sg{}{}",
            self.bv,
            self.w_cap,
            self.block_threads,
            self.subgroup_width,
            if self.fuse_output_norm { "_fused_out" } else { "" }
        )
    }

    pub fn num_subgroups(&self) -> u32 {
        self.block_threads
            .div_ceil(self.subgroup_width.max(1))
            .max(1)
    }

    pub fn cols_per_lane(&self) -> u32 {
        self.w_cap.div_ceil(self.subgroup_width.max(1)).max(1)
    }

    /// Total GPU launches for the recurrence + output-norm stages of `gated_delta`
    /// (excluding `conv1d + window` Launch 0): `1` when `fuse_output_norm` (2/layer),
    /// `2` when split output norm (3/layer).
    pub fn recurrence_launch_count(&self) -> u32 {
        if self.fuse_output_norm { 1 } else { 2 }
    }
}

/// Physically priced `FusedDecodeTokenScan` candidate ready for `DevicePhysics`
/// evaluation or `ScanWyPayload::FusedDecodeTokenScan` integration.
#[derive(Clone, Debug)]
pub struct FusedDecodeTokenScanCandidate {
    pub config: FusedDecodeTokenScanConfig,
    pub local_layout: LaunchLocalSmemLayout,
    pub derived_fences: Vec<DerivedFence>,
    pub physical_spec: PhysicalCandidateSpec,
}

/// Propose physically priced [`FusedDecodeTokenScanCandidate`]s for single-token
/// decode (`M = 1`) on `device` at `(width, heads, batch)` (`[NV, B]`).
///
/// Exact physical accounting:
/// - **State DRAM floor**: `1R (delta[src]) + 1W (delta[dst]) = 2 * W * W * 4 B/head`
///   (`4.0 MiB/layer` at `NV = 32, W = 128`, eliminating `192 MiB/step` of `pool.state_tid` bounce!).
/// - **Zero intermediate operand DRAM**: `q/k` L2-norm and `g/beta` run inline on
///   L2-resident `convolved` + `projection` (no global `q_buf/k_buf/v_buf/d_buf/b_buf`).
/// - **Metal (Apple9/Apple10)**: admits `BV = W` with `fuse_output_norm = true`
///   (`1` recurrence+output launch -> `2` launches/layer total).
/// - **CUDA (`sm_120`)**: admits `BV = 4, 8, 16, 32` with `fuse_output_norm = false`
///   (saturates 170 SMs -> `3` launches/layer total).
pub fn propose_fused_decode_token_scan_candidates(
    device: &seismic_operand::DeviceSpec,
    width: u64,
    heads: u64,
    batch: u64,
) -> Result<Vec<FusedDecodeTokenScanCandidate>, String> {
    device.validate().map_err(|e| e.to_string())?;
    let avail_smem = crate::physics::device_avail_smem_per_cta(device);
    let w_cap = if width <= 64 {
        64u32
    } else if width <= 128 {
        128u32
    } else {
        return Err(format!(
            "FusedDecodeTokenScan requires width <= 128, got {width}"
        ));
    };
    let is_metal = matches!(
        device.dialect_floor(),
        seismic_operand::DialectVersionFloor::MetalMsl { .. }
    );
    let bvs: Vec<u32> = [w_cap, 64, 32, 16, 8, 4]
        .into_iter()
        .filter(|&b| b <= w_cap)
        .collect();
    let mut out = Vec::new();
    for sg in device.capabilities().subgroup.full_widths() {
        let max_threads = super::whole_subgroups_per_cta(device, sg) * sg;
        if sg == 0 || max_threads < sg {
            continue;
        }
        for &bv in &bvs {
            let desired_threads = if bv >= 64 {
                (2 * w_cap).min(max_threads)
            } else {
                w_cap.min(max_threads)
            };
            let block_threads = (desired_threads / sg).max(1) * sg;
            let fuse_modes: &[bool] = if bv == w_cap {
                if is_metal { &[true, false] } else { &[false, true] }
            } else {
                &[false]
            };
            for &fuse_output_norm in fuse_modes {
                let cfg = FusedDecodeTokenScanConfig {
                    bv,
                    w_cap,
                    block_threads,
                    subgroup_width: sg,
                    fuse_output_norm,
                };
                // Fused single-token streaming uses 0 SMEM when `!fuse_output_norm`
                // and only `W * 4 + num_subgroups * 4` bytes of SMEM for the
                // cross-warp RMSNorm sum when `fuse_output_norm` is true!
                let mut reqs = vec![LocalTempRequest {
                    id: REG_ID_S_STATE.to_string(),
                    owner_origin: "fused_decode_token_scan".to_string(),
                    scope: ValueReplicationScope::Lane,
                    elem_bytes: 4,
                    extents: vec![SymExpr::Const(i64::from(cfg.cols_per_lane()))],
                    align_bytes: 4,
                    live_interval: (0, 1),
                    participant: ParticipantKind::LaneSsa,
                    phase_deps: vec![],
                }];
                if fuse_output_norm {
                    reqs.push(LocalTempRequest {
                        id: "y_norm_buf".to_string(),
                        owner_origin: "fused_decode_token_scan".to_string(),
                        scope: ValueReplicationScope::Cta,
                        elem_bytes: 4,
                        extents: vec![SymExpr::Const(i64::from(w_cap))],
                        align_bytes: 16,
                        live_interval: (0, 1),
                        participant: ParticipantKind::CrossLaneCollective,
                        phase_deps: vec![],
                    });
                    reqs.push(LocalTempRequest {
                        id: "rms_partials".to_string(),
                        owner_origin: "fused_decode_token_scan".to_string(),
                        scope: ValueReplicationScope::Cta,
                        elem_bytes: 4,
                        extents: vec![SymExpr::Const(i64::from(cfg.num_subgroups()))],
                        align_bytes: 16,
                        live_interval: (0, 1),
                        participant: ParticipantKind::CrossLaneCollective,
                        phase_deps: vec![],
                    });
                }
                let Ok(solved) = solve_launch_local_layout(&reqs, avail_smem, &|_| None) else {
                    continue;
                };
                let tiles = width.div_ceil(u64::from(bv));
                let instances = heads.saturating_mul(batch);
                // Exact physical floor: 1R + 1W of FP32 state [W, W] + 1R convolved (q,k,v) + 1W out.
                let state_bytes = instances.saturating_mul(2 * width * width * 4);
                let io_bytes = instances.saturating_mul((4 * width + 4) * 4);
                let global_bytes = state_bytes.saturating_add(io_bytes);
                let repeated_read_bytes = instances
                    .saturating_mul(tiles.saturating_sub(1))
                    .saturating_mul((2 * width + 4) * 4);
                let k_span = u64::from(sg) * u64::from(cfg.cols_per_lane());
                let shfl_ops = u64::from(sg) * u64::from(sg.ilog2());
                let norm_ops = if fuse_output_norm { 6 * width } else { 0 };
                let total_flops = instances as f64
                    * (width as f64 * (8 * k_span + 2 * shfl_ops + 2) as f64 + norm_ops as f64);
                let dynamic_barriers_per_cta = if fuse_output_norm {
                    crate::planner::EventDemand::Exact(1)
                } else {
                    crate::planner::EventDemand::Exact(0)
                };
                let wg_bytes = if fuse_output_norm {
                    instances.saturating_mul((width + u64::from(cfg.num_subgroups())) * 4)
                } else {
                    0
                };
                let physical_spec = PhysicalCandidateSpec {
                    id: cfg.variant_id(),
                    block_threads,
                    subgroup_width: sg,
                    estimated_grid: [tiles, heads, batch],
                    smem_bytes: solved.layout.total_smem_bytes,
                    regs_per_thread: cfg.cols_per_lane() * 3 + 20,
                    union_tax_extra_regs: 0,
                    compute: crate::planner::ComputeDemand::vector_fp32(total_flops),
                    link_us: 0.0,
                    global_bytes,
                    repeated_read_bytes,
                    instruction_demand: Default::default(),
                    l2_bytes: 0,
                    workgroup_traffic: Some(WorkgroupTraffic::Launch {
                        read_bytes: wg_bytes,
                        write_bytes: wg_bytes,
                    }),
                    dynamic_barriers_per_cta,
                    launch_count: cfg.recurrence_launch_count(),
                };
                let mut derived_fences = solved.derived_fences;
                if fuse_output_norm
                    && !derived_fences
                        .iter()
                        .any(|f| f.after_phase == 0 && f.before_phase == 1)
                {
                    derived_fences.push(DerivedFence {
                        after_phase: 0,
                        before_phase: 1,
                        scope: DerivedFenceScope::Threadgroup,
                        reason: "fused_decode_rms_norm_stage_to_reduce".to_string(),
                    });
                }
                out.push(FusedDecodeTokenScanCandidate {
                    config: cfg,
                    local_layout: solved.layout,
                    derived_fences,
                    physical_spec,
                });
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::precision::ObservableTarget;
    use seismic_loop_ir::compute::TapeOutputDesc;
    use seismic_loop_ir::{AxisId, PureExpr, TensorId, ValId, WorkDomainId};

    fn make_rank1_stmt(
        key_dim: SymExpr,
        value_dim: SymExpr,
        state_dtype: DType,
    ) -> Statement {
        Statement::Scan {
            domain: WorkDomainId(1),
            iter_domain: IterationDomain::Range {
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(64),
                step: SymExpr::Const(1),
            },
            law: RecurrenceLaw::Rank1Affine {
                key_dim,
                value_dim,
                state_dtype,
                per_channel_decay: false,
                q: TensorId(1),
                k: TensorId(2),
                v: TensorId(3),
                decay: TensorId(4),
                beta: TensorId(5),
            },
            segment_reset: None,
            state_in: vec![],
            state_out: vec![],
            tape_outputs: vec![TapeOutputDesc {
                tensor: TensorId(6),
                indices: vec![PureExpr::Axis(AxisId(0))],
                dtype: DType::F32,
                precision_target: Some(ObservableTarget::result(0)),
            }],
            checkpoints: vec![],
            exact_floor: false,
            state_precision_target: Some(ObservableTarget::result(0)),
        }
    }

    fn rank1_scan_fixture(
        max_threads_per_cta: u32,
        dialect: seismic_operand::DialectVersionFloor,
    ) -> (ScheduledScan, seismic_operand::DeviceSpec) {
        let scan = ScheduledScan {
            domain: WorkDomainId(1),
            iter_domain: IterationDomain::Range {
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(64),
                step: SymExpr::Const(1),
            },
            kind: ScanScheduleKind::WyChunkedScan {
                law_kind: WyLawKind::ScalarDecayRank1Affine,
                has_segment_reset: false,
                tape_outputs: vec![TapeOutputDesc {
                    tensor: TensorId(6),
                    indices: vec![PureExpr::Axis(AxisId(0))],
                    dtype: DType::F32,
                    precision_target: Some(ObservableTarget::result(0)),
                }],
                checkpoints: vec![],
            },
            exact_required: false,
        };
        let device = seismic_operand::DeviceSpec::try_new(
            seismic_operand::PhysicalIdentity::Uuid([0x86; 16]),
            seismic_operand::DeviceCapabilities {
                subgroup: seismic_operand::SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: seismic_operand::SubgroupOps::FULL,
                matrix_atoms: Vec::new(),
                packed_dots: Vec::new(),
                storage: seismic_operand::StorageCapabilities::default(),
                float_controls: Default::default(),
                execution_mode_edges: Vec::new(),
            },
            seismic_operand::HardExecutionLimits {
                max_threads_per_cta,
                max_local_size: [max_threads_per_cta, max_threads_per_cta, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 64 * 1024,
                max_static_smem_bytes_per_cta: 64 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            },
            dialect,
            seismic_operand::OnChipHierarchySpec::default(),
        )
        .unwrap();
        (scan, device)
    }

    #[test]
    fn scan_partition_requires_width_coverage_before_committing_a_single_winner() {
        let (scan, device) = rank1_scan_fixture(
            1024,
            seismic_operand::DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
        );
        let op = ScheduledOpKind::Scan(scan);
        let w = SymExpr::Param(ValId(25));
        let stmt = make_rank1_stmt(w.clone(), w.clone(), DType::F32);
        for upper in [None, Some(64), Some(128), Some(129)] {
            let mut facts = crate::planning::region_compose::ValEquiv::default();
            facts.record_bounds(ValId(25), Some(1), upper);
            let ctx = ProviderPlanContext {
                device: &device,
                val_equiv: &facts,
                is_prefill: true,
                exact_precision: false,
            };
            let frontier = propose_scan_frontier_for_stmt_with_fission(
                &op, &stmt, true, &[SymExpr::Const(32)], &ctx,
            ).unwrap();
            let mut token = false;
            let mut chunked = false;
            for record in frontier.entries() {
                let alt = &record.alternative;
                match &alt.payload {
                    TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken { .. }) => token = true,
                    TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(_)) => {
                        chunked = true;
                        assert!(alt.proof_obligations.iter().any(|ob| matches!(
                            ob, ProofObligation::ExtentAtMost { expr, max_cap, .. }
                            if expr == &w && upper.is_some_and(|hi| hi <= *max_cap)
                        )));
                    }
                    _ => unreachable!(),
                }
            }
            assert!(token);
            assert_eq!(chunked, upper.is_some_and(|hi| hi <= 128));
        }
    }

    #[test]
    fn vulkan_scan_frontier_respects_the_device_limit_and_precision() {
        let sq = make_rank1_stmt(SymExpr::Const(128), SymExpr::Const(128), DType::F32);
        let val_equiv = crate::planning::region_compose::ValEquiv::default();
        for limit in [64, 80, 128, 256] {
            let (scan, device) = rank1_scan_fixture(
                limit,
                seismic_operand::DialectVersionFloor::VulkanSpirv {
                    api_major: 1,
                    api_minor: 3,
                    spirv_major: 1,
                    spirv_minor: 6,
                },
            );
            let op = ScheduledOpKind::Scan(scan);
            for exact_precision in [false, true] {
                let ctx = ProviderPlanContext {
                    device: &device,
                    val_equiv: &val_equiv,
                    is_prefill: true,
                    exact_precision,
                };
                let frontier = propose_scan_frontier_for_stmt_with_fission(
                    &op, &sq, true, &[SymExpr::Const(32)], &ctx,
                ).unwrap();
                let mut sequential = false;
                let mut chunked = false;
                for record in frontier.entries() {
                    let launch = &record.alternative.physical_spec;
                    assert!(launch.block_threads <= limit);
                    assert_eq!(launch.block_threads % launch.subgroup_width, 0);
                    match &record.alternative.payload {
                        TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken {
                            block_threads, ..
                        }) => {
                            assert_eq!(*block_threads, launch.block_threads);
                            sequential = true;
                        }
                        TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(plan)) => {
                            assert_eq!(plan.tile.block_threads, launch.block_threads);
                            chunked = true;
                        }
                        _ => panic!("scan provider returned a different operation"),
                    }
                }
                assert!(sequential, "missing ordered scan on {limit}-thread Vulkan target");
                assert_eq!(chunked, !exact_precision, "Vulkan thread limit {limit}");
            }
        }
    }

    #[test]
    fn token_rows_price_real_owners_and_only_cross_the_state_boundary_once() {
        let (scan, device) = rank1_scan_fixture(
            1024,
            seismic_operand::DialectVersionFloor::CudaPtx {
                sm_arch: 86, ptx_major: 8, ptx_minor: 0,
            },
        );
        let ctx = ProviderPlanContext {
            device: &device,
            val_equiv: &Default::default(),
            is_prefill: false,
            exact_precision: false,
        };
        let mut stmt = make_rank1_stmt(SymExpr::Const(128), SymExpr::Const(96), DType::F32);
        let op = ScheduledOpKind::Scan(scan);
        let check = |stmt: &Statement| {
            let frontier = propose_scan_frontier_for_stmt_with_fission(
                &op, stmt, true, &[SymExpr::Const(2), SymExpr::Const(16)], &ctx,
            ).unwrap();
            let spec = frontier.entries().next().unwrap().alternative.physical_spec.clone();
            assert_eq!(spec.estimated_grid, [3072, 1, 1]);
            assert_eq!(spec.block_threads, 128);
            spec
        };
        if let Statement::Scan { state_in, .. } = &mut stmt {
            state_in.push(seismic_loop_ir::RegionValue::Tensor(TensorId(11)));
        }
        let full = check(&stmt);
        assert_eq!(full.instruction_demand.cta_folds, 2 * 64 * 3072);
        assert_eq!(full.global_bytes, 32 * 4 * (2 * 128 * 96 + 64 * (2 * 128 + 2 * 96 + 2)));
        assert_eq!(full.total_flops(), 3072.0 * 64.0 * (8.0 * 128.0 + 2.0));
        if let Statement::Scan {
            law: RecurrenceLaw::Rank1Affine { q, k, beta, decay, .. }, tape_outputs, ..
        } = &mut stmt {
            *q = *k;
            *beta = *decay;
            tape_outputs.clear();
        }
        let replay = check(&stmt);
        assert_eq!(replay.instruction_demand.cta_folds, 0);
        assert_eq!(replay.global_bytes, 32 * 4 * (2 * 128 * 96 + 64 * (128 + 96 + 1)));
        assert_eq!(replay.repeated_read_bytes, 32 * 4 * 64 * 95 * 129);
        assert_eq!(replay.total_flops(), 3072.0 * 64.0 * 3.0 * 128.0);
        let io = 4 * 3072 * 128 * 65;
        assert_eq!(replay.workgroup_bytes(), Some((io, io)));
    }

    #[test]
    fn extract_fission_facts_enforces_square_f32_and_fission_stage() {
        let sq = make_rank1_stmt(SymExpr::Const(128), SymExpr::Const(128), DType::F32);
        let facts_fissioned = extract_matrix_wy_fission_facts(
            &sq,
            true,
            vec![SymExpr::Const(1), SymExpr::Const(32)],
        )
        .expect("Rank1Affine facts");
        assert!(facts_fissioned.eligible_square_f32_state);
        assert!(facts_fissioned.in_fissioned_rank1_stage);
        assert_eq!(facts_fissioned.w_dim, SymExpr::Const(128));
        assert_eq!(
            facts_fissioned.outer_parallel_extents,
            vec![SymExpr::Const(1), SymExpr::Const(32)]
        );

        let non_sq = make_rank1_stmt(SymExpr::Const(64), SymExpr::Const(128), DType::F32);
        let facts_non_sq =
            extract_matrix_wy_fission_facts(&non_sq, true, vec![]).expect("non-square facts");
        assert!(!facts_non_sq.eligible_square_f32_state);

        let f16_state = make_rank1_stmt(SymExpr::Const(128), SymExpr::Const(128), DType::F16);
        let facts_f16 =
            extract_matrix_wy_fission_facts(&f16_state, true, vec![]).expect("f16 facts");
        assert!(!facts_f16.eligible_square_f32_state);

        // Fail-closed: absent facts MUST be rejected by check_matrix_wy_eligibility_with_facts.
        let (scan, device) = rank1_scan_fixture(
            1024,
            seismic_operand::DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
        );
        let val_equiv = crate::planning::region_compose::ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &device,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        assert!(check_matrix_wy_eligibility_with_facts(&scan, None, &ctx).is_err());
        let non_fissioned =
            extract_matrix_wy_fission_facts(&sq, false, vec![]).expect("non-fissioned facts");
        assert!(check_matrix_wy_eligibility_with_facts(&scan, Some(&non_fissioned), &ctx).is_err());

        // Outer head/batch count comes from enclosing ParFor extents (2 * 16 = 32), never literal 8.
        let op = ScheduledOpKind::Scan(scan);
        let frontier_32 = propose_scan_frontier_for_stmt_with_fission(
            &op,
            &sq,
            true,
            &[SymExpr::Const(2), SymExpr::Const(16)],
            &ctx,
        )
        .expect("fissioned square F32 scan frontier");
        let wy_entry = frontier_32
            .entries()
            .find(|e| {
                matches!(
                    &e.alternative.payload,
                    TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(cfg))
                        if !cfg.is_decode_token_scan()
                )
            })
            .expect("must propose multi-token MatrixChunkedWy");
        if let TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(cfg)) =
            &wy_entry.alternative.payload
        {
            assert_eq!(cfg.tile.subgroup_width, wy_entry.alternative.physical_spec.subgroup_width);
            assert_eq!(cfg.smem_bytes, wy_entry.local_layout.total_smem_bytes);
            assert!(wy_entry.derived_fences.iter().any(|edge|
                edge.after_phase == cfg.p_phase3ab_write && edge.before_phase == cfg.p_phase3ab_write));
            let expected_v_tiles = 128u64.div_ceil(u64::from(cfg.tile.bv));
            assert_eq!(
                wy_entry.alternative.physical_spec.estimated_grid,
                [expected_v_tiles, 16, 2]
            );
            assert_eq!(
                wy_entry.alternative.physical_spec,
                cfg.launch_spec(128, 64, [16, 2]).unwrap(),
            );
        }

        // Missing/wrong stmt kind must fail closed (invariant error, never fabricated ValId(0)).
        assert!(propose_scan_frontier_for_stmt(&op, None, &ctx).is_err());
    }

    #[test]
    fn matrix_wy_distinguishes_unknown_and_specialized_interval_lengths() {
        let mut facts = crate::planning::region_compose::ValEquiv::default();
        let range = IterationDomain::Range {
            axis: AxisId(0),
            start: SymExpr::Const(7),
            end: SymExpr::Param(ValId(3)),
            step: SymExpr::Const(1),
        };
        let ragged = IterationDomain::RaggedRange {
            axis: AxisId(0),
            start: PureExpr::Val(ValId(2)),
            end: PureExpr::Val(ValId(3)),
        };
        assert_eq!(scan_steps(&range, &facts), None);
        facts.record_known_const(ValId(3), 40);
        assert_eq!(scan_steps(&range, &facts), Some(33));
        assert_eq!(scan_steps(&ragged, &facts), None);
        facts.record_known_const(ValId(2), 40);
        assert_eq!(scan_steps(&ragged, &facts), Some(0));
    }

    #[test]
    fn matrix_wy_prices_all_value_tiles_and_the_short_final_chunk() {
        let cfg = MatrixWyTileConfig {
            chunk_c: 32, bv: 16, w_cap: 128, block_threads: 128, subgroup_width: 32,
        };
        let reqs = build_matrix_wy_local_temps(&cfg, "wy_accesses");
        let solved = solve_launch_local_layout(&reqs, 64 * 1024, &|_| None).unwrap();
        let (phases, _) = build_matrix_wy_phase_plan(&cfg, &solved.layout, &solved.derived_fences);
        let one = phases.launch_spec(128, 1, [1, 1]).unwrap();
        assert_eq!(one.global_bytes, 2 * 128 * 128 * 4 + 2056);
        assert_eq!(one.repeated_read_bytes, 7 * 258 * 4);
        assert_eq!(one.uncached_global_bytes(), 2 * 128 * 128 * 4 + 9280);
        assert_eq!(one.l2_bytes, 0);
        let single_tile = phases.launch_spec(16, 33, [1, 1]).unwrap();
        assert_eq!(single_tile.repeated_read_bytes, 0);

        // W=17 uses two CTAs, but the second emits just one output row.
        let tail = phases.launch_spec(17, 1, [1, 1]).unwrap();
        let reads_per_tile = 1 + (2 * 128 + 128 + 1) + (2 * 4 * 128) + (16 * 4) + (128 + 4 * (32 + 128) + 16 * 32);
        let writes_per_tile = 274 + 2 + 1 + 32 + 16;
        assert_eq!(tail.workgroup_bytes(), Some((
            4 * (2 * reads_per_tile + 17 * 4),
            4 * 2 * writes_per_tile,
        )));
        let full = phases.launch_spec(17, 32, [1, 1]).unwrap();
        let both = phases.launch_spec(17, 33, [3, 2]).unwrap();
        assert_eq!(both.estimated_grid, [2, 3, 2]);
        assert_eq!(both.total_flops(), 6.0 * (full.total_flops() + tail.total_flops()));
        let (r, w) = full.workgroup_bytes().unwrap();
        let (tr, tw) = tail.workgroup_bytes().unwrap();
        assert_eq!(both.workgroup_bytes(), Some((6 * (r + tr), 6 * (w + tw))));
        assert_eq!(both.global_bytes, 6 * (full.global_bytes + tail.global_bytes - 2 * 17 * 17 * 4));
        assert_eq!(both.dynamic_barriers_per_cta,
            full.dynamic_barriers_per_cta.combine(tail.dynamic_barriers_per_cta));
        assert!(phases.launch_spec(128, u64::MAX, [1, 1]).is_err());
    }

    #[test]
    fn build_matrix_wy_phase_plan_produces_consistent_phases_and_exact_barriers() {
        let cfg = MatrixWyTileConfig {
            chunk_c: 32,
            bv: 16,
            w_cap: 128,
            block_threads: 128,
            subgroup_width: 32,
        };
        let reqs = build_matrix_wy_local_temps(&cfg, "test_wy");
        let solved = solve_launch_local_layout(&reqs, 64 * 1024, &|_| None)
            .expect("matrix wy layout must fit 64 KiB");
        let (plan, fences) =
            build_matrix_wy_phase_plan(&cfg, &solved.layout, &solved.derived_fences);
        assert_eq!(plan.p_stage_d, 0);
        assert_eq!(plan.p_phase1a_read_d, 1);
        assert!(plan.reduce_phases.is_empty(), "warp-disjoint SIMT must emit 0 reduction phases");
        assert!(fences.len() > solved.derived_fences.len());

        // Zero-barrier warp-disjoint SIMT: 0 intra-phase reduction barriers (down from 4096);
        // only the 6 + d_c_has_alias stage handoff barriers remain per chunk.
        let stage = 6 + u64::from(plan.d_c_has_alias);
        assert_eq!(plan.dynamic_barriers_for_chunk(32), stage);
        assert_eq!(plan.dynamic_barriers_for_chunk(10), stage);
        assert_eq!(
            plan.dynamic_barriers_for_seq(42),
            crate::planner::EventDemand::Exact(2 * stage)
        );

        // Single-subgroup (num_subgroups == 1): identical 0 reduction barriers, stage barriers only.
        let cfg_1sg = MatrixWyTileConfig {
            chunk_c: 16,
            bv: 8,
            w_cap: 32,
            block_threads: 32,
            subgroup_width: 32,
        };
        let reqs = build_matrix_wy_local_temps(&cfg_1sg, "single_subgroup");
        let solved = solve_launch_local_layout(&reqs, 64 * 1024, &|_| None).unwrap();
        let (plan, _) = build_matrix_wy_phase_plan(&cfg_1sg, &solved.layout, &solved.derived_fences);
        assert!(plan.reduce_phases.is_empty());
        assert_eq!(plan.dynamic_barriers_for_chunk(16), 6 + u64::from(plan.d_c_has_alias));
    }

    #[test]
    fn matrix_wy_proposes_apple10_nax_c32_in_32k_and_cuda_sm120_mma_with_zero_reduce_barriers() {
        use seismic_operand::{
            DialectVersionFloor, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
            MatrixLayoutTransparency, MatrixScaleSupport,
        };

        let nax32_sg = MatrixAtomSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let nax32_tg4 = MatrixAtomSpec {
            scope: MatrixAtomScope::Threadgroup {
                simdgroups: std::num::NonZeroU8::new(4).unwrap(),
            },
            ..nax32_sg.clone()
        };
        // Invalid on Metal 4.0 (k=8 with OpaqueCooperative) -> must never be proposed.
        let invalid_m4_sg8 = MatrixAtomSpec {
            m: 8,
            n: 8,
            k: 8,
            ..nax32_sg.clone()
        };
        let apple10 = crate::test_devices::build_device_spec(crate::test_devices::TestDeviceParams {
            dialect_floor: DialectVersionFloor::MetalMsl {
                gpu_family: 10,
                msl_major: 4,
                msl_minor: 0,
            },
            matrix_atoms: vec![nax32_sg.clone(), nax32_tg4.clone(), invalid_m4_sg8.clone()],
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            subgroup_sizes: [32, 32],
            supports_shared_u16: true,
            ..Default::default()
        });

        let stmt = make_rank1_stmt(SymExpr::Const(128), SymExpr::Const(128), DType::F32);
        let sched = crate::planning::schedule_scan_for_device_spec(
            &stmt,
            &apple10,
            &seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
            &seismic_lang::program::ExactFloorSet::default(),
            &seismic_lang::precision::DeclaredProvenance::default(),
        )
        .unwrap();
        let val_equiv = crate::planning::ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &apple10,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let frontier = propose_scan_frontier_for_stmt_with_fission(
            &ScheduledOpKind::Scan(sched),
            &stmt,
            true,
            &[SymExpr::Const(1), SymExpr::Const(32)],
            &ctx,
        )
        .expect("Apple10 NAX frontier");

        let mut saw_nax_c32_sg = false;
        let mut saw_nax_c32_tg4 = false;
        for entry in frontier.entries() {
            let TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(plan)) =
                &entry.alternative.payload
            else {
                continue;
            };
            assert!(plan.reduce_phases.is_empty());
            assert!(entry.alternative.physical_spec.workgroup_traffic.is_some());
            assert!(entry.local_layout.total_smem_bytes <= 32 * 1024);
            assert_eq!(plan.smem_bytes, entry.local_layout.total_smem_bytes);
            if let Some(atom) = &plan.mma_atom {
                assert_ne!(*atom, invalid_m4_sg8, "invalid Metal 4.0 8x8x8 OpaqueCooperative must never be proposed");
                assert_eq!(plan.stage_dtype, Some(DType::F16));
                assert!(
                    !entry.alternative.physical_spec.compute.matrix_atoms().is_empty(),
                    "MMA candidate must declare matrix_atoms ComputeDemand"
                );
                assert!(plan.dynamic_barriers_for_chunk(32) <= 7);
                if plan.tile.chunk_c == 32 && plan.tile.bv == 16 && plan.tile.w_cap == 128 {
                    if *atom == nax32_sg {
                        saw_nax_c32_sg = true;
                    }
                    if *atom == nax32_tg4 {
                        saw_nax_c32_tg4 = true;
                    }
                }
            }
        }
        assert!(saw_nax_c32_sg, "Apple10 must unlock C=32, BV=16, W=128 NAX Subgroup in 32 KiB TGEM");
        assert!(saw_nax_c32_tg4, "Apple10 must unlock C=32, BV=16, W=128 NAX Threadgroup(4) in 32 KiB TGEM");

        // CUDA SM120 16x8x16 BF16->F32 must unlock C=32, BV=32, W=128 MMA with 0 reduction barriers.
        let cuda_bf16 = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MatrixElem::BF16,
            b: MatrixElem::BF16,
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
        let sm120 = crate::test_devices::build_device_spec(crate::test_devices::TestDeviceParams {
            dialect_floor: DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            matrix_atoms: vec![cuda_bf16.clone()],
            max_smem_bytes_per_cta: 100 * 1024,
            subgroup_sizes: [32, 32],
            supports_shared_u16: true,
            ..Default::default()
        });
        let sm120_sched = crate::planning::schedule_scan_for_device_spec(
            &stmt,
            &sm120,
            &seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
            &seismic_lang::program::ExactFloorSet::default(),
            &seismic_lang::precision::DeclaredProvenance::default(),
        )
        .unwrap();
        let sm120_ctx = ProviderPlanContext {
            device: &sm120,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let sm120_frontier = propose_scan_frontier_for_stmt_with_fission(
            &ScheduledOpKind::Scan(sm120_sched),
            &stmt,
            true,
            &[SymExpr::Const(1), SymExpr::Const(32)],
            &sm120_ctx,
        )
        .expect("SM120 MMA frontier");
        let has_sm120_bv32 = sm120_frontier.entries().any(|e| {
            matches!(
                &e.alternative.payload,
                TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(p))
                if p.tile.chunk_c == 32
                    && p.tile.bv == 32
                    && p.tile.w_cap == 128
                    && p.mma_atom.as_ref() == Some(&cuda_bf16)
                    && p.stage_dtype == Some(DType::BF16)
                    && p.dynamic_barriers_for_chunk(32) <= 7
                    && !e.alternative.physical_spec.compute.matrix_atoms().is_empty()
            )
        });
        assert!(has_sm120_bv32, "SM120 must propose C=32, BV=32, W=128 BF16 MMA candidate");

        // Served zero-step ragged scan on MMA device must omit MMA candidates so
        // emitted matrix_sites never mismatches empty 0-op ComputeDemand.
        let mut ragged_stmt = stmt.clone();
        if let Statement::Scan { iter_domain, .. } = &mut ragged_stmt {
            *iter_domain = IterationDomain::RaggedRange {
                axis: AxisId(0),
                start: PureExpr::Val(ValId(10)),
                end: PureExpr::Val(ValId(11)),
            };
        }
        let rag_sched = crate::planning::schedule_scan_for_device_spec(
            &ragged_stmt,
            &sm120,
            &seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
            &seismic_lang::program::ExactFloorSet::default(),
            &seismic_lang::precision::DeclaredProvenance::default(),
        )
        .unwrap();
        let rag_zero = propose_scan_frontier_for_stmt_with_visits(
            &ScheduledOpKind::Scan(rag_sched),
            &ragged_stmt,
            true,
            &[SymExpr::Const(1), SymExpr::Const(4)],
            &ScanVisitProfile::PerSegment(vec![0]),
            &sm120_ctx,
        )
        .expect("ragged zero-length frontier on SM120");
        for e in rag_zero.entries() {
            if let TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(p)) =
                &e.alternative.payload
            {
                assert!(p.mma_atom.is_none(), "zero-step served scan must not propose MMA atom");
                assert!(e.alternative.physical_spec.compute.matrix_atoms().is_empty());
            }
        }
    }

    #[test]
    fn phase2b_taped_scan_prices_publication_traffic_instead_of_unpriced() {
        let untaped_stmt = make_rank1_stmt(SymExpr::Const(64), SymExpr::Const(64), DType::F32);
        let mut taped_stmt = untaped_stmt.clone();
        if let Statement::Scan { tape_outputs, .. } = &mut taped_stmt {
            tape_outputs.push(TapeOutputDesc {
                tensor: TensorId(7),
                indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(1))],
                dtype: DType::F32,
                precision_target: Some(ObservableTarget::result(1)),
            });
        }
        let dev = crate::test_devices::build_device_spec(crate::test_devices::TestDeviceParams::default());
        let val_equiv = crate::planning::ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &dev,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let outer = vec![SymExpr::Const(4), SymExpr::Const(1)];
        let untaped_facts = extract_matrix_wy_fission_facts(&untaped_stmt, true, outer.clone()).unwrap();
        let taped_facts = extract_matrix_wy_fission_facts(&taped_stmt, true, outer.clone()).unwrap();
        assert!(!untaped_facts.row.taped);
        assert!(taped_facts.row.taped);

        let mk_op = |s: &Statement| {
            let sched = crate::planning::schedule_scan_for_device_spec(
                s,
                &dev,
                &seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
                &seismic_lang::program::ExactFloorSet::default(),
                &seismic_lang::precision::DeclaredProvenance::default(),
            )
            .unwrap();
            ScheduledOpKind::Scan(sched)
        };
        let f_untaped = propose_scan_frontier_for_stmt_with_fission(
            &mk_op(&untaped_stmt),
            &untaped_stmt,
            true,
            &outer,
            &ctx,
        )
        .unwrap();
        let f_taped = propose_scan_frontier_for_stmt_with_fission(
            &mk_op(&taped_stmt),
            &taped_stmt,
            true,
            &outer,
            &ctx,
        )
        .unwrap();
        assert!(
            f_untaped.cuts.is_empty(),
            "untaped scan must be priced without provider cuts, got {:?}",
            f_untaped.cuts
        );
        assert!(
            f_taped.cuts.is_empty(),
            "taped scan with bound dims MUST be priced with explicit tape publication traffic (F3), got {:?}",
            f_taped.cuts
        );
        let untaped_fallback = f_untaped
            .entries()
            .find(|e| {
                matches!(
                    e.alternative.payload,
                    TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken { .. })
                )
            })
            .expect("untaped token-by-token scan candidate");
        let taped_first = f_taped.entries().next().expect("taped scan candidate");
        assert!(
            !taped_first
                .alternative
                .physical_spec
                .instruction_demand
                .unresolved
                .contains(crate::planner::MissingServiceRates::SYMBOLIC_DOMAIN),
            "taped scan must not be marked SYMBOLIC_DOMAIN"
        );
        let untaped_bytes = untaped_fallback.alternative.physical_spec.global_bytes;
        let taped_bytes = taped_first.alternative.physical_spec.global_bytes;
        let expected_delta = 64u64 * 4 * 64 * 64 * 4;
        assert_eq!(
            taped_bytes - untaped_bytes,
            expected_delta,
            "taped publication must charge exact steps*heads*keys*values*dtype_bytes"
        );
        let physics = seismic_operand::DevicePhysics::test_fixture(&dev, |_| Ok(10.0))
            .expect("calibrated test physics");
        let untaped_eval = crate::planner::evaluate_physical_candidates(
            std::slice::from_ref(&untaped_fallback.alternative.physical_spec),
            &physics,
        )
        .expect("untaped scan evaluation");
        let taped_eval = crate::planner::evaluate_physical_candidates(
            std::slice::from_ref(&taped_first.alternative.physical_spec),
            &physics,
        )
        .expect("taped scan evaluation");
        assert!(
            taped_eval.cost.predicted_critical_path_us
                > untaped_eval.cost.predicted_critical_path_us,
            "taped scan ({:.3} us) must price strictly slower than untaped ({:.3} us)",
            taped_eval.cost.predicted_critical_path_us,
            untaped_eval.cost.predicted_critical_path_us
        );
        assert!(taped_eval.cost.barrier_us > 0.0);
    }

    #[test]
    fn diagonal_affine_scan_prices_token_by_token_with_workgroup_traffic_and_runtime_zero_barriers() {
        let diag_stmt = Statement::Scan {
            domain: WorkDomainId(2),
            iter_domain: IterationDomain::Range {
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(16),
                step: SymExpr::Const(1),
            },
            law: RecurrenceLaw::DiagonalAffine {
                state_dim: SymExpr::Const(64),
                channel_dim: SymExpr::Const(32),
                state_dtype: DType::F32,
                decay: TensorId(1),
                input_proj: TensorId(2),
                output_proj: TensorId(3),
                input: TensorId(4),
            },
            segment_reset: None,
            state_in: vec![],
            state_out: vec![],
            tape_outputs: vec![TapeOutputDesc {
                tensor: TensorId(5),
                indices: vec![PureExpr::Axis(AxisId(0))],
                dtype: DType::F32,
                precision_target: Some(ObservableTarget::result(0)),
            }],
            checkpoints: vec![],
            exact_floor: false,
            state_precision_target: Some(ObservableTarget::result(0)),
        };
        let dev = crate::test_devices::build_device_spec(crate::test_devices::TestDeviceParams::default());
        let val_equiv = crate::planning::ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &dev,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let sched = crate::planning::schedule_scan_for_device_spec(
            &diag_stmt,
            &dev,
            &seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
            &seismic_lang::program::ExactFloorSet::default(),
            &seismic_lang::precision::DeclaredProvenance::default(),
        )
        .unwrap();
        let outer = vec![SymExpr::Const(1), SymExpr::Const(8)];
        let frontier = propose_scan_frontier_for_stmt_with_fission(
            &ScheduledOpKind::Scan(sched),
            &diag_stmt,
            false,
            &outer,
            &ctx,
        )
        .expect("DiagonalAffine scan must produce priced TokenByToken frontier");
        assert!(frontier.cuts.is_empty(), "DiagonalAffine must be priced, got {:?}", frontier.cuts);
        let entry = frontier.entries().next().expect("TokenByToken entry");
        assert!(matches!(
            entry.alternative.payload,
            TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken { .. })
        ));
        let spec = &entry.alternative.physical_spec;
        assert!(spec.workgroup_traffic.is_some(), "DiagonalAffine must report workgroup_traffic");
        assert!(spec.global_bytes > 0);
        assert!(spec.total_flops() > 0.0);
        assert!(spec.instruction_demand.unresolved.is_empty());

        // H1c: runtime-bounded RaggedRange with served length 0 must emit Conditional(k > 0)
        // for MatrixChunkedWy so static PTX `bar.sync 0;` reconciles cleanly.
        let mut ragged_stmt = make_rank1_stmt(SymExpr::Const(64), SymExpr::Const(64), DType::F32);
        if let Statement::Scan { iter_domain, .. } = &mut ragged_stmt {
            *iter_domain = IterationDomain::RaggedRange {
                axis: AxisId(0),
                start: PureExpr::Val(ValId(10)),
                end: PureExpr::Val(ValId(11)),
            };
        }
        let rag_sched = crate::planning::schedule_scan_for_device_spec(
            &ragged_stmt,
            &dev,
            &seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
            &seismic_lang::program::ExactFloorSet::default(),
            &seismic_lang::precision::DeclaredProvenance::default(),
        )
        .unwrap();
        let rag_frontier = propose_scan_frontier_for_stmt_with_visits(
            &ScheduledOpKind::Scan(rag_sched),
            &ragged_stmt,
            true,
            &[SymExpr::Const(1), SymExpr::Const(4)],
            &ScanVisitProfile::PerSegment(vec![0]),
            &ctx,
        )
        .expect("ragged zero-length scan frontier");
        let wy_zero = rag_frontier
            .entries()
            .find(|e| {
                matches!(
                    e.alternative.payload,
                    TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(_))
                )
            })
            .expect("MatrixChunkedWy entry");
        assert!(
            matches!(
                wy_zero.alternative.physical_spec.dynamic_barriers_per_cta,
                crate::planner::EventDemand::Conditional(k) if k > 0
            ),
            "runtime-bounded zero-length WY must emit Conditional(k > 0), got {:?}",
            wy_zero.alternative.physical_spec.dynamic_barriers_per_cta
        );
    }

    #[test]
    fn d2_decode_token_scan_slim_smem_bf16_guard_and_fused_candidates() {
        use seismic_operand::{
            DialectVersionFloor, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
            MatrixLayoutTransparency, MatrixScaleSupport,
        };

        // 1. SIMT C=32 must NOT allocate dead `SMEM_ID_REDUCE`.
        let c32_cfg = MatrixWyTileConfig {
            chunk_c: 32,
            bv: 16,
            w_cap: 128,
            block_threads: 128,
            subgroup_width: 32,
        };
        let c32_reqs = build_matrix_wy_local_temps(&c32_cfg, "simt_no_reduce");
        assert!(
            !c32_reqs.iter().any(|r| r.id == SMEM_ID_REDUCE),
            "dead SMEM_ID_REDUCE must not be allocated in SIMT mode"
        );

        // 2. Single-token decode fast path (`chunk_c == 1`) uses ONLY 5 slim SMEM slots
        //    (~1.1 KiB) and ONLY 2 CTA barriers/token (down from 6-7).
        let c1_cfg = MatrixWyTileConfig {
            chunk_c: 1,
            bv: 16,
            w_cap: 128,
            block_threads: 128,
            subgroup_width: 32,
        };
        let c1_reqs = build_matrix_wy_local_temps(&c1_cfg, "decode_c1");
        assert_eq!(c1_reqs.len(), 6, "S_reg + K_c + Q_c + V_c + d_c + b_c");
        let c1_solved = solve_launch_local_layout(&c1_reqs, 32 * 1024, &|_| None).unwrap();
        assert!(
            c1_solved.layout.total_smem_bytes <= 2048,
            "decode C=1 SMEM must be <= 2 KiB, got {}",
            c1_solved.layout.total_smem_bytes
        );
        let (c1_plan, c1_fences) =
            build_matrix_wy_phase_plan(&c1_cfg, &c1_solved.layout, &c1_solved.derived_fences);
        assert!(c1_plan.is_decode_token_scan());
        assert_eq!(c1_plan.dynamic_barriers_for_chunk(1), 2);
        assert_eq!(c1_fences.len(), 2);

        // 3. BF16 truncation guard: when SM120 exposes BOTH F16 and BF16 16x8x16 atoms,
        //    BF16 MUST be excluded so 10-bit F16 wins for FP32 K/Q staging.
        let mk_cuda_atom = |elem: MatrixElem| MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: elem,
            b: elem,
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
        let sm120_both = crate::test_devices::build_device_spec(crate::test_devices::TestDeviceParams {
            dialect_floor: DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            matrix_atoms: vec![mk_cuda_atom(MatrixElem::BF16), mk_cuda_atom(MatrixElem::F16)],
            max_smem_bytes_per_cta: 100 * 1024,
            subgroup_sizes: [32, 32],
            supports_shared_u16: true,
            ..Default::default()
        });
        let stmt = make_rank1_stmt(SymExpr::Const(128), SymExpr::Const(128), DType::F32);
        let sched = crate::planning::schedule_scan_for_device_spec(
            &stmt,
            &sm120_both,
            &seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
            &seismic_lang::program::ExactFloorSet::default(),
            &seismic_lang::precision::DeclaredProvenance::default(),
        )
        .unwrap();
        let val_equiv = crate::planning::ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &sm120_both,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let frontier = propose_scan_frontier_for_stmt_with_fission(
            &ScheduledOpKind::Scan(sched),
            &stmt,
            true,
            &[SymExpr::Const(1), SymExpr::Const(32)],
            &ctx,
        )
        .unwrap();
        let mut saw_f16 = false;
        for entry in frontier.entries() {
            if let TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(p)) =
                &entry.alternative.payload
            {
                assert_ne!(
                    p.stage_dtype,
                    Some(DType::BF16),
                    "BF16 MMA must be excluded when eligible F16 MMA exists on device"
                );
                if p.stage_dtype == Some(DType::F16) {
                    saw_f16 = true;
                }
            }
        }
        assert!(saw_f16, "F16 MMA must remain admitted when both F16 and BF16 exist");

        // 4. `propose_fused_decode_token_scan_candidates`:
        //    - Apple10 Metal: `BV = W = 128`, `fuse_output_norm = true` (1 recurrence launch -> 2/layer),
        //      exact 4.0 MiB state DRAM floor (2 * 128 * 128 * 4 * 32).
        //    - CUDA SM120: `BV = 4/8`, `fuse_output_norm = false` (0 CTA barriers, 0 SMEM -> 3/layer).
        let apple10 = crate::test_devices::build_device_spec(crate::test_devices::TestDeviceParams {
            dialect_floor: DialectVersionFloor::MetalMsl {
                gpu_family: 10,
                msl_major: 4,
                msl_minor: 0,
            },
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            subgroup_sizes: [32, 32],
            supports_shared_u16: true,
            ..Default::default()
        });
        let metal_cands = propose_fused_decode_token_scan_candidates(&apple10, 128, 32, 1).unwrap();
        let metal_fused = metal_cands
            .iter()
            .find(|c| c.config.bv == 128 && c.config.fuse_output_norm)
            .expect("Apple10 must propose BV=W fused output norm candidate");
        assert_eq!(metal_fused.config.recurrence_launch_count(), 1);
        assert_eq!(metal_fused.physical_spec.estimated_grid, [1, 32, 1]);
        assert_eq!(
            metal_fused.physical_spec.global_bytes,
            32 * (2 * 128 * 128 * 4 + (4 * 128 + 4) * 4)
        );

        let cuda_cands = propose_fused_decode_token_scan_candidates(&sm120_both, 128, 32, 1).unwrap();
        let cuda_bv4 = cuda_cands
            .iter()
            .find(|c| c.config.bv == 4 && !c.config.fuse_output_norm)
            .expect("SM120 must propose BV=4 unfused output candidate");
        assert_eq!(cuda_bv4.config.recurrence_launch_count(), 2);
        assert_eq!(cuda_bv4.physical_spec.estimated_grid, [32, 32, 1]);
        assert_eq!(cuda_bv4.physical_spec.smem_bytes, 0);
        assert_eq!(
            cuda_bv4.physical_spec.dynamic_barriers_per_cta,
            crate::planner::EventDemand::Exact(0)
        );
    }
}
