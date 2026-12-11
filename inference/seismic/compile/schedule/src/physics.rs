//! Pure-physics scheduling laws for hybrid sequence recurrences, small
//! fixed-point micro-loops (`mHC` Sinkhorn), and attention pipe-balance.
//!
//! Zero model names, zero op-name tables, zero SKU lookup tables: every
//! decision is derived strictly from [`TargetContext`] capacities and
//! [`TargetPhysics`] throughput / memory-hierarchy rates.

use seismic_loop_ir::{Block, Stmt, SymExpr};

use crate::{check_resource_budget, ResourceBudget, TargetContext};

/// Orthogonal hardware throughput, cache, and execution-model parameters
/// paired with [`TargetContext`] for closed-form scheduling laws.
///
/// Contains zero SKU names or vendor enums: every solver inspects only these
/// numeric physical properties and [`TargetContext`] resource limits.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TargetPhysics {
    /// Number of SMs / GPU cores / CUs.
    pub num_sms: u32,
    /// Shared L2 / SLC cache capacity in bytes.
    pub l2_bytes: u64,
    /// Peak sustained memory bandwidth `B_stream` in GB/s.
    pub stream_bw_gb_s: f64,
    /// Peak FP32 vector throughput `P_vec` in TFLOP/s.
    pub vec_fp32_tflops: f64,
    /// Peak matrix / tensor-core throughput `P_tc` in TFLOP/s (active precision).
    pub tc_tflops: f64,
    /// Matrix / tensor-core FMA ops per clock per SM/SIMD/core (`R_TC`).
    /// Used in the universal pipe-balance ratio `rho = 2 * D * R_SFU / R_TC`.
    pub tc_fma_ops_per_clk: f64,
    /// Transcendental SFU (`exp2`) ops per clock per SM/SIMD/core (`R_SFU`).
    pub sfu_ops_per_clk: f64,
    /// Shader / core clock frequency in GHz.
    pub clock_ghz: f64,
    /// Per-kernel launch or split-barrier overhead `tau` in microseconds.
    pub launch_overhead_us: f64,
    /// Whether hardware supports Programmatic Dependent Launch (PDL) state preload.
    pub has_pdl: bool,
    /// Whether register allocation bills the static union across disjoint live
    /// ranges (forbidding register-reusing fused epilogues).
    pub dynamic_caching_union_tax: bool,
    /// Whether matrix accumulators stay in opaque register-resident cooperative
    /// tensors with zero scratchpad round-trip.
    pub has_opaque_cooperative_tensor: bool,
    /// Active attention / matrix operand element width in bytes (`1` = FP8, `2` = BF16/FP16).
    pub active_operand_bytes: u32,
    /// Effective DRAM / unified-memory round-trip latency `L_mem` in nanoseconds
    /// (used in Little's Law: `required_bytes_in_flight = stream_bw * L_mem / num_sms`).
    pub mem_latency_ns: f64,
    /// Shared L2 / SLC sustained bandwidth in GB/s (for Split-L2 vs Recompute costing).
    pub l2_bw_gb_s: f64,
    /// Maximum resident warps/simdgroups per SM/core supported by the scheduler.
    pub max_warps_per_sm: u32,
    /// Maximum native global load vector width in bytes (`16` = 128-bit `v4.u32`).
    pub max_load_vector_bytes: u32,
}

impl TargetPhysics {
    /// Deterministic reference [`TargetPhysics`] fixture for unit and integration
    /// tests that compile or schedule kernels without an opened hardware device.
    /// Production code must supply measured [`TargetPhysics`] from an opened device.
    pub const fn reference_for_tests() -> Self {
        Self {
            num_sms: 64,
            l2_bytes: 32 * 1024 * 1024,
            stream_bw_gb_s: 1000.0,
            vec_fp32_tflops: 32.0,
            tc_tflops: 128.0,
            tc_fma_ops_per_clk: 512.0,
            sfu_ops_per_clk: 16.0,
            clock_ghz: 2.0,
            launch_overhead_us: 2.0,
            has_pdl: false,
            dynamic_caching_union_tax: false,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 2,
            mem_latency_ns: 300.0,
            l2_bw_gb_s: 3000.0,
            max_warps_per_sm: 48,
            max_load_vector_bytes: 16,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.num_sms == 0 {
            return Err("TargetPhysics::num_sms must be > 0".to_string());
        }
        if !self.stream_bw_gb_s.is_finite() || self.stream_bw_gb_s <= 0.0 {
            return Err("TargetPhysics::stream_bw_gb_s must be finite and > 0".to_string());
        }
        if !self.vec_fp32_tflops.is_finite() || self.vec_fp32_tflops <= 0.0 {
            return Err("TargetPhysics::vec_fp32_tflops must be finite and > 0".to_string());
        }
        if !self.tc_tflops.is_finite() || self.tc_tflops <= 0.0 {
            return Err("TargetPhysics::tc_tflops must be finite and > 0".to_string());
        }
        if !self.tc_fma_ops_per_clk.is_finite() || self.tc_fma_ops_per_clk <= 0.0 {
            return Err("TargetPhysics::tc_fma_ops_per_clk must be finite and > 0".to_string());
        }
        if !self.sfu_ops_per_clk.is_finite() || self.sfu_ops_per_clk <= 0.0 {
            return Err("TargetPhysics::sfu_ops_per_clk must be finite and > 0".to_string());
        }
        if !self.clock_ghz.is_finite() || self.clock_ghz <= 0.0 {
            return Err("TargetPhysics::clock_ghz must be finite and > 0".to_string());
        }
        if !self.launch_overhead_us.is_finite() || self.launch_overhead_us < 0.0 {
            return Err("TargetPhysics::launch_overhead_us must be finite and >= 0".to_string());
        }
        if self.active_operand_bytes == 0 {
            return Err("TargetPhysics::active_operand_bytes must be > 0".to_string());
        }
        if !self.mem_latency_ns.is_finite() || self.mem_latency_ns <= 0.0 {
            return Err("TargetPhysics::mem_latency_ns must be finite and > 0".to_string());
        }
        if !self.l2_bw_gb_s.is_finite() || self.l2_bw_gb_s <= 0.0 {
            return Err("TargetPhysics::l2_bw_gb_s must be finite and > 0".to_string());
        }
        if self.max_warps_per_sm == 0 {
            return Err("TargetPhysics::max_warps_per_sm must be > 0".to_string());
        }
        if self.max_load_vector_bytes == 0 || !self.max_load_vector_bytes.is_power_of_two() {
            return Err("TargetPhysics::max_load_vector_bytes must be a power of two >= 1".to_string());
        }
        Ok(())
    }
}

fn align_regs(regs: u32, granularity: u32) -> u32 {
    if granularity > 1 {
        regs.div_ceil(granularity) * granularity
    } else {
        regs
    }
}

fn preferred_subgroup_width(target: &TargetContext) -> u32 {
    let [a, b] = target.supported_subgroup_sizes;
    let min_nonzero = match (a, b) {
        (0, 0) => 32,
        (0, x) | (x, 0) => x,
        (x, y) => x.min(y),
    };
    min_nonzero.max(1)
}

// ---- 1. Universal Pareto Chunk Sizing (select_recurrence_strategy) ----

/// Algebraic family of a linear state recurrence `S_t = A_t(S_{t-1}) + u_t k_t^T`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RecurrenceAlgebra {
    /// Scalar decay `A_t(S) = gamma_t * S` (Mamba-2 SSD; no `solve_tril`, no `W`).
    ScalarDecay,
    /// Scalar decay + rank-1 Householder `A_t(S) = gamma_t S (I - beta_t k_t k_t^T)` (GDN).
    ScalarGatedHouseholder,
    /// Per-key-channel diagonal decay + rank-1 Householder (KDA).
    ChannelGatedDplr,
}

/// Shape and boundary contract for a linear state recurrence step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrenceProblem {
    pub algebra: RecurrenceAlgebra,
    /// Number of tokens `M` in the step/prefill batch.
    pub seq_len_m: u32,
    /// Number of value heads `H_v`.
    pub num_v_heads: u32,
    /// Key / state column dimension `d_k` (e.g. `128`).
    pub head_dim_k: u32,
    /// Value / state row dimension `d_v` (e.g. `128` for GDN/KDA, `64` for SSD).
    pub head_dim_v: u32,
    /// Model hidden dimension `H_model` (used for `output_proj` L2 fusion gate).
    pub model_dim: u32,
    /// Operand element width in bytes (e.g. `2` for BF16/FP16). FP32 state is always `4` B.
    pub operand_elem_bytes: u32,
    /// True when step-exact early-stop replay (`stop[b]`) requires bit-exact
    /// sequential state updates rather than parallel chunked evaluation.
    pub requires_step_exact_stop: bool,
    /// True when the state `S'` is completely written back and dead before
    /// entering the `output_proj` weight-decode loop.
    pub output_proj_liveness_disjoint: bool,
}

impl RecurrenceProblem {
    fn validate(&self) -> Result<(), String> {
        if self.seq_len_m == 0 {
            return Err("RecurrenceProblem::seq_len_m must be >= 1".to_string());
        }
        if self.num_v_heads == 0 || self.head_dim_k == 0 || self.head_dim_v == 0 {
            return Err("RecurrenceProblem dimensions (H_v, d_k, d_v) must be > 0".to_string());
        }
        if self.operand_elem_bytes == 0 {
            return Err("RecurrenceProblem::operand_elem_bytes must be > 0".to_string());
        }
        Ok(())
    }
}

/// Sealed recurrence schedule strategy emitted by [`select_recurrence_strategy`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RecurrenceStrategy {
    /// 1-launch zero-scratch register-resident sequential step (`M <= M_chunk*`).
    FusedRecurrentStep {
        block_v: u32,
        threads_per_cta: u32,
        ctas_per_head: u32,
        state_regs_per_thread: u32,
        scratch_bytes: u32,
        uses_atomics: bool,
        pdl_state_preload: bool,
        fuse_output_proj: bool,
    },
    /// Chunked WY factorization (`GDN` / `KDA`) with block-recursive `solve_tril`.
    ChunkedWy {
        chunk_size: u32,
        block_k: u32,
        block_v: u32,
        stages: u8,
        smem_bytes_per_cta: u32,
        ctas_per_sm: u32,
        state_regs_per_thread: u32,
        block_recursive_solve_tril: bool,
        solve_tril_block: u32,
        intra_chunk_flop_overhead_ratio: f64,
    },
    /// Chunked State Space Duality (`Mamba-2 SSD`, `A = 0, T_b = I, W = 0`).
    ChunkedSsd {
        chunk_size: u32,
        block_k: u32,
        block_v: u32,
        stages: u8,
        smem_bytes_per_cta: u32,
        ctas_per_sm: u32,
        state_regs_per_thread: u32,
        intra_chunk_flop_overhead_ratio: f64,
    },
}

/// Complete recurrence scheduling decision and derived physics crossover.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecurrenceSelection {
    pub strategy: RecurrenceStrategy,
    /// Derived token-count crossover `M_chunk*` above which chunked WY/SSD
    /// beats register-resident sequential execution.
    pub m_chunk_crossover: u32,
    /// Modelled sequential register-resident latency at `problem.seq_len_m` (µs).
    pub t_seq_us: f64,
    /// Modelled chunked WY/SSD latency at `problem.seq_len_m` (µs).
    pub t_chunked_us: f64,
    /// Sequential arithmetic intensity `I_seq(M)` in FLOP/byte.
    pub arithmetic_intensity_seq: f64,
}

#[derive(Clone, Copy, Debug)]
struct ChunkTileCandidate {
    chunk_size: u32,
    block_k: u32,
    block_v: u32,
    stages: u8,
    smem_bytes_per_cta: u32,
    ctas_per_sm: u32,
    state_regs_per_thread: u32,
    intra_chunk_flop_overhead_ratio: f64,
}

fn per_token_head_inter_flops(algebra: RecurrenceAlgebra, d_k: u32, d_v: u32) -> f64 {
    let dk = f64::from(d_k);
    let dv = f64::from(d_v);
    match algebra {
        RecurrenceAlgebra::ScalarDecay => 4.0 * dk * dv,
        RecurrenceAlgebra::ScalarGatedHouseholder | RecurrenceAlgebra::ChannelGatedDplr => {
            6.0 * dk * dv
        }
    }
}

fn per_token_head_intra_flops(algebra: RecurrenceAlgebra, c: u32, d_k: u32, d_v: u32) -> f64 {
    let cf = f64::from(c);
    let dk = f64::from(d_k);
    let dv = f64::from(d_v);
    match algebra {
        RecurrenceAlgebra::ScalarDecay => cf * (dk + dv),
        RecurrenceAlgebra::ScalarGatedHouseholder | RecurrenceAlgebra::ChannelGatedDplr => {
            4.5 * cf * dk + (cf * cf) / 3.0
        }
    }
}

fn chunk_stage_smem_bytes(
    algebra: RecurrenceAlgebra,
    c: u32,
    b_k: u32,
    b_v: u32,
    elem_bytes: u32,
) -> u32 {
    // `chunk_fwd_h` stages `W[C, B_k] + K_tilde[C, B_k] + U[C, B_v]` for WY
    // (`U_raw` overwritten in-place by `U`), or `B_tilde[C, B_k] + U[C, B_v]` for SSD.
    let cols = match algebra {
        RecurrenceAlgebra::ScalarDecay => b_k.saturating_add(b_v),
        RecurrenceAlgebra::ScalarGatedHouseholder | RecurrenceAlgebra::ChannelGatedDplr => {
            b_k.saturating_mul(2).saturating_add(b_v)
        }
    };
    c.saturating_mul(cols).saturating_mul(elem_bytes)
}

fn select_fused_step_geometry(
    problem: &RecurrenceProblem,
    target: &TargetContext,
    physics: &TargetPhysics,
) -> Result<(u32, u32, u32, u32), String> {
    let sg = preferred_subgroup_width(target);
    let sm_bw_b_per_ns = (physics.stream_bw_gb_s / f64::from(physics.num_sms.max(1))).max(1e-3);
    let b_req_per_sm = (sm_bw_b_per_ns * physics.mem_latency_ns).max(1.0);
    let bytes_per_lane = f64::from(physics.max_load_vector_bytes.clamp(4, 16));
    let hv = f64::from(problem.num_v_heads);
    let dk = f64::from(problem.head_dim_k);
    let dv = f64::from(problem.head_dim_v);
    let state_bytes = 8.0 * hv * dv * dk;
    let flops_step =
        hv * per_token_head_inter_flops(problem.algebra, problem.head_dim_k, problem.head_dim_v);

    let mut best: Option<((i64, bool, u32), (u32, u32, u32, u32))> = None;
    let mut b_v = problem.head_dim_v;
    loop {
        if problem.head_dim_v % b_v == 0 {
            let ctas_per_head = problem.head_dim_v / b_v;
            let full_head = ctas_per_head == 1;
            let scratch_bytes = if full_head {
                0.0
            } else {
                2.0 * hv * dv * 4.0
            };
            let num_ctas_seq = f64::from(problem.num_v_heads.saturating_mul(ctas_per_head));
            let eta_grid = (num_ctas_seq / f64::from(physics.num_sms.max(1))).min(1.0);

            for &warps in &[1u32, 2, 4, 8, 16] {
                let threads = sg.saturating_mul(warps);
                if threads > target.max_threads_per_cta || warps > physics.max_warps_per_sm {
                    continue;
                }
                let state_regs = b_v.saturating_mul(problem.head_dim_k).div_ceil(threads);
                let total_regs = align_regs(state_regs, target.reg_alloc_granularity);
                if total_regs > target.max_regs_per_thread {
                    continue;
                }
                let c_reg = target.max_regs_per_sm / total_regs.saturating_mul(threads).max(1);
                let c_warp = physics.max_warps_per_sm / warps;
                let c_active = target.max_ctas_per_sm.min(c_reg).min(c_warp);
                if c_active == 0 {
                    continue;
                }
                let budget = ResourceBudget {
                    regs_per_thread: total_regs,
                    smem_bytes: 0,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(sg),
                };
                if check_resource_budget(budget, threads, target).is_err() {
                    continue;
                }
                let active_warps = c_active.saturating_mul(warps);
                let b_flight = f64::from(active_warps) * f64::from(sg) * bytes_per_lane;
                let eta_mlp = (b_flight / b_req_per_sm).min(1.0).max(1e-3);
                let t_state_us = state_bytes / (physics.stream_bw_gb_s * 1e3 * eta_mlp);
                let t_scratch_us = scratch_bytes / (physics.stream_bw_gb_s * 1e3);
                let t_compute_us = (f64::from(problem.seq_len_m) * flops_step)
                    / (physics.vec_fp32_tflops * 1e6 * eta_grid.max(1e-6));
                let t_total_us = t_state_us + t_scratch_us + t_compute_us;
                let score_ns = (t_total_us * 1_000.0).round() as i64;
                // Minimize predicted latency (`score_ns`); break ties on equal
                // latency in favor of 0-scratch full-head residency and higher
                // active warp occupancy.
                let key = (score_ns, !full_head, u32::MAX - active_warps);
                if best.as_ref().is_none_or(|(bk, _)| key < *bk) {
                    best = Some((key, (b_v, threads, ctas_per_head, state_regs)));
                }
            }
        }
        if b_v <= 16 {
            break;
        }
        b_v /= 2;
    }

    best.map(|(_, geom)| geom).ok_or_else(|| {
        format!(
            "target {} cannot fit FP32 recurrent state [{}, {}] in register file",
            target.name, problem.head_dim_v, problem.head_dim_k
        )
    })
}

fn select_pareto_chunk_tile(
    problem: &RecurrenceProblem,
    target: &TargetContext,
    physics: &TargetPhysics,
) -> Result<ChunkTileCandidate, String> {
    let sg = preferred_subgroup_width(target);
    let inter_flops =
        per_token_head_inter_flops(problem.algebra, problem.head_dim_k, problem.head_dim_v);

    let mut bk_candidates = Vec::with_capacity(3);
    for cand in [problem.head_dim_k.min(64), problem.head_dim_k.min(32), problem.head_dim_k] {
        if cand > 0 && !bk_candidates.contains(&cand) {
            bk_candidates.push(cand);
        }
    }
    let mut bv_candidates = Vec::with_capacity(3);
    for cand in [problem.head_dim_v.min(64), problem.head_dim_v.min(32), problem.head_dim_v] {
        if cand > 0 && !bv_candidates.contains(&cand) {
            bv_candidates.push(cand);
        }
    }

    let threads_per_cta = (sg * 4).min(target.max_threads_per_cta).max(sg);
    let warps_per_cta = (threads_per_cta / sg).max(1);
    let mut best: Option<((i64, u32, u8), ChunkTileCandidate)> = None;

    for &b_k in &bk_candidates {
        for &b_v in &bv_candidates {
            let state_regs = b_v
                .saturating_mul(problem.head_dim_k)
                .div_ceil(threads_per_cta);
            let total_regs = align_regs(state_regs, target.reg_alloc_granularity);
            if total_regs > target.max_regs_per_thread {
                continue;
            }
            let max_by_regs =
                target.max_regs_per_sm / total_regs.saturating_mul(threads_per_cta).max(1);
            let max_by_warps = physics.max_warps_per_sm / warps_per_cta;

            for &c in &[16u32, 32, 64, 128] {
                let intra = per_token_head_intra_flops(
                    problem.algebra,
                    c,
                    problem.head_dim_k,
                    problem.head_dim_v,
                );
                let overhead_ratio = intra / inter_flops.max(1e-6);
                let stage_bytes = chunk_stage_smem_bytes(
                    problem.algebra,
                    c,
                    b_k,
                    b_v,
                    problem.operand_elem_bytes,
                );

                for &stages in &[1u8, 2, 3, 4] {
                    let smem_bytes = stage_bytes.saturating_mul(u32::from(stages));
                    if smem_bytes > target.max_smem_bytes_per_cta {
                        continue;
                    }
                    let max_by_smem = if smem_bytes > 0 {
                        target.max_smem_bytes_per_sm / smem_bytes
                    } else {
                        target.max_ctas_per_sm
                    };
                    let ctas_per_sm = max_by_smem
                        .min(max_by_regs)
                        .min(max_by_warps)
                        .min(target.max_ctas_per_sm);
                    if ctas_per_sm == 0 {
                        continue;
                    }
                    let budget = ResourceBudget {
                        regs_per_thread: total_regs,
                        smem_bytes,
                        min_ctas_per_sm: ctas_per_sm,
                        required_subgroup_size: Some(sg),
                    };
                    if check_resource_budget(budget, threads_per_cta, target).is_err() {
                        continue;
                    }

                    // Closed-form SM-level Little's Law time per token-head (ns):
                    // A CTA owns state tile `S[B_v, d_k]` (`v_frac = B_v / d_v` of one head)
                    // and sweeps `k_steps = ceil(d_k / B_k)` K-tiles per chunk of `C` tokens.
                    let ctas_f = f64::from(ctas_per_sm);
                    let sm_tc_gflops = (physics.tc_tflops * 1e3) / f64::from(physics.num_sms.max(1));
                    let sm_bw_b_per_ns = physics.l2_bw_gb_s.max(physics.stream_bw_gb_s)
                        / f64::from(physics.num_sms.max(1));
                    let v_frac = f64::from(b_v) / f64::from(problem.head_dim_v);
                    let k_steps = f64::from(problem.head_dim_k.div_ceil(b_k.max(1)));
                    let chunk_flops = f64::from(c) * (inter_flops + intra) * v_frac;
                    let state_tile_bytes = 8.0 * f64::from(b_v) * f64::from(problem.head_dim_k);
                    let t_compute_ns = chunk_flops / sm_tc_gflops.max(1e-6);
                    let t_xfer_ns = (k_steps * f64::from(stage_bytes) + state_tile_bytes)
                        / sm_bw_b_per_ns.max(1e-6);
                    let base_step = t_compute_ns.max(t_xfer_ns).max(1e-3);
                    let t_step_ns = if stages == 1 {
                        // Single-stage serial stall within one CTA can be hidden by
                        // other resident CTAs, while retaining the aggregate per-SM
                        // throughput floor `base_step`.
                        let serial_stall = t_compute_ns.min(t_xfer_ns);
                        base_step + serial_stall / ctas_f
                    } else {
                        let needed_in_flight = (physics.mem_latency_ns / base_step).ceil();
                        let covered = f64::from(stages - 1);
                        let unhidden_lat = if covered < needed_in_flight {
                            physics.mem_latency_ns * (1.0 - covered / needed_in_flight.max(1.0))
                        } else {
                            0.0
                        };
                        base_step + unhidden_lat / ctas_f
                    };
                    let ns_per_token_head =
                        t_step_ns / (f64::from(c) * v_frac.max(1e-6));
                    let score_ps = (ns_per_token_head * 1_000.0).round() as i64;
                    let key = (score_ps, u32::MAX - c, u8::MAX - stages);
                    if best.as_ref().is_none_or(|(bk, _)| key < *bk) {
                        best = Some((
                            key,
                            ChunkTileCandidate {
                                chunk_size: c,
                                block_k: b_k,
                                block_v: b_v,
                                stages,
                                smem_bytes_per_cta: smem_bytes,
                                ctas_per_sm,
                                state_regs_per_thread: state_regs,
                                intra_chunk_flop_overhead_ratio: overhead_ratio,
                            },
                        ));
                    }
                }
            }
        }
    }

    best.map(|(_, cand)| cand).ok_or_else(|| {
        format!(
            "target {} cannot fit any valid chunked recurrence tile (smem_cap={} B)",
            target.name, target.max_smem_bytes_per_cta
        )
    })
}

fn eval_recurrence_times_us(
    m: u32,
    problem: &RecurrenceProblem,
    ctas_per_head_seq: u32,
    chunk_c: u32,
    physics: &TargetPhysics,
) -> (f64, f64) {
    let mf = f64::from(m);
    let hv = f64::from(problem.num_v_heads);
    let dk = f64::from(problem.head_dim_k);
    let dv = f64::from(problem.head_dim_v);
    let elem_b = f64::from(problem.operand_elem_bytes);

    // FP32 state read + write = 8 * H_v * d_v * d_k bytes.
    let state_bytes = 8.0 * hv * dv * dk;
    let state_bw_us = state_bytes / (physics.stream_bw_gb_s * 1e3);

    // Sequential register-resident time: load S -> M serial steps in RF -> store S'.
    let flops_step =
        hv * per_token_head_inter_flops(problem.algebra, problem.head_dim_k, problem.head_dim_v);
    let num_ctas_seq = f64::from(problem.num_v_heads.saturating_mul(ctas_per_head_seq));
    let eta_grid = (num_ctas_seq / f64::from(physics.num_sms)).min(1.0);
    let per_tok_seq_us = flops_step / (physics.vec_fp32_tflops * 1e6 * eta_grid.max(1e-6));
    let t_seq_us = state_bw_us + mf * per_tok_seq_us + physics.launch_overhead_us;

    // Chunked WY / SSD time: state R+W + intermediate chunk traffic + TC compute + launches.
    let intra_flops =
        per_token_head_intra_flops(problem.algebra, chunk_c, problem.head_dim_k, problem.head_dim_v);
    let inter_flops =
        per_token_head_inter_flops(problem.algebra, problem.head_dim_k, problem.head_dim_v);
    let total_chunk_flops = mf * hv * (inter_flops + intra_flops);

    let (b_wy_bytes, n_launches) = match problem.algebra {
        RecurrenceAlgebra::ScalarDecay => {
            // Prepare `U, B_tilde` + fused carry/output = 2 launches.
            let b = mf * hv * (dv + dk) * elem_b;
            (b, 2.0)
        }
        RecurrenceAlgebra::ScalarGatedHouseholder | RecurrenceAlgebra::ChannelGatedDplr => {
            // Prepare `A` / `solve_tril` + `chunk_fwd_h` + `chunk_fwd_o` = 3 launches.
            let n_chunks = f64::from(m.div_ceil(chunk_c));
            let cf = f64::from(chunk_c);
            let b = mf * hv * (2.0 * dk + dv) * elem_b + n_chunks * hv * cf * cf * 2.0;
            (b, 3.0)
        }
    };
    // Smooth L2/DRAM working-set miss fraction using measured `physics.l2_bw_gb_s`.
    let l2_hit_frac = if b_wy_bytes > 0.0 {
        ((physics.l2_bytes as f64) / b_wy_bytes).min(1.0)
    } else {
        1.0
    };
    let wy_xfer_us = b_wy_bytes
        * (l2_hit_frac / physics.l2_bw_gb_s.max(physics.stream_bw_gb_s)
            + (1.0 - l2_hit_frac) / physics.stream_bw_gb_s)
        / 1e3;
    let t_chunk_us = state_bw_us
        + wy_xfer_us
        + total_chunk_flops / (physics.tc_tflops * 1e6)
        + n_launches * physics.launch_overhead_us;

    (t_seq_us, t_chunk_us)
}

/// Derive the optimal linear-recurrence schedule (`FusedRecurrentStep` vs
/// `ChunkedWy` / `ChunkedSsd`) and exact `M_chunk*` crossover strictly from
/// [`TargetContext`] capacities and [`TargetPhysics`] rates.
///
/// Enforces:
/// - `M_chunk*` is derived directly from `T_chunked(M) < T_seq(M)` starting at
///   `M = 1` (zero hardcoded token cutoffs); speculative verify with
///   `requires_step_exact_stop` always uses 1-launch zero-scratch `FusedRecurrentStep`
///   to preserve bit-exact step-by-step state replay.
/// - `M >= M_chunk*` uses `ChunkedWy` or `ChunkedSsd` with universal Pareto tile
///   `C = 64, B_k = 64, B_v = 64` (2-stage when `SMEM >= 48 KiB`; 1-stage `C = 64`
///   or 2-stage `C = 32, B_k = 64` when `TG-SRAM == 32 KiB`).
/// - `output_proj` fusion is admitted iff all 4 physical conditions hold:
///   disjoint liveness, no dynamic-caching register-union tax, `H_v >= N_SM`,
///   and split-K partial buffer `4 * H_v * H_model <= 0.25 * L2`.
pub fn select_recurrence_strategy(
    problem: &RecurrenceProblem,
    target: &TargetContext,
    physics: &TargetPhysics,
) -> Result<RecurrenceSelection, String> {
    problem.validate()?;
    physics.validate()?;

    let seq_res = select_fused_step_geometry(problem, target, physics);
    let chunk_res = select_pareto_chunk_tile(problem, target, physics);

    let inter_flops_per_tok =
        per_token_head_inter_flops(problem.algebra, problem.head_dim_k, problem.head_dim_v);
    let state_bytes_per_head = 8.0 * f64::from(problem.head_dim_k) * f64::from(problem.head_dim_v);
    let arithmetic_intensity_seq =
        (f64::from(problem.seq_len_m) * inter_flops_per_tok) / state_bytes_per_head;

    let (use_fused_step, m_chunk_crossover, t_seq_us, t_chunked_us, seq_geom_opt, chunk_tile_opt) =
        match (seq_res, chunk_res) {
            (Ok(seq_geom), Ok(chunk_tile)) => {
                let ctas_per_head_seq = seq_geom.2;
                let search_hi = problem.seq_len_m.max(256);
                let mut m_chunk_crossover: u32 = u32::MAX;
                for candidate_m in 1..=search_hi {
                    let (ts, tc) = eval_recurrence_times_us(
                        candidate_m,
                        problem,
                        ctas_per_head_seq,
                        chunk_tile.chunk_size,
                        physics,
                    );
                    if tc < ts {
                        m_chunk_crossover = candidate_m;
                        break;
                    }
                }
                let (t_seq_us, t_chunked_us) = eval_recurrence_times_us(
                    problem.seq_len_m,
                    problem,
                    ctas_per_head_seq,
                    chunk_tile.chunk_size,
                    physics,
                );
                let use_fused = problem.requires_step_exact_stop || t_seq_us <= t_chunked_us;
                (
                    use_fused,
                    m_chunk_crossover,
                    t_seq_us,
                    t_chunked_us,
                    Some(seq_geom),
                    Some(chunk_tile),
                )
            }
            (Ok(seq_geom), Err(_)) => {
                let (t_seq_us, _) = eval_recurrence_times_us(
                    problem.seq_len_m,
                    problem,
                    seq_geom.2,
                    16,
                    physics,
                );
                (true, u32::MAX, t_seq_us, f64::INFINITY, Some(seq_geom), None)
            }
            (Err(seq_err), Ok(chunk_tile)) => {
                if problem.requires_step_exact_stop {
                    return Err(seq_err);
                }
                let (_, t_chunked_us) = eval_recurrence_times_us(
                    problem.seq_len_m,
                    problem,
                    1,
                    chunk_tile.chunk_size,
                    physics,
                );
                (false, 1, f64::INFINITY, t_chunked_us, None, Some(chunk_tile))
            }
            (Err(seq_err), Err(chunk_err)) => {
                return Err(format!(
                    "no feasible recurrence plan on target {}: sequential ({seq_err}); chunked ({chunk_err})",
                    target.name
                ));
            }
        };

    let strategy = if use_fused_step {
        let (block_v_seq, threads_seq, ctas_per_head_seq, state_regs_seq) =
            seq_geom_opt.expect("use_fused_step guarantees feasible sequential geometry");
        let split_k_bytes = 4u64
            .saturating_mul(u64::from(problem.num_v_heads))
            .saturating_mul(u64::from(problem.model_dim)) as f64;
        let l2_hit_frac = if split_k_bytes > 0.0 {
            ((physics.l2_bytes as f64) / split_k_bytes).min(1.0)
        } else {
            1.0
        };
        let t_fused_overhead_us = 2.0
            * split_k_bytes
            * (l2_hit_frac / physics.l2_bw_gb_s.max(physics.stream_bw_gb_s)
                + (1.0 - l2_hit_frac) / physics.stream_bw_gb_s)
            / 1e3;
        let out_bytes = u64::from(problem.num_v_heads)
            .saturating_mul(u64::from(problem.head_dim_v))
            .saturating_mul(u64::from(problem.operand_elem_bytes)) as f64;
        let t_unfused_overhead_us =
            physics.launch_overhead_us + (2.0 * out_bytes) / (physics.stream_bw_gb_s * 1e3);
        let fuse_output_proj = problem.output_proj_liveness_disjoint
            && !physics.dynamic_caching_union_tax
            && problem.num_v_heads >= physics.num_sms
            && t_fused_overhead_us < t_unfused_overhead_us;
        let full_head = block_v_seq == problem.head_dim_v;
        RecurrenceStrategy::FusedRecurrentStep {
            block_v: block_v_seq,
            threads_per_cta: threads_seq,
            ctas_per_head: ctas_per_head_seq,
            state_regs_per_thread: state_regs_seq,
            scratch_bytes: if full_head { 0 } else { problem.head_dim_v * 4 },
            uses_atomics: !full_head,
            pdl_state_preload: physics.has_pdl,
            fuse_output_proj,
        }
    } else {
        let chunk_tile = chunk_tile_opt.expect("chunked strategy guarantees feasible chunk tile");
        match problem.algebra {
            RecurrenceAlgebra::ScalarDecay => RecurrenceStrategy::ChunkedSsd {
                chunk_size: chunk_tile.chunk_size,
                block_k: chunk_tile.block_k,
                block_v: chunk_tile.block_v,
                stages: chunk_tile.stages,
                smem_bytes_per_cta: chunk_tile.smem_bytes_per_cta,
                ctas_per_sm: chunk_tile.ctas_per_sm,
                state_regs_per_thread: chunk_tile.state_regs_per_thread,
                intra_chunk_flop_overhead_ratio: chunk_tile.intra_chunk_flop_overhead_ratio,
            },
            RecurrenceAlgebra::ScalarGatedHouseholder | RecurrenceAlgebra::ChannelGatedDplr => {
                let block_recursive =
                    chunk_tile.chunk_size > 16 && !target.supported_mmas.is_empty();
                RecurrenceStrategy::ChunkedWy {
                    chunk_size: chunk_tile.chunk_size,
                    block_k: chunk_tile.block_k,
                    block_v: chunk_tile.block_v,
                    stages: chunk_tile.stages,
                    smem_bytes_per_cta: chunk_tile.smem_bytes_per_cta,
                    ctas_per_sm: chunk_tile.ctas_per_sm,
                    state_regs_per_thread: chunk_tile.state_regs_per_thread,
                    block_recursive_solve_tril: block_recursive,
                    solve_tril_block: if block_recursive { 16 } else { chunk_tile.chunk_size },
                    intra_chunk_flop_overhead_ratio: chunk_tile.intra_chunk_flop_overhead_ratio,
                }
            }
        }
    };

    Ok(RecurrenceSelection {
        strategy,
        m_chunk_crossover,
        t_seq_us,
        t_chunked_us,
        arithmetic_intensity_seq,
    })
}

// ---- 2. Small Fixed-Point Micro-Loop (FixedPointMicroLoop) ----

/// Normalization axis alternating inside a bounded small-matrix fixed-point loop
/// (e.g. Sinkhorn-Knopp doubly-stochastic projection in `mHC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NormAxis {
    RowSum,
    ColSum,
}

/// Structural specification of a bounded small-matrix iterative fixed-point loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FixedPointMicroLoopSpec {
    /// Small matrix extent `[rows, cols]` (e.g. `[4, 4]` for `mHC` = 16 floats).
    pub matrix_extent: [u32; 2],
    /// Bounded iteration count (e.g. `20` for Sinkhorn-Knopp).
    pub iterations: u32,
    /// Alternating normalization axes per iteration.
    pub axes: [NormAxis; 2],
    /// Element width in bytes (typically `4` for F32).
    pub elem_bytes: u32,
}

impl FixedPointMicroLoopSpec {
    pub const fn matrix_elems(&self) -> u32 {
        self.matrix_extent[0].saturating_mul(self.matrix_extent[1])
    }
}

/// Physical residency chosen for a [`FixedPointMicroLoopSpec`].
/// DRAM materialization across iterations is unrepresentable by construction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MicroLoopResidency {
    /// 0-SMEM, 0-DRAM, 0-barrier warp-shuffle register micro-loop
    /// (`rows * cols <= subgroup_width`, e.g. 16 lanes for `4x4` Sinkhorn).
    WarpShuffleRegisters {
        active_lanes: u32,
        subgroup_width: u32,
        row_xor_masks: Vec<u32>,
        col_xor_masks: Vec<u32>,
    },
    /// 0-DRAM threadgroup scratchpad residency for `subgroup_width < elems <= 256`.
    ThreadgroupSmem { smem_bytes: u32 },
}

/// Sealed schedule contract for a bounded small-matrix fixed-point micro-loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixedPointMicroLoopSchedule {
    pub residency: MicroLoopResidency,
    /// Shared memory required (`0` for `WarpShuffleRegisters`).
    pub smem_bytes: u32,
    /// Global DRAM round-trip bytes across all iterations (always `0`).
    pub dram_roundtrip_bytes: u32,
    /// Workgroup barrier count per iteration (`0` for `WarpShuffleRegisters`).
    pub barrier_count: u32,
    /// Subgroup XOR shuffles per iteration (`4` for `4x4`: `xor 1, 2, 4, 8`).
    pub shuffles_per_iter: u32,
    /// Number of separate kernel launches eliminated by in-register micro-loop fusion.
    pub eliminated_launches: u32,
}

/// Maximum small-matrix element count eligible for in-register / on-chip
/// `FixedPointMicroLoop` residency (`16 x 16 = 256` floats = 1 KiB).
pub const MAX_MICRO_LOOP_ELEMS: u32 = 256;

fn power_of_two_butterfly_masks(count: u32, stride: u32) -> Vec<u32> {
    let mut masks = Vec::new();
    let mut step = 1u32;
    while step < count {
        masks.push(step * stride);
        step <<= 1;
    }
    masks
}

/// Schedule a bounded small-matrix fixed-point micro-loop strictly from
/// [`TargetContext`] subgroup width and scratchpad capacity.
///
/// For `4x4` Sinkhorn-Knopp (`16` floats) on any target with `subgroup_width >= 16`,
/// schedules a **0-SMEM, 0-DRAM, 0-barrier 16-lane warp-shuffle register micro-loop**
/// with `row_xor_masks = [1, 2]` and `col_xor_masks = [4, 8]`.
pub fn schedule_fixed_point_micro_loop(
    spec: &FixedPointMicroLoopSpec,
    target: &TargetContext,
) -> Result<FixedPointMicroLoopSchedule, String> {
    let [rows, cols] = spec.matrix_extent;
    if rows == 0 || cols == 0 {
        return Err("FixedPointMicroLoop matrix_extent must be non-zero".to_string());
    }
    if spec.iterations == 0 {
        return Err("FixedPointMicroLoop iterations must be > 0".to_string());
    }
    if spec.elem_bytes == 0 {
        return Err("FixedPointMicroLoop elem_bytes must be > 0".to_string());
    }
    let elems = spec.matrix_elems();
    if elems > MAX_MICRO_LOOP_ELEMS {
        return Err(format!(
            "FixedPointMicroLoop extent {rows}x{cols} ({elems} elems) exceeds on-chip cap {MAX_MICRO_LOOP_ELEMS}"
        ));
    }

    let sg = preferred_subgroup_width(target);
    if elems <= sg && rows.is_power_of_two() && cols.is_power_of_two() {
        // Assign 1 element per lane across `0..elems`: `row = lane / cols`, `col = lane % cols`.
        let row_xor_masks = power_of_two_butterfly_masks(cols, 1);
        let col_xor_masks = power_of_two_butterfly_masks(rows, cols);
        let shuffles_per_iter = (row_xor_masks.len() + col_xor_masks.len()) as u32;
        return Ok(FixedPointMicroLoopSchedule {
            residency: MicroLoopResidency::WarpShuffleRegisters {
                active_lanes: elems,
                subgroup_width: sg,
                row_xor_masks,
                col_xor_masks,
            },
            smem_bytes: 0,
            dram_roundtrip_bytes: 0,
            barrier_count: 0,
            shuffles_per_iter,
            eliminated_launches: spec.iterations.saturating_sub(1),
        });
    }

    let smem_bytes = elems.saturating_mul(spec.elem_bytes);
    if smem_bytes > target.max_smem_bytes_per_cta {
        return Err(format!(
            "FixedPointMicroLoop smem {smem_bytes} B exceeds per-CTA cap {} B on {}",
            target.max_smem_bytes_per_cta, target.name
        ));
    }
    Ok(FixedPointMicroLoopSchedule {
        residency: MicroLoopResidency::ThreadgroupSmem { smem_bytes },
        smem_bytes,
        dram_roundtrip_bytes: 0,
        barrier_count: 2,
        shuffles_per_iter: 0,
        eliminated_launches: spec.iterations.saturating_sub(1),
    })
}

fn block_has_global_mutation(block: &Block) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Store { .. } | Stmt::Repack { .. } | Stmt::Atomic { .. } => return true,
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_global_mutation(then_block) || block_has_global_mutation(else_block) {
                    return true;
                }
            }
            Stmt::For { body, .. } => {
                if block_has_global_mutation(body) {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if block_has_global_mutation(cond_block) || block_has_global_mutation(body) {
                    return true;
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    false
}

/// Structurally detect a bounded, side-effect-free small-matrix fixed-point
/// loop inside a `seismic-loop-ir` [`Block`] (e.g. 20-iter `4x4` Sinkhorn-Knopp).
///
/// Returns `None` if no bounded constant-trip `Stmt::For` loop exists, if the
/// loop body performs global stores/atomics, or if `matrix_extent` exceeds
/// [`MAX_MICRO_LOOP_ELEMS`].
pub fn detect_fixed_point_micro_loop(
    block: &Block,
    matrix_extent: [u32; 2],
) -> Option<FixedPointMicroLoopSpec> {
    let [rows, cols] = matrix_extent;
    let elems = rows.checked_mul(cols)?;
    if elems == 0 || elems > MAX_MICRO_LOOP_ELEMS {
        return None;
    }
    for (_, stmt) in &block.stmts {
        if let Stmt::For {
            start: SymExpr::Const(lo),
            end: SymExpr::Const(hi),
            step: SymExpr::Const(st),
            body,
            ..
        } = stmt
        {
            if *st <= 0 || *hi <= *lo {
                continue;
            }
            let trips = ((*hi - *lo) + (*st - 1)) / *st;
            if trips <= 0 || block_has_global_mutation(body) {
                continue;
            }
            return Some(FixedPointMicroLoopSpec {
                matrix_extent,
                iterations: trips as u32,
                axes: [NormAxis::RowSum, NormAxis::ColSum],
                elem_bytes: 4,
            });
        }
    }
    None
}

// ---- 3. Attention Pipe-Balance Ratio (rho = 2 * D * R_SFU / R_TC) ----

/// Softmax exponential strategy selected by the universal pipe-balance law.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SoftmaxExp2Strategy {
    /// Hardware SFU transcendental (`MUFU` / `v_exp_f32` / `fast::exp2`),
    /// selected when `rho > 4.0` (SFU share `< 25%` of GEMM time).
    HardwareSfu,
    /// Hybrid FMA cubic-polynomial `exp2` + conditional rescaling (or 2-wave
    /// SFU/WMMA ping-pong), selected when `rho <= 4.0` (`T_SFU / T_GEMM >= 25%`).
    HybridPolyExp2ConditionalRescale,
}

/// Attention tile, register, and scratchpad geometry derived strictly from
/// [`TargetContext`] and [`TargetPhysics`].
///
/// Note: tile ranking in [`attention_pipe_balance_policy`] uses an analytical
/// heuristic score (not a certified performance floor bound).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusedContractionTileSchedule {
    pub br: u32,
    pub bc: u32,
    pub bd: u32,
    pub br_wave: u32,
    pub waves_per_cta: u32,
    pub estimated_vgprs_per_thread: u32,
    /// Resident waves per SM/CU (`ctas_per_sm * waves_per_cta`).
    ///
    /// Legacy field name kept for API compatibility; use
    /// [`FusedContractionTileSchedule::resident_waves_per_cu`] for clarity.
    pub waves_per_simd: u32,
    pub smem_bytes_per_cta: u32,
    pub kv_stages: u8,
    pub zero_smem_score_residency: bool,
    pub nontemporal_kv_only: bool,
}

impl FusedContractionTileSchedule {
    /// Resident waves per SM/CU (`ctas_per_sm * waves_per_cta`).
    pub const fn resident_waves_per_cu(&self) -> u32 {
        self.waves_per_simd
    }
}

/// Complete attention pipe-balance & tiling policy returned by
/// [`attention_pipe_balance_policy`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionPipeBalancePolicy {
    pub head_dim: u32,
    /// Universal pipe-balance ratio `rho = T_GEMM / T_SFU = 2 * D * R_SFU / R_TC`.
    pub pipe_balance_rho: f64,
    /// Reciprocal SFU-to-GEMM ratio `1 / rho = T_SFU / T_GEMM`.
    pub sfu_to_gemm_ratio: f64,
    pub exp2_strategy: SoftmaxExp2Strategy,
    /// Enable conditional `O` rescaling when `rho <= 4.0`.
    pub conditional_rescaling: bool,
    /// Mandate 2-wave SFU/WMMA ping-pong whenever `T_SFU / T_GEMM >= 0.25` (`rho <= 4.0`).
    pub require_two_wave_sfu_ping_pong: bool,
    pub tile: FusedContractionTileSchedule,
}

/// Compute the universal attention pipe-balance policy and hardware-optimal
/// tile geometry strictly from `(head_dim, target, physics)` — zero SKU checks.
///
/// Compares hardware SFU softmax (`max(T_GEMM, T_SFU + T_vec_softmax)`) against
/// hybrid vector-FMA polynomial `exp2` + conditional rescaling
/// (`max(T_GEMM, T_hybrid_exp2 + T_vec_cond)`) directly from `tc_fma_ops_per_clk`,
/// `sfu_ops_per_clk`, and `vec_fp32_tflops`.
pub fn attention_pipe_balance_policy(
    head_dim: u32,
    target: &TargetContext,
    physics: &TargetPhysics,
) -> Result<AttentionPipeBalancePolicy, String> {
    if head_dim == 0 {
        return Err("attention head_dim must be > 0".to_string());
    }
    physics.validate()?;

    let tile = derive_attention_tile(head_dim, target, physics)?;

    let pipe_balance_rho =
        (2.0 * f64::from(head_dim) * physics.sfu_ops_per_clk) / physics.tc_fma_ops_per_clk;
    let sfu_to_gemm_ratio = 1.0 / pipe_balance_rho;

    // Derive pipe crossover directly from hardware throughput rates (clocks per score):
    // - One GEMM phase (`QK^T` or `PV`): `D / R_TC`
    // - Hardware SFU `exp2`: `1 / R_SFU`
    // - Vector FMA polynomial `exp2` (degree-4 Horner + range reduction = 6 FMAs): `6 / R_vec_fma`
    // - Vector softmax ops (`scale, max, sub, add, cvt` = 5 ops) + `O` rescale (`D / Bc` FMAs)
    let vec_fma_ops_per_clk = ((physics.vec_fp32_tflops * 1_000.0)
        / (2.0 * f64::from(physics.num_sms) * physics.clock_ghz))
        .max(1e-6);
    let t_gemm_phase = f64::from(head_dim) / physics.tc_fma_ops_per_clk;
    let t_sfu = 1.0 / physics.sfu_ops_per_clk;
    let t_vec_poly = 6.0 / vec_fma_ops_per_clk;
    let t_vec_softmax = (5.0 + f64::from(head_dim) / f64::from(tile.bc.max(1))) / vec_fma_ops_per_clk;
    let t_vec_cond = 5.0 / vec_fma_ops_per_clk;
    let t_hybrid_exp2 = 1.0 / (physics.sfu_ops_per_clk + vec_fma_ops_per_clk / 6.0);
    let t_hw = t_gemm_phase.max(t_sfu + t_vec_softmax);
    let t_hybrid = t_gemm_phase.max(t_hybrid_exp2 + t_vec_cond);
    let sfu_bottlenecked = t_vec_poly < t_sfu && t_hw > t_hybrid;

    let exp2_strategy = if sfu_bottlenecked {
        SoftmaxExp2Strategy::HybridPolyExp2ConditionalRescale
    } else {
        SoftmaxExp2Strategy::HardwareSfu
    };

    Ok(AttentionPipeBalancePolicy {
        head_dim,
        pipe_balance_rho,
        sfu_to_gemm_ratio,
        exp2_strategy,
        conditional_rescaling: sfu_bottlenecked,
        require_two_wave_sfu_ping_pong: sfu_bottlenecked,
        tile,
    })
}

/// Closed-form physics tile solver over `(bd, br, bc, waves_per_cta, kv_stages, q_in_regs)`
/// minimizing `T_tile = (max(T_tc, T_sfu, T_mem) + T_q_smem + T_barrier) / (br * bc)`
/// strictly over SMEM/RF-feasible tiles from [`TargetContext`] and [`TargetPhysics`].
fn derive_attention_tile(
    head_dim: u32,
    target: &TargetContext,
    physics: &TargetPhysics,
) -> Result<FusedContractionTileSchedule, String> {
    let sg = preferred_subgroup_width(target);
    let elem_b = physics.active_operand_bytes;
    let s_max = target.max_smem_bytes_per_cta;

    let bd_candidates: [u32; 2] = if head_dim <= 128 {
        [head_dim, 0]
    } else {
        [head_dim, 128]
    };

    let rf_pool_bytes = u64::from(target.max_regs_per_sm).saturating_mul(4);
    let min_mma_m = target
        .supported_mmas
        .iter()
        .map(|spec| spec.m)
        .filter(|&m| m > 0)
        .min()
        .unwrap_or(8);

    let sm_dram_b_per_clk =
        (physics.stream_bw_gb_s / (f64::from(physics.num_sms) * physics.clock_ghz)).max(1e-6);
    let sm_l2_b_per_clk = (physics.l2_bw_gb_s.max(physics.stream_bw_gb_s)
        / (f64::from(physics.num_sms) * physics.clock_ghz))
        .max(1e-6);
    let sm_bw_b_per_ns = (physics.stream_bw_gb_s / f64::from(physics.num_sms)).max(1e-6);
    let b_req_per_sm = (sm_bw_b_per_ns * physics.mem_latency_ns).max(1.0);
    let bytes_per_lane = f64::from(physics.max_load_vector_bytes.clamp(4, 16));

    let mut best: Option<((i64, u32, u32, u32), FusedContractionTileSchedule)> = None;

    for &bd in &bd_candidates {
        if bd == 0 {
            continue;
        }
        let d_split = bd < head_dim;
        let d_chunks = head_dim.div_ceil(bd).max(1);

        for &br in &[128u32, 64, 32] {
            for &bc in &[64u32, 32] {
                let kv_stage_bytes = match bc.checked_mul(bd).and_then(|v| v.checked_mul(elem_b)) {
                    Some(v) => v,
                    None => continue,
                };

                for &waves_per_cta in &[8u32, 4] {
                    let threads_per_cta = waves_per_cta.saturating_mul(sg);
                    if threads_per_cta > target.max_threads_per_cta
                        || waves_per_cta > physics.max_warps_per_sm
                        || br % waves_per_cta != 0
                    {
                        continue;
                    }
                    let br_wave = br / waves_per_cta;
                    if br_wave < 8 {
                        continue;
                    }

                    for &kv_stages in &[2u8, 1] {
                        for &q_in_regs in &[true, false] {
                            // D-split MLA reloads Q slices across D-chunks through scratchpad.
                            if physics.has_opaque_cooperative_tensor && d_split && q_in_regs {
                                continue;
                            }

                            let q_bytes = if q_in_regs {
                                0
                            } else {
                                match br.checked_mul(bd).and_then(|v| v.checked_mul(elem_b)) {
                                    Some(v) => v,
                                    None => continue,
                                }
                            };
                            let p_smem_bytes = if physics.has_opaque_cooperative_tensor {
                                if d_split {
                                    br.saturating_mul(bc).saturating_mul(elem_b)
                                } else {
                                    0
                                }
                            } else if physics.dynamic_caching_union_tax {
                                br.saturating_mul(bc).saturating_mul(elem_b)
                            } else {
                                0
                            };
                            let kv_bytes = kv_stage_bytes.saturating_mul(u32::from(kv_stages));
                            let smem_bytes = q_bytes
                                .saturating_add(kv_bytes)
                                .saturating_add(p_smem_bytes);
                            if smem_bytes > s_max {
                                continue;
                            }

                            // Register footprint derived from accumulator (`O`), score (`S`),
                            // optional register-resident `Q`, and softmax control state.
                            let o_regs = br_wave.saturating_mul(bd).div_ceil(sg);
                            let s_regs = br_wave.saturating_mul(bc).div_ceil(sg);
                            let q_regs = if q_in_regs {
                                br_wave
                                    .saturating_mul(bd)
                                    .saturating_mul(elem_b)
                                    .div_ceil(sg.saturating_mul(4))
                            } else {
                                0
                            };
                            let raw_regs = if physics.has_opaque_cooperative_tensor {
                                o_regs.saturating_add(s_regs).saturating_add(q_regs).saturating_add(8)
                            } else if q_in_regs {
                                let kv_regs = 8u32.saturating_mul(1 + elem_b);
                                let softmax_ctrl_regs = br_wave.saturating_mul(2).saturating_add(8);
                                o_regs
                                    .saturating_add(s_regs)
                                    .saturating_add(q_regs)
                                    .saturating_add(kv_regs)
                                    .saturating_add(softmax_ctrl_regs)
                            } else {
                                let ctrl_regs = if p_smem_bytes > 0 { 16 } else { 32 };
                                o_regs.saturating_add(s_regs).saturating_add(ctrl_regs)
                            };
                            let aligned_regs = align_regs(raw_regs, target.reg_alloc_granularity);
                            if aligned_regs > target.max_regs_per_thread {
                                continue;
                            }

                            // Exact CTA-granular occupancy from hardware capacities (zero lookup tables).
                            let ctas_by_regs = if physics.dynamic_caching_union_tax {
                                let per_cta_pool = u64::from(aligned_regs)
                                    .saturating_mul(u64::from(threads_per_cta))
                                    .saturating_mul(4)
                                    .saturating_add(u64::from(smem_bytes));
                                (rf_pool_bytes / per_cta_pool.max(1)) as u32
                            } else {
                                target.max_regs_per_sm
                                    / aligned_regs.saturating_mul(threads_per_cta).max(1)
                            };
                            let ctas_by_smem = if smem_bytes > 0 {
                                target.max_smem_bytes_per_sm / smem_bytes
                            } else {
                                target.max_ctas_per_sm
                            };
                            let ctas_by_warps = physics.max_warps_per_sm / waves_per_cta;
                            let ctas_per_sm = ctas_by_regs
                                .min(ctas_by_smem)
                                .min(ctas_by_warps)
                                .min(target.max_ctas_per_sm);
                            if ctas_per_sm == 0 {
                                continue;
                            }
                            let resident_waves_per_cu = ctas_per_sm.saturating_mul(waves_per_cta);

                            // Closed-form clocks per attention score element:
                            // `T_tile = (T_step + T_q_smem + T_barrier) / (br * bc)`
                            let mma_eff = (f64::from(br_wave) / f64::from(min_mma_m)).min(1.0);
                            let scores = f64::from(br) * f64::from(bc);
                            let t_tc_clks = (2.0 * scores * f64::from(head_dim))
                                / (physics.tc_fma_ops_per_clk * mma_eff);
                            let t_sfu_clks = scores / physics.sfu_ops_per_clk;

                            let b_flight =
                                f64::from(resident_waves_per_cu) * f64::from(sg) * bytes_per_lane;
                            let eta_mlp = (b_flight / b_req_per_sm).min(1.0).max(1e-3);
                            let kv_dram_bytes =
                                2.0 * f64::from(bc) * f64::from(head_dim) * f64::from(elem_b);
                            let t_mem_clks = kv_dram_bytes / (sm_dram_b_per_clk * eta_mlp);

                            let t_compute_clks = t_tc_clks.max(t_sfu_clks);
                            let t_step_clks = if kv_stages >= 2 {
                                t_compute_clks.max(t_mem_clks)
                            } else {
                                t_compute_clks + t_mem_clks
                            };
                            let t_q_smem_clks = if q_in_regs {
                                0.0
                            } else {
                                (f64::from(br) * f64::from(head_dim) * f64::from(elem_b))
                                    / sm_l2_b_per_clk
                            };
                            // 2 CTA barriers per D-chunk (KV stage load + P/O sync),
                            // amortized across concurrent CTAs on the SM.
                            let t_barrier_clks = (2.0 * f64::from(d_chunks) * f64::from(waves_per_cta))
                                / f64::from(ctas_per_sm);
                            let clks_per_score =
                                (t_step_clks + t_q_smem_clks + t_barrier_clks) / scores;
                            let score_fixed = (clks_per_score * 1_000_000.0).round() as i64;

                            let key = (
                                score_fixed,
                                u32::MAX - resident_waves_per_cu,
                                u32::MAX - br,
                                smem_bytes,
                            );

                            let schedule = FusedContractionTileSchedule {
                                br,
                                bc,
                                bd,
                                br_wave,
                                waves_per_cta,
                                estimated_vgprs_per_thread: aligned_regs,
                                waves_per_simd: resident_waves_per_cu,
                                smem_bytes_per_cta: smem_bytes,
                                kv_stages,
                                zero_smem_score_residency: physics.has_opaque_cooperative_tensor,
                                nontemporal_kv_only: q_in_regs && !physics.dynamic_caching_union_tax,
                            };

                            if best.as_ref().is_none_or(|(best_key, _)| key < *best_key) {
                                best = Some((key, schedule));
                            }
                        }
                    }
                }
            }
        }
    }

    best.map(|(_, sched)| sched).ok_or_else(|| {
        format!(
            "target {} cannot fit any valid attention tile (smem_cap={} B, max_regs={})",
            target.name, target.max_smem_bytes_per_cta, target.max_regs_per_thread
        )
    })
}

// ---- 4. Little's Law Software-Pipelining & Prefetch Overlap Plan ----

/// Add `+16B` bank-conflict padding when a 16B-aligned SMEM/LDS/TG-SRAM row
/// stride is a multiple of 64B (64B/128B/256B -> 4–8-way conflicts on 32-bank
/// shared memory). Single owner shared by schedule SMEM sizing and codegen.
#[inline]
pub const fn bank_conflict_padded_stride(raw_bytes: u32) -> u32 {
    let rem = raw_bytes % 16;
    let aligned = if rem == 0 {
        raw_bytes
    } else {
        raw_bytes.saturating_add(16 - rem)
    };
    if aligned >= 64 && aligned % 64 == 0 {
        aligned.saturating_add(16)
    } else {
        aligned
    }
}

/// Physical stage transport class for [`derive_pipeline_overlap_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineStageMode {
    /// Hardware asynchronous copy (`TMA` or `cp.async`) supporting deep multi-stage queues.
    HardwareAsync {
        /// True for warp-specialized TMA producer/consumer pipelines (adds +1 stage
        /// to decouple asynchronous producer/consumer phase turnaround).
        warp_specialized: bool,
    },
    /// Synchronous GPU global->shared staging (`Vector16Copy`, `SwarToSmem`,
    /// `ExactSignedI8Scale2`): double-buffers (`<= 2` stages) when 2 stages fit
    /// in SMEM/LDS/TG-SRAM.
    SyncSmem {
        /// True when the tile copy can split `ld_global -> regs` before MMA and
        /// `st_shared` after MMA without exceeding the register budget.
        register_buffer_eligible: bool,
    },
    /// Direct global/device tensor reads (zero operand SMEM staging; `stage_count = 1`).
    DirectDevice,
    /// CPU tiled SIMD pipeline (`stage_count = 1`, Little's Law `cpu_prefetch_bytes`).
    Cpu,
}

/// Geometry and memory footprint inputs for [`derive_pipeline_overlap_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineOverlapQuery {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    /// Global bytes loaded per K-tile per CTA (A + B codes & scales).
    pub tile_global_bytes: u32,
    /// Shared memory bytes consumed per pipeline stage (codes + staged scales + mbarriers).
    pub stage_smem_bytes: u32,
    /// Fixed shared memory bytes that do not scale with `stage_count` (epilogue, s32 stage, etc.).
    pub fixed_smem_bytes: u32,
    /// Target resident CTAs per SM/CU to preserve occupancy when sizing SMEM stages.
    pub ctas_per_sm_target: u32,
    pub mode: PipelineStageMode,
}

/// Closed-form Little's Law software-pipelining & prefetch overlap plan derived
/// strictly from [`TargetPhysics`] and [`TargetContext`] (zero SKU tables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineOverlapPlan {
    /// Number of SMEM/LDS/TG-SRAM pipeline stages (`0` if even 1 stage exceeds SMEM cap).
    pub stage_count: u8,
    /// On non-`cp.async` GPUs, split `ld_global -> regs` before MMA and `st_shared`
    /// after MMA so global load latency hides behind MMA instead of stalling on
    /// `s_waitcnt vmcnt(0)` before compute.
    pub register_buffered_copy: bool,
    /// Little's Law CPU prefetch lookahead distance in bytes (64B-aligned; `0` on GPUs).
    pub cpu_prefetch_bytes: u32,
}

/// Derive the optimal SMEM pipeline stage count, register-buffered copy policy,
/// and CPU prefetch lookahead distance strictly from [`TargetPhysics`] and
/// [`TargetContext`] via Little's Law.
pub fn derive_pipeline_overlap_plan(
    query: PipelineOverlapQuery,
    target: &TargetContext,
    physics: &TargetPhysics,
) -> PipelineOverlapPlan {
    match query.mode {
        PipelineStageMode::DirectDevice => PipelineOverlapPlan {
            stage_count: u8::from(query.fixed_smem_bytes <= target.max_smem_bytes_per_cta),
            register_buffered_copy: false,
            cpu_prefetch_bytes: 0,
        },
        PipelineStageMode::Cpu => {
            let num_cores = f64::from(physics.num_sms.max(1));
            let bw_per_core_b_per_ns = physics.stream_bw_gb_s / num_cores;
            let raw_bytes = (bw_per_core_b_per_ns * physics.mem_latency_ns).ceil() as u32;
            let l1_budget = 16 * 1024u32;
            let clamped = raw_bytes.clamp(64, l1_budget);
            let aligned = clamped.div_ceil(64) * 64;
            PipelineOverlapPlan {
                stage_count: 1,
                register_buffered_copy: false,
                cpu_prefetch_bytes: aligned,
            }
        }
        PipelineStageMode::HardwareAsync { warp_specialized } => {
            let ctas_per_sm = query.ctas_per_sm_target.max(1);
            let smem_cap = target
                .max_smem_bytes_per_cta
                .min(target.max_smem_bytes_per_sm / ctas_per_sm);
            if query.fixed_smem_bytes > smem_cap || query.stage_smem_bytes == 0 {
                return PipelineOverlapPlan {
                    stage_count: 0,
                    register_buffered_copy: false,
                    cpu_prefetch_bytes: 0,
                };
            }
            let s_max = smem_cap
                .saturating_sub(query.fixed_smem_bytes)
                / query.stage_smem_bytes;
            if s_max == 0 {
                return PipelineOverlapPlan {
                    stage_count: 0,
                    register_buffered_copy: false,
                    cpu_prefetch_bytes: 0,
                };
            }
            let active_ctas = f64::from(physics.num_sms.max(1).saturating_mul(ctas_per_sm));
            let stream_bw_per_cta = physics.stream_bw_gb_s / active_ctas;
            let l2_bw_per_cta =
                physics.l2_bw_gb_s.max(physics.stream_bw_gb_s) / active_ctas;
            let tc_per_cta = (physics.tc_tflops * 1e3) / active_ctas;

            let flops_per_step = 2.0
                * f64::from(query.tile_m.max(1))
                * f64::from(query.tile_n.max(1))
                * f64::from(query.tile_k.max(1));
            let t_compute_ns = flops_per_step / tc_per_cta.max(1e-6);
            let tile_bytes_f = f64::from(query.tile_global_bytes.max(1));
            let t_xfer_ns = tile_bytes_f / l2_bw_per_cta.max(1e-6);
            let t_step_ns = t_compute_ns.max(t_xfer_ns).max(1.0);

            let bif_cta = stream_bw_per_cta * physics.mem_latency_ns;
            let in_flight_lat = (physics.mem_latency_ns / t_step_ns).ceil() as u32;
            let in_flight_bw = (bif_cta / tile_bytes_f).ceil() as u32;
            let s_req = 1u32
                .saturating_add(in_flight_lat.max(in_flight_bw).max(1))
                .saturating_add(u32::from(warp_specialized));

            let stage_count = if s_max < 2 {
                s_max as u8
            } else {
                s_req.clamp(2, s_max.min(u32::from(u8::MAX))) as u8
            };
            PipelineOverlapPlan {
                stage_count,
                register_buffered_copy: false,
                cpu_prefetch_bytes: 0,
            }
        }
        PipelineStageMode::SyncSmem {
            register_buffer_eligible,
        } => {
            let ctas_per_sm = query.ctas_per_sm_target.max(1);
            let smem_cap = target
                .max_smem_bytes_per_cta
                .min(target.max_smem_bytes_per_sm / ctas_per_sm);
            if query.fixed_smem_bytes > smem_cap || query.stage_smem_bytes == 0 {
                return PipelineOverlapPlan {
                    stage_count: 0,
                    register_buffered_copy: false,
                    cpu_prefetch_bytes: 0,
                };
            }
            let s_max = smem_cap
                .saturating_sub(query.fixed_smem_bytes)
                / query.stage_smem_bytes;
            let stage_count = s_max.min(2) as u8;
            PipelineOverlapPlan {
                stage_count,
                register_buffered_copy: register_buffer_eligible && stage_count >= 2,
                cpu_prefetch_bytes: 0,
            }
        }
    }
}

#[cfg(test)]
mod overlap_tests {
    use super::*;

    #[test]
    fn derive_pipeline_overlap_plan_rtx5090_tma_derives_3_to_5_stages() {
        let rtx5090_target = TargetContext {
            name: "rtx5090".to_string(),
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 24,
            supported_subgroup_sizes: [32, 0],
            supported_mmas: Vec::new(),
            max_grid_dim: None,
            supports_shared_u16: true,
            supports_in_dispatch_host_poll: true,
        };
        let rtx5090_physics = TargetPhysics {
            num_sms: 170,
            l2_bytes: 96 * 1024 * 1024,
            stream_bw_gb_s: 1792.0,
            vec_fp32_tflops: 104.8,
            tc_tflops: 1676.0,
            tc_fma_ops_per_clk: 2048.0,
            sfu_ops_per_clk: 32.0,
            clock_ghz: 2.41,
            launch_overhead_us: 2.0,
            has_pdl: true,
            dynamic_caching_union_tax: false,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 1,
            mem_latency_ns: 350.0,
            l2_bw_gb_s: 10000.0,
            max_warps_per_sm: 48,
            max_load_vector_bytes: 16,
        };

        // 128x128x128 NVFP4 TMA -> 3 stages
        let p_128x128 = derive_pipeline_overlap_plan(
            PipelineOverlapQuery {
                tile_m: 128,
                tile_n: 128,
                tile_k: 128,
                tile_global_bytes: 18432,
                stage_smem_bytes: 18448,
                fixed_smem_bytes: 128,
                ctas_per_sm_target: 1,
                mode: PipelineStageMode::HardwareAsync {
                    warp_specialized: true,
                },
            },
            &rtx5090_target,
            &rtx5090_physics,
        );
        assert_eq!(p_128x128.stage_count, 3);
        assert!(!p_128x128.register_buffered_copy);

        // 128x64x128 NVFP4 TMA -> 4 stages
        let p_128x64 = derive_pipeline_overlap_plan(
            PipelineOverlapQuery {
                tile_m: 128,
                tile_n: 64,
                tile_k: 128,
                tile_global_bytes: 13824,
                stage_smem_bytes: 13840,
                fixed_smem_bytes: 128,
                ctas_per_sm_target: 1,
                mode: PipelineStageMode::HardwareAsync {
                    warp_specialized: true,
                },
            },
            &rtx5090_target,
            &rtx5090_physics,
        );
        assert_eq!(p_128x64.stage_count, 4);

        // 64x64x128 NVFP4 TMA -> 5 stages
        let p_64x64 = derive_pipeline_overlap_plan(
            PipelineOverlapQuery {
                tile_m: 64,
                tile_n: 64,
                tile_k: 128,
                tile_global_bytes: 9216,
                stage_smem_bytes: 9232,
                fixed_smem_bytes: 128,
                ctas_per_sm_target: 1,
                mode: PipelineStageMode::HardwareAsync {
                    warp_specialized: true,
                },
            },
            &rtx5090_target,
            &rtx5090_physics,
        );
        assert_eq!(p_64x64.stage_count, 5);

        // SyncSmem (SwarToSmem / RDNA3 / Metal 3.2): 2 stages when 2 stages + epilogue fit,
        // 1 stage when only 1 fits, and register_buffered_copy enabled when eligible.
        let rdna3_target = TargetContext {
            name: "rdna3".to_string(),
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            ..rtx5090_target.clone()
        };
        let p_sync_2 = derive_pipeline_overlap_plan(
            PipelineOverlapQuery {
                tile_m: 64,
                tile_n: 64,
                tile_k: 32,
                tile_global_bytes: 8192,
                stage_smem_bytes: 9216,
                fixed_smem_bytes: 8192,
                ctas_per_sm_target: 1,
                mode: PipelineStageMode::SyncSmem {
                    register_buffer_eligible: true,
                },
            },
            &rdna3_target,
            &rtx5090_physics,
        );
        assert_eq!(p_sync_2.stage_count, 2);
        assert!(p_sync_2.register_buffered_copy);

        let p_sync_1 = derive_pipeline_overlap_plan(
            PipelineOverlapQuery {
                tile_m: 64,
                tile_n: 64,
                tile_k: 32,
                tile_global_bytes: 8192,
                stage_smem_bytes: 14 * 1024,
                fixed_smem_bytes: 12 * 1024,
                ctas_per_sm_target: 1,
                mode: PipelineStageMode::SyncSmem {
                    register_buffer_eligible: true,
                },
            },
            &rdna3_target,
            &rtx5090_physics,
        );
        assert_eq!(p_sync_1.stage_count, 1);
        assert!(!p_sync_1.register_buffered_copy);
    }

    #[test]
    fn recurrence_selection_handles_single_feasible_plan_and_no_crossover() {
        let problem = RecurrenceProblem {
            algebra: RecurrenceAlgebra::ScalarGatedHouseholder,
            seq_len_m: 512,
            head_dim_k: 64,
            head_dim_v: 64,
            num_v_heads: 32,
            model_dim: 2048,
            operand_elem_bytes: 2,
            requires_step_exact_stop: false,
            output_proj_liveness_disjoint: false,
        };
        // 1. Target with 0 SMEM: chunked tile is infeasible, sequential FusedRecurrentStep
        //    is feasible -> select_recurrence_strategy must succeed with FusedRecurrentStep.
        let target = TargetContext {
            name: "test-gpu".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 65536,
            max_smem_bytes_per_sm: 65536,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let phys = TargetPhysics::reference_for_tests();
        let mut zero_smem_target = target.clone();
        zero_smem_target.max_smem_bytes_per_cta = 0;
        zero_smem_target.max_smem_bytes_per_sm = 0;
        let sel_zero_smem = select_recurrence_strategy(&problem, &zero_smem_target, &phys)
            .expect("0-SMEM target must still select feasible FusedRecurrentStep");
        assert!(
            matches!(sel_zero_smem.strategy, RecurrenceStrategy::FusedRecurrentStep { .. }),
            "expected FusedRecurrentStep when chunked is infeasible, got {:?}",
            sel_zero_smem.strategy
        );
        assert_eq!(sel_zero_smem.m_chunk_crossover, u32::MAX);

        // 2. When TC throughput is slower than vector FP32 (so chunked NEVER beats sequential
        //    over 1..=search_hi), an unsuccessful crossover search must NOT treat
        //    seq_len_m == search_hi as a chunk win!
        let mut slow_tc_phys = phys.clone();
        slow_tc_phys.tc_tflops = slow_tc_phys.vec_fp32_tflops * 0.25;
        let sel_no_cross = select_recurrence_strategy(&problem, &target, &slow_tc_phys)
            .expect("slow-TC target must select FusedRecurrentStep");
        assert!(
            matches!(sel_no_cross.strategy, RecurrenceStrategy::FusedRecurrentStep { .. }),
            "unsuccessful crossover search must NOT treat upper endpoint as chunk win, got {:?}",
            sel_no_cross.strategy
        );
        assert_eq!(sel_no_cross.m_chunk_crossover, u32::MAX);
    }
}
