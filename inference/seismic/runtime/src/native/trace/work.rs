//! Demand of the selected physical launch and pre-realization semantic floor.
//! Requested operand bytes are neither allocation capacity nor observed DRAM
//! transactions. The measured service reference and compiler forecast (`U_pred`)
//! are kept strictly separate from the certified pre-realization semantic floor `L`.
use crate::execution::{
    PreparedCompiledKernel,
    dispatch::{DispatchTensorSource, PreparedKernelLaunch, eval_sym_expr},
};
use crate::hardware_profile::{CalibrationApplicability, HARDWARE_PROBE_REV};
use seismic_lang::entry::TensorAccess;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry::RepresentationKind;
use seismic_lang::types::DType;
use seismic_loop_ir::{SymExpr, TensorId};
use seismic_measure::floor::{
    ComputeOpConvention, ComputeServiceAxis, FloorComparison, MeasuredExecutionTime,
    PhysicalTensorSlice, ProblemIdentity, RateCeilingKind, ResidencyScope, ServiceDemand,
    ServiceEnvelope, ServiceRatio, ServiceTimeBound, ServiceWindow, StepComputeDemand,
    StepExternalIoDemand, StepFloorEvaluation, StepHardwarePeakEnvelope, StepSemanticFloor,
    TimingBoundary, UnknownGapReason,
};
use seismic_operand::{DevicePhysics, MatrixElem, OperandFormat, PhysicalService};
use seismic_schedule::{
    ScheduledKernel, ScheduledNodeKind, format_matches_mma, tensor_physical_bytes,
    planner::{MissingServiceRates, PhysicalCandidateSpec, evaluate_physical_candidates},
};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct TracedWork {
    /// Fastest individual samples for the opened device, in decimal units.
    /// No extrapolation from clock speed, GPU family or core count.
    pub observed_peak_read_gb_s: Option<f64>,
    pub observed_peak_vector_tflop_s: Option<f64>,
    pub observed_peak_matrix_tflop_s: Option<f64>,
    pub observed_peak_pipe_tflop_s: Option<f64>,
    pub accessed_bytes: Option<u64>,
    pub flops: Option<f64>,
    pub compulsory_bytes: Option<u64>,
    pub compulsory_flops: Option<u64>,
    pub compulsory_reference_us: Option<f64>,
    pub memory_reference_us: Option<f64>,
    pub compute_reference_us: Option<f64>,
    /// Certified pre-realization semantic floor comparison (`L` vs measured `U`
    /// at matching `TimingBoundary::DeviceBusy`), using `seismic_measure::floor`
    /// directly without duplicate wrappers.
    pub semantic_floor: Option<FloorComparison>,
    /// Certified pre-realization service time bound `L` derived from logical
    /// operand slices + independent finite-interval [`ServiceEnvelope`], preserved
    /// alongside [`Self::semantic_floor`] so falsified runs (`U_actual < L`) still
    /// retain the exact `L` and unclamped `L / U_actual > 1.0`.
    pub semantic_bound: Option<ServiceTimeBound>,
    /// Pre-realization logical [`ProblemIdentity`] minted strictly from unpadded
    /// logical operand slices (never selected launch padded bytes or restricted
    /// provider menu).
    pub semantic_problem: Option<ProblemIdentity>,
    /// Compulsory pre-realization [`ServiceDemand`]s derived from [`Self::semantic_problem`].
    pub semantic_demands: Vec<ServiceDemand>,
    /// Exact [`UnknownGapReason`] when the semantic floor is uncertified.
    pub semantic_floor_gap: Option<UnknownGapReason>,
    /// Selected-candidate compiler forecast (`U_pred`) in microseconds.
    pub predicted_us: Option<f64>,
    /// Selected-candidate forecast sensitivity interval `(lo_us, hi_us)` from
    /// calibrated service rate extrema.
    pub predicted_interval_us: Option<(f64, f64)>,
    /// Applicability stamp of the calibrated [`DevicePhysics`] that priced this launch.
    pub calibration_applicability: Option<CalibrationApplicability>,
    /// SHA-256 digest of the compiled lowered kernel artifact for this launch.
    pub artifact_digest: Option<[u8; 32]>,
    /// Optional provider menu scope label (hook for `StepProgram` threading).
    pub provider_menu_scope: Option<String>,
    /// Whole-step external read slices (weights + cross-step state reads ONLY;
    /// NEVER fusion-eliminable intermediate activations).
    pub step_external_reads: Vec<PhysicalTensorSlice>,
    /// Whole-step external write slices (cross-step state writes ONLY;
    /// NEVER fusion-eliminable intermediate activations).
    pub step_external_writes: Vec<PhysicalTensorSlice>,
    /// Whole-step compulsory matrix FLOPs contributed by this launch (under fixed contract).
    pub step_compulsory_matrix_flops: Option<u64>,
    /// Whole-step compulsory vector FLOPs contributed by this launch (under fixed contract).
    pub step_compulsory_vector_flops: Option<u64>,
    /// Independent whole-step semantic floor evaluation (`L_step <= inf_{p legal} T(p | S, C)`),
    /// kept strictly separate from any per-launch floor sum.
    pub step_semantic_floor: Option<StepFloorEvaluation>,
    pub gaps: Vec<String>,
}

impl TracedWork {
    /// Lower bound `L` in microseconds whenever a certified pre-realization
    /// [`ServiceTimeBound`] or conditional [`FloorComparison`] is present.
    pub fn semantic_floor_us(&self) -> Option<f64> {
        if let Some(FloorComparison::Conditional(ratio)) = &self.semantic_floor {
            return Some(ratio.floor_lower_bound_ns() / 1e3);
        }
        self.semantic_bound
            .as_ref()
            .map(|b| b.lower_bound_ns() / 1e3)
    }

    /// True iff a certified semantic floor was falsified (`U_actual < L` beyond
    /// timing uncertainty, i.e., [`UnknownGapReason::MeasurementBelowBound`]).
    pub fn semantic_floor_falsified(&self) -> bool {
        matches!(
            &self.semantic_floor,
            Some(FloorComparison::UnknownGap {
                reason: UnknownGapReason::MeasurementBelowBound,
                ..
            })
        )
    }

    /// True iff `self.semantic_floor` holds a certified conditional comparison.
    pub fn has_certified_semantic_floor(&self) -> bool {
        matches!(&self.semantic_floor, Some(FloorComparison::Conditional(_)))
    }

    /// Honest gap reason describing why the semantic floor was uncertified or
    /// falsified, derived directly from [`UnknownGapReason`].
    pub fn semantic_floor_gap_description(&self) -> Option<String> {
        match &self.semantic_floor {
            Some(FloorComparison::Conditional(_)) => None,
            Some(FloorComparison::UnknownGap { reason, .. }) => Some(format_unknown_gap(reason)),
            None => Some(format_unknown_gap(
                self.semantic_floor_gap
                    .as_ref()
                    .unwrap_or(&UnknownGapReason::MissingEnvelope),
            )),
        }
    }

    /// High-bit tag marking a `PhysicalTensorSlice::backing_id` synthesized
    /// from a compiled kernel's local `TensorId` (when raw device allocation IDs
    /// are not attached to the trace extract). Callers aggregating launches
    /// across a step resolve it via [`Self::resolve_step_slice_backing_id`] so
    /// repeated layers stay distinct while repeated steps deduplicate cleanly.
    pub const LOCAL_TENSOR_BACKING_BIT: u64 = 1u64 << 63;

    /// Resolve a slice's `backing_id` in the context of a traced launch's
    /// `(entry, launch_index, artifact, occurrence)`. Real physical allocation
    /// IDs (without [`Self::LOCAL_TENSOR_BACKING_BIT`]) are returned unchanged.
    pub fn resolve_step_slice_backing_id(
        backing_id: u64,
        entry: &str,
        launch_index: usize,
        artifact: Option<&str>,
        occurrence: usize,
    ) -> u64 {
        if backing_id & Self::LOCAL_TENSOR_BACKING_BIT == 0 {
            return backing_id;
        }
        let mut h = Sha256::new();
        h.update(b"seismic.step_local_slice.v1");
        h.update(backing_id.to_le_bytes());
        h.update((entry.len() as u64).to_le_bytes());
        h.update(entry.as_bytes());
        h.update((launch_index as u64).to_le_bytes());
        if let Some(art) = artifact {
            h.update((art.len() as u64).to_le_bytes());
            h.update(art.as_bytes());
        }
        h.update((occurrence as u64).to_le_bytes());
        let digest = h.finalize();
        let id = u64::from_le_bytes(digest[..8].try_into().expect("sha256 has >= 8 bytes"));
        id | Self::LOCAL_TENSOR_BACKING_BIT
    }

    /// Record whole-step compulsory external boundary slices (weights + cross-step
    /// state ONLY — never intermediate activations!) and whole-step compulsory FLOPs.
    pub fn record_step_external_boundary(
        &mut self,
        external_reads: &[(u64, u64, u64)],
        external_writes: &[(u64, u64, u64)],
        compulsory_matrix_flops: u64,
        compulsory_vector_flops: u64,
    ) {
        self.step_external_reads = external_reads
            .iter()
            .map(|&(backing_id, byte_offset, byte_len)| PhysicalTensorSlice {
                backing_id,
                byte_offset,
                byte_len,
            })
            .collect();
        self.step_external_writes = external_writes
            .iter()
            .map(|&(backing_id, byte_offset, byte_len)| PhysicalTensorSlice {
                backing_id,
                byte_offset,
                byte_len,
            })
            .collect();
        self.step_compulsory_matrix_flops = Some(compulsory_matrix_flops);
        self.step_compulsory_vector_flops = Some(compulsory_vector_flops);
    }

    /// Canonicalize and deduplicate overlapping/adjacent physical tensor slices
    /// by `(backing_id, byte_offset, byte_len)` interval union via the single-owner
    /// [`seismic_measure::floor::normalize_physical_slices`].
    pub fn normalize_step_external_slices(
        slices: &[PhysicalTensorSlice],
    ) -> Result<Vec<PhysicalTensorSlice>, String> {
        seismic_measure::floor::normalize_physical_slices(slices).map_err(|e| e.to_string())
    }

    /// Compute the independent whole-step semantic lower bound `L_step` across
    /// collected whole-step external reads/writes and compulsory FLOPs against an
    /// independent hardware peak envelope (without requiring a measured duration).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_whole_step_semantic_floor(
        external_reads: &[PhysicalTensorSlice],
        external_writes: &[PhysicalTensorSlice],
        compulsory_matrix_flops: u128,
        compulsory_vector_flops: u128,
        external_mem_peak_gb_s: Option<f64>,
        matrix_compute_peak_tflop_s: Option<f64>,
        vector_compute_peak_tflop_s: Option<f64>,
        architectural_ceiling: bool,
        envelope_assumption: &str,
        cold_dram: bool,
    ) -> Result<StepSemanticFloor, String> {
        let normalized_reads = Self::normalize_step_external_slices(external_reads)?;
        let normalized_writes = Self::normalize_step_external_slices(external_writes)?;
        let io = StepExternalIoDemand {
            weight_read_slices: normalized_reads,
            state_read_slices: Vec::new(),
            state_write_slices: normalized_writes,
        };
        let compute = StepComputeDemand {
            compulsory_matrix_flops,
            compulsory_vector_flops,
        };
        let env = StepHardwarePeakEnvelope::from_aggregate_and_pipes(
            external_mem_peak_gb_s,
            matrix_compute_peak_tflop_s,
            vector_compute_peak_tflop_s,
            if architectural_ceiling {
                RateCeilingKind::Architectural
            } else {
                RateCeilingKind::EmpiricalProbe
            },
            envelope_assumption,
        );
        let residency = if cold_dram {
            ResidencyScope::ColdDram
        } else {
            ResidencyScope::WarmCache
        };
        StepSemanticFloor::compute(
            &io,
            compute,
            &env,
            residency,
            TimingBoundary::DeviceBusy,
        )
        .map_err(|e| e.to_string())
    }

    /// Evaluate the independent whole-step semantic lower bound `L_step` across
    /// collected whole-step external reads/writes and compulsory FLOPs against an
    /// independent hardware peak envelope and measured whole-step duration.
    ///
    /// NEVER sums per-launch floors and NEVER clamps `step_floor_fraction` to `1.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_whole_step_semantic_floor(
        external_reads: &[PhysicalTensorSlice],
        external_writes: &[PhysicalTensorSlice],
        compulsory_matrix_flops: u128,
        compulsory_vector_flops: u128,
        external_mem_peak_gb_s: Option<f64>,
        matrix_compute_peak_tflop_s: Option<f64>,
        vector_compute_peak_tflop_s: Option<f64>,
        architectural_ceiling: bool,
        envelope_assumption: &str,
        cold_dram: bool,
        actual_step_us: f64,
        uncertainty_us: f64,
    ) -> Result<StepFloorEvaluation, String> {
        let floor = Self::compute_whole_step_semantic_floor(
            external_reads,
            external_writes,
            compulsory_matrix_flops,
            compulsory_vector_flops,
            external_mem_peak_gb_s,
            matrix_compute_peak_tflop_s,
            vector_compute_peak_tflop_s,
            architectural_ceiling,
            envelope_assumption,
            cold_dram,
        )?;
        floor
            .evaluate_against_measured(actual_step_us, uncertainty_us, TimingBoundary::DeviceBusy)
            .map_err(|e| e.to_string())
    }

    pub fn step_floor_us(&self) -> Option<f64> {
        self.step_semantic_floor
            .as_ref()
            .map(|e| e.floor.step_floor_us)
    }

    pub fn step_floor_fraction(&self) -> Option<f64> {
        self.step_semantic_floor
            .as_ref()
            .map(|e| e.step_floor_fraction)
    }

    pub fn step_floor_falsified(&self) -> bool {
        self.step_semantic_floor.as_ref().is_some_and(|e| e.falsified)
    }

    pub fn step_floor_scope_label(&self) -> Option<&'static str> {
        self.step_semantic_floor
            .as_ref()
            .map(|e| e.floor.scope_label())
    }

    pub fn step_floor_gap_description(&self) -> Option<String> {
        self.step_semantic_floor
            .as_ref()
            .and_then(|e| e.gap_reason.as_ref())
            .map(format_unknown_gap)
    }

    /// Evaluate the pre-realization semantic floor `L` against independent
    /// architectural/physical finite-interval [`ServiceEnvelope`]s and a measured
    /// [`TimingBoundary::DeviceBusy`] execution time (`measured_seconds ± uncertainty_seconds`).
    pub fn evaluate_semantic_floor(
        &mut self,
        envelopes: &[ServiceEnvelope],
        measured_seconds: f64,
        uncertainty_seconds: f64,
    ) -> Option<&FloorComparison> {
        let measured_ns = measured_seconds * 1e9;
        let delta_ns = uncertainty_seconds * 1e9;
        let Some(problem) = &self.semantic_problem else {
            self.semantic_bound = None;
            self.semantic_floor_gap = Some(UnknownGapReason::UnprovenDemand);
            self.semantic_floor = Some(FloorComparison::UnknownGap {
                measured_ns,
                reason: UnknownGapReason::UnprovenDemand,
            });
            return self.semantic_floor.as_ref();
        };
        if self.semantic_demands.is_empty() {
            self.semantic_bound = None;
            self.semantic_floor_gap = Some(UnknownGapReason::UnprovenDemand);
            self.semantic_floor = Some(FloorComparison::UnknownGap {
                measured_ns,
                reason: UnknownGapReason::UnprovenDemand,
            });
            return self.semantic_floor.as_ref();
        }
        let Ok(measured) =
            MeasuredExecutionTime::try_new(measured_ns, delta_ns, problem.scope().clone())
        else {
            self.semantic_bound = None;
            self.semantic_floor_gap = Some(UnknownGapReason::UnprovenDemand);
            self.semantic_floor = Some(FloorComparison::UnknownGap {
                measured_ns,
                reason: UnknownGapReason::UnprovenDemand,
            });
            return self.semantic_floor.as_ref();
        };

        let mut best_bound: Option<ServiceTimeBound> = None;
        let mut last_err: Option<UnknownGapReason> = None;
        for demand in &self.semantic_demands {
            for env in envelopes {
                match ServiceTimeBound::try_new(demand.clone(), env) {
                    Ok(bound) => {
                        best_bound = match best_bound {
                            None => Some(bound),
                            Some(prev) => match ServiceTimeBound::roofline_max(&prev, &bound) {
                                Ok(stronger) => Some(stronger),
                                Err(err) => {
                                    last_err = Some(err);
                                    Some(prev)
                                }
                            },
                        };
                    }
                    Err(err) => {
                        if last_err.is_none() {
                            last_err = Some(err);
                        }
                    }
                }
            }
        }

        let Some(bound) = best_bound else {
            let reason = if envelopes.is_empty() {
                UnknownGapReason::MissingEnvelope
            } else {
                last_err.unwrap_or(UnknownGapReason::MissingEnvelope)
            };
            self.semantic_bound = None;
            self.semantic_floor_gap = Some(reason.clone());
            self.semantic_floor = Some(FloorComparison::UnknownGap {
                measured_ns,
                reason,
            });
            return self.semantic_floor.as_ref();
        };

        let comparison = ServiceRatio::compute(&bound, &measured);
        self.semantic_floor_gap = match &comparison {
            FloorComparison::Conditional(_) => None,
            FloorComparison::UnknownGap { reason, .. } => Some(reason.clone()),
        };
        self.semantic_bound = Some(bound);
        self.semantic_floor = Some(comparison);
        self.semantic_floor.as_ref()
    }

    /// Construct and evaluate a pre-realization contraction semantic floor from
    /// logical operand slices + an independent finite-interval cold-DRAM
    /// [`ServiceEnvelope`] at `TimingBoundary::DeviceBusy`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_contraction_cold_dram_floor(
        &mut self,
        m: u64,
        n: u64,
        k: u64,
        a_bytes: u64,
        b_bytes: u64,
        device_identity: &str,
        precision_tag: &str,
        envelope_bytes: u64,
        envelope_interval_ns: u64,
        envelope_assumption: &str,
        measured_seconds: f64,
        uncertainty_seconds: f64,
    ) -> Result<Option<&FloorComparison>, String> {
        let a = PhysicalTensorSlice {
            backing_id: 1,
            byte_offset: 0,
            byte_len: a_bytes,
        };
        let b = PhysicalTensorSlice {
            backing_id: 2,
            byte_offset: 0,
            byte_len: b_bytes,
        };
        let out = PhysicalTensorSlice {
            backing_id: 3,
            byte_offset: 0,
            byte_len: 1,
        };
        let problem = ProblemIdentity::for_contraction(
            m,
            n,
            k,
            a,
            b,
            out,
            false,
            device_identity,
            precision_tag,
            ResidencyScope::ColdDram,
            TimingBoundary::DeviceBusy,
            1,
            ServiceWindow {
                initial_state: "cold_dram_operands",
                completion: "device_busy_end",
            },
        )?;
        let demand = ServiceDemand::cold_dram(&problem, "cold_dram_read")
            .map_err(|r| format_unknown_gap(&r))?;
        let env = ServiceEnvelope::every_prefix(
            &problem,
            seismic_measure::floor::Service::ColdDramBytes,
            "cold_dram_read",
            envelope_bytes,
            envelope_interval_ns,
            envelope_assumption,
        )
        .map_err(|r| format_unknown_gap(&r))?;
        self.semantic_problem = Some(problem);
        self.semantic_demands = vec![demand];
        Ok(self.evaluate_semantic_floor(&[env], measured_seconds, uncertainty_seconds))
    }

    pub(crate) fn extract(
        prepared: &PreparedCompiledKernel,
        launch: &PreparedKernelLaunch,
        groups: [u64; 3],
        physics: &DevicePhysics,
        words: &[u64],
    ) -> Self {
        let floating = |acc| matches!(acc, MatrixElem::F16 | MatrixElem::BF16 | MatrixElem::F32);
        let mut result = Self {
            observed_peak_read_gb_s: physics
                .memory()
                .curve()
                .observations()
                .iter()
                .flat_map(|o| o.samples_bytes_per_ns())
                .reduce(f64::max),
            observed_peak_vector_tflop_s: Some(physics.vector_f32_samples().hi() / 1000.),
            observed_peak_matrix_tflop_s: physics
                .matrices()
                .iter()
                .filter(|m| floating(m.atom.acc))
                .map(|m| m.ops_per_ns.hi() / 1000.)
                .reduce(f64::max),
            calibration_applicability: Some(CalibrationApplicability::from_physics(
                physics,
                HARDWARE_PROBE_REV,
            )),
            artifact_digest: prepared
                .lowered_kernels()
                .get(launch.launch_index)
                .map(|k| k.source_digest),
            semantic_floor_gap: Some(UnknownGapReason::UnprovenDemand),
            ..Default::default()
        };
        let Some(item) = prepared.launches().nth(launch.launch_index) else {
            result.gaps.push("no scheduled launch".into());
            return result;
        };
        if matches!(
            launch.grid,
            crate::execution::dispatch::ResolvedGrid::Indirect { .. }
        ) {
            result
                .gaps
                .push("indirect grid is an upper envelope".into());
            return result;
        }
        let kernel = item.kernel();
        let Some(selected) = kernel.resolved_alternative() else {
            result.gaps.push("no selected launch census".into());
            return result;
        };
        let spec = &selected.physical_spec;
        let matrix_atoms = spec.compute.matrix_atoms();
        result.observed_peak_pipe_tflop_s = if spec.compute.unpriced_residual_ops() > 0.0 {
            None
        } else if matrix_atoms.is_empty() {
            result.observed_peak_vector_tflop_s
        } else if let [(a, _)] = matrix_atoms {
            if a.exact_math() == Some(false) {
                physics
                    .matrices()
                    .iter()
                    .find(|m| m.capability_index == a.index() && floating(m.atom.acc))
                    .map(|m| m.ops_per_ns.hi() / 1000.)
            } else {
                None
            }
        } else {
            None
        };
        if groups != spec.estimated_grid
            || launch.dispatch_base != [0; 3]
            || launch.block != kernel.block()
            || spec.launch_count != 1
        {
            result
                .gaps
                .push("issued geometry differs from unsliced census".into());
            return result;
        }
        if kernel.split_reduce().is_none() {
            result.contractions(prepared, kernel, spec, physics, words);
        }
        // Propagate FLOPs for non-contraction ops (FA2 attention, ChunkedWy,
        // MatrixChunkedWy, norms, RoPE, softmax, activations, split-reduce)
        // and any fused vector epilogue ops without double-counting contractions.
        result.populate_non_contraction_step_flops(spec);
        if let Ok(selected_eval) = evaluate_physical_candidates(std::slice::from_ref(spec), physics) {
            if selected_eval.cost.service_load.missing.is_empty()
                && selected_eval.cost.predicted_critical_path_us.is_finite()
                && selected_eval.cost.predicted_critical_path_us >= 0.0
            {
                result.predicted_us = Some(selected_eval.cost.predicted_critical_path_us);
            }
        }
        if spec.is_symbolic() {
            result.gaps.extend(
                spec.instruction_demand
                    .unresolved
                    .names()
                    .map(str::to_owned),
            );
            // The quantized row kernel has an unresolved scalar cost but
            // independently projects the full requested byte count.
            if spec.instruction_demand.unresolved != MissingServiceRates::SCALAR {
                return result;
            }
        }
        let footprint = spec.global_bytes.checked_add(spec.l2_bytes);
        result.accessed_bytes = footprint.and_then(|n| n.checked_add(spec.repeated_read_bytes));
        let mut mem_interval_us: Option<(f64, f64)> = None;
        if let (Some(window), Some(bytes)) = (footprint, result.accessed_bytes) {
            result.memory_reference_us = if bytes == 0 {
                mem_interval_us = Some((0.0, 0.0));
                Some(0.)
            } else if window > 0 && spec.instruction_demand.possible_reuse_bytes == 0 {
                let curve = physics.memory().curve();
                if curve.extrapolates(window) {
                    result
                        .gaps
                        .push("working set outside measured range".into());
                }
                match curve.cost(window, bytes).resolved() {
                    Some(cost) => {
                        mem_interval_us = Some((cost.lo() / 1000., cost.hi() / 1000.));
                        Some(cost.nominal() / 1000.)
                    }
                    None => {
                        result.gaps.push("unresolved repeat read cost".into());
                        None
                    }
                }
            } else {
                result.gaps.push("indeterminate distinct footprint".into());
                None
            };
        }
        if spec.compute.unpriced_residual_ops() > 0.0 {
            result
                .gaps
                .push("unresolved floating-point operation mix".into());
            return result;
        }
        let mut matrix_ref_us = 0.0_f64;
        let mut matrix_lo_us = 0.0_f64;
        let mut matrix_hi_us = 0.0_f64;
        let mut matrix_measured = true;
        let mut primary_matrix_pipe: Option<PhysicalService> = None;
        for &(atom, ops) in matrix_atoms {
            let Some(service) = physics
                .matrices()
                .iter()
                .find(|m| m.capability_index == atom.index())
            else {
                result.gaps.push("unmeasured matrix".into());
                return result;
            };
            if !floating(service.atom.acc) {
                result.gaps.push("integer matrix operations".into());
                return result;
            }
            if atom.exact_math() == Some(false) {
                let svc = PhysicalService::Matrix(service.id);
                if matrix_atoms.len() == 1 {
                    primary_matrix_pipe = Some(svc);
                }
                if let Ok(samples) = physics.get_samples(svc) {
                    matrix_ref_us += ops / samples.nominal() / 1000.;
                    matrix_lo_us += ops / samples.hi() / 1000.;
                    matrix_hi_us += ops / samples.lo() / 1000.;
                } else {
                    matrix_measured = false;
                }
            } else {
                matrix_measured = false;
            }
        }
        let pipe = if matrix_atoms.is_empty() {
            Some(PhysicalService::VectorF32)
        } else {
            primary_matrix_pipe
        };
        if let (Some(bytes), Some(ops), Some(rate)) = (
            result.compulsory_bytes,
            result.compulsory_flops,
            pipe.and_then(|p| physics.get(p).ok()),
        ) {
            let curve = physics.memory().curve();
            if bytes > 0 {
                if curve.extrapolates(bytes) {
                    result
                        .gaps
                        .push("compulsory operands outside measured range".into());
                }
                if let Some(cost) = curve.cost(bytes, bytes).resolved() {
                    result.compulsory_reference_us =
                        Some(cost.nominal().max(ops as f64 / rate) / 1000.);
                } else {
                    result.gaps.push("unresolved compulsory read cost".into());
                }
            }
        }
        result.flops = spec.issued_arithmetic_ops();
        let tree_combines = result
            .flops
            .map(|issued| (issued - spec.compute.total_flops()).max(0.0))
            .unwrap_or(0.0);
        let vector_ops = spec.compute.vector_fp32_ops() + tree_combines;
        let mut compute_interval_us: Option<(f64, f64)> = None;
        result.compute_reference_us = match result.flops {
            Some(0.) => {
                compute_interval_us = Some((0.0, 0.0));
                Some(0.)
            }
            Some(_) if !matrix_measured => None,
            Some(_) => {
                let vector_ref = if vector_ops > 0.0 {
                    physics.get_samples(PhysicalService::VectorF32).ok().map(|s| {
                        (
                            vector_ops / s.hi() / 1000.,
                            vector_ops / s.nominal() / 1000.,
                            vector_ops / s.lo() / 1000.,
                        )
                    })
                } else {
                    Some((0.0, 0.0, 0.0))
                };
                vector_ref.map(|(v_lo, v_nom, v_hi)| {
                    compute_interval_us = Some((matrix_lo_us.max(v_lo), matrix_hi_us.max(v_hi)));
                    matrix_ref_us.max(v_nom)
                })
            }
            None => None,
        };
        if let (Some(pred), Some((m_lo, m_hi)), Some((c_lo, c_hi))) = (
            result.predicted_us,
            mem_interval_us,
            compute_interval_us,
        ) {
            let launch_rate = physics.launch_rate().rate();
            let lo = (m_lo.max(c_lo) + launch_rate.lo() / 1000.).min(pred);
            let hi = (m_hi.max(c_hi) + launch_rate.hi() / 1000.).max(pred);
            if lo.is_finite() && hi.is_finite() && lo >= 0.0 && hi >= lo {
                result.predicted_interval_us = Some((lo, hi));
            }
        }
        result
    }

    // Conventional 2 FLOPs per multiply-accumulate and one read per
    // logical operand element for a fixed direct contraction. These are
    // pre-realization algebraic demands at the logical operand interface
    // (never padded launch bytes or restricted provider menus).
    fn contractions(
        &mut self,
        prepared: &PreparedCompiledKernel,
        kernel: &ScheduledKernel,
        spec: &PhysicalCandidateSpec,
        physics: &DevicePhysics,
        words: &[u64],
    ) {
        if !kernel
            .graph()
            .nodes
            .iter()
            .any(|n| matches!(&n.kind, ScheduledNodeKind::Contract { .. }))
        {
            return;
        }
        let layout = prepared.dispatch_layout();
        let mut vals = HashMap::new();
        let mut extents = HashMap::new();
        for p in layout
            .explicit_dim_params
            .iter()
            .chain(&layout.inferred_dim_params)
        {
            if let Some(v) = p.specialized {
                vals.insert(p.val_id, i64::from(v));
            }
        }
        for &(v, _, index) in &layout.param_words {
            if let Some(&word) = words.get(index) {
                vals.insert(v, word as i64);
            }
        }
        for t in &layout.all_tensor_extents {
            if let Some(&word) = words.get(t.word_offset) {
                extents.insert((t.tensor_id, t.axis), word as i64);
                if let SymExpr::Param(v) = &t.expr {
                    vals.insert(*v, word as i64);
                }
            }
        }
        let eval = |s: &SymExpr| u64::try_from(eval_sym_expr(s, &vals, &extents).ok()?).ok();
        let is_external_weight = |tensor_id: TensorId| -> bool {
            layout.tensor_params.iter().any(|tp| {
                tp.tensor_id == tensor_id
                    && !tp.is_slab
                    && matches!(
                        tp.source,
                        DispatchTensorSource::Parameter(TensorAccess::Shared, _)
                    )
            })
        };
        let mut flops: Option<u64> = None;
        let mut contract_matrix_flops = 0u64;
        let mut contract_vector_flops = 0u64;
        let mut seen_inputs: HashMap<TensorId, u64> = HashMap::new();
        let mut external_weight_reads: HashMap<TensorId, u64> = HashMap::new();
        let mut inputs_complete = true;
        let mut single_contraction: Option<(
            u64,
            u64,
            u64,
            PhysicalTensorSlice,
            PhysicalTensorSlice,
            bool,
        )> = None;
        let mut contraction_count = 0usize;
        for node in &kernel.graph().nodes {
            let ScheduledNodeKind::Contract {
                contract_map,
                recipes,
                ..
            } = &node.kind
            else {
                continue;
            };
            contraction_count += 1;
            let Some(map) = contract_map else { return };
            if eval(&map.k_start) != Some(0) || eval(&map.k_step) != Some(1) {
                return;
            }
            let (Some(m), Some(n), Some(k)) = (
                eval(&map.logical_m),
                eval(&map.logical_n),
                eval(&map.logical_k),
            ) else {
                return;
            };
            let mut b_group_indexed = false;
            let batch = if let Some(batch) = &map.batched_rank3 {
                if !batch.cta_guards.is_empty() {
                    return;
                }
                let Some(&g) = extents.get(&(map.a_tensor, batch.a_group_axis)) else {
                    return;
                };
                if batch.b_group_expr.is_some() {
                    b_group_indexed = true;
                    inputs_complete = false;
                }
                let Ok(g) = u64::try_from(g) else { return };
                g
            } else {
                1
            };
            if m == 0 || n == 0 || k == 0 || batch == 0 {
                return;
            }
            let Some(node_flops) = [2, m, n, k, batch]
                .into_iter()
                .try_fold(1u64, u64::checked_mul)
            else {
                return;
            };
            let Some(work) = node_flops.checked_add(flops.unwrap_or(0)) else {
                return;
            };
            flops = Some(work);
            let a_fmt = recipes
                .iter()
                .find(|(t, _)| *t == map.a_tensor)
                .map(|(_, r)| r.format());
            let b_fmt = recipes
                .iter()
                .find(|(t, _)| *t == map.b_tensor)
                .map(|(_, r)| r.format());
            let matrix_legal = contraction_matrix_legal(
                prepared.precision(),
                a_fmt,
                b_fmt,
                spec,
                physics,
            );
            if matrix_legal {
                contract_matrix_flops = contract_matrix_flops.saturating_add(node_flops);
            } else {
                contract_vector_flops = contract_vector_flops.saturating_add(node_flops);
            }

            if map.origins.is_some() || map.a_tensor == map.b_tensor {
                inputs_complete = false;
                single_contraction = None;
                continue;
            }
            let a_bytes = a_fmt.and_then(|fmt| operand_logical_bytes(&[batch, m, k], fmt));
            let b_bytes = if b_group_indexed {
                None
            } else {
                b_fmt.and_then(|fmt| operand_logical_bytes(&[batch, n, k], fmt))
            };
            if let Some(a_len) = a_bytes {
                seen_inputs
                    .entry(map.a_tensor)
                    .and_modify(|prev| *prev = (*prev).max(a_len))
                    .or_insert(a_len);
            } else {
                inputs_complete = false;
            }
            if let Some(b_len) = b_bytes {
                seen_inputs
                    .entry(map.b_tensor)
                    .and_modify(|prev| *prev = (*prev).max(b_len))
                    .or_insert(b_len);
                if b_len > 0 && is_external_weight(map.b_tensor) {
                    external_weight_reads
                        .entry(map.b_tensor)
                        .and_modify(|prev| *prev = (*prev).max(b_len))
                        .or_insert(b_len);
                }
            } else {
                inputs_complete = false;
            }
            if contraction_count == 1 {
                if let (Some(a_len), Some(b_len), Some(eff_m)) =
                    (a_bytes, b_bytes, m.checked_mul(batch))
                {
                    single_contraction = Some((
                        eff_m,
                        n,
                        k,
                        PhysicalTensorSlice {
                            backing_id: u64::from(map.a_tensor.0),
                            byte_offset: 0,
                            byte_len: a_len,
                        },
                        PhysicalTensorSlice {
                            backing_id: u64::from(map.b_tensor.0),
                            byte_offset: 0,
                            byte_len: b_len,
                        },
                        matrix_legal,
                    ));
                }
            } else {
                single_contraction = None;
            }
        }
        let inputs = if inputs_complete {
            seen_inputs
                .values()
                .try_fold(0u64, |acc, &len| acc.checked_add(len))
        } else {
            None
        };
        self.compulsory_flops = flops;
        self.compulsory_bytes = flops.and(inputs);

        // Wire live whole-step external boundary reads (provable read-only
        // weight tensors ONLY — never fusion-eliminable intermediate
        // activations!) and per-pipe compulsory contraction FLOPs via the
        // single-owner `record_step_external_boundary`.
        let mut ext_reads: Vec<(u64, u64, u64)> = external_weight_reads
            .into_iter()
            .map(|(tid, len)| (Self::LOCAL_TENSOR_BACKING_BIT | u64::from(tid.0), 0, len))
            .collect();
        ext_reads.sort_unstable_by_key(|&(id, off, len)| (id, off, len));
        if !ext_reads.is_empty() || contract_matrix_flops > 0 || contract_vector_flops > 0 {
            self.record_step_external_boundary(
                &ext_reads,
                &[],
                contract_matrix_flops,
                contract_vector_flops,
            );
        }

        // Mint pre-realization logical ProblemIdentity + compulsory ServiceDemands
        // strictly from logical unpadded contraction slices. Never synthesize a
        // ServiceEnvelope from empirical calibration probes; leave gap as
        // `UnknownGapReason::MissingEnvelope` until an independent architectural
        // finite-interval envelope is supplied.
        if let Some((eff_m, n, k, a_slice, b_slice, matrix_legal)) = single_contraction {
            let out_placeholder = PhysicalTensorSlice {
                backing_id: u64::MAX,
                byte_offset: 0,
                byte_len: 1,
            };
            if let Ok(problem) = ProblemIdentity::for_contraction(
                eff_m,
                n,
                k,
                a_slice,
                b_slice,
                out_placeholder,
                false,
                physics.spec().default_executor_key().to_string(),
                format!("{:?}", prepared.precision()),
                ResidencyScope::ColdDram,
                TimingBoundary::DeviceBusy,
                1,
                ServiceWindow {
                    initial_state: "cold_dram_operands",
                    completion: "device_busy_end",
                },
            ) {
                let mut demands = Vec::new();
                if let Ok(dram) = ServiceDemand::cold_dram(&problem, "cold_dram_read") {
                    demands.push(dram);
                }
                let compute_axis = if matrix_legal {
                    ComputeServiceAxis::MatrixCompute
                } else {
                    ComputeServiceAxis::VectorCompute
                };
                if let Ok(compute) = ServiceDemand::from_contraction_compute_ops(
                    &problem,
                    "contraction_flops",
                    ComputeOpConvention::Flops,
                    compute_axis,
                ) {
                    demands.push(compute);
                }
                if !demands.is_empty() {
                    self.semantic_problem = Some(problem);
                    self.semantic_demands = demands;
                    self.semantic_floor_gap = Some(UnknownGapReason::MissingEnvelope);
                }
            }
        }
    }

    fn populate_non_contraction_step_flops(&mut self, spec: &PhysicalCandidateSpec) {
        let to_u64 = |ops: f64| -> u64 {
            if ops.is_finite() && ops > 0.0 {
                ops.round().min(u64::MAX as f64) as u64
            } else {
                0
            }
        };
        let scheduled_matrix = to_u64(spec.compute.matrix_ops());
        let scheduled_vector = to_u64(spec.compute.vector_fp32_ops());
        if self.step_compulsory_matrix_flops.is_none() && self.step_compulsory_vector_flops.is_none()
        {
            if scheduled_matrix > 0 || scheduled_vector > 0 {
                self.step_compulsory_matrix_flops = Some(scheduled_matrix);
                self.step_compulsory_vector_flops = Some(scheduled_vector);
            }
        } else {
            // Contraction launch with fused vector epilogue ops (e.g., bias,
            // activation, norm) when the contractions themselves used the matrix pipe.
            if self.step_compulsory_vector_flops == Some(0) && scheduled_vector > 0 {
                self.step_compulsory_vector_flops = Some(scheduled_vector);
            }
        }
    }
}

fn operand_logical_bytes(extents: &[u64], fmt: &OperandFormat) -> Option<u64> {
    let epb = u64::from(fmt.elems_per_block());
    let bpb = u64::from(fmt.bytes_per_block());
    if epb == 0 || bpb == 0 {
        return None;
    }
    let bytes = tensor_physical_bytes(extents, epb, bpb);
    (bytes > 0).then_some(bytes)
}

/// True iff this contraction can legally execute on a hardware matrix pipe of
/// `physics.spec()` under `precision` (checking actual operand format & dtype
/// legality, never merely `!legal_matrix_atoms().is_empty()`).
fn contraction_matrix_legal(
    precision: &PrecisionContract,
    a_fmt: Option<&OperandFormat>,
    b_fmt: Option<&OperandFormat>,
    spec: &PhysicalCandidateSpec,
    physics: &DevicePhysics,
) -> bool {
    if spec.compute.uses_matrix_unit() {
        return true;
    }
    let legal_atoms = physics.spec().legal_matrix_atoms();
    if legal_atoms.is_empty() {
        return false;
    }
    let is_exact = matches!(precision, PrecisionContract::Exact);
    legal_atoms.iter().any(|legal| {
        let atom = legal.spec();
        if is_exact && matches!(atom.a, MatrixElem::TF32) {
            return false;
        }
        let b_ok = b_fmt.is_some_and(|fmt| format_matches_mma(fmt, atom));
        let a_ok = match (is_exact, a_fmt) {
            (true, Some(fmt)) => format_matches_mma(fmt, atom),
            (false, Some(fmt)) => {
                matches!(
                    fmt.kind(),
                    RepresentationKind::Dense(DType::F32 | DType::F16 | DType::BF16)
                ) || format_matches_mma(fmt, atom)
            }
            (_, None) => !is_exact,
        };
        a_ok && b_ok
    })
}

fn format_unknown_gap(reason: &UnknownGapReason) -> String {
    match reason {
        UnknownGapReason::MissingEnvelope => {
            "semantic floor uncertified: MissingEnvelope (no independent finite-interval service envelope supplied)".into()
        }
        UnknownGapReason::UnprovenDemand => {
            "semantic floor uncertified: UnprovenDemand (pre-realization logical operand demand not established)".into()
        }
        UnknownGapReason::MeasurementBelowBound => {
            "semantic floor falsified: MeasurementBelowBound (U_actual < L beyond timing uncertainty)".into()
        }
        other => format!("semantic floor uncertified: {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantic_floor_certifies_falsifies_and_reports_honest_unknown_gaps() {
        // 1. Certified cold-DRAM contraction floor:
        //    A = 1 MiB, B = 3 MiB => 4 MiB = 4_194_304 compulsory logical bytes.
        //    Architectural finite-interval envelope = 1000 bytes/ns (1 TB/s) =>
        //    L = 4194.304 ns = 4.194304 us.
        let mut work = TracedWork::default();
        work.evaluate_contraction_cold_dram_floor(
            1024,
            1024,
            512,
            1 << 20,
            3 << 20,
            "cuda:0",
            "Standard",
            1000,
            1,
            "datasheet HBM finite-interval port bound",
            5e-6, // 5.0 us actual > 4.194304 us floor
            1e-8, // 0.01 us uncertainty
        )
        .expect("contraction floor evaluation succeeds");
        assert!(work.has_certified_semantic_floor());
        assert!(!work.semantic_floor_falsified());
        assert!(work.semantic_floor_gap_description().is_none());
        let floor_us = work.semantic_floor_us().expect("floor_us present");
        assert!((floor_us - 4.194_304).abs() < 1e-6, "got {floor_us}");

        // 2. Falsified measurement (U_actual + delta < L):
        //    Measured 3.0 us ± 0.01 us < 4.194304 us => MeasurementBelowBound!
        let mut falsified = TracedWork::default();
        falsified
            .evaluate_contraction_cold_dram_floor(
                1024,
                1024,
                512,
                1 << 20,
                3 << 20,
                "cuda:0",
                "Standard",
                1000,
                1,
                "datasheet HBM finite-interval port bound",
                3e-6,
                1e-8,
            )
            .expect("falsified floor evaluation runs");
        assert!(!falsified.has_certified_semantic_floor());
        assert!(falsified.semantic_floor_falsified());
        let l_us = falsified.semantic_floor_us().expect("bound preserved even when falsified");
        assert!((l_us - 4.194_304).abs() < 1e-6, "got {l_us}");
        assert!(
            falsified
                .semantic_floor_gap_description()
                .unwrap()
                .contains("MeasurementBelowBound")
        );

        // 3. Missing envelope when logical demand IS proven:
        let mut missing_env = TracedWork {
            semantic_problem: work.semantic_problem.clone(),
            semantic_demands: work.semantic_demands.clone(),
            ..Default::default()
        };
        missing_env.evaluate_semantic_floor(&[], 5e-6, 1e-8);
        assert!(!missing_env.has_certified_semantic_floor());
        assert!(!missing_env.semantic_floor_falsified());
        assert!(matches!(
            missing_env.semantic_floor,
            Some(FloorComparison::UnknownGap {
                reason: UnknownGapReason::MissingEnvelope,
                ..
            })
        ));
        assert!(
            missing_env
                .semantic_floor_gap_description()
                .unwrap()
                .contains("MissingEnvelope")
        );
    }

    #[test]
    fn normalize_step_external_slices_merges_overlaps_and_whole_step_floor_does_not_clamp() {
        let raw = vec![
            PhysicalTensorSlice { backing_id: 2, byte_offset: 100, byte_len: 50 },
            PhysicalTensorSlice { backing_id: 1, byte_offset: 0, byte_len: 2_000_000 },
            PhysicalTensorSlice { backing_id: 1, byte_offset: 1_000_000, byte_len: 3_000_000 },
            PhysicalTensorSlice { backing_id: 1, byte_offset: 4_000_000, byte_len: 1_000_000 },
        ];
        let normalized = TracedWork::normalize_step_external_slices(&raw).unwrap();
        assert_eq!(
            normalized,
            vec![
                PhysicalTensorSlice { backing_id: 1, byte_offset: 0, byte_len: 5_000_000 },
                PhysicalTensorSlice { backing_id: 2, byte_offset: 100, byte_len: 50 },
            ]
        );
        // 5_000_050 B @ 1000 GB/s = 5.00005 us; measured 4.0 us => falsified, fraction > 1.0!
        let eval = TracedWork::evaluate_whole_step_semantic_floor(
            &raw,
            &[],
            0,
            0,
            Some(1000.0),
            None,
            None,
            true,
            "datasheet HBM ceiling",
            true,
            4.0,
            0.05,
        )
        .unwrap();
        assert!(eval.falsified);
        assert!(eval.step_floor_fraction > 1.25);
    }
}
