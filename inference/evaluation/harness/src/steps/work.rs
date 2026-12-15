use serde_json::{Value, json};
use std::collections::BTreeSet;

#[derive(Default)]
pub(super) struct Aggregate {
    samples: usize,
    seconds: Option<f64>,
    bytes: Option<u64>,
    flops: Option<f64>,
    compulsory_bytes: Option<u64>,
    compulsory_flops: Option<u64>,
    memory: Option<f64>,
    compute: Option<f64>,
    reference: Option<f64>,
    peak_read: Option<f64>,
    peak_vector: Option<f64>,
    peak_matrix: Option<f64>,
    peak_pipe: Option<f64>,
    roofline: Option<f64>,
    roof_memory: Option<f64>,
    roof_compute: Option<f64>,
    compulsory_reference: Option<f64>,
    floor_us: Option<f64>,
    floor_falsified: bool,
    step_external_reads: Vec<(u64, u64, u64)>,
    step_external_writes: Vec<(u64, u64, u64)>,
    step_compulsory_matrix_flops: u128,
    step_compulsory_vector_flops: u128,
    step_normalized_reads: Vec<(u64, u64, u64)>,
    step_normalized_writes: Vec<(u64, u64, u64)>,
    step_compulsory_external_read_bytes: Option<u64>,
    step_compulsory_external_write_bytes: Option<u64>,
    step_compulsory_matrix_flops_per_step: Option<u64>,
    step_compulsory_vector_flops_per_step: Option<u64>,
    step_floor_us: Option<f64>,
    step_floor_fraction: Option<f64>,
    step_floor_falsified: bool,
    step_floor_scope: Option<&'static str>,
    step_floor_dominant_axis: Option<&'static str>,
    step_envelope_json: Option<Value>,
    predicted_us: Option<f64>,
    predicted_interval_us: Option<(f64, f64)>,
    gaps: BTreeSet<String>,
}

impl Aggregate {
    pub(super) fn push(&mut self, launch: &seismic::TracedLaunch, duration: f64) {
        if launch.geometry.is_none_or(|g| g.workgroups.contains(&0)) {
            return;
        }
        let work = &launch.work;
        let first = self.samples == 0;
        self.samples += 1;
        if duration > 0. && duration.is_finite() {
            self.seconds = if first {
                Some(duration)
            } else {
                self.seconds.map(|s| s + duration)
            };
        } else {
            self.seconds = None;
            self.gaps.insert("missing positive device interval".into());
        }
        let bytes = |total: Option<u64>, n: Option<u64>| {
            if first {
                n
            } else {
                total.zip(n).and_then(|(a, b)| a.checked_add(b))
            }
        };
        let add = |total: Option<f64>, n: Option<f64>| {
            if first {
                n
            } else {
                total.zip(n).map(|(a, b)| a + b)
            }
        };
        let add_pair = |total: Option<(f64, f64)>, n: Option<(f64, f64)>| {
            if first {
                n
            } else {
                total.zip(n).map(|((a0, a1), (b0, b1))| (a0 + b0, a1 + b1))
            }
        };
        // Never assign the fastest of several different per-launch pipe rates
        // to every launch of a mixed entry. Compose per-launch times first.
        let same = |prior: Option<f64>, value: Option<f64>| {
            if first || prior == value { value } else { None }
        };
        // Device-wide hardware peak ceilings belong to the device, not to one
        // launch: ignore untraced/authored launches that report `None` and take
        // the authoritative positive finite ceiling across launches so mixed-op
        // steps produce a real live `L_step` envelope (conservative max never
        // overestimates the lower bound).
        let merge_peak = |prior: Option<f64>, value: Option<f64>| match (
            prior.filter(|v| v.is_finite() && *v > 0.0),
            value.filter(|v| v.is_finite() && *v > 0.0),
        ) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        self.peak_read = merge_peak(self.peak_read, work.observed_peak_read_gb_s);
        self.peak_vector = merge_peak(self.peak_vector, work.observed_peak_vector_tflop_s);
        self.peak_matrix = merge_peak(self.peak_matrix, work.observed_peak_matrix_tflop_s);
        self.peak_pipe = same(self.peak_pipe, work.observed_peak_pipe_tflop_s);
        let duration_for = |demand: Option<f64>, rate: Option<f64>, scale: f64| match demand {
            Some(0.) => Some(0.),
            Some(n) => rate.filter(|v| *v > 0.).map(|v| n / v / scale),
            None => None,
        };
        let memory = duration_for(
            work.accessed_bytes.map(|x| x as f64),
            work.observed_peak_read_gb_s,
            1e3,
        );
        let compute = duration_for(work.flops, work.observed_peak_pipe_tflop_s, 1e6);
        self.roof_memory = add(self.roof_memory, memory);
        self.roof_compute = add(self.roof_compute, compute);
        self.roofline = add(self.roofline, memory.zip(compute).map(|(x, y)| x.max(y)));
        self.bytes = bytes(self.bytes, work.accessed_bytes);
        self.compulsory_bytes = bytes(self.compulsory_bytes, work.compulsory_bytes);
        self.compulsory_flops = bytes(self.compulsory_flops, work.compulsory_flops);
        self.flops = add(self.flops, work.flops);
        self.memory = add(self.memory, work.memory_reference_us);
        self.compute = add(self.compute, work.compute_reference_us);
        self.compulsory_reference = add(self.compulsory_reference, work.compulsory_reference_us);
        self.reference = add(
            self.reference,
            work.compute_reference_us
                .zip(work.memory_reference_us)
                .map(|(c, m)| c.max(m)),
        );
        self.floor_us = add(self.floor_us, work.semantic_floor_us());
        self.floor_falsified |= work.semantic_floor_falsified();
        if let Some(gap) = work.semantic_floor_gap_description() {
            self.gaps.insert(gap);
        }
        // Accumulate whole-step compulsory external boundary slices (weights +
        // cross-step state ONLY, never fusion-eliminable intermediates).
        for slice in &work.step_external_reads {
            let backing_id = seismic::TracedWork::resolve_step_slice_backing_id(
                slice.backing_id,
                &launch.entry,
                launch.launch,
                launch.artifact.as_deref(),
                launch.occurrence,
            );
            self.step_external_reads
                .push((backing_id, slice.byte_offset, slice.byte_len));
        }
        for slice in &work.step_external_writes {
            let backing_id = seismic::TracedWork::resolve_step_slice_backing_id(
                slice.backing_id,
                &launch.entry,
                launch.launch,
                launch.artifact.as_deref(),
                launch.occurrence,
            );
            self.step_external_writes
                .push((backing_id, slice.byte_offset, slice.byte_len));
        }
        if let Some(m_flops) = work.step_compulsory_matrix_flops {
            self.step_compulsory_matrix_flops =
                self.step_compulsory_matrix_flops.saturating_add(u128::from(m_flops));
        }
        if let Some(v_flops) = work.step_compulsory_vector_flops {
            self.step_compulsory_vector_flops =
                self.step_compulsory_vector_flops.saturating_add(u128::from(v_flops));
        }
        if let Some(step_us) = work.step_floor_us() {
            self.step_floor_us = Some(step_us);
            self.step_floor_fraction = work.step_floor_fraction();
            self.step_floor_falsified |= work.step_floor_falsified();
            self.step_floor_scope = work.step_floor_scope_label();
            if let Some(gap) = work.step_floor_gap_description() {
                self.gaps.insert(gap);
            }
        }
        self.predicted_us = add(
            self.predicted_us,
            work.predicted_us.filter(|v| v.is_finite() && *v >= 0.0),
        );
        self.predicted_interval_us = add_pair(
            self.predicted_interval_us,
            work.predicted_interval_us
                .filter(|(lo, hi)| lo.is_finite() && hi.is_finite() && *lo >= 0.0 && *hi >= *lo),
        );
        self.gaps.extend(work.gaps.iter().cloned());
    }

    /// Evaluate the independent whole-step semantic floor `L_step` across all
    /// accumulated whole-step compulsory external slices and FLOPs against an
    /// independent hardware peak rate envelope and the measured step duration.
    ///
    /// Strictly independent of `launch_floor_sum_us` (never sums per-launch floors)
    /// and NEVER clamps `step_floor_fraction` to `1.0`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_step_semantic_floor(
        &mut self,
        external_mem_peak_gb_s: Option<f64>,
        matrix_compute_peak_tflop_s: Option<f64>,
        vector_compute_peak_tflop_s: Option<f64>,
        architectural_ceiling: bool,
        envelope_assumption: &str,
        cold_dram: bool,
        uncertainty_us: f64,
    ) -> Result<(), String> {
        let actual_step_us = self
            .seconds
            .filter(|s| s.is_finite() && *s > 0.0)
            .map(|s| s * 1e6)
            .ok_or_else(|| "missing positive measured step duration".to_owned())?;
        self.evaluate_step_semantic_floor_normalized(
            1,
            actual_step_us,
            external_mem_peak_gb_s,
            matrix_compute_peak_tflop_s,
            vector_compute_peak_tflop_s,
            architectural_ceiling,
            envelope_assumption,
            cold_dram,
            uncertainty_us,
        )
    }

    /// Evaluate the live whole-step semantic floor `L_step` for `steps >= 1`
    /// attributed steps against the traced device's observed hardware peak
    /// envelope and non-overlapping per-step device duration `actual_step_us`.
    ///
    /// Normalizes external boundary slice sets via interval-union deduplication
    /// and divides accumulated compulsory FLOPs by `steps`, explicitly tagging
    /// the observed probe envelope as `EmpiricalProbe` (`whole_step_conditional_empirical_floor`).
    pub(super) fn evaluate_live_step_semantic_floor(
        &mut self,
        steps: usize,
        actual_step_us: f64,
    ) {
        let has_step_demand = !self.step_external_reads.is_empty()
            || !self.step_external_writes.is_empty()
            || self.step_compulsory_matrix_flops > 0
            || self.step_compulsory_vector_flops > 0;
        if !has_step_demand {
            return;
        }
        if self.peak_read.is_none() && self.peak_matrix.is_none() && self.peak_vector.is_none() {
            self.gaps.insert(
                "whole-step semantic floor uncertified: missing consistent hardware peak envelope across launches".into(),
            );
            return;
        }
        if let Err(err) = self.evaluate_step_semantic_floor_normalized(
            steps,
            actual_step_us,
            self.peak_read,
            self.peak_matrix,
            self.peak_vector,
            false,
            "observed device peak probe envelope (conditional empirical floor)",
            true,
            0.0,
        ) {
            self.gaps.insert(format!(
                "whole-step semantic floor uncertified: {err}"
            ));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_step_semantic_floor_normalized(
        &mut self,
        steps: usize,
        actual_step_us: f64,
        external_mem_peak_gb_s: Option<f64>,
        matrix_compute_peak_tflop_s: Option<f64>,
        vector_compute_peak_tflop_s: Option<f64>,
        architectural_ceiling: bool,
        envelope_assumption: &str,
        cold_dram: bool,
        uncertainty_us: f64,
    ) -> Result<(), String> {
        let step_divisor = u128::from(steps.max(1) as u64);
        let matrix_flops_per_step = self.step_compulsory_matrix_flops / step_divisor;
        let vector_flops_per_step = self.step_compulsory_vector_flops / step_divisor;

        let mut scratch = seismic::TracedWork::default();
        scratch.record_step_external_boundary(
            &self.step_external_reads,
            &self.step_external_writes,
            0,
            0,
        );
        let normalized_reads =
            seismic::TracedWork::normalize_step_external_slices(&scratch.step_external_reads)?;
        let normalized_writes =
            seismic::TracedWork::normalize_step_external_slices(&scratch.step_external_writes)?;
        let eval = seismic::TracedWork::evaluate_whole_step_semantic_floor(
            &normalized_reads,
            &normalized_writes,
            matrix_flops_per_step,
            vector_flops_per_step,
            external_mem_peak_gb_s,
            matrix_compute_peak_tflop_s,
            vector_compute_peak_tflop_s,
            architectural_ceiling,
            envelope_assumption,
            cold_dram,
            actual_step_us,
            uncertainty_us,
        )?;
        self.step_normalized_reads = normalized_reads
            .iter()
            .map(|s| (s.backing_id, s.byte_offset, s.byte_len))
            .collect();
        self.step_normalized_writes = normalized_writes
            .iter()
            .map(|s| (s.backing_id, s.byte_offset, s.byte_len))
            .collect();
        self.step_compulsory_external_read_bytes =
            u64::try_from(eval.floor.compulsory_external_read_bytes).ok();
        self.step_compulsory_external_write_bytes =
            u64::try_from(eval.floor.compulsory_external_write_bytes).ok();
        self.step_compulsory_matrix_flops_per_step = u64::try_from(matrix_flops_per_step).ok();
        self.step_compulsory_vector_flops_per_step = u64::try_from(vector_flops_per_step).ok();
        self.step_floor_us = Some(eval.floor.step_floor_us);
        self.step_floor_fraction = Some(eval.step_floor_fraction);
        self.step_floor_falsified = eval.falsified;
        self.step_floor_scope = Some(eval.floor.scope_label());
        self.step_floor_dominant_axis = Some(eval.floor.dominant_axis_label());
        self.step_envelope_json = Some(json!({
            "external_mem_peak_gb_s": external_mem_peak_gb_s,
            "matrix_compute_peak_tflop_s": matrix_compute_peak_tflop_s,
            "vector_compute_peak_tflop_s": vector_compute_peak_tflop_s,
            "ceiling_kind": if architectural_ceiling { "architectural" } else { "empirical_probe" },
            "envelope_assumption": envelope_assumption,
        }));
        if eval.falsified {
            self.gaps.insert(
                "whole-step semantic floor falsified: MeasurementBelowBound (U_actual < L_step beyond timing uncertainty)".into(),
            );
        }
        Ok(())
    }

    /// Emit the top-level whole-step semantic floor JSON object for `steps::attribution`.
    pub(super) fn extend_step_floor(&self, report: &mut Value, steps: usize) {
        let count = steps.max(1) as f64;
        let slices_json = |slices: &[(u64, u64, u64)]| -> Value {
            Value::Array(
                slices
                    .iter()
                    .map(|&(backing_id, byte_offset, byte_len)| {
                        json!({
                            "backing_id": backing_id,
                            "byte_offset": byte_offset,
                            "byte_len": byte_len,
                        })
                    })
                    .collect(),
            )
        };
        let fields = json!({
            "launch_floor_sum_us_per_step": self.floor_us.map(|us| us / count),
            "step_floor_us": self.step_floor_us,
            "step_floor_fraction": self.step_floor_fraction,
            "step_floor_falsified": self.step_floor_falsified,
            "step_floor_scope": self.step_floor_scope.unwrap_or("unestablished_per_launch_only"),
            "step_floor_dominant_axis": self.step_floor_dominant_axis,
            "step_compulsory_external_read_bytes": self.step_compulsory_external_read_bytes,
            "step_compulsory_external_write_bytes": self.step_compulsory_external_write_bytes,
            "step_external_read_slices": slices_json(&self.step_normalized_reads),
            "step_external_write_slices": slices_json(&self.step_normalized_writes),
            "step_compulsory_matrix_flops_per_step": self.step_compulsory_matrix_flops_per_step,
            "step_compulsory_vector_flops_per_step": self.step_compulsory_vector_flops_per_step,
            "step_hardware_peak_envelope": self.step_envelope_json,
            "step_floor_basis": "independent whole-step semantic lower bound L_step from deduplicated external I/O (weights + cross-step state, excluding fusion-eliminable intermediates) and whole-step compulsory FLOPs divided by hardware peak rates",
            "step_floor_gaps": self.gaps,
        });
        let Value::Object(map) = fields else {
            unreachable!()
        };
        report
            .as_object_mut()
            .expect("attribution report object")
            .extend(map);
    }

    pub(super) fn extend(&self, row: &mut Value) {
        let mut gaps = self.gaps.clone();
        if self.bytes.is_none() {
            gaps.insert("incomplete issued byte demand".into());
        }
        if self.flops.is_none() {
            gaps.insert("incomplete floating-point demand".into());
        }
        if self.compulsory_bytes.is_none() || self.compulsory_flops.is_none() {
            gaps.insert("incomplete compulsory contraction evidence".into());
        }
        if self.roofline.is_none() {
            gaps.insert("incomplete measured roofline".into());
        }
        if self.reference.is_none() {
            gaps.insert("incomplete empirical service reference".into());
        }
        if self.samples == 0 && self.floor_us.is_none() {
            gaps.insert(
                "semantic floor uncertified: UnprovenDemand (no active launches represented)".into(),
            );
        }
        let seconds = self.seconds.filter(|s| s.is_finite());
        let actual_us = seconds.map(|s| s * 1e6);
        let rate = |n: Option<f64>, s: Option<f64>, scale: f64| {
            n.zip(s)
                .filter(|(_, t)| *t > 0.)
                .map(|(x, t)| x / t / scale)
        };
        // Certified semantic floor fraction `floor_us / actual_us`: NEVER clamped to 1.0!
        let floor_fraction = self
            .floor_us
            .zip(actual_us)
            .filter(|(l, u)| l.is_finite() && *l >= 0.0 && u.is_finite() && *u > 0.0)
            .map(|(l, u)| l / u);
        // Compiler forecast residual `U_actual - U_pred`: strictly diagnostic, never an additive cause.
        let forecast_diagnostic = actual_us.zip(self.predicted_us).map(|(actual, pred)| {
            let residual_us = actual - pred;
            json!({
                "kind": "diagnostic_only_not_additive_cause",
                "residual_us": residual_us,
                "abs_error_us": residual_us.abs(),
                "actual_us": actual,
                "predicted_us": pred,
                "predicted_interval_us": self.predicted_interval_us.map(|(lo, hi)| [lo, hi]),
                "within_predicted_interval": self
                    .predicted_interval_us
                    .map(|(lo, hi)| actual >= lo && actual <= hi),
            })
        });
        let bytes = self.bytes.map(|n| n as f64);
        let values = json!({
            "accessed_bytes":self.bytes,"flops":self.flops,
            "work_basis":"selected launch global requests and primary floating-point pipe",
            "rate_basis":"sum of raw device timestamp intervals for represented launches",
            "rate_elapsed_us":actual_us,
            "observed_peak_read_gb_s":self.peak_read,
            "observed_peak_vector_tflop_s":self.peak_vector,
            "observed_peak_matrix_tflop_s":self.peak_matrix,
            "observed_peak_pipe_tflop_s":self.peak_pipe,
            "bandwidth_fraction":rate(self.roof_memory,seconds,1e6),
            "compute_fraction":rate(self.roof_compute,seconds,1e6),
            "empirical_roofline_us":self.roofline,
            "empirical_roofline_fraction":rate(self.roofline,seconds,1e6),
            "roofline_basis":"per-launch maximum of requested bytes at fastest measured read and issued FLOPs at fastest matched arithmetic rate",
            "compulsory_bytes":self.compulsory_bytes,"compulsory_flops":self.compulsory_flops,
            "compulsory_basis":"direct contraction operands, one logical read each, two FLOPs per multiply-accumulate",
            "achieved_gb_s":rate(bytes,seconds,1e9),"achieved_tflop_s":rate(self.flops,seconds,1e12),
            "reference_gb_s":rate(bytes,self.memory,1e3),"reference_tflop_s":rate(self.flops,self.compute,1e6),
            "reference_us":self.reference,"reference_fraction":rate(self.reference,seconds,1e6),
            "reference_basis":"measured traversal and primary arithmetic, maximum per launch",
            "compulsory_reference_us":self.compulsory_reference,
            "compulsory_reference_fraction":rate(self.compulsory_reference,seconds,1e6),
        });
        let floor_values = json!({
            "floor_us":self.floor_us,
            "floor_fraction":floor_fraction,
            "floor_falsified":self.floor_falsified,
            "launch_floor_sum_us":self.floor_us,
            "launch_floor_sum_fraction":floor_fraction,
            "launch_floor_sum_basis":"sum of per-launch semantic floors; diagnostic only, not a whole-step lower bound L_step (does not account for cross-launch overlap or fusion)",
            "step_floor_us":self.step_floor_us,
            "step_floor_fraction":self.step_floor_fraction,
            "step_floor_falsified":self.step_floor_falsified,
            "step_floor_scope":self.step_floor_scope.unwrap_or("unestablished_per_launch_only"),
            "step_floor_dominant_axis":self.step_floor_dominant_axis,
            "step_compulsory_external_read_bytes":self.step_compulsory_external_read_bytes,
            "step_compulsory_external_write_bytes":self.step_compulsory_external_write_bytes,
            "step_hardware_peak_envelope":self.step_envelope_json,
            "step_floor_basis":"independent whole-step semantic lower bound L_step from deduplicated external I/O (weights + cross-step state, excluding fusion-eliminable intermediates) and whole-step compulsory FLOPs divided by hardware peak rates",
            "predicted_us":self.predicted_us,
            "predicted_interval_us":self.predicted_interval_us.map(|(lo, hi)| [lo, hi]),
            "forecast_diagnostic":forecast_diagnostic,
            "work_gaps":gaps,
        });
        let map = row.as_object_mut().expect("attribution row");
        for chunk in [values, floor_values] {
            let Value::Object(fields) = chunk else {
                unreachable!()
            };
            map.extend(fields);
        }
    }
}

#[test]
fn kernel_rates_match_only_complete_timed_work() {
    let mut aggregate = Aggregate::default();
    let mut launch = seismic::TracedLaunch {
        entry: "projection".into(),
        program: None,
        artifact: None,
        algorithm: None,
        launch: 0,
        occurrence: 0,
        device: None,
        indirect_envelope: false,
        geometry: Some(seismic::TracedLaunchGeometry {
            workgroups: [1; 3],
            dispatch_base: [0; 3],
            threads_per_workgroup: [1; 3],
            shared_bytes: 0,
        }),
        work: seismic::TracedWork {
            observed_peak_read_gb_s: Some(40.),
            observed_peak_pipe_tflop_s: Some(40.),
            accessed_bytes: Some(1_000_000),
            flops: Some(2_000_000_000.),
            memory_reference_us: Some(20.),
            compute_reference_us: Some(40.),
            compulsory_reference_us: Some(12.),
            compulsory_bytes: Some(100_000),
            compulsory_flops: Some(200_000_000),
            predicted_us: Some(45.),
            predicted_interval_us: Some((40., 55.)),
            ..Default::default()
        },
    };
    let row = |a: &Aggregate| {
        let mut row = json!({});
        a.extend(&mut row);
        row
    };
    aggregate.push(&launch, 0.0001);
    launch.work.memory_reference_us = Some(60.);
    aggregate.push(&launch, 0.0003);
    let data = row(&aggregate);
    assert_eq!(data["accessed_bytes"], 2_000_000);
    assert_eq!(data["reference_us"], 100.);
    assert_eq!(data["compulsory_reference_us"], 24.);
    assert!(data["floor_us"].is_null());
    assert_eq!(data["floor_falsified"], false);
    assert_eq!(data["predicted_us"], 90.);
    assert_eq!(data["predicted_interval_us"], json!([80., 110.]));
    assert_eq!(
        data["forecast_diagnostic"]["kind"],
        "diagnostic_only_not_additive_cause"
    );
    assert!((data["forecast_diagnostic"]["residual_us"].as_f64().unwrap() - 310.).abs() < 1e-9);
    assert!(
        data["work_gaps"]
            .as_array()
            .unwrap()
            .iter()
            .any(|g| g.as_str().is_some_and(|s| s.contains("MissingEnvelope")))
    );
    for (key, expected) in [
        ("achieved_gb_s", 5.),
        ("achieved_tflop_s", 10.),
        ("reference_fraction", 0.25),
        ("bandwidth_fraction", 0.125),
        ("compute_fraction", 0.25),
        ("empirical_roofline_fraction", 0.25),
        ("compulsory_reference_fraction", 0.06),
    ] {
        assert!((data[key].as_f64().unwrap() - expected).abs() < 1e-12);
    }
    launch.work.flops = None;
    aggregate.push(&launch, 0.0001);
    assert!(row(&aggregate)["achieved_tflop_s"].is_null());
    assert!(row(&aggregate)["achieved_gb_s"].is_number());
    aggregate.push(&launch, 0.);
    assert!(row(&aggregate)["achieved_gb_s"].is_null());
}

#[test]
fn certified_and_falsified_semantic_floor_never_clamps_fraction() {
    let base_launch = || seismic::TracedLaunch {
        entry: "gemm".into(),
        program: None,
        artifact: None,
        algorithm: None,
        launch: 0,
        occurrence: 0,
        device: None,
        indirect_envelope: false,
        geometry: Some(seismic::TracedLaunchGeometry {
            workgroups: [1; 3],
            dispatch_base: [0; 3],
            threads_per_workgroup: [1; 3],
            shared_bytes: 0,
        }),
        work: seismic::TracedWork {
            observed_peak_read_gb_s: Some(1000.),
            observed_peak_pipe_tflop_s: Some(100.),
            accessed_bytes: Some(4_000_000),
            flops: Some(1_000_000_000.),
            memory_reference_us: Some(4.),
            compute_reference_us: Some(10.),
            compulsory_reference_us: Some(4.),
            compulsory_bytes: Some(4_000_000),
            compulsory_flops: Some(1_000_000_000),
            predicted_us: Some(12.),
            predicted_interval_us: Some((10., 14.)),
            ..Default::default()
        },
    };

    // 1. Certified run: 4_000_000 bytes @ 1000 bytes/ns => L = 4000 ns = 4.0 us.
    //    Measured U = 8.0 us ± 0.1 us => floor_fraction = 0.5, floor_falsified = false, no floor gap!
    let mut ok_launch = base_launch();
    ok_launch
        .work
        .evaluate_contraction_cold_dram_floor(
            1000,
            1000,
            500,
            1_000_000,
            3_000_000,
            "cuda:0",
            "Standard",
            1000,
            1,
            "datasheet HBM finite-interval port bound",
            8e-6,
            1e-7,
        )
        .unwrap();
    let mut agg_ok = Aggregate::default();
    agg_ok.push(&ok_launch, 8e-6);
    let mut row_ok = json!({});
    agg_ok.extend(&mut row_ok);
    assert!((row_ok["floor_us"].as_f64().unwrap() - 4.0).abs() < 1e-9);
    assert!((row_ok["floor_fraction"].as_f64().unwrap() - 0.5).abs() < 1e-9);
    assert_eq!(row_ok["floor_falsified"], false);
    assert!(row_ok["work_gaps"].as_array().unwrap().is_empty());

    // 2. Falsified run: U = 2.0 us ± 0.1 us < L = 4.0 us =>
    //    floor_falsified = true AND floor_fraction = 2.0 (NEVER clamped to 1.0!).
    let mut bad_launch = base_launch();
    bad_launch
        .work
        .evaluate_contraction_cold_dram_floor(
            1000,
            1000,
            500,
            1_000_000,
            3_000_000,
            "cuda:0",
            "Standard",
            1000,
            1,
            "datasheet HBM finite-interval port bound",
            2e-6,
            1e-7,
        )
        .unwrap();
    let mut agg_bad = Aggregate::default();
    agg_bad.push(&bad_launch, 2e-6);
    let mut row_bad = json!({});
    agg_bad.extend(&mut row_bad);
    assert!((row_bad["floor_us"].as_f64().unwrap() - 4.0).abs() < 1e-9);
    assert!((row_bad["floor_fraction"].as_f64().unwrap() - 2.0).abs() < 1e-9);
    assert_eq!(row_bad["floor_falsified"], true);
    assert!(
        row_bad["work_gaps"]
            .as_array()
            .unwrap()
            .iter()
            .any(|g| g.as_str().is_some_and(|s| s.contains("MeasurementBelowBound")))
    );
}

#[test]
fn whole_step_semantic_floor_stays_independent_of_launch_sum_and_never_clamps() {
    let make_launch = |name: &str| seismic::TracedLaunch {
        entry: name.into(),
        program: None,
        artifact: None,
        algorithm: None,
        launch: 0,
        occurrence: 0,
        device: None,
        indirect_envelope: false,
        geometry: Some(seismic::TracedLaunchGeometry {
            workgroups: [1; 3],
            dispatch_base: [0; 3],
            threads_per_workgroup: [1; 3],
            shared_bytes: 0,
        }),
        work: seismic::TracedWork::default(),
    };

    // Two launches whose per-launch cold-DRAM floors sum to 9.0 + 15.0 = 24.0 us,
    // while whole-step external I/O (excluding intermediate H) = 10 MB -> 10.0 us
    // and whole-step compulsory matrix FLOPs = 1.7e9 -> 17.0 us => L_step = 17.0 us!
    let mut l1 = make_launch("stage1");
    l1.work
        .evaluate_contraction_cold_dram_floor(
            1000, 1000, 100, 5_000_000, 4_000_000, "cuda:0", "Standard", 1000, 1,
            "datasheet HBM", 9e-6, 1e-7,
        )
        .unwrap();
    l1.work.record_step_external_boundary(
        &[(10, 0, 4_000_000), (20, 0, 1_000_000)],
        &[],
        200_000_000,
        0,
    );

    let mut l2 = make_launch("stage2");
    l2.work
        .evaluate_contraction_cold_dram_floor(
            1000, 1000, 750, 4_000_000, 11_000_000, "cuda:0", "Standard", 1000, 1,
            "datasheet HBM", 15e-6, 1e-7,
        )
        .unwrap();
    l2.work.record_step_external_boundary(
        // Duplicate read of weight 10 deduplicated at step level!
        &[(10, 0, 4_000_000), (11, 0, 4_000_000)],
        &[(21, 0, 1_000_000)],
        1_500_000_000,
        0,
    );

    // 1. Valid fused+overlapped execution completes in 18.0 us (< 24.0 us launch sum, >= 17.0 us L_step).
    let mut agg_valid = Aggregate::default();
    agg_valid.push(&l1, 8e-6);
    agg_valid.push(&l2, 10e-6);
    agg_valid
        .evaluate_step_semantic_floor(
            Some(1000.0),
            Some(100.0),
            Some(20.0),
            true,
            "datasheet HBM + tensor core peak",
            true,
            0.1,
        )
        .unwrap();
    let mut row_valid = json!({});
    agg_valid.extend(&mut row_valid);
    assert!((row_valid["launch_floor_sum_us"].as_f64().unwrap() - 24.0).abs() < 1e-9);
    assert!((row_valid["step_floor_us"].as_f64().unwrap() - 17.0).abs() < 1e-9);
    assert!((row_valid["step_floor_fraction"].as_f64().unwrap() - (17.0 / 18.0)).abs() < 1e-9);
    assert_eq!(row_valid["step_floor_falsified"], false);
    assert_eq!(row_valid["step_floor_scope"], "whole_step_architectural_floor");

    // 2. Falsified step duration (15.0 us < L_step 17.0 us): NEVER clamps step_floor_fraction to 1.0!
    let mut agg_bad = Aggregate::default();
    agg_bad.push(&l1, 7e-6);
    agg_bad.push(&l2, 8e-6);
    agg_bad
        .evaluate_step_semantic_floor(
            Some(1000.0),
            Some(100.0),
            Some(20.0),
            true,
            "datasheet HBM + tensor core peak",
            true,
            0.1,
        )
        .unwrap();
    let mut row_bad = json!({});
    agg_bad.extend(&mut row_bad);
    assert!((row_bad["step_floor_us"].as_f64().unwrap() - 17.0).abs() < 1e-9);
    assert!((row_bad["step_floor_fraction"].as_f64().unwrap() - (17.0 / 15.0)).abs() < 1e-9);
    assert_eq!(row_bad["step_floor_falsified"], true);
    assert!(
        row_bad["work_gaps"]
            .as_array()
            .unwrap()
            .iter()
            .any(|g| g.as_str().is_some_and(|s| s.contains("MeasurementBelowBound")))
    );
}

#[test]
fn live_step_semantic_floor_handles_mixed_ops_untraced_launches_and_local_slices() {
    let local_w = seismic::TracedWork::LOCAL_TENSOR_BACKING_BIT | 1;
    let make_launch = |entry: &str, occ: usize| seismic::TracedLaunch {
        entry: entry.into(),
        program: None,
        artifact: Some("art-hash".into()),
        algorithm: None,
        launch: 0,
        occurrence: occ,
        device: None,
        indirect_envelope: false,
        geometry: Some(seismic::TracedLaunchGeometry {
            workgroups: [1; 3],
            dispatch_base: [0; 3],
            threads_per_workgroup: [1; 3],
            shared_bytes: 0,
        }),
        work: seismic::TracedWork::default(),
    };

    // Two layers of `project` repeated across 2 steps (4 launches total), plus
    // a vector op and an authored/untraced launch with `None` peak rates.
    let mut agg = Aggregate::default();
    for _step in 0..2 {
        for layer in 0..2 {
            let mut proj = make_launch("project", layer);
            proj.work.observed_peak_read_gb_s = Some(500.0);
            proj.work.observed_peak_matrix_tflop_s = Some(100.0);
            proj.work.observed_peak_vector_tflop_s = Some(20.0);
            proj.work.observed_peak_pipe_tflop_s = Some(100.0);
            proj.work
                .record_step_external_boundary(&[(local_w, 0, 2_000_000)], &[], 1_000_000_000, 0);
            agg.push(&proj, 12e-6);
        }
        let mut norm = make_launch("rms_norm", 0);
        norm.work.observed_peak_read_gb_s = Some(500.0);
        norm.work.observed_peak_vector_tflop_s = Some(20.0);
        norm.work.observed_peak_pipe_tflop_s = Some(20.0);
        norm.work.step_compulsory_vector_flops = Some(10_000_000);
        agg.push(&norm, 2e-6);

        // Authored/untraced launch with `None` peak rates must NOT wipe the step envelope.
        let authored = make_launch("authored_copy", 0);
        agg.push(&authored, 1e-6);
    }

    // Per-step: 2 layers × 2 MB = 4 MB @ 500 GB/s = 8.0 us;
    // matrix FLOPs = 2e9 @ 100 TFLOP/s = 20.0 us -> L_step = 20.0 us.
    // Measured per-step duration = 27.0 us -> fraction = 20 / 27.
    agg.evaluate_live_step_semantic_floor(2, 27.0);
    let mut report = json!({});
    agg.extend_step_floor(&mut report, 2);
    assert_eq!(report["step_compulsory_external_read_bytes"], 4_000_000);
    assert_eq!(report["step_compulsory_matrix_flops_per_step"], 2_000_000_000);
    assert_eq!(report["step_compulsory_vector_flops_per_step"], 10_000_000);
    assert!((report["step_floor_us"].as_f64().unwrap() - 20.0).abs() < 1e-9);
    assert!((report["step_floor_fraction"].as_f64().unwrap() - (20.0 / 27.0)).abs() < 1e-9);
    assert_eq!(report["step_floor_falsified"], false);
    assert_eq!(
        report["step_floor_scope"],
        "whole_step_conditional_empirical_floor"
    );
}
