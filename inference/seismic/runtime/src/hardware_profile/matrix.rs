//! Throughput of actual opened atoms. Measurements are attached to the device
//! by HardwareProfile and resolved by exact instruction and participant width.
use std::sync::Arc;

use super::protocol::{self, Paired};
use seismic_measure::MatrixKey;
use seismic_operand::recipe::{MatrixAtomScope, MatrixAtomSpec, MatrixElem};
use seismic_operand::{LegalMatrixAtomId, SampledRate};

/// Independent output tiles produced per CTA, delegated to the single-owner
/// [`MatrixAtomScope::owners_per_cta`] definition.
pub(super) fn owners(atom: &MatrixAtomSpec, threads: u32, width: u32) -> Option<u32> {
    atom.scope.owners_per_cta(threads, width)
}

#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
struct Observation {
    atom: MatrixAtomSpec,
    subgroup_width: u32,
    threads_per_cta: u32,
    grid_ctas: u64,
    batch_reps: u32,
    timer_unit_ns: u64,
    tops: f64,
    trials: Vec<Paired>,
}

impl Observation {
    fn measured(&self) -> Result<SampledRate, String> {
        let (m, n) = output_shape(
            &self.atom,
            self.atom.layout == seismic_operand::recipe::MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let owner_count = owners(&self.atom, self.threads_per_cta, self.subgroup_width)
            .ok_or_else(|| {
                format!(
                    "incompatible CTA geometry (threads={}, subgroup_width={}) for matrix scope {:?}",
                    self.threads_per_cta, self.subgroup_width, self.atom.scope
                )
            })?;
        let work = self.grid_ctas as f64
            * f64::from(owner_count)
            * f64::from(CHAINS * ROUNDS)
            * f64::from(self.batch_reps)
            * 2.
            * f64::from(m)
            * f64::from(n)
            * f64::from(self.atom.k);
        let full = protocol::WatchdogPolicy::gpu_full_window();
        let timer_unit_s = self.timer_unit_ns as f64 * 1e-9;
        let floor = super::gpu_contrast_floor(timer_unit_s);
        let trial =
            protocol::final_trial_certified(&self.trials, SHORT, spans(&self.atom), full, floor)?;
        super::certified_paired_rate(trial, work, full, timer_unit_s)
    }

    fn valid(&self) -> bool {
        let atom = &self.atom;
        [atom.m, atom.n, atom.k]
            .into_iter()
            .all(|n| n > 0 && u16::try_from(n).is_ok())
            && atom
                .required_subgroup_size
                .is_none_or(|width| width == self.subgroup_width)
            && self.grid_ctas != 0
            && self.batch_reps > 0
            && self.batch_reps.is_power_of_two()
            && self.batch_reps <= super::MAX_GPU_ARM_REPS
            && self.timer_unit_ns > 0
            && self.subgroup_width > 0
            && self.threads_per_cta > 0
            && self.threads_per_cta.is_multiple_of(self.subgroup_width)
            && atom
                .scope
                .owners_per_cta(self.threads_per_cta, self.subgroup_width)
                .is_some()
            && match atom.scope {
                MatrixAtomScope::Threadgroup { .. } => self.subgroup_width == 32,
                MatrixAtomScope::Thread
                | MatrixAtomScope::Subgroup
                | MatrixAtomScope::Warpgroup { .. }
                | MatrixAtomScope::CtaGroup { .. } => true,
            }
            && self.tops.is_finite()
            && self.tops > 0.0
            && (self.trials.is_empty()
                || self
                    .measured()
                    .is_ok_and(|rate| rate.nominal() / 1e3 == self.tops))
    }

    fn key(&self) -> MatrixKey {
        let dtype = |elem: MatrixElem| match elem {
            MatrixElem::S8 => String::from("i8"),
            MatrixElem::S32 => String::from("i32"),
            _ => format!("{elem:?}").to_ascii_lowercase(),
        };
        let a = &self.atom;
        MatrixKey::new(
            a.m as u16,
            a.n as u16,
            a.k as u16,
            dtype(a.a),
            dtype(a.b),
            dtype(a.acc),
        )
    }
}

#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct MatrixMeasurements(Vec<Observation>);

impl MatrixMeasurements {
    pub fn record(
        &mut self,
        atom: &MatrixAtomSpec,
        subgroup_width: u32,
        threads_per_cta: u32,
        grid_ctas: u64,
        tops: f64,
    ) -> Result<(), &'static str> {
        let sample = Observation {
            atom: atom.clone(),
            subgroup_width,
            threads_per_cta,
            grid_ctas,
            batch_reps: 1,
            timer_unit_ns: super::CONSERVATIVE_GPU_TICK_NS,
            tops,
            trials: Vec::new(),
        };
        self.insert(sample)
    }

    fn insert(&mut self, sample: Observation) -> Result<(), &'static str> {
        if !sample.valid() {
            return Err("invalid matrix observation");
        }
        if self.lookup(&sample.atom, sample.subgroup_width).is_some() {
            return Err("duplicate matrix observation");
        }
        self.0.push(sample);
        Ok(())
    }

    fn lookup(&self, atom: &MatrixAtomSpec, width: u32) -> Option<&Observation> {
        self.0
            .iter()
            .find(|v| v.subgroup_width == width && &v.atom == atom)
    }

    fn qualified(&self, atom: &MatrixAtomSpec, width: u32) -> Result<&Observation, String> {
        self.lookup(atom, width)
            .filter(|v| v.valid())
            .ok_or_else(|| format!("unmeasured matrix atom {atom:?} at subgroup width {width}"))
    }

    /// Live calibration requires the original complete sequence of intervals.
    pub fn samples(&self, atom: &MatrixAtomSpec, width: u32) -> Result<SampledRate, String> {
        self.qualified(atom, width)?.measured()
    }

    /// Scalar diagnostic, also available for synthetic reports.
    pub fn ops_per_ns(&self, atom: &MatrixAtomSpec, width: u32) -> Result<f64, String> {
        Ok(self.qualified(atom, width)?.tops * 1e3)
    }

    /// A class-only diagnostic has no way to select among distinct atoms
    /// or widths. A selected launch must use ops_per_ns with its own atom.
    fn unique_rate(&self, matches: impl Fn(&MatrixAtomSpec) -> bool) -> Option<f64> {
        let mut observations = self.0.iter().filter(|v| matches(&v.atom));
        let observation = observations.next()?;
        observations.next().is_none().then_some(observation.tops)
    }

    pub fn fp_tflops(&self) -> Option<f64> {
        self.unique_rate(|atom| {
            matches!(
                atom.acc,
                MatrixElem::F16 | MatrixElem::BF16 | MatrixElem::F32
            )
        })
    }

    pub fn s8_tops(&self) -> Option<f64> {
        self.unique_rate(|atom| {
            (atom.a, atom.b, atom.acc) == (MatrixElem::S8, MatrixElem::S8, MatrixElem::S32)
        })
    }

    /// A legacy shape key cannot represent different scopes or layouts.
    /// Export only observations unambiguous under that projection.
    pub fn rates_gops(&self) -> impl Iterator<Item = (MatrixKey, f64)> + '_ {
        self.0.iter().filter_map(|v| {
            let key = v.key();
            self.0
                .iter()
                .all(|other| std::ptr::eq(v, other) || other.key() != key)
                .then_some((key, v.tops * 1e3))
        })
    }

    pub(super) fn valid(&self) -> bool {
        self.0.iter().enumerate().all(|(i, v)| {
            v.valid()
                && !self.0[..i]
                    .iter()
                    .any(|o| o.subgroup_width == v.subgroup_width && o.atom == v.atom)
        })
    }

    pub(super) fn canonicalize(mut self) -> Self {
        for sample in &mut self.0 {
            if sample.trials.is_empty() {
                sample.tops = super::round_sig3(sample.tops);
            }
        }
        self
    }

    #[cfg(test)]
    pub(crate) fn fixture(fp: f64, signed: Option<f64>) -> Self {
        use seismic_operand::recipe::{MatrixAtomScope, MatrixLayoutTransparency};
        let mut samples = Self::default();
        for (elem, acc, k, rate) in [
            (MatrixElem::BF16, MatrixElem::F32, 16, Some(fp)),
            (MatrixElem::S8, MatrixElem::S32, 32, signed),
        ] {
            if let Some(tops) = rate {
                let atom = MatrixAtomSpec::new_dense(
                    16,
                    8,
                    k,
                    elem,
                    elem,
                    acc,
                    MatrixAtomScope::Subgroup,
                    Some(32),
                    MatrixLayoutTransparency::ExplicitLaneMap,
                );
                samples.record(&atom, 32, 64, 256, tops).unwrap();
            }
        }
        samples
    }
}

#[test]
fn qualified_matrix_measurements_preserve_instruction_and_width() {
    use seismic_operand::recipe::{MatrixAtomScope, MatrixLayoutTransparency};
    let mut atom = MatrixAtomSpec::new_dense(
        16,
        8,
        16,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
        MatrixAtomScope::Subgroup,
        None,
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    let mut samples = MatrixMeasurements::default();
    samples.record(&atom, 32, 64, 128, 2.).unwrap();
    assert_eq!(samples.fp_tflops(), Some(2.));
    assert!(samples.samples(&atom, 32).is_err());
    samples.record(&atom, 64, 64, 128, 3.).unwrap();
    assert_eq!(samples.fp_tflops(), None);
    assert!(samples.record(&atom, 32, 64, 256, 4.).is_err());
    assert_eq!(samples.ops_per_ns(&atom, 32).unwrap(), 2000.);
    assert_eq!(samples.ops_per_ns(&atom, 64).unwrap(), 3000.);
    assert_eq!(samples.rates_gops().count(), 0);
    atom.acc = MatrixElem::F16;
    assert!(samples.ops_per_ns(&atom, 32).is_err());
    samples.record(&atom, 32, 64, 128, 5.).unwrap();
    assert_eq!(samples.ops_per_ns(&atom, 32).unwrap(), 5000.);
    atom.layout = MatrixLayoutTransparency::OpaqueCooperative;
    assert!(samples.ops_per_ns(&atom, 32).is_err());
}

use super::{
    Allocation, ArmRepsUnresolvedReason, CheckedOutput, CompiledProbeSource, DeviceSpec,
    DeviceStores, DialectVersionFloor, DirectLaunchAbi, OpenedKind, PreparedGpuProbe,
    ResolvedArmReps, allocate_probe_buffer, backend_timer_unit_ns, emit_probe_for_backend,
    emit_tc_mma, queued_gpu_window, resolve_gpu_arm_reps, submit_gpu_batch, warmup_gpu,
};

const SHORT: u64 = 4;
// Four rounds * 64 iterations keep the entire BF16 accumulation
// within 256 equal dyadic increments. FP16 can represent 2048.
fn spans(atom: &MatrixAtomSpec) -> &'static [u64] {
    if atom.acc == MatrixElem::BF16 {
        &[16, 64]
    } else {
        &[16, 64, 256]
    }
}
const CHAINS: u32 = 2;
const ROUNDS: u32 = 4;

/// Packed constant and its exact numerical value. Distinct runtime words
/// produce two independent accumulators without input-dependent roundoff.
fn operand(elem: MatrixElem, index: u32) -> (u32, f32) {
    // A = 1/2, and B alternates 1 and 1/2. Integers use 2, 3, 4.
    let one = index % 2;
    let value = if one == 1 { 1.0f32 } else { 0.5 };
    let word = match elem {
        MatrixElem::F32 | MatrixElem::TF32 => value.to_bits(),
        MatrixElem::F16 => (14 + one) << 10,
        MatrixElem::BF16 => (126 + one) << 7,
        MatrixElem::F8E4M3 | MatrixElem::MxFp8 => (6 + one) << 3,
        MatrixElem::F8E5M2 => (14 + one) << 2,
        MatrixElem::MxFp4 | MatrixElem::NvFp4 => (1 + one) * 0x11,
        MatrixElem::S8 | MatrixElem::U8 => {
            return ((2 + index % 3) * 0x01010101, (2 + index % 3) as f32);
        }
        MatrixElem::S32 | MatrixElem::U32 => return (2 + index % 3, (2 + index % 3) as f32),
    };
    let repeat = match MatrixAtomSpec::elem_min_bytes(elem) {
        1 => 0x01010101,
        2 => 0x00010001,
        _ => 1,
    };
    (word * repeat, value)
}

pub fn asymmetric_mma_init_word(elem: MatrixElem, index: u32) -> u32 {
    operand(elem, index).0
}

pub(super) fn words(atom: &MatrixAtomSpec, chains: u32, iters: u64) -> Vec<u64> {
    [iters, u64::from(asymmetric_mma_init_word(atom.a, 0))]
        .into_iter()
        .chain((1..=chains).map(|i| u64::from(asymmetric_mma_init_word(atom.b, i))))
        .collect()
}

/// The Volta m8n8k4 warp executes four independent products. Its PTX
/// accumulator store map arranges their four quad pairs as one 16x16 tile.
pub(super) fn output_shape(atom: &MatrixAtomSpec, ptx: bool) -> (u32, u32) {
    if ptx && (atom.m, atom.n, atom.k) == (8, 8, 4) {
        (16, 16)
    } else {
        (atom.m, atom.n)
    }
}

#[derive(Debug)]
pub(super) struct Probe<'a> {
    #[allow(dead_code)]
    pub(super) id: LegalMatrixAtomId,
    index: usize,
    pub(super) atom: &'a MatrixAtomSpec,
    pub(super) width: u32,
    threads: u32,
    output: (u32, u32),
}

/// Single shared filter backed directly by [`DeviceSpec::legal_matrix_atoms`].
/// Guarantees `device.legal_matrix_atoms().len() == matrix::probes(device).len()`
/// for every GPU `DeviceSpec`.
pub(super) fn probes(device: &DeviceSpec) -> Vec<Probe<'_>> {
    if device.cpu_simd_lanes().is_some() {
        return Vec::new();
    }
    device
        .legal_matrix_atoms()
        .into_iter()
        .map(|legal| {
            let width = legal.chosen_width();
            let threads = match (device.dialect_floor(), legal.scope()) {
                (DialectVersionFloor::MetalMsl { .. }, MatrixAtomScope::Threadgroup { .. })
                | (_, MatrixAtomScope::Warpgroup { .. }) => legal
                    .scope()
                    .participants_per_owner(width)
                    .expect("legal matrix atom scope has positive participant width"),
                (DialectVersionFloor::VulkanSpirv { .. }, _)
                    if device.limits().max_threads_per_cta >= 64 =>
                {
                    64u32.next_multiple_of(width)
                }
                _ => width,
            };
            Probe {
                id: legal.id(),
                index: legal.capability_index(),
                atom: legal.spec(),
                width,
                threads,
                output: output_shape(
                    legal.spec(),
                    matches!(device.dialect_floor(), DialectVersionFloor::CudaPtx { .. }),
                ),
            }
        })
        .collect()
}

impl Probe<'_> {
    pub(super) fn validation_bytes(&self, blocks: u64) -> u64 {
        // Expected, poison and readback for each unique timed workload.
        self.bytes_per_cta() * blocks * 3 * (1 + spans(self.atom).len() as u64)
    }

    pub(super) fn bytes_per_cta(&self) -> u64 {
        let owner_count = owners(self.atom, self.threads, self.width)
            .expect("probe CTA geometry matches matrix atom scope");
        u64::from(owner_count)
            * u64::from(CHAINS)
            * u64::from(self.output.0)
            * u64::from(self.output.1)
            * u64::from(MatrixAtomSpec::elem_min_bytes(self.atom.acc))
    }

    fn expected(&self, iters: u64, blocks: u64) -> Vec<u8> {
        let atom = self.atom;
        let products = atom.k as f32 * ROUNDS as f32 * iters as f32;
        // Both UE4M3 0x30 and UE8M0 0x7e encode 1/2, on each operand.
        let scale = if atom.is_block_scaled() { 0.25 } else { 1. };
        let mut subgroup = Vec::new();
        for chain in 1..=CHAINS {
            let value = products * scale * operand(atom.a, 0).1 * operand(atom.b, chain).1;
            let bytes = match atom.acc {
                MatrixElem::F16 => seismic_collectives::f32_to_f16_bits_rn(value)
                    .to_le_bytes()
                    .to_vec(),
                MatrixElem::BF16 => seismic_collectives::f32_to_bf16_bits_rn(value)
                    .to_le_bytes()
                    .to_vec(),
                MatrixElem::F32 => value.to_le_bytes().to_vec(),
                MatrixElem::S32 | MatrixElem::U32 => (value as u32).to_le_bytes().to_vec(),
                _ => unreachable!("illegal accumulator"),
            };
            subgroup.extend(bytes.repeat((self.output.0 * self.output.1) as usize));
        }
        let owner_count = owners(self.atom, self.threads, self.width)
            .expect("probe CTA geometry matches matrix atom scope");
        subgroup.repeat((blocks * u64::from(owner_count)) as usize)
    }

    pub(super) fn emit(&self, device: &DeviceSpec) -> Result<CompiledProbeSource, String> {
        emit_probe_for_backend(
            device,
            &format!("seismic_probe_tc_mma_{}", self.index),
            DirectLaunchAbi::new(1, 2 + CHAINS as usize),
            self.threads,
            |b| {
                emit_tc_mma(
                    b,
                    self.atom,
                    self.threads,
                    self.width,
                    CHAINS,
                    ROUNDS,
                    false,
                )
            },
            |b| emit_tc_mma(b, self.atom, self.threads, self.width, CHAINS, ROUNDS, true),
            |b| {
                emit_tc_mma(
                    b,
                    self.atom,
                    self.threads,
                    self.width,
                    CHAINS,
                    ROUNDS,
                    false,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn measure(
        &self,
        kind: &OpenedKind,
        probe: &PreparedGpuProbe,
        memory: &DeviceStores,
        sink: &Arc<Allocation>,
        sink_bytes: u64,
        desired_ctas: u64,
        measurements: &mut MatrixMeasurements,
    ) -> Result<(), String> {
        let initial_blocks = desired_ctas.min(sink_bytes / self.bytes_per_cta());
        if initial_blocks == 0 {
            return Err("sink cannot hold one CTA".into());
        }
        // Admit all WINDOW_ARMS disjoint sinks together, stepping `blocks` down
        // on capacity refusal so persisted MatrixProbe records deterministically
        // match `WatchdogPolicy::gpu_full_window()`.
        let (blocks, extra_sinks) = super::admit_grid(initial_blocks, |g| {
            let alloc_bytes = (g * self.bytes_per_cta()).max(4096);
            let mut extra = Vec::with_capacity(protocol::WINDOW_ARMS - 1);
            for _ in 1..protocol::WINDOW_ARMS {
                extra.push(allocate_probe_buffer(kind, memory, &[alloc_bytes])?.0);
            }
            Ok(extra)
        })
        .map_err(|e| e.to_string())?;
        let mut sinks = Vec::with_capacity(protocol::WINDOW_ARMS);
        sinks.push(sink.clone());
        sinks.extend(extra_sinks);
        let bytes = usize::try_from(blocks * self.bytes_per_cta()).map_err(|e| e.to_string())?;
        // Precompute ALL oracles before DVFS warmup and timing so no CPU oracle
        // construction occurs inside a measurement window.
        let mut checks = std::collections::BTreeMap::new();
        for &iters in std::iter::once(&SHORT).chain(spans(self.atom)) {
            checks.insert(iters, CheckedOutput::new(self.expected(iters, blocks)));
        }

        // Sustained DVFS warmup before timing using the first long span.
        let long0 = spans(self.atom)[0];
        warmup_gpu(
            kind,
            probe,
            &[sinks[0].as_ref()],
            &words(self.atom, CHAINS, long0),
            [blocks, 1, 1],
            [u64::from(self.threads), 1, 1],
        )?;

        // Derive base batch repetitions from backend timer unit, replicate
        // spread, and host-sync duty cycle under the exact WatchdogPolicy cap.
        let policy = protocol::WatchdogPolicy::gpu_full_window();
        let arm_reps = resolve_gpu_arm_reps(
            kind,
            probe,
            &[sinks[0].as_ref()],
            SHORT,
            long0,
            &words(self.atom, CHAINS, SHORT),
            &words(self.atom, CHAINS, long0),
            [blocks, 1, 1],
            [u64::from(self.threads), 1, 1],
            protocol::WINDOW_ARMS,
        )?;
        if let ResolvedArmReps::Unresolved {
            base_reps,
            observed_max_arm_s,
            achieved_delta_s,
            replicate_err_s,
            required_delta_s,
            reason,
        } = arm_reps
        {
            if observed_max_arm_s == 0.0 || reason == ArmRepsUnresolvedReason::ZeroDurationTie {
                return Err(format!("matrix probe {:?} unresolved timer: {reason:?}", self.atom));
            }
            tracing::warn!(
                atom = ?self.atom,
                base_reps,
                achieved_delta_us = achieved_delta_s * 1e6,
                replicate_err_us = replicate_err_s * 1e6,
                required_delta_us = required_delta_s * 1e6,
                ?reason,
                "matrix probe base arm contrast unresolved at long0; deferring to protocol span escalation and final-trial certification"
            );
        }
        let base_reps = arm_reps.base_reps();
        let timer_unit_ns = backend_timer_unit_ns(kind)?;
        let floor = super::gpu_contrast_floor(timer_unit_ns as f64 * 1e-9);

        let trials = protocol::windowed_series_certified(
            SHORT,
            spans(self.atom),
            protocol::WINDOW_ARMS,
            floor,
            |plan, reps, times| {
            queued_gpu_window(
                &mut checks,
                &sinks,
                plan,
                times,
                |checks, iters, dst| checks[&iters].poison(dst, bytes),
                |iters, dst| {
                    let total_reps = arm_reps.checked_total_reps(reps, policy)?;
                    submit_gpu_batch(
                        kind,
                        probe,
                        &[&[dst.as_ref()]],
                        false,
                        &words(self.atom, CHAINS, iters),
                        [blocks, 1, 1],
                        [u64::from(self.threads), 1, 1],
                        total_reps,
                    )
                    .map_err(|err| err.to_string())
                },
                |checks, iters, dst| {
                    checks
                        .get_mut(&iters)
                        .expect("prepared matrix oracle")
                        .verify(dst, bytes)
                },
            )
        })?;
        let mut observed = Observation {
            atom: self.atom.clone(),
            subgroup_width: self.width,
            threads_per_cta: self.threads,
            grid_ctas: blocks,
            batch_reps: base_reps,
            timer_unit_ns,
            trials,
            tops: 0.,
        };
        observed.tops = observed.measured()?.nominal() / 1e3;
        measurements.insert(observed).map_err(str::to_owned)
    }
}

#[test]
fn legal_matrix_atoms_match_probes_exactly_across_gpu_dialects() {
    use crate::compile_bridge::{
        cuda_device_spec_from_props, metal_device_spec_from_props, vulkan_device_spec_from_props,
    };
    let (id, mut caps, limits, _, hierarchy) =
        cuda_device_spec_from_props(None, Some((12, 0))).into_parts();
    caps.matrix_atoms = seismic_operand::recipe::cuda_matrix_candidates(120, true, true);
    // Add a duplicate alias and a Thread-scoped atom to verify single-authority filtering matches identically.
    let dup = caps.matrix_atoms[0].clone();
    caps.matrix_atoms.push(dup);
    caps.matrix_atoms.push(MatrixAtomSpec::new_dense(
        1,
        16,
        2,
        MatrixElem::BF16,
        MatrixElem::BF16,
        MatrixElem::F32,
        MatrixAtomScope::Thread,
        None,
        seismic_operand::recipe::MatrixLayoutTransparency::ExplicitLaneMap,
    ));
    let cuda = DeviceSpec::try_new(
        id,
        caps,
        limits,
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        hierarchy,
    )
    .unwrap();
    for device in [
        cuda,
        metal_device_spec_from_props(None, true),
        vulkan_device_spec_from_props(None),
    ] {
        let legal = device.legal_matrix_atoms();
        let all = probes(&device);
        assert_eq!(legal.len(), all.len());
        for (l, p) in legal.iter().zip(&all) {
            assert_eq!(l.id(), p.id);
            assert_eq!(l.capability_index(), p.index);
            assert_eq!(l.spec(), p.atom);
            assert_eq!(l.chosen_width(), p.width);
        }
    }
}

#[test]
fn emit_every_enabled_matrix_probe() {
    use crate::compile_bridge::{cuda_device_spec_from_props, metal_device_spec_from_props};
    let (id, mut caps, limits, _, hierarchy) =
        cuda_device_spec_from_props(None, Some((12, 0))).into_parts();
    caps.matrix_atoms = seismic_operand::recipe::cuda_matrix_candidates(120, true, true);
    let cuda = DeviceSpec::try_new(
        id,
        caps,
        limits,
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        hierarchy,
    )
    .unwrap();
    for device in [cuda, metal_device_spec_from_props(None, true)] {
        let all = probes(&device);
        assert!(!all.is_empty());
        assert_eq!(all.len(), device.legal_matrix_atoms().len());
        for probe in all {
            for &iters in spans(probe.atom) {
                let outputs = probe.expected(iters, 2);
                assert_eq!(outputs.len() as u64, 2 * probe.bytes_per_cta());
                assert_ne!(outputs, probe.expected(SHORT, 2));
                assert_eq!(words(probe.atom, CHAINS, iters).len(), 2 + CHAINS as usize);
            }
            probe
                .emit(&device)
                .unwrap_or_else(|e| panic!("{probe:?}: {e}"));
        }
    }
}

#[test]
fn metal_tensor_scope_calibrates_one_output_per_owner() {
    let (id, mut caps, limits, floor, hierarchy) =
        crate::compile_bridge::metal_device_spec_from_props(None, true).into_parts();
    caps.matrix_atoms.retain(|a| (a.m, a.n, a.k) == (32, 32, 32));
    let independent = caps.matrix_atoms.clone();
    assert!(independent.iter().any(|a| a.a == MatrixElem::F16));
    assert!(independent.iter().any(|a| a.a == MatrixElem::BF16));
    for n in [1, 2, 3, 4, 8] {
        let simdgroups = std::num::NonZeroU8::new(n).unwrap();
        caps.matrix_atoms.extend(independent.iter().cloned().map(|mut a| {
            a.scope = MatrixAtomScope::Threadgroup { simdgroups };
            a
        }));
    }
    let device = DeviceSpec::try_new(id, caps, limits, floor, hierarchy).unwrap();
    let all = probes(&device);
    assert_eq!(all.len(), 6 * independent.len());
    assert_eq!(all.len(), device.legal_matrix_atoms().len());
    for probe in all {
        let source = probe.emit(&device).unwrap();
        let expected = match probe.atom.scope {
            MatrixAtomScope::Threadgroup { simdgroups } => {
                assert_eq!(probe.threads, 32 * u32::from(simdgroups.get()));
                format!("metal::execution_simdgroups<{simdgroups}>>")
            }
            MatrixAtomScope::Subgroup => "metal::execution_simdgroup>".into(),
            _ => unreachable!(),
        };
        assert!(source.source.text.contains(&expected));
        assert_eq!(source.entry.group_size, Some([probe.threads, 1, 1]));
        assert_eq!(probe.bytes_per_cta(), u64::from(CHAINS) * 32 * 32 * 4);
        assert_eq!(
            probe.expected(SHORT, 2).len() as u64,
            2 * probe.bytes_per_cta()
        );
    }
}

#[test]
fn matrix_observation_batch_reps_scales_work_and_validates_strictly() {
    use seismic_operand::recipe::{MatrixAtomScope, MatrixLayoutTransparency};
    let atom = MatrixAtomSpec::new_dense(
        16,
        8,
        16,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
        MatrixAtomScope::Subgroup,
        Some(32),
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    let batch_reps = 64u32;
    let timer_unit_ns = super::CONSERVATIVE_GPU_TICK_NS;
    let floor = super::gpu_contrast_floor(timer_unit_ns as f64 * 1e-9);

    // 1. Clean resolved contrast: `delta = (16 - 4) * 10 us = 120 us >= 100 us`
    //    -> certified dispatch-free differential (`includes_dispatch == false`)
    //    and survives postcard serialize -> restore bit-for-bit.
    let trials = protocol::windowed_series_certified(
        SHORT,
        spans(&atom),
        protocol::WINDOW_ARMS,
        floor,
        |plan, scale, out| {
            for (&iters, slot) in plan.iter().zip(out) {
                *slot = (10e-6 + iters as f64 * 10e-6) * f64::from(scale);
            }
            Ok(())
        },
    )
    .unwrap();
    let mut obs = Observation {
        atom: atom.clone(),
        subgroup_width: 32,
        threads_per_cta: 32,
        grid_ctas: 256,
        batch_reps,
        timer_unit_ns,
        tops: 0.0,
        trials,
    };
    let measured = obs.measured().unwrap();
    assert!(!measured.includes_dispatch());
    obs.tops = measured.nominal() / 1e3;
    assert!(obs.valid());

    let bytes = postcard::to_allocvec(&obs).unwrap();
    let decoded: Observation = postcard::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, obs);
    assert_eq!(decoded.batch_reps, batch_reps);
    assert_eq!(decoded.timer_unit_ns, timer_unit_ns);
    assert_eq!(decoded.measured().unwrap(), measured);
    assert!(decoded.valid());

    // 2. Positive below-floor across the entire ladder (`1 us` at `long0 = 16`
    //    escalates to `long1 = 64` at `5 us`, still < `100 us` timer floor):
    //    MUST return inclusive (`includes_dispatch == true`) BOTH fresh AND after
    //    postcard serialize -> restore!
    let below_floor_trials = protocol::windowed_series_certified(
        SHORT,
        spans(&atom),
        protocol::WINDOW_ARMS,
        floor,
        |plan, scale, out| {
            for (&iters, slot) in plan.iter().zip(out) {
                let extra = if iters <= SHORT {
                    0.0
                } else if iters <= 16 {
                    1e-6
                } else {
                    5e-6
                };
                *slot = (100e-6 + extra) * f64::from(scale);
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(
        below_floor_trials.len(),
        spans(&atom).len(),
        "certified series must escalate past positive sub-floor long0"
    );
    let mut below_obs = Observation {
        atom: atom.clone(),
        subgroup_width: 32,
        threads_per_cta: 32,
        grid_ctas: 256,
        batch_reps: 1,
        timer_unit_ns,
        tops: 0.0,
        trials: below_floor_trials,
    };
    let below_fresh = below_obs.measured().unwrap();
    assert!(
        below_fresh.includes_dispatch(),
        "below-floor escalated matrix contrast must degrade to inclusive, got {below_fresh:?}"
    );
    below_obs.tops = below_fresh.nominal() / 1e3;
    assert!(below_obs.valid());
    let below_encoded = postcard::to_allocvec(&below_obs).unwrap();
    let below_restored: Observation = postcard::from_bytes(&below_encoded).unwrap();
    let below_after = below_restored.measured().unwrap();
    assert_eq!(below_after, below_fresh);
    assert!(below_after.includes_dispatch());

    // 3. Premature stop at positive sub-floor `long0` MUST be rejected on replay.
    let premature = Observation {
        trials: below_obs.trials[..1].to_vec(),
        ..below_obs.clone()
    };
    assert!(
        premature.measured().is_err(),
        "premature stop at sub-floor long0 must be rejected by final_trial_certified"
    );

    // 4. Positive sub-floor `long0 = 16` (`40 us` < `100 us`) escalates to
    //    `long1 = 64` (`200 us` >= `100 us`): MUST return dispatch-free
    //    differential (`includes_dispatch == false`) across fresh AND restore!
    let esc_ok_trials = protocol::windowed_series_certified(
        SHORT,
        spans(&atom),
        protocol::WINDOW_ARMS,
        floor,
        |plan, scale, out| {
            for (&iters, slot) in plan.iter().zip(out) {
                let extra = if iters <= SHORT {
                    0.0
                } else if iters <= 16 {
                    40e-6
                } else {
                    200e-6
                };
                *slot = (100e-6 + extra) * f64::from(scale);
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(esc_ok_trials.len(), 2);
    let mut esc_ok_obs = Observation {
        atom: atom.clone(),
        subgroup_width: 32,
        threads_per_cta: 32,
        grid_ctas: 256,
        batch_reps: 1,
        timer_unit_ns,
        tops: 0.0,
        trials: esc_ok_trials,
    };
    let esc_ok_rate = esc_ok_obs.measured().unwrap();
    assert!(!esc_ok_rate.includes_dispatch());
    esc_ok_obs.tops = esc_ok_rate.nominal() / 1e3;
    assert!(esc_ok_obs.valid());
    let esc_encoded = postcard::to_allocvec(&esc_ok_obs).unwrap();
    let esc_restored: Observation = postcard::from_bytes(&esc_encoded).unwrap();
    assert_eq!(esc_restored.measured().unwrap(), esc_ok_rate);

    // 5. Invalid batch_reps (0, non-power-of-two, above MAX_GPU_ARM_REPS) and
    //    timer_unit_ns == 0 are strictly rejected.
    for bad in [0, 3, super::MAX_GPU_ARM_REPS * 2] {
        let mut invalid = obs.clone();
        invalid.batch_reps = bad;
        assert!(!invalid.valid(), "batch_reps={bad} must be rejected");
    }
    let mut bad_timer = obs.clone();
    bad_timer.timer_unit_ns = 0;
    assert!(!bad_timer.valid(), "timer_unit_ns=0 must be rejected");
}
