//! Raw service measurements with explicit timing boundaries.
use super::{HardwareProfile, SampledRate, protocol};
use seismic_operand::PhysicalService;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum TraversalTrial {
    PrimedRead {
        bytes: u64,
        trials: Vec<protocol::Paired>,
    },
    WorkerPool {
        service: PhysicalService,
        work: f64,
        seconds: [f64; 5],
    },
    ResidentRead {
        bytes: u64,
        grid: u64,
        threads: u32,
        trials: Vec<protocol::Paired>,
    },
    SparseChase {
        nodes: usize,
        trials: Vec<protocol::Paired>,
    },
}

impl TraversalTrial {
    fn service(&self) -> Option<PhysicalService> {
        match self {
            Self::WorkerPool { service, .. } => Some(*service),
            Self::ResidentRead { .. } => Some(PhysicalService::L2Read),
            Self::PrimedRead { .. } | Self::SparseChase { .. } => None,
        }
    }

    pub fn samples(&self) -> Result<SampledRate, String> {
        let full = protocol::WatchdogPolicy::gpu_full_window();
        let (last, work) = match self {
            Self::PrimedRead { bytes, trials } => {
                (trials.last().ok_or("empty primed read")?, *bytes as f64)
            }
            Self::WorkerPool {
                service,
                work,
                seconds,
            } => {
                let rate = protocol::body(*work, *seconds)?;
                return if *service == PhysicalService::Launch {
                    SampledRate::new(
                        1. / rate.hi(),
                        1. / rate.nominal(),
                        1. / rate.lo(),
                        rate.sample_count(),
                    )
                } else {
                    Ok(rate)
                };
            }
            Self::ResidentRead { bytes, trials, .. } => (
                protocol::final_trial(trials, 4, &[32, 128], full)?,
                *bytes as f64,
            ),
            Self::SparseChase { nodes, trials } => {
                let long = (*nodes as u64).min(32768);
                (
                    protocol::final_trial(trials, long / 4, &[long, long * 2], full)?,
                    1.,
                )
            }
        };
        match last.differential(work, full)? {
            Some(rate) => Ok(rate),
            None => last.achieved(work, full),
        }
    }
}

impl HardwareProfile {
    /// Match each GPU read key to its raw paired series. Body-only fixture
    /// and CPU observations are never credentials for an opened GPU.
    pub(super) fn check_grid_trials(&self) -> Result<(), String> {
        let mut arms = self.traversal_trials.iter().filter_map(|t| match t {
            TraversalTrial::PrimedRead { bytes, trials } => Some((*bytes, trials)),
            _ => None,
        });
        let first = self
            .working_set_reads
            .first()
            .ok_or("missing primed traversal")?
            .key();
        for read in &self.working_set_reads {
            let seismic_operand::ReadTraversal::Grid(key) = read.key() else {
                return Err("GPU read needs grid geometry".into());
            };
            let (bytes, trials) = arms.next().ok_or("missing paired traversal")?;
            if key.bytes != bytes || read.key() != first.with_bytes(bytes) {
                return Err("mismatched grid read geometry".into());
            }
            let full = protocol::WatchdogPolicy::gpu_full_window();
            let last = protocol::final_trial(
                trials,
                1,
                read_passes(bytes, first.bytes()),
                full,
            )?;
            let checked = seismic_operand::ReadObservation::paired_grid(
                key,
                read.samples_bytes_per_ns(),
                last.long(),
                last.differences(full)?,
            )?;
            if checked != *read {
                return Err("paired read timing mismatch".into());
            }
        }
        if arms.next().is_some() {
            return Err("extraneous paired read".into());
        }
        Ok(())
    }

    pub fn dram_samples(&self) -> Result<SampledRate, String> {
        let stream = self
            .stream
            .and_then(super::StreamMeasurement::external_tier)
            .ok_or("no external memory observation")?;
        let observation = self
            .working_set_reads
            .iter()
            .find(|r| r.key().bytes() == stream.working_set_bytes())
            .ok_or("missing sustained traversal")?;
        let [lo, _, nominal, _, hi] = observation.samples_bytes_per_ns();
        let rate = SampledRate::new(lo, nominal, hi, 5)?;
        Ok(match observation.key() {
            seismic_operand::ReadTraversal::Grid(_) => rate.inclusive(),
            seismic_operand::ReadTraversal::WorkerPool { .. } => rate,
        })
    }

    pub fn worker_samples(&self, service: PhysicalService) -> Result<SampledRate, String> {
        self.traversal_trials
            .iter()
            .find(|t| t.service() == Some(service))
            .ok_or_else(|| format!("missing paired observations for {service:?}"))?
            .samples()
    }

    /// Measured sparse pointer-chase latency in nanoseconds per hop, when
    /// recorded by a [`TraversalTrial::SparseChase`] trial.
    pub fn sparse_chase_latency_ns(&self) -> Option<f64> {
        let rate = self
            .traversal_trials
            .iter()
            .find(|t| matches!(t, TraversalTrial::SparseChase { .. }))?
            .samples()
            .ok()?;
        let ns = 1.0 / rate.nominal();
        (ns.is_finite() && ns > 0.0).then_some(ns)
    }
}

/// Closed form for every lane, including masked tails and cyclic rotations.
/// The lane's linear sequence wraps once per address that crosses the end.
pub(super) fn read_output(bytes: u64, lanes: u64, threads: u32, passes: u64) -> Vec<u8> {
    let count = bytes / 16;
    let mut rotations: Vec<_> = (0..passes)
        .map(|i| i * (u64::from(threads) + 1) % count)
        .collect();
    let shifts: u64 = rotations.iter().sum();
    let whole: u64 = rotations.iter().map(|r| r / lanes).sum();
    for r in &mut rotations {
        *r %= lanes;
    }
    rotations.sort_unstable();
    let mut output = vec![0; lanes as usize * 4];
    for lane in 0..lanes.min(count) {
        let n = 1 + (count - 1 - lane) / lanes;
        let tail = (count - 1 - lane) % lanes;
        let wraps = whole + passes - rotations.partition_point(|r| *r <= tail) as u64;
        let indices = passes * (lane * n + lanes * (n * (n - 1) / 2)) + n * shifts - wraps * count;
        let base = (n * passes) as u32;
        let checksum = base
            .wrapping_mul(super::STREAM_SEED.wrapping_mul(4).wrapping_add(2))
            .wrapping_add(
                (indices as u32)
                    .wrapping_mul(16)
                    .wrapping_add(base.wrapping_mul(6))
                    .wrapping_mul(0x9E37_79B9),
            );
        let i = lane as usize * 4;
        output[i..i + 4].copy_from_slice(&checksum.to_le_bytes());
    }
    output
}

#[test]
fn rotated_grid_checks_every_lane_and_wrap() {
    for (vectors, lanes, threads, passes) in [
        (4, 32, 8, 8),
        (91, 32, 8, 32),
        (1024, 256, 64, 3),
        (823, 123, 41, 46),
    ] {
        let mut words = vec![0; vectors * 4];
        super::fill_non_cancelling_stream_words(&mut words, super::STREAM_SEED);
        let mut expected = vec![0u32; lanes];
        for it in 0..passes {
            for i in 0..vectors {
                let start = 4 * ((i + it * (threads + 1)) % vectors);
                for word in &words[start..start + 4] {
                    expected[i % lanes] = expected[i % lanes].wrapping_add(*word);
                }
            }
        }
        assert_eq!(
            read_output(
                vectors as u64 * 16,
                lanes as u64,
                threads as u32,
                passes as u64
            ),
            expected
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }
}

pub(super) fn read_passes(bytes: u64, largest: u64) -> &'static [u64] {
    const PASSES: &[u64] = &[2, 8, 32, 128, 512, 2048];
    let count = PASSES.partition_point(|k| *k == 2 || bytes * *k <= largest);
    &PASSES[..count]
}
