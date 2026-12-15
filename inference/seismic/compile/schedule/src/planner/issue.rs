//! Work and span are distinct. A subgroup issues a masked instruction once,
//! while the longest accumulator chain limits even a completely idle GPU.
use super::{DeviceServiceLoad, LaunchUtilization, MissingServiceRates, ResponsePoint};
use seismic_operand::{DevicePhysics, ExecutionPhysics, SampledRate};

/// Domain-typed execution utilization pairing physical grid size with GPU FMA chain work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionUtilization {
    /// CPU worker pool: optional physical CTA count (required for stateful AMX tile sessions).
    Cpu { physical_ctas: Option<u64> },
    /// GPU workgroup dispatch: physical CTA count (`0` for unconditioned transfer-only queries)
    /// and scheduled dependent FMA chains.
    Gpu { physical_ctas: u64, gpu_fma: GpuFma },
}

/// Guaranteed work at the lowered instruction boundary. Four-wide loads can
/// create extra tail instructions, never fewer than a fully packed subgroup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GpuFma {
    selected: Path,
    cooperative: Path,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Path {
    steps: u64,
    waves: u64,
}

impl GpuFma {
    pub(super) const NONE: Self = Self {
        selected: Path { steps: 0, waves: 0 },
        cooperative: Path { steps: 0, waves: 0 },
    };

    /// Geometry resolution distributes the reduction across the subgroup.
    /// Already cooperative work and unrelated fused instructions are unchanged.
    pub fn warp_tiled(self) -> Self {
        Self { selected: self.cooperative, ..self }
    }

    /// A structured emitter can prove a longer data-dependency chain
    /// than any one operation alone.
    pub(crate) fn lanes(steps: u64, waves: u64) -> Self {
        assert!(steps <= waves, "a dependency path must belong to the issued work");
        let selected = Path { steps, waves };
        Self { selected, cooperative: selected }
    }

    /// Independent outputs occupy adjacent lanes. Each lane carries its
    /// entire accumulator through the reduction.
    pub(crate) fn serial(outputs: u64, k: u64, width: u32) -> Option<Self> {
        let waves = outputs.div_ceil(u64::from(width)).checked_mul(k)?;
        let mut work = Self::lanes(if outputs == 0 { 0 } else { k }, waves);
        work.cooperative = Self::subgroup(outputs, k, width, 1)?.selected;
        Some(work)
    }

    /// The duplicate rows of a masked tile execute before the store mask.
    /// The split boundaries floor(p*K/S) produce two adjacent slice lengths.
    pub(crate) fn subgroup(outputs: u64, k: u64, width: u32, partitions: u32) -> Option<Self> {
        let width = u64::from(width);
        let slices = u64::from(partitions);
        let short = k / slices;
        let long = k % slices;
        let steps = k.div_ceil(slices).div_ceil(width);
        let per_output = (slices - long).checked_mul(short.div_ceil(width))?
            .checked_add(long.checked_mul(steps)?)?;
        Some(Self::lanes(if outputs == 0 { 0 } else { steps }, outputs.checked_mul(per_output)?))
    }

    pub(super) fn combine(self, other: Self, missing: &mut MissingServiceRates) -> Self {
        Self {
            selected: self.selected.combine(other.selected, missing),
            cooperative: self.cooperative.combine(other.cooperative, missing),
        }
    }
}

impl Path {
    fn combine(self, other: Self, missing: &mut MissingServiceRates) -> Self {
        Self {
            // Fusion alone does not prove one accumulator feeds another.
            steps: self.steps.max(other.steps),
            waves: self.waves.checked_add(other.waves).unwrap_or_else(|| {
                *missing |= MissingServiceRates::DEMAND_OVERFLOW;
                0
            }),
        }
    }
}

#[derive(Default)]
pub(super) struct IssueTime {
    pub(super) inclusive_us: f64,
    pub(super) incremental_us: f64,
    pub(super) fma_us: f64,
}

impl LaunchUtilization {
    pub(super) fn issue(
        &self,
        physics: &DevicePhysics,
        point: ResponsePoint,
        load: &mut DeviceServiceLoad,
    ) -> Result<IssueTime, String> {
        let mut span = IssueTime::default();
        match (self.execution, physics.execution()) {
            (
                ExecutionUtilization::Gpu {
                    physical_ctas,
                    gpu_fma,
                },
                ExecutionPhysics::Gpu(gpu),
            ) => {
                let wg = gpu.workgroup();
                let mut time = |samples: SampledRate, count: u64| -> f64 {
                    if count == 0 {
                        return 0.;
                    }
                    load.varies |= samples.lo() != samples.hi();
                    let us = count as f64 / (point.coefficient(samples, false) * 1000.);
                    if samples.includes_dispatch() {
                        span.inclusive_us = span.inclusive_us.max(us);
                    } else {
                        span.incremental_us = span.incremental_us.max(us);
                    }
                    us
                };
                // One physical grid, even when several logical operations fuse.
                load.group_issue_us = time(wg.groups_per_ns, physical_ctas);
                load.fma_wave_us = time(wg.fma_waves_per_ns, gpu_fma.selected.waves);
                let chain = time(wg.fma_steps_per_ns, gpu_fma.selected.steps);
                span.fma_us = chain.max(load.fma_wave_us);
                Ok(span)
            }
            (ExecutionUtilization::Cpu { .. }, ExecutionPhysics::Cpu(_)) => Ok(span),
            _ => Err("execution utilization domain does not match device physics".into()),
        }
    }
}
