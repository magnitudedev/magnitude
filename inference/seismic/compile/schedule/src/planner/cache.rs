//! Replay service bounds for a fixed physical plan. No placement inference
//! from cache capacity, no independence assumption between launches.
use super::{
    DagPlanCandidate, EventDemand, evaluate_dag_at, MissingServiceRates, PhysicalCandidateSpec,
    ReadPattern, ResponsePoint,
};
use crate::physics::ResourceGraph;
use seismic_operand::DevicePhysics;

/// Single-owner predicate for whether a launch's repeated/possible-reuse reads
/// form an unresolved L2 replay envelope (matching `evaluate_at`: only when no
/// measured operational repeated-read curve prices the pattern directly and a
/// distinct L2 level exists).
pub(super) fn has_unresolved_cache_reuse(
    launch: &PhysicalCandidateSpec,
    device: &DevicePhysics,
    resources: &ResourceGraph,
) -> bool {
    let repeated = launch.repeated_read_bytes;
    let possible = launch.instruction_demand.possible_reuse_bytes;
    if repeated == 0 && possible == 0 {
        return false;
    }
    ReadPattern::Repeated {
        known: repeated,
        possible,
    }
    .curve(device)
    .is_none()
        && resources.has_distinct_l2()
}

impl DagPlanCandidate {
    pub(super) fn has_guarded_work(&self) -> bool {
        self.nodes.iter().any(|n| n.launch.instruction_demand.unresolved
            .contains(MissingServiceRates::GUARDED_WORK))
    }

    /// True iff `missing` contains only work-envelope flags AND every flagged
    /// barrier uncertainty carries a proven positive finite upper bound
    /// (`EventDemand::Conditional(n)` with `n > 0`, never `Unresolved` or
    /// `Conditional(0)`).
    pub(crate) fn has_sound_work_envelope(&self, missing: MissingServiceRates) -> bool {
        if !missing.only_work_envelope() {
            return false;
        }
        if missing.contains(MissingServiceRates::BARRIER_COUNT)
            && self.nodes.iter().any(|n| {
                n.launch.dynamic_barriers_per_cta.requires_evidence()
                    && !matches!(n.launch.dynamic_barriers_per_cta, EventDemand::Conditional(c) if c > 0)
            })
        {
            return false;
        }
        if missing.contains(MissingServiceRates::SUBGROUP_BARRIER_COUNT)
            && self.nodes.iter().any(|n| {
                n.launch.instruction_demand.subgroup_barriers.requires_evidence()
                    && !matches!(
                        n.launch.instruction_demand.subgroup_barriers,
                        EventDemand::Conditional(c) if c > 0
                    )
            })
        {
            return false;
        }
        true
    }

    /// Every split of R repeated bytes between DRAM and L2 has each
    /// component in [0,R]. Guarded launches execute zero through all rows.
    /// Heterogeneous causal grids with finite `EventDemand::Conditional(n)`
    /// barriers execute between `0` and `n` barriers per CTA wave.
    /// The launch model, publication DAG and service loads are monotone in
    /// each component at fixed geometry and rates, so lower/upper endpoints
    /// strictly enclose every realization.
    #[cfg(test)]
    pub(super) fn replay_bounds_us(
        &self,
        device: &DevicePhysics,
        resources: &ResourceGraph,
        required_ctas: u32,
    ) -> Option<(f64, f64)> {
        self.response_us(device, resources, required_ctas, true, false)
    }

    /// Build the exact `(lower, upper)` resolved DAG endpoints enclosing every
    /// execution realization of a sound work envelope (`CACHE_REUSE`,
    /// `GUARDED_WORK`, positive `EventDemand::Conditional(c)` workgroup and
    /// subgroup barriers, and any combination thereof).
    ///
    /// Single source of truth shared by [`Self::response_us`] and
    /// `calibrated::Responses::envelope_endpoints`.
    pub(crate) fn work_envelope_dags(
        &self,
        device: &DevicePhysics,
        resources: &ResourceGraph,
    ) -> Option<(Self, Self)> {
        let mut lower = self.clone();
        let mut upper = self.clone();
        let mut has_cache_reuse = false;
        for (lo, hi) in lower.nodes.iter_mut().zip(&mut upper.nodes) {
            match hi.launch.dynamic_barriers_per_cta {
                EventDemand::Conditional(c) if c > 0 => {
                    hi.launch.dynamic_barriers_per_cta = EventDemand::Exact(c);
                    lo.launch.dynamic_barriers_per_cta = EventDemand::Exact(0);
                    // On the lower-bound clone only, a guarded/conditional
                    // branch with static barrier sites may execute 0 times;
                    // `upper` still reconciles the real static `BarrierSites`.
                    if let Some(res) = lo.residency.as_mut() {
                        if let super::BarrierEmission::Generated(sites) = &mut res.emission {
                            sites.workgroup = 0;
                        }
                    }
                }
                d if d.requires_evidence() => return None,
                _ => {}
            }
            match hi.launch.instruction_demand.subgroup_barriers {
                EventDemand::Conditional(c) if c > 0 => {
                    hi.launch.instruction_demand.subgroup_barriers = EventDemand::Exact(c);
                    lo.launch.instruction_demand.subgroup_barriers = EventDemand::Exact(0);
                    if let Some(res) = lo.residency.as_mut() {
                        if let super::BarrierEmission::Generated(sites) = &mut res.emission {
                            sites.subgroup = 0;
                        }
                    }
                }
                d if d.requires_evidence() => return None,
                _ => {}
            }
            let d = hi.launch.instruction_demand;
            if d.unresolved.contains(MissingServiceRates::GUARDED_WORK) {
                if d.unresolved != MissingServiceRates::GUARDED_WORK || hi.launch.l2_bytes != 0 {
                    return None;
                }
                lo.launch.instruction_demand.unresolved = MissingServiceRates::default();
                hi.launch.instruction_demand.unresolved = MissingServiceRates::default();
                lo.launch.global_bytes = 0;
                lo.launch.repeated_read_bytes = 0;
                lo.launch.instruction_demand.possible_reuse_bytes = 0;
                lo.launch.compute.clear();
                lo.launch.instruction_demand.arithmetic = Default::default();
                lo.launch.instruction_demand.gpu_fma = Default::default();
                if has_unresolved_cache_reuse(&hi.launch, device, resources) {
                    has_cache_reuse = true;
                } else if !device.memory().is_attributed() {
                    // Smaller requests can cost more at a traversal knot.
                    // For nonempty traffic, enclose every distinct footprint
                    // from one byte to the ceiling at fixed maximal volume.
                    // price_services delegates to cost_over_footprints, whose
                    // marginal cost for additional accesses is nonnegative.
                    hi.launch.instruction_demand.possible_reuse_bytes =
                        hi.launch.global_bytes.saturating_sub(1);
                }
            } else if has_unresolved_cache_reuse(&hi.launch, device, resources) {
                has_cache_reuse = true;
                lo.launch.repeated_read_bytes = 0;
                let possible =
                    std::mem::take(&mut lo.launch.instruction_demand.possible_reuse_bytes);
                lo.launch.global_bytes = lo.launch.global_bytes.checked_sub(possible)?;
            }
        }
        if has_cache_reuse {
            if !resources.has_distinct_l2() {
                return None;
            }
            for node in &mut upper.nodes {
                let launch = &mut node.launch;
                let bytes = std::mem::take(&mut launch.repeated_read_bytes);
                let possible = std::mem::take(&mut launch.instruction_demand.possible_reuse_bytes);
                // Possible repetitions are already included in global_bytes.
                launch.global_bytes = launch.global_bytes.checked_add(bytes)?;
                launch.l2_bytes = launch
                    .l2_bytes
                    .checked_add(bytes)?
                    .checked_add(possible)?;
            }
        }
        Some((lower, upper))
    }

    pub(super) fn response_us(
        &self, device: &DevicePhysics, resources: &ResourceGraph, required_ctas: u32,
        replay: bool, sampled: bool,
    ) -> Option<(f64, f64)> {
        let price = |plan: &Self, point| evaluate_dag_at(plan, device, resources, required_ctas, point)
            .ok()?.predicted_us().ok();
        let has_guarded = self.has_guarded_work();
        let (fast, slow) = if sampled || (replay && has_guarded) {
            (ResponsePoint::Fast, ResponsePoint::Slow)
        } else {
            (ResponsePoint::Nominal, ResponsePoint::Nominal)
        };
        if !replay {
            return Some((price(self, fast)?, price(self, slow)?));
        }
        let (lower, upper) = self.work_envelope_dags(device, resources)?;
        let high = price(&upper, slow)?;
        let low = price(&lower, fast)?;
        (low >= 0.0 && low <= high && high.is_finite()).then_some((low, high))
    }
}
