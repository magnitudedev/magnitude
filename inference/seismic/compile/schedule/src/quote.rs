//! Evidence projected from the winning execution DAG, with no second
//! selection, graph reconstruction, or evaluation of device time.

use crate::planning::partition::{GlobalPartitionSearchResult, StepOperatorNode};
use crate::planning::RegionDispatchRegime;
use crate::ScheduleProgramOptions;
use seismic_measure::pricing::{PriceError, SelectedEstimate};
use seismic_operand::DeviceSpec;

/// Fixed at the same search boundary as the admitted alternatives.
#[derive(Clone, Debug)]
pub(crate) struct QuoteScope {
    target: seismic_topology::PhysicalIdentity,
    precision_digest: [u8; 32],
    class_rows: u32,
    history_tokens: std::collections::BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    scan_visits: std::collections::BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>,
}

impl QuoteScope {
    pub(crate) fn of(
        device: &DeviceSpec,
        nodes: &[StepOperatorNode],
        request: Option<(&ScheduleProgramOptions, &std::collections::BTreeMap<usize, seismic_measure::pricing::ObservedHistory>)>,
        scan_visits: Option<&std::collections::BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>>,
    ) -> Option<Self> {
        let (options, history_tokens) = request?;
        let regime = nodes.first()?.regime;
        let class_rows = match regime {
            RegionDispatchRegime::Decode { batch_m }
            | RegionDispatchRegime::Verify { batch_m }
            | RegionDispatchRegime::Prefill { batch_m } => batch_m,
            RegionDispatchRegime::General => return None,
        };
        if nodes.iter().any(|n| n.regime != regime) {
            return None;
        }
        Some(Self {
            target: device.device_id().clone(),
            precision_digest: options.precision.stable_digest(),
            class_rows,
            history_tokens: history_tokens.clone(),
            scan_visits: scan_visits.cloned().unwrap_or_default(),
        })
    }
}

impl GlobalPartitionSearchResult {
    /// Report this conditional search at its input device, precision and
    /// row class. Unbound extents preclude a point estimate. A
    /// result here does not claim a bound, live residency or admission.
    pub fn conditional_quote(&self) -> Result<SelectedEstimate, PriceError> {
        let cost = &self.winning_cost;
        let dag = &self.winning_dag;
        assert_eq!(dag.id, cost.plan_id, "cost belongs to the selected DAG");
        let wall_us = cost.predicted_us()?;
        let scope = self.scope.as_ref().ok_or_else(|| {
            PriceError::Launches("search has no single program row class".into())
        })?;
        let mut unresolved: Vec<_> = self.plan.unresolved.iter().map(|gap| format!("{gap:?}")).collect();
        if let crate::planner::DecisionOutcome::Observed {
            order_uncertain: true, fastest_us, slowest_us, ..
        } = self.decision.outcome() {
            unresolved.push(format!(
                "Observed service variation leaves the plan order uncertain. Nominal winners span {fastest_us} to {slowest_us} us."
            ));
        }
        Ok(SelectedEstimate {
            plan_id: cost.plan_id.clone(),
            target: scope.target.clone(),
            precision_digest: scope.precision_digest,
            class_rows: scope.class_rows,
            history_tokens: scope.history_tokens.clone(),
            scan_visits: scope.scan_visits.clone(),
            exchange_service_us: dag.exchanges.iter().map(|e| e.realization.estimated_us()).sum(),
            launches: self.total_launch_count as u64,
            dram_bytes: cost.service_load.dram_bytes,
            l2_bytes: cost.service_load.l2_bytes,
            working_set_bytes: cost.service_load.working_set_bytes,
            extrapolated_working_set: cost.service_load.extrapolated_working_set,
            critical_path_us: cost.critical_path_us,
            capacity_us: cost.service_load.bottleneck_us(),
            wall_us,
            unresolved,
        })
    }
}
