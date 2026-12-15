//! Conditional ordering under one shared unknown throughput. The evaluator
//! exports operands of its own divisions, never a surrogate duration.

use super::{DagCriticalPathCost, MissingServiceRates};
use serde::{Serialize, Serializer};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ThroughputTerm {
    pub(super) service: MissingServiceRates,
    unused: MissingServiceRates,
    matrix_key: Option<super::MatrixInstruction>,
    quantity: f64,
    utilization: f64,
    pub(super) known_overlap_us: f64,
    pub(super) inclusive_us: f64,
    invalid: bool,
}

impl Default for ThroughputTerm {
    fn default() -> Self {
        Self {
            service: MissingServiceRates::default(),
            unused: MissingServiceRates::default(),
            matrix_key: None,
            quantity: 0.0,
            utilization: 1.0,
            known_overlap_us: 0.0,
            inclusive_us: 0.0,
            invalid: false,
        }
    }
}

impl ThroughputTerm {
    pub(super) fn record_unused(&mut self, key: MissingServiceRates) {
        self.unused |= key;
    }

    pub(super) fn record_matrix_identity(
        &mut self,
        instruction: super::MatrixInstruction,
        quantity: f64,
        utilization: f64,
    ) {
        if quantity == 0.0 {
            self.unused |= MissingServiceRates::MATRIX_IDENTITY;
        } else if self.service.is_empty() && !self.invalid {
            // Only one unknown-rate matrix slot can yield a single-rate proof.
            // A second unmeasured matrix term invalidates single-rate ordering.
            self.service = MissingServiceRates::MATRIX_IDENTITY;
            self.matrix_key = Some(instruction);
            self.quantity = quantity;
            self.utilization = utilization;
        } else {
            self.invalid = true;
        }
    }

    pub(super) fn invalidate(&mut self) {
        self.invalid = true;
    }

    fn admits(self, key: MissingServiceRates) -> bool {
        if self.invalid {
            return false;
        }
        if self.service == key {
            return true;
        }
        let mut unused = self.unused;
        unused |= key;
        self.service.is_empty() && unused == self.unused
    }
}

/// Left relative to right for every positive value of a shared service
/// rate. A weak order permits ties, including after numerical rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum ServiceOrder {
    NoSlower,
    NoFaster,
    Equivalent,
}

/// For R measured in operations or bytes per microsecond the launch costs
/// `max(inclusive_us, max(known_overlap_us, (quantity / R) / utilization) + launch_us) + barrier_us`
/// when R is differential (or `max(inclusive_us, known_overlap_us + launch_us, (quantity / R) [/ utilization]) + barrier_us`
/// when R is inclusive).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct LaunchExpression {
    pub inclusive_us: f64,
    pub known_overlap_us: f64,
    pub quantity: f64,
    pub utilization: f64,
    pub barrier_us: f64,
    pub launch_us: f64,
}

impl LaunchExpression {
    fn no_slower(self, other: Self) -> bool {
        // Keep both divisions in evaluator order. Comparing rounded
        // quantity/utilization ratios could invert their order at some R.
        //
        // The R -> +inf floor of one isolated launch is
        // `max(inclusive_us, known_overlap_us + launch_us)`. Comparing those
        // exact IEEE-754 floors alongside componentwise monotonicity of
        // `(quantity, 1 / utilization, barrier_us, launch_us)` guarantees
        // `self(R) <= other(R)` for every positive R (whether R is
        // differential or inclusive).
        let self_floor = self.inclusive_us.max(self.known_overlap_us + self.launch_us);
        let other_floor = other.inclusive_us.max(other.known_overlap_us + other.launch_us);
        self_floor <= other_floor
            && self.quantity <= other.quantity
            && self.utilization >= other.utilization
            && self.barrier_us <= other.barrier_us
            && self.launch_us <= other.launch_us
    }
}

/// Evidence for the launch model with its supplied geometry, rounded
/// demands, cache-service assignments and known rates fixed. This does not
/// establish measured speed, a time bound or search completeness.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ServiceOrderProof {
    order: ServiceOrder,
    #[serde(serialize_with = "service_name")]
    shared_rate: MissingServiceRates,
    left: LaunchExpression,
    right: LaunchExpression,
}

impl ServiceOrderProof {
    pub fn order(&self) -> ServiceOrder {
        self.order
    }

    pub fn shared_rate(&self) -> MissingServiceRates {
        self.shared_rate
    }

    pub fn left(&self) -> &LaunchExpression {
        &self.left
    }

    pub fn right(&self) -> &LaunchExpression {
        &self.right
    }
}

fn service_name<S: Serializer>(service: &MissingServiceRates, out: S) -> Result<S::Ok, S::Error> {
    out.serialize_str(service.names().next().expect("one shared rate"))
}

impl DagCriticalPathCost {
    /// Only a complete set of coefficients defines a numeric estimate.
    pub fn predicted_us(&self) -> Result<f64, super::PriceError> {
        if !self.service_load.missing.is_empty() {
            return Err(super::PriceError::MissingRates(self.service_load.missing));
        }
        if !self.effective_wall_us.is_finite() || self.effective_wall_us < 0.0 {
            return Err(super::PriceError::Launches(format!(
                "invalid predicted duration for {}", self.plan_id
            )));
        }
        Ok(self.effective_wall_us)
    }

    fn single_launch_expression(
        &self,
        shared_rate: MissingServiceRates,
    ) -> Option<(LaunchExpression, Option<super::MatrixInstruction>)> {
        let [node] = self.node_costs.as_slice() else {
            return None;
        };
        let term = node.expression?;
        if term.invalid
            || term.service != self.service_load.missing
            || !term.admits(shared_rate)
            || !self.effective_wall_us.is_finite()
            || !term.inclusive_us.is_finite()
            || term.inclusive_us < 0.0
            || !term.known_overlap_us.is_finite()
            || term.known_overlap_us < 0.0
            || !term.quantity.is_finite()
            || !(term.utilization > 0.0 && term.utilization <= 1.0)
        {
            return None;
        }
        Some((
            LaunchExpression {
                inclusive_us: term.inclusive_us,
                known_overlap_us: term.known_overlap_us,
                quantity: term.quantity,
                utilization: term.utilization,
                barrier_us: node.barrier_us,
                launch_us: node.launch_us,
            },
            term.matrix_key,
        ))
    }

    /// Compare plans evaluated against the same profile without guessing a
    /// missing throughput. For one isolated launch every full-device service
    /// duration is covered by its conditioned span, and resident load is
    /// bounded by that span. Thus its wall time is the launch expression.
    /// Different missing services, unpriced events, unknown demand and
    /// competing terms without a monotone proof all leave the order open.
    pub fn order_for_shared_rates(&self, other: &Self) -> Option<ServiceOrderProof> {
        let mut shared_rate = self.service_load.missing;
        shared_rate |= other.service_load.missing;
        if shared_rate.is_empty() {
            return None;
        }
        let (left, left_key) = self.single_launch_expression(shared_rate)?;
        let (right, right_key) = other.single_launch_expression(shared_rate)?;
        if let (Some(lk), Some(rk)) = (left_key, right_key) {
            if lk != rk {
                return None;
            }
        }
        let order = match (left.no_slower(right), right.no_slower(left)) {
            (true, true) => ServiceOrder::Equivalent,
            (true, false) => ServiceOrder::NoSlower,
            (false, true) => ServiceOrder::NoFaster,
            (false, false) => return None,
        };
        Some(ServiceOrderProof {
            order,
            shared_rate,
            left,
            right,
        })
    }
}
