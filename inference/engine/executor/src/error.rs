//! Closed numerical execution failures at the program boundary.

use magnitude_family_contracts::{DeferredForm, WeightRole};
use std::{error, fmt};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceError {
    Lost(String),
    Execution(String),
    Transfer(String),
}

impl DeviceError {
    /// Classify a seismic call failure, preserving terminal device loss as
    /// [`Self::Lost`].
    pub fn from_call(error: seismic::CallError) -> Self {
        fn is_lost(error: &seismic::CallError) -> bool {
            match error {
                seismic::CallError::Execution(seismic::ExecutionError::DeviceLost(_)) => true,
                seismic::CallError::Unfenced { issue, fence } => {
                    matches!(fence, seismic::ExecutionError::DeviceLost(_)) || is_lost(issue)
                }
                _ => false,
            }
        }
        if is_lost(&error) {
            Self::Lost(error.to_string())
        } else {
            Self::Execution(error.to_string())
        }
    }
}

impl fmt::Display for DeviceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lost(source) => write!(formatter, "device lost: {source}"),
            Self::Execution(source) => write!(formatter, "device execution failed: {source}"),
            Self::Transfer(source) => write!(formatter, "device transfer failed: {source}"),
        }
    }
}

impl error::Error for DeviceError {}

/// Weights a sequence's step named could not be read from the model's
/// artifact: a stored table's rows (`StoredTable`) or a streamed layer's
/// experts (`ExpertBank`). The step read other values in their place, so
/// the sequence fails; nothing of a step other than the one that named them
/// is affected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightReadError {
    pub detail: String,
}

impl fmt::Display for WeightReadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "model weights could not be read: {}", self.detail)
    }
}

impl error::Error for WeightReadError {}

#[derive(Clone, Debug, PartialEq)]
pub enum PlanError {
    InvalidDefinition(String),
    Unsupported(&'static str),
    /// A sublayer operator the executor does not implement at `position`.
    UnsupportedOperator {
        operator: &'static str,
        position: &'static str,
    },
    /// A form the family contract defines only as an interface point.
    Deferred(DeferredForm),
    /// A weight with a resident second-level scale, bound by an entry that
    /// has no accumulator-scale port for it.
    UnportedScale(WeightRole),
    Topology(&'static str),
    Arithmetic(&'static str),
    ResourcePlanning(String),
    /// A kernel call of the load's programs at statics outside its kernel's
    /// domain on the backend, found while charging the load's memory: the
    /// model's shapes are beyond what the engine's kernels execute.
    KernelDomain(Box<seismic::KernelDomainViolation>),
    Resource(CapacityError),
    /// The load's weight bound (a cap or a device room) is below the
    /// weights a load holds with its expert bank at its minimum: each group's least records, what its steps need
    /// resident at once to make progress (`ExpertBankPlan::least_records`).
    WeightBound { bound: crate::WeightBound, needed: u64 },
    /// The load's routed experts cannot be streamed.
    Unstreamed(UnstreamedExperts),
    /// The plan's settle is waiting on unmeasured standing figures.
    Pending(crate::assessment::PendingPrices),
    /// The plan's settle has no prices for its holdings and they cannot be
    /// measured, with why.
    Unavailable(String),
}

/// Why a load's routed experts cannot be streamed through an expert bank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnstreamedExperts {
    /// The backend lacks an entry of the bank of one of the model's routed
    /// forms, or the shared-route decode form a fused bank-served decode
    /// takes.
    Backend(seismic::BackendName),
    /// The device holds no host tier, which every miss lands in
    /// (`platform::host_tier`), for `reason`.
    Untiered { backend: seismic::BackendName, reason: String },
    /// The bank's largest lent allocation (`ExpertBankPlan::largest_lent`)
    /// of `lent` bytes exceeds the device's single allocation of `most`.
    Allocation { lent: u64, most: u64 },
    /// The model routes no experts.
    Unrouted,
    /// A routed layer whose record form (gated or up-only) or selected
    /// experts differ from the first streamed layer's, which the bank's
    /// entries and words share.
    Shape(magnitude_family_contracts::SublayerIndex),
    /// A routed layer that selects in another order than the first streamed
    /// layer (form, score function, selection bias, router input, or the
    /// elements of the weights a route reads of the next layer): a layer's
    /// hints rank the next layer's choices by its own.
    SelectionOrder(magnitude_family_contracts::SublayerIndex),
    /// An expert stack whose experts are not each one range of its stored
    /// experts' bytes, uploaded as stored, nor contiguous in its resident
    /// form.
    Record(WeightRole),
    /// The expert stacks of a routed layer disagree on their experts.
    Geometry(WeightRole),
}

impl fmt::Display for UnstreamedExperts {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Backend(backend) => {
                write!(formatter, "{} has no expert-streaming entries", backend.as_str())
            }
            Self::Untiered { backend, reason } => write!(
                formatter,
                "this {} device holds no host tier for an expert bank's misses to land in: {reason}",
                backend.as_str()
            ),
            Self::Allocation { lent, most } => write!(
                formatter,
                "the expert bank's lent records take one allocation of {lent} bytes, past the device's {most}"
            ),
            Self::Unrouted => formatter.write_str("the model routes no experts"),
            Self::Shape(index) => write!(
                formatter,
                "routed layer {index:?} differs in record form or selected experts from the first streamed layer"
            ),
            Self::SelectionOrder(index) => write!(
                formatter,
                "routed layer {index:?} selects in another order than the first streamed layer"
            ),
            Self::Record(role) => write!(
                formatter,
                "{:?}/{:?} does not hold each expert as one range of its stored bytes",
                role.scope, role.kind
            ),
            Self::Geometry(role) => write!(
                formatter,
                "{:?}/{:?} differs from its layer's expert geometry",
                role.scope, role.kind
            ),
        }
    }
}

impl fmt::Display for PlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDefinition(detail) => formatter.write_str(detail),
            Self::Unsupported(feature) => write!(formatter, "unsupported {feature}"),
            Self::UnsupportedOperator { operator, position } => {
                write!(formatter, "unsupported {operator} operator as {position}")
            }
            Self::Deferred(form) => write!(formatter, "unsupported {} (deferred)", form.name()),
            Self::UnportedScale(role) => write!(
                formatter,
                "unsupported second-level scale of {:?}/{:?}: its entry has no \
                 accumulator-scale port",
                role.scope, role.kind
            ),
            Self::Topology(detail) => formatter.write_str(detail),
            Self::Arithmetic(detail) => write!(formatter, "plan arithmetic failed: {detail}"),
            Self::ResourcePlanning(detail) => {
                write!(formatter, "resource planning failed: {detail}")
            }
            Self::KernelDomain(violation) => violation.fmt(formatter),
            Self::Resource(source) => source.fmt(formatter),
            Self::WeightBound { bound, needed } => write!(
                formatter,
                "{bound} is below the {needed} bytes the load's weights need with its expert bank \
                 at its minimum, the records its steps need at once"
            ),
            Self::Unstreamed(reason) => write!(formatter, "experts cannot stream: {reason}"),
            Self::Pending(pending) => write!(formatter, "the plan's prices are pending: {pending}"),
            Self::Unavailable(reason) => write!(formatter, "the plan has no prices: {reason}"),
        }
    }
}

impl error::Error for PlanError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapacityError {
    pub resource: ResourceKind,
    pub required: u64,
    pub available: u64,
    /// Total units (or bytes) that must be freed to satisfy the refused claim.
    /// Always `>= 1` by construction: for measured deficits this is at least
    /// `required.saturating_sub(available)` (and strictly larger when a store
    /// was already past its budget or boundary cap); for unsized driver
    /// refusals (`required == 0`, e.g. `vkQueueSubmit2` OOM or Metal command
    /// buffer OOM), this is `1` so ledger relief always reclaims at least one
    /// cache entry or request instead of planning a vacuous 0-byte no-op.
    shortfall: u64,
    /// True iff a request-state refusal exceeded the store's structural ceiling
    /// (`min(capacity, user_cap)`) even alone with all reclaimable cache freed,
    /// rather than a transient live OS supply shortfall (#620).
    structural: bool,
}

impl CapacityError {
    /// A capacity refusal whose exact byte/unit size was not supplied by the
    /// refusing driver call (for example `vkQueueSubmit2` OOM,
    /// `vkAllocateCommandBuffers` OOM, Metal command-buffer OOM, or an untyped
    /// `AllocationFailed`). Keeps `required == 0, available == 0` so callers
    /// never fabricate bogus byte counts (`"1 bytes"`), while guaranteeing
    /// `lacks() >= 1` so relief always makes forward progress.
    pub fn unspecified(resource: ResourceKind) -> Self {
        Self {
            resource,
            required: 0,
            available: 0,
            shortfall: 1,
            structural: false,
        }
    }

    /// A capacity deficit where `available` of `required` units are present.
    /// When `required == 0`, constructs an unspecified refusal via
    /// [`Self::unspecified`] so `lacks() >= 1` holds by construction. When
    /// `required > 0` and `available >= required` (e.g. fragmentation or a
    /// contiguous-allocation refusal), `available` is clamped to `0` so
    /// `available < required` holds by construction.
    pub fn new(resource: ResourceKind, required: u64, available: u64) -> Self {
        if required == 0 {
            return Self::unspecified(resource);
        }
        let available = if available >= required { 0 } else { available };
        Self {
            resource,
            required,
            available,
            shortfall: required.saturating_sub(available),
            structural: false,
        }
    }

    /// A capacity deficit from a ledger [`Short`](crate::memory::ledger::Short):
    /// preserves the full `short.over` shortfall (which may exceed
    /// `short.required` when the store is already over budget or boundary cap)
    /// while reporting accurate available room (including reclaimable cache
    /// when `short.scope` is populated) and preserving whether the refusal is
    /// structural or transient live OS pressure (#620).
    pub fn from_short(resource: ResourceKind, short: &crate::memory::ledger::Short) -> Self {
        let (raw_available, structural) = match short.scope {
            Some(crate::memory::ledger::RefusalScope::Structural { available }) => (available, true),
            Some(crate::memory::ledger::RefusalScope::Live { available }) => (available, false),
            None => (short.available(), false),
        };
        let available = if short.required > 0 && raw_available >= short.required {
            short.available().min(short.required.saturating_sub(1))
        } else {
            raw_available
        };
        Self {
            resource,
            required: short.required,
            available,
            shortfall: short.over.max(short.required.saturating_sub(short.available())).max(1),
            structural,
        }
    }

    /// Whether this capacity refusal exceeded the store's structural ceiling
    /// (`min(capacity, user_cap)`) even alone with all reclaimable cache freed.
    pub fn is_structural(&self) -> bool {
        self.structural
    }

    /// Whether the refusal carried no exact byte/unit count from the driver.
    pub fn is_unspecified(&self) -> bool {
        self.required == 0
    }

    /// Units (or bytes) that must be freed to satisfy the refused claim.
    /// Always `>= 1` by construction: equals `required.saturating_sub(available)`
    /// normally, the full over-budget deficit `short.over` when the store was
    /// already past its budget or boundary cap, or `1` for an unsized driver
    /// refusal.
    pub fn lacks(&self) -> u64 {
        self.shortfall.max(self.required.saturating_sub(self.available)).max(1)
    }

    /// Re-attribute a host-staging refusal to [`ResourceKind::DeviceMemory`]
    /// on unified-memory devices (`!split_host`) where there is no separate
    /// host-staging store: both Vulkan heaps share the single device ledger,
    /// so every capacity refusal must target `DeviceMemory` so scheduler
    /// relief (`smaller_prefill_rows`, unified cache reclaim) engages on it.
    pub fn normalize_resource(mut self, split_host: bool) -> Self {
        if !split_host && self.resource == ResourceKind::HostStaging {
            self.resource = ResourceKind::DeviceMemory;
        }
        self
    }
}

impl fmt::Display for CapacityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_unspecified() {
            return write!(
                formatter,
                "{:?} capacity exhausted under memory pressure",
                self.resource
            );
        }
        let unit = self.resource.measure().label(self.required);
        write!(
            formatter,
            "{:?} requires {} {}; {} available",
            self.resource, self.required, unit, self.available
        )
    }
}

impl error::Error for CapacityError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvariantError {
    pub context: &'static str,
    pub detail: String,
}

impl fmt::Display for InvariantError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.context, self.detail)
    }
}

impl error::Error for InvariantError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmitError {
    Capacity(CapacityError),
    Device(DeviceError),
    Invariant(InvariantError),
}

impl SubmitError {
    /// Re-attribute a [`ResourceKind::HostStaging`] capacity refusal to
    /// [`ResourceKind::DeviceMemory`] on unified-memory devices
    /// (`!split_host`), where there is no separate host-staging store.
    pub fn normalize_resource(self, split_host: bool) -> Self {
        match self {
            Self::Capacity(capacity) => Self::Capacity(capacity.normalize_resource(split_host)),
            other => other,
        }
    }

    /// Classify a Seismic [`seismic::ExecutionError`] for a device with or
    /// without a separate host-staging store (`split_host`).
    pub fn from_execution_for(error: seismic::ExecutionError, split_host: bool) -> Self {
        Self::from_execution(error).normalize_resource(split_host)
    }

    /// Classify a Seismic [`seismic::CallError`] for a device with or without
    /// a separate host-staging store (`split_host`).
    pub fn from_call_for(error: seismic::CallError, split_host: bool) -> Self {
        Self::from_call(error).normalize_resource(split_host)
    }

    /// Whether the failure is a terminal device loss (dead GPU context).
    pub fn is_device_lost(&self) -> bool {
        matches!(self, Self::Device(DeviceError::Lost(_)))
    }

    /// Non-Seismic execution error string (e.g. thread spawn, kernel preparation,
    /// or host-side resource error). Takes `String` (never `impl Display`) so
    /// typed Seismic errors cannot bypass [`Self::from_call`] / [`Self::from_tensor`]
    /// / [`Self::from_workflow`] / [`Self::from_execution`].
    pub fn execution(detail: String) -> Self {
        Self::Device(DeviceError::Execution(detail))
    }

    /// Classify a Seismic [`seismic::ExecutionError`], preserving capacity
    /// refusals (`AllocationCapacity`, `DeviceRefused`, `AllocationFailed`) as
    /// [`Self::Capacity`] and terminal device loss as [`DeviceError::Lost`].
    pub fn from_execution(error: seismic::ExecutionError) -> Self {
        if let Some((required, available)) = error.capacity_refusal() {
            let resource = match &error {
                seismic::ExecutionError::DeviceRefused {
                    reading: seismic::RefusalReading::Host
                        | seismic::RefusalReading::HeapReserve { .. },
                    ..
                } => ResourceKind::HostStaging,
                _ => ResourceKind::DeviceMemory,
            };
            return Self::Capacity(CapacityError::new(resource, required, available));
        }
        match error {
            seismic::ExecutionError::AllocationFailed(_) => {
                Self::Capacity(CapacityError::unspecified(ResourceKind::DeviceMemory))
            }
            seismic::ExecutionError::DeviceLost(reason) => Self::Device(DeviceError::Lost(reason)),
            other => Self::Device(DeviceError::Execution(other.to_string())),
        }
    }

    /// Classify a Seismic [`seismic::TensorError`], preserving capacity
    /// refusals and device loss instead of erasing them to an execution string.
    pub fn from_tensor(error: seismic::TensorError) -> Self {
        match error {
            seismic::TensorError::Execution(execution) => Self::from_execution(execution),
            other => Self::Device(DeviceError::Execution(other.to_string())),
        }
    }

    /// Classify a Seismic [`seismic::WorkflowError`], preserving capacity
    /// refusals and device loss instead of erasing them to an execution string.
    pub fn from_workflow(error: seismic::WorkflowError) -> Self {
        match error {
            seismic::WorkflowError::TensorView(tensor) => Self::from_tensor(tensor),
            other => Self::Device(DeviceError::Execution(other.to_string())),
        }
    }

    /// Classify a Seismic [`seismic::CallError`], preserving capacity refusals
    /// and device loss instead of erasing them to an execution string.
    pub fn from_call(error: seismic::CallError) -> Self {
        match error {
            seismic::CallError::Execution(execution) => Self::from_execution(execution),
            seismic::CallError::Workflow(workflow) => Self::from_workflow(workflow),
            seismic::CallError::Invocation(seismic::InvocationError::AllocationCapacity {
                required,
                available,
            }) => {
                let required = u64::try_from(&required).unwrap_or(u64::MAX);
                Self::Capacity(CapacityError::new(
                    ResourceKind::DeviceMemory,
                    required,
                    available,
                ))
            }
            other => Self::Device(DeviceError::from_call(other)),
        }
    }
}

impl From<seismic::ExecutionError> for SubmitError {
    fn from(error: seismic::ExecutionError) -> Self {
        Self::from_execution(error)
    }
}

impl From<seismic::TensorError> for SubmitError {
    fn from(error: seismic::TensorError) -> Self {
        Self::from_tensor(error)
    }
}

impl From<seismic::WorkflowError> for SubmitError {
    fn from(error: seismic::WorkflowError) -> Self {
        Self::from_workflow(error)
    }
}

impl From<seismic::CallError> for SubmitError {
    fn from(error: seismic::CallError) -> Self {
        Self::from_call(error)
    }
}

/// Unit in which a [`ResourceKind`] capacity shortage is measured.
///
/// Every [`ResourceKind`] explicitly declares whether it counts memory bytes or
/// discrete execution slots/rows/banks so non-byte resources can never be
/// misclassified as insufficient memory or formatted as `"bytes"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceMeasure {
    Bytes,
    Count {
        singular: &'static str,
        plural: &'static str,
    },
}

impl ResourceMeasure {
    pub const fn label(self, amount: u64) -> &'static str {
        match self {
            Self::Bytes => {
                if amount == 1 {
                    "byte"
                } else {
                    "bytes"
                }
            }
            Self::Count { singular, plural } => {
                if amount == 1 {
                    singular
                } else {
                    plural
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceKind {
    DeviceMemory,
    /// Host RAM a dedicated device stages its uploads through.
    HostStaging,
    /// The device memory a request's state reservation draws on, as it
    /// opens or grows ahead of a step (`memory::ledger::Ledger::reserve`,
    /// `memory::ledger::Ledger::extend`).
    RequestState,
    StateRows,
    RecurrentBanks,
    Workspace,
    Output,
    Feature,
}

impl ResourceKind {
    /// Whether this resource is measured in bytes of memory or in discrete
    /// execution slots/counts. Exhaustive by construction so any future variant
    /// must declare its measure.
    pub const fn measure(self) -> ResourceMeasure {
        match self {
            Self::DeviceMemory | Self::HostStaging | Self::RequestState => ResourceMeasure::Bytes,
            Self::StateRows => ResourceMeasure::Count {
                singular: "state row",
                plural: "state rows",
            },
            Self::RecurrentBanks => ResourceMeasure::Count {
                singular: "recurrent bank",
                plural: "recurrent banks",
            },
            Self::Workspace => ResourceMeasure::Count {
                singular: "workspace slot",
                plural: "workspace slots",
            },
            Self::Output => ResourceMeasure::Count {
                singular: "output slot",
                plural: "output slots",
            },
            Self::Feature => ResourceMeasure::Count {
                singular: "feature slot",
                plural: "feature slots",
            },
        }
    }
}

impl fmt::Display for SubmitError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Capacity(source) => source.fmt(formatter),
            Self::Device(source) => source.fmt(formatter),
            Self::Invariant(source) => source.fmt(formatter),
        }
    }
}

impl error::Error for SubmitError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submit_error_preserves_allocation_capacity_distinct_from_device_lost() {
        let cap = SubmitError::from_tensor(seismic::TensorError::Execution(
            seismic::ExecutionError::AllocationCapacity {
                required: 40_370_176u64.into(),
                available: 34_000_000,
            },
        ));
        assert!(!cap.is_device_lost());
        assert_eq!(
            cap,
            SubmitError::Capacity(CapacityError::new(
                ResourceKind::DeviceMemory,
                40_370_176,
                34_000_000,
            ))
        );

        let inv_cap = SubmitError::from_call(seismic::CallError::Invocation(
            seismic::InvocationError::AllocationCapacity {
                required: 1_048_576u64.into(),
                available: 512_000,
            },
        ));
        assert!(!inv_cap.is_device_lost());
        assert_eq!(
            inv_cap,
            SubmitError::Capacity(CapacityError::new(
                ResourceKind::DeviceMemory,
                1_048_576,
                512_000,
            ))
        );

        let lost = SubmitError::from_execution(seismic::ExecutionError::DeviceLost(
            "CUDA_ERROR_LAUNCH_FAILED".into(),
        ));
        assert!(lost.is_device_lost());

        let call_exec_cap = SubmitError::from(seismic::CallError::Execution(
            seismic::ExecutionError::AllocationCapacity {
                required: 262_144u64.into(),
                available: 200_000,
            },
        ));
        assert!(!call_exec_cap.is_device_lost());
        assert_eq!(
            call_exec_cap,
            SubmitError::Capacity(CapacityError::new(
                ResourceKind::DeviceMemory,
                262_144,
                200_000,
            ))
        );

        let refused = SubmitError::from_call(seismic::CallError::Execution(
            seismic::ExecutionError::DeviceRefused {
                required: 262_144,
                reading: seismic::RefusalReading::HeapBudget {
                    budget: 8_000_000_000,
                    usage: 8_000_000_000,
                },
            },
        ));
        assert!(matches!(
            refused,
            SubmitError::Capacity(ref c)
                if c.resource == ResourceKind::DeviceMemory && c.required == 262_144 && c.available == 0
        ));

        let alloc_failed = SubmitError::from_call(seismic::CallError::Execution(
            seismic::ExecutionError::AllocationFailed("pool exhausted".into()),
        ));
        assert!(matches!(
            alloc_failed,
            SubmitError::Capacity(ref c) if c.resource == ResourceKind::DeviceMemory
        ));

        let wf_cap = SubmitError::from(seismic::WorkflowError::TensorView(
            seismic::TensorError::Execution(seismic::ExecutionError::AllocationCapacity {
                required: 65_536u64.into(),
                available: 4_096,
            }),
        ));
        assert_eq!(
            wf_cap,
            SubmitError::Capacity(CapacityError::new(
                ResourceKind::DeviceMemory,
                65_536,
                4_096,
            ))
        );
        assert!(matches!(lost, SubmitError::Device(DeviceError::Lost(_))));
    }

    #[test]
    fn resource_kind_measure_separates_bytes_from_execution_counts() {
        for byte_kind in [
            ResourceKind::DeviceMemory,
            ResourceKind::HostStaging,
            ResourceKind::RequestState,
        ] {
            assert_eq!(byte_kind.measure(), ResourceMeasure::Bytes);
            let err = CapacityError::new(byte_kind, 4096, 1024);
            assert!(err.to_string().contains("4096 bytes"), "{err}");
        }

        for (count_kind, expected_plural) in [
            (ResourceKind::Output, "output slots"),
            (ResourceKind::Workspace, "workspace slots"),
            (ResourceKind::StateRows, "state rows"),
            (ResourceKind::RecurrentBanks, "recurrent banks"),
            (ResourceKind::Feature, "feature slots"),
        ] {
            assert!(matches!(count_kind.measure(), ResourceMeasure::Count { .. }));
            let err = CapacityError::new(count_kind, 2, 1);
            let formatted = err.to_string();
            assert!(
                formatted.contains(&format!("2 {expected_plural}")),
                "expected {expected_plural:?} in {formatted:?}"
            );
            assert!(!formatted.contains("bytes"), "must not say bytes: {formatted}");
        }
    }

    #[test]
    fn unsized_driver_refusal_keeps_positive_shortfall_and_never_formats_zero_bytes() {
        let vk_submit_oom = SubmitError::from_call(seismic::CallError::Execution(
            seismic::ExecutionError::DeviceRefused {
                required: 0,
                reading: seismic::RefusalReading::HeapBudget {
                    budget: 11_895_214_080,
                    usage: 10_456_383_488,
                },
            },
        ));
        let SubmitError::Capacity(ref cap) = vk_submit_oom else {
            panic!("expected Capacity for unsized vkQueueSubmit2 OOM, got {vk_submit_oom:?}");
        };
        assert_eq!(cap.resource, ResourceKind::DeviceMemory);
        assert!(cap.is_unspecified());
        assert!(cap.lacks() >= 1, "unsized refusal must still ask ledger relief for >= 1 byte");
        let text = cap.to_string();
        assert!(!text.contains("0 bytes"), "must not format 0 bytes: {text}");
        assert!(!text.contains("1 bytes"), "must not fabricate 1 bytes: {text}");

        let host_oom = SubmitError::from_execution(seismic::ExecutionError::DeviceRefused {
            required: 0,
            reading: seismic::RefusalReading::Host,
        });
        assert!(matches!(
            host_oom,
            SubmitError::Capacity(ref c)
                if c.resource == ResourceKind::HostStaging && c.is_unspecified() && c.lacks() >= 1
        ));

        let alloc_failed = SubmitError::from_execution(
            seismic::ExecutionError::AllocationFailed("pool exhausted".into()),
        );
        assert!(matches!(
            alloc_failed,
            SubmitError::Capacity(ref c)
                if c.resource == ResourceKind::DeviceMemory && c.is_unspecified() && c.lacks() >= 1
        ));
    }

    #[test]
    fn unified_memory_submit_error_never_labels_host_staging() {
        let host_refusal = seismic::ExecutionError::DeviceRefused {
            required: 0,
            reading: seismic::RefusalReading::Host,
        };
        let heap_reserve = seismic::ExecutionError::DeviceRefused {
            required: 256 << 20,
            reading: seismic::RefusalReading::HeapReserve {
                heap: 0,
                budget: 32 << 30,
                usage: (32 << 30) - (128 << 20),
                reserve: 128 << 20,
            },
        };

        for err in [host_refusal, heap_reserve] {
            let unified = SubmitError::from_call_for(seismic::CallError::Execution(err.clone()), false);
            assert!(
                matches!(unified, SubmitError::Capacity(ref c) if c.resource == ResourceKind::DeviceMemory),
                "unified memory must attribute refusal to DeviceMemory, got {unified:?}"
            );
            let formatted = unified.to_string();
            assert!(
                !formatted.contains("HostStaging"),
                "unified memory diagnostic must never label HostStaging: {formatted}"
            );
            assert!(
                formatted.contains("DeviceMemory"),
                "unified memory diagnostic must label DeviceMemory: {formatted}"
            );

            let discrete = SubmitError::from_execution_for(err, true);
            assert!(
                matches!(discrete, SubmitError::Capacity(ref c) if c.resource == ResourceKind::HostStaging),
                "discrete GPU must preserve HostStaging, got {discrete:?}"
            );
        }
    }
}
