//! Measurements, calibrated resource costs and performance bounds. A [`Work`]
//! supplies the timed operation. [`links`] prices transfers against the physical
//! topology using observations provided by the transport implementation.
//!
//! - **The session** ([`session`]): a placed work sampled round by round,
//!   each sample one submission of its passes queued behind its lead (an
//!   untimed pass, or a work measured alone's sample before it), its
//!   repetitions calibrated so a sample covers a minimum device time.
//!   Tuning's comparisons and every point measured here take their times
//!   through it.
//! - **The clock** ([`clock`]): a session runs at the device's sustained
//!   clock, raised by a gauge of the holder's own work and held per clock
//!   key ([`HeldClocks`]); work without a clock (a CPU) is not raised.
//! - **The statistics** ([`statistics`]): the median and its anytime-valid
//!   interval, the paired sign test a comparison resolves by, and the one
//!   stopping rule ([`Timing::resolved`], [`MEDIAN_TOLERANCE`]).
//! - **Deadlines** ([`Deadline`]): optional work stops at its cutoff.
//! - **Lines** ([`Line`]): a cost that grows with a quantity, fitted
//!   through measured points and refined by observations of real work,
//!   with its state ([`LineState`]).
//! - **Pricing** ([`pricing`]): what one kernel call and one launch of
//!   calls cost, from their bytes and FLOPs and the device's measured
//!   rates.
//! - **Records** ([`measure_all`], [`Record`], [`RecordStore`]): measured
//!   points kept under the caller's keys, each begun before its host's
//!   cutoff and timed to its end, so what is recorded never follows from
//!   how long the host took to reach it, through a store the host
//!   implements, read bounded and written atomically ([`JsonFileStore`]),
//!   or held for a host that keeps none ([`HeldStore`]).

#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]

pub mod calibration;
pub mod clock;
mod deadline;
pub mod floor;
pub mod line;
pub mod links;
pub mod pricing;
mod measure;
pub mod probes;
pub mod session;
pub mod statistics;
mod store;
mod work;

pub use calibration::{
    Acquired, CacheKnee, CalibrationError, ContentionDomainKey, ContentionPhysics, ExecutorKey,
    GigaBytesPerSec, GigaOpsPerSec, MatrixKey, Measured, MeasuredCeilings, MemoryTierPhysics,
    Microseconds, Nanoseconds, PipeKind, PipeRateMap, Ratio, Seconds, SharedExecutionUnit,
    StoreKey, SubmissionPhysics, TransferCurve, TransferHop, TransferRouteKey, TransferSample,
    TransferTransportPath,
};
pub use clock::{warm, Clock, HeldClocks, Raise, RaiseOutcome, SustainedClock};
pub use deadline::{Deadline, WorkError};
pub use floor::{
    belady_min_cold_misses, belady_min_misses, collective_bus_contention_gap_ms,
    collective_phases_bus_contention_gap_ms, normalize_physical_slices, BoundProvenance,
    CandidateTraffic, CollectiveTransfer, DeviceEngineWork, EngineWork, ExecutionGap, FloorError,
    FloorLedger, FloorRung, RateCeilingKind, ResidencyCut, ServiceCutCertificate,
    StepComputeDemand, StepExternalIoDemand, StepFloorAxis, StepFloorEvaluation,
    StepHardwarePeakEnvelope, StepRouteAlternative, StepSemanticFloor, TransferRouting,
};
pub use line::{InvalidLine, Line, LineState, Sums, Terms};
pub use measure::{
    measure, measure_all, Attempt, Measure, MeasuredImplementation, MeasuredPoint, Outcome, Reason, Record, RecordStore, Stop,
    StoreError, Unformed,
};
pub use probes::{
    AccessDirection, ConcurrentPortEvaluation, InterconnectContentionProbe,
    JointProgressObservation, MemoryHierarchyProbe, ParticipantProgress,
    ParticipantServiceInterval, PhysicalPortId, PipeThroughputProbe, PortChannelCapacities,
    PortLeg, PortServiceModel, ProbeError, RoutePortIncidence, StorageDirectIoProbe,
    SubmissionQuantumProbe,
};
pub use session::{sample, Counted, Measurement, Passes, Rounds, Slot, SlotFailure, Slotted};
pub use statistics::{
    fewest_bounding, median, median_interval, median_of, Shuffle, Tally, Timing, Verdict,
    MEDIAN_TOLERANCE,
};
pub use store::{HeldStore, JsonFileStore, Stored};
pub use work::{Gauge, Pending, Work};
