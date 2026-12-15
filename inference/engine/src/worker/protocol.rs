//! The private host/worker protocol (integration spec §8.1).
//!
//! Only immutable, device-free values cross: the execution manifest, prepared
//! numerical input, generation options and the constraint *description*
//! (`ConstraintPlan`); the worker instantiates the matcher with its own
//! vocabulary. Output flows back under per-request credit: the host grants one
//! batch of credit per output batch its consumer drains, and the worker drains
//! the engine's bounded publication queue only while it holds credit, so a slow
//! consumer backs up to the engine's publication bound.
//!
//! The encoding (serde) is versioned with the engine build: both ends
//! exchange [`EngineBuild`] first and refuse a mismatch.

use super::measure::{MeasureFailure, MeasureRequest, MeasurementProgress};
use crate::census::AllocationCensus;
use crate::error::{LoadError, RequestError, UnloadCause};
use crate::options::{ExecutionManifest, ReadyInfo};
use magnitude_chat::ConstraintPlan;
use magnitude_executor::UnpreparedUnits;
use magnitude_family_contracts::PreparedModelInput;
use magnitude_generation::{DetailedUsage, FinishReason, Options, OutputToken};
use magnitude_scheduler::prefix_cache::PrefixRetention;
pub use magnitude_scheduler::protocol::{HotReloadError, HotReloadReceipt, RoomAnswer, RoomRefusal};
use seismic::measure::Record;
use seismic::{PointKey, StoreIdentity};
use serde::{Deserialize, Serialize};
use std::fmt;

/// The engine build identity: the package version and a digest of the
/// engine's dependency closure (`build.rs`). Two processes speak the protocol
/// only with equal builds.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EngineBuild(pub String);

impl EngineBuild {
    pub fn current() -> Self {
        Self(env!("MAGNITUDE_ENGINE_BUILD").to_owned())
    }
}

impl fmt::Display for EngineBuild {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Host-assigned identity of a measurement room claim, unique for one
/// worker connection: its answer names it, so the answer to a claim
/// released before it arrived answers no later claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RoomClaimId(pub u64);

/// Host-assigned request identity, unique for one worker connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct HostRequestId(pub u64);

impl fmt::Display for HostRequestId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Admission {
    pub request_id: HostRequestId,
    pub input: PreparedModelInput,
    pub options: Options,
    pub constraint: Option<ConstraintPlan>,
    /// Whether the request's prompt state is kept for later exact-prefix
    /// reuse. The prefix cache belongs to the worker's one loaded model, so
    /// package, tokenizer and codec identities are fixed for every path.
    pub retention: PrefixRetention,
    /// Output batches the request's publication queue holds; also the host's
    /// initial credit.
    pub output_capacity: usize,
}

/// Serializable wire representation of `magnitude_executor::programs::RowClass`
/// for live serving hot-reload commands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HotReloadRowClass {
    Decode { segments: usize },
    Verify { rows: usize, segments: usize },
    Prefill { rows: usize, segments: usize },
}

impl From<HotReloadRowClass> for magnitude_executor::programs::RowClass {
    fn from(value: HotReloadRowClass) -> Self {
        match value {
            HotReloadRowClass::Decode { segments } => Self::Decode { segments },
            HotReloadRowClass::Verify { rows, segments } => Self::Verify { rows, segments },
            HotReloadRowClass::Prefill { rows, segments } => Self::Prefill { rows, segments },
        }
    }
}

impl From<magnitude_executor::programs::RowClass> for HotReloadRowClass {
    fn from(value: magnitude_executor::programs::RowClass) -> Self {
        match value {
            magnitude_executor::programs::RowClass::Decode { segments } => {
                Self::Decode { segments }
            }
            magnitude_executor::programs::RowClass::Verify { rows, segments } => {
                Self::Verify { rows, segments }
            }
            magnitude_executor::programs::RowClass::Prefill { rows, segments } => {
                Self::Prefill { rows, segments }
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum HostMessage {
    Hello { build: EngineBuild },
    /// Load and serve the model. The caller chooses whether to stop before
    /// opening any device when a preparation marker is missing.
    Load {
        manifest: ExecutionManifest,
        unprepared: UnpreparedUnits,
    },
    /// Prewarm the compiler on the selected topology, then exit.
    Prepare {
        manifest: ExecutionManifest,
    },
    /// Measure this machine as `request` asks (the measurement job,
    /// [`super::measure`]), reporting each record as it is stored; then
    /// exit. Nothing is loaded.
    Measure {
        request: MeasureRequest,
    },
    Admit(Admission),
    /// The host's consumer drained `batches` output batches.
    Credit {
        request_id: HostRequestId,
        batches: u32,
    },
    /// Ordered stop: accepted output drains, then `Completed`.
    Stop {
        request_id: HostRequestId,
    },
    /// The host abandoned the request; no further messages arrive for it.
    Cancel {
        request_id: HostRequestId,
    },
    Status {
        request_id: HostRequestId,
    },
    Observe,
    /// Claim `bytes` of device memory beside the loaded model for the
    /// service's measurement job, in place of any claim before: committed
    /// on the device's ledger, which cache yields to at once, answered by
    /// `MeasurementRoom` naming `claim` and held until
    /// `ReleaseMeasurementRoom`.
    ClaimMeasurementRoom { claim: RoomClaimId, bytes: u64 },
    /// The measurement job holding the room was started as `process`: its
    /// footprint is credited against the room from now, so its growth is
    /// never read as others'.
    AttachMeasurementProcess { process: magnitude_executor::ProcessId },
    /// The measurement job ended: its room is free again.
    ReleaseMeasurementRoom,
    /// The measurement job stored new records: price the experts again
    /// from what is stored.
    Reprice,
    /// Hot-reload the live target program's compiled plan for `(row_class, demand_bits)`
    /// in place via `TargetProgram::hot_reload_row_class`.
    HotReloadRowClass {
        row_class: HotReloadRowClass,
        demand_bits: u32,
    },
    Shutdown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TuningOperation {
    Discovery,
    Form,
    Measure,
    Promote,
    Confirm,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuningWork {
    pub entry: String,
    pub operation: TuningOperation,
}

/// Engine load progress. Tuning reports time budget; import reports resident bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoadProgress {
    /// Device selection, planning and opening the device.
    Preparing,
    /// Compiling the kernels selected for this device.
    Compiling { completed: u64, total: u64 },
    /// Tuning kernels for the device. Reported only by a Prepare that searches, never by a
    /// load: `total` is the tuning time in milliseconds and `completed` the milliseconds
    /// spent. It starts at zero when the search begins; tuning may finish before `total`.
    Tuning {
        completed: u64,
        total: u64,
        work: Option<TuningWork>,
        measured_configurations: u64,
        formed_programs: u64,
    },
    /// Loading and qualifying compiled programs and planning execution graphs for the load.
    Initializing,
    /// Target weight import, in resident bytes. It starts at zero before any import.
    ImportingWeights { completed_bytes: u64, total_bytes: u64 },
    /// State allocation, memory policy and warm-up.
    Finalizing,
}

/// Where an admitted request is in scheduling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequestState {
    Runnable,
    AwaitingCompletion,
    OutputBlocked,
    Preempted,
    /// It never ran, and waits for memory to be reclaimed; it may yet be
    /// refused for memory.
    MemoryBlocked,
    Finished(FinishReason),
}

/// A live request's scheduling state and progress through its input and
/// output. Prefill is complete once `resident_tokens >= prompt_tokens`;
/// its leading `cached_tokens` were restored from a retained prefix rather
/// than computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestProgress {
    pub state: RequestState,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub resident_tokens: usize,
    pub output_tokens: usize,
}

/// A completed request's wall-clock timing: its prompt from first service to
/// first output token, its generation from there to its last.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionTimings {
    pub prompt_ns: u64,
    pub predicted_ns: u64,
}

/// A loaded worker's observation of its memory (integration spec §5.4,
/// §9.2): what the model holds and what each store it uses has left.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryObservation {
    /// The heap's standing, classified.
    pub census: AllocationCensus,
    /// A fresh reading of every store the loaded executor's placements
    /// reach, and host RAM, in store order.
    pub stores: Vec<StoreHeadroom>,
}

/// One store's observed available bytes. Only the worker observes a
/// device store's live memory: it has the executor open.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreHeadroom {
    pub store: StoreIdentity,
    /// Available bytes bounded by every applicable process limit; this
    /// process's existing charges are already absent from it.
    pub headroom_bytes: u64,
    /// Physical free bytes before user-configured memory limits, for exact
    /// hardware snapshot attribution (`used = total - free`, never inflating "Other apps").
    /// NOTE: No `skip_serializing_if` — serialized over binary `postcard` IPC.
    #[serde(default)]
    pub physical_free_bytes: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum WorkerMessage {
    Hello {
        build: EngineBuild,
    },
    LoadProgress {
        progress: LoadProgress,
    },
    Ready {
        ready: ReadyInfo,
    },
    /// A `Prepare` finished; the worker exits after this message.
    Prepared,
    /// A `Measure` is about to record its attempt of `key` and time it.
    Attempting {
        key: PointKey,
    },
    /// A `Measure` opened its device.
    Opened,
    /// Standing benchmark progress updated.
    MeasureProgress {
        progress: MeasurementProgress,
    },
    /// A `Measure` stored `record` of `key`.
    Recorded {
        key: PointKey,
        record: Record,
    },
    /// A `Measure` finished, with what it could not measure; the worker
    /// exits after this message.
    MeasureFinished {
        failures: Vec<MeasureFailure>,
    },
    /// The requested marker was missing, or a warm-up did not complete.
    /// The worker exits after this message.
    Unprepared,
    LoadFailed {
        error: LoadError,
    },
    /// The request began: it became resident, or published before it did.
    /// One refused before it began is answered `AdmissionRefused` instead.
    Admitted {
        request_id: HostRequestId,
    },
    AdmissionRefused {
        request_id: HostRequestId,
        error: RequestError,
    },
    Output {
        request_id: HostRequestId,
        tokens: Vec<OutputToken>,
    },
    Completed {
        request_id: HostRequestId,
        finish: FinishReason,
        usage: DetailedUsage,
        method: String,
        timings: ExecutionTimings,
    },
    Failed { request_id: HostRequestId, error: RequestError },
    /// `None` when the request is not live in the worker.
    Status {
        request_id: HostRequestId,
        progress: Option<RequestProgress>,
    },
    Observed {
        observation: Result<MemoryObservation, RequestError>,
    },
    /// The census changed: sent as the owner counts a change of its
    /// memory, never on a timer.
    Census {
        census: AllocationCensus,
    },
    /// The answer to `ClaimMeasurementRoom` `claim`, or why the worker
    /// cannot answer it. A claim the host released is answered by no
    /// message, as is one the model's end released (`Unloaded` follows).
    MeasurementRoom { claim: RoomClaimId, room: Result<RoomAnswer, RequestError> },
    /// The answer to `HostMessage::HotReloadRowClass`.
    HotReloaded {
        result: Result<Result<HotReloadReceipt, HotReloadError>, RequestError>,
    },
    /// The model stopped serving. Every open request has already received
    /// its terminal outcome; the worker exits after this message.
    Unloaded { cause: UnloadCause },
    /// The scheduler has released the request's execution resources.
    Retired { request_id: HostRequestId },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::InsufficientMemory;
    use crate::options::InputModalities;
    use magnitude_executor::StoreAllocation;
    use crate::census::{BankResize, ExpertResidency, ServingCensus};

    fn round_trip<T: Serialize + serde::de::DeserializeOwned>(value: &T) -> T {
        postcard::from_bytes(&postcard::to_allocvec(value).unwrap()).unwrap()
    }

    /// Memory observations, their failure and a store-qualified load
    /// refusal survive the process encoding.
    #[test]
    fn memory_values_round_trip_through_the_worker_encoding() {
        let device = StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([7; 16]));
        let positive = |value| std::num::NonZeroU64::new(value).unwrap();
        let observation = MemoryObservation {
            census: AllocationCensus {
                stores: vec![StoreAllocation {
                    store: device.clone(),
                    model_bytes: 1,
                    context_bytes: 2,
                    compute_bytes: 3,
                    auxiliary_bytes: 4,
                }],
                serving: ServingCensus {
                    group_places: std::num::NonZeroUsize::new(3).unwrap(),
                    group_capacity: std::num::NonZeroUsize::new(8).unwrap(),
                    experts: Some(ExpertResidency {
                        experts: positive(256),
                        slots: 64,
                        floor: 26,
                        ceiling: 256,
                        stores: vec![(device.clone(), 10)],
                        host: Some(magnitude_executor::HostResidency {
                            slots: 12,
                            ceiling: 256,
                            bytes: 14,
                            backing: false,
                            last_resize: None,
                        }),
                        cover: magnitude_executor::ExpertCover { begun: 1, reading: false },
                        disk_bytes: 11,
                        tables: vec![magnitude_executor::TableResidency {
                            records: 40,
                            floor: 1,
                            ceiling: positive(42),
                            bytes: 13,
                            last_resize: Some(BankResize::Shrank {
                                to: 40,
                                by: positive(1),
                                at_unix_ms: 12,
                            }),
                        }],
                        last_resize: None,
                    }),
                },
            },
            stores: vec![
                StoreHeadroom {
                    store: device.clone(),
                    headroom_bytes: 5,
                    physical_free_bytes: Some(5),
                },
                StoreHeadroom {
                    store: StoreIdentity::HostRam,
                    headroom_bytes: 6,
                    physical_free_bytes: Some(6),
                },
            ],
        };
        let WorkerMessage::Observed {
            observation: Ok(decoded),
        } = round_trip(&WorkerMessage::Observed {
            observation: Ok(observation.clone()),
        })
        else {
            panic!("observation changed shape")
        };
        assert_eq!(decoded, observation);
        let failed = RequestError::MemoryObservationUnavailable {
            reason: "blind".into(),
        };
        let WorkerMessage::Observed {
            observation: Err(decoded),
        } = round_trip(&WorkerMessage::Observed {
            observation: Err(failed.clone()),
        })
        else {
            panic!("observation failure changed shape")
        };
        assert_eq!(decoded, failed);
        let refusal = LoadError::InsufficientMemory {
            purpose: "target import".into(),
            store: StoreIdentity::HostRam,
            memory: InsufficientMemory {
                required: 8,
                available: 9,
            },
        };
        assert_eq!(round_trip(&refusal), refusal);
        let modalities = InputModalities { image: true };
        assert_eq!(round_trip(&modalities), modalities);

        let reload_req = HostMessage::HotReloadRowClass {
            row_class: HotReloadRowClass::Decode { segments: 1 },
            demand_bits: magnitude_executor::Demand::SELECT.bits(),
        };
        let HostMessage::HotReloadRowClass {
            row_class,
            demand_bits,
        } = round_trip(&reload_req)
        else {
            panic!("hot-reload request changed shape");
        };
        assert_eq!(row_class, HotReloadRowClass::Decode { segments: 1 });
        assert_eq!(demand_bits, magnitude_executor::Demand::SELECT.bits());

        let incompatible = HotReloadError::IncompatibleReload {
            active_generation: 7,
            reason: "kv dtype mismatch".into(),
        };
        let WorkerMessage::HotReloaded {
            result: Ok(Err(decoded_err)),
        } = round_trip(&WorkerMessage::HotReloaded {
            result: Ok(Err(incompatible.clone())),
        })
        else {
            panic!("hot-reload incompatible error changed shape");
        };
        assert_eq!(decoded_err, incompatible);
    }
}
