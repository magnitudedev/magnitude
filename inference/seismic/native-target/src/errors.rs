//! Failures reported by target description, native compilation, device discovery,
//! target opening, and execution.

use std::fmt;
use std::path::PathBuf;

/// A malformed immutable target description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetDescriptionError {
    BackendIdentityMismatch,
    EmptyLimit(&'static str),
    InvalidAlignment(&'static str),
    DuplicateResourceName(&'static str),
}

impl fmt::Display for TargetDescriptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BackendIdentityMismatch => {
                f.write_str("target identity names a different backend family")
            }
            Self::EmptyLimit(name) => write!(f, "target limit `{name}` is zero"),
            Self::InvalidAlignment(name) => {
                write!(f, "target alignment `{name}` is not a nonzero power of two")
            }
            Self::DuplicateResourceName(name) => {
                write!(f, "target addressable resource `{name}` is declared twice")
            }
        }
    }
}

impl std::error::Error for TargetDescriptionError {}

/// Failures a fully described kernel may meet in the native toolchain.
///
/// Unsupported semantics and target-limit violations are intentionally absent:
/// those are description, construction, or reconciliation defects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeCompilationError {
    /// The installation's native toolchain cannot be used on this host.
    ToolchainUnavailable(ToolchainUnavailable),
    /// The device's architecture is not one the installed toolchain targets.
    UnsupportedArchitecture {
        architecture: String,
        supported: Vec<String>,
    },
    ToolchainFailure(String),
    MalformedToolchainOutput(String),
    DeviceLost(String),
    CacheFailure(String),
    ToolchainResourceExhausted(String),
}

/// Why an owned native toolchain library cannot be used. `library` is the
/// file name the installation layout defines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolchainUnavailable {
    /// The toolchain's directory could not be determined.
    Unlocated { reason: String },
    /// The library is absent from the resolved directory.
    Missing { library: String, directory: PathBuf },
    /// The library is present but cannot be loaded or lacks an entry point.
    Unusable {
        library: String,
        path: PathBuf,
        reason: String,
    },
    /// The library is present with a version this build cannot use.
    IncompatibleVersion {
        library: String,
        path: PathBuf,
        found: String,
        required: String,
    },
}

impl fmt::Display for ToolchainUnavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unlocated { reason } => {
                write!(f, "the toolchain directory cannot be determined: {reason}")
            }
            Self::Missing { library, directory } => {
                write!(f, "{library} is not present in {}", directory.display())
            }
            Self::Unusable {
                library,
                path,
                reason,
            } => write!(f, "{library} at {} is unusable: {reason}", path.display()),
            Self::IncompatibleVersion {
                library,
                path,
                found,
                required,
            } => write!(
                f,
                "{library} at {} is version {found}, but this build requires {required}",
                path.display()
            ),
        }
    }
}

impl fmt::Display for NativeCompilationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ToolchainUnavailable(reason) => write!(f, "toolchain unavailable: {reason}"),
            Self::UnsupportedArchitecture {
                architecture,
                supported,
            } => write!(
                f,
                "architecture {architecture} is not supported by the installed toolchain (supported: {})",
                supported.join(", ")
            ),
            Self::ToolchainFailure(message) => write!(f, "toolchain failure: {message}"),
            Self::MalformedToolchainOutput(message) => {
                write!(f, "malformed toolchain output: {message}")
            }
            Self::DeviceLost(message) => write!(f, "device lost: {message}"),
            Self::CacheFailure(message) => write!(f, "native cache failure: {message}"),
            Self::ToolchainResourceExhausted(message) => {
                write!(f, "toolchain resources exhausted: {message}")
            }
        }
    }
}

impl std::error::Error for NativeCompilationError {}

/// Target discovery/opening failures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetError {
    UnsupportedDevice(String),
    UnsupportedDriver(String),
    UnsupportedToolchain(String),
    DeviceUnavailable(String),
    /// The device could not be opened now: the driver is out of memory, or
    /// the device is held by another process. Opening it later may succeed.
    DeviceBusy(String),
    /// Opening or initializing the device failed with device loss (e.g.
    /// `VK_ERROR_DEVICE_LOST` during or after a GPU driver timeout / TDR).
    DeviceLost(String),
    /// Device/profile evidence was acquired, but could not certify the
    /// analytical contract. The immutable device description remains valid.
    InvalidExecutionProfile(String),
}

/// Execution failures after a valid invocation was accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionError {
    AllocationFailed(String),
    /// Resource refusal after the invocation's source prefix may have executed.
    AllocationCapacity {
        required: seismic_lang::expr::BigUint,
        available: u64,
    },
    /// The driver itself refused an allocation of `required` bytes that
    /// every ledger admitted, with its own reading of the memory it refused
    /// from, taken at the refusal.
    DeviceRefused {
        required: u64,
        reading: RefusalReading,
    },
    /// A closed executable violated a compiler-owned construction premise.
    ConstructionContradiction(String),
    SubmissionFailed(String),
    SynchronizationFailed(String),
    DeviceLost(String),
    /// The target could not establish whether already issued work has
    /// stopped accessing its resources. Keep the original diagnostic.
    Unfenced(Box<ExecutionError>),
    /// Issuing the schedule failed after earlier work was accepted, and
    /// its completion independently failed as well. The inner failure
    /// distinguishes a terminal fault from a lost observation.
    /// Both failures are retained because either one may determine recovery.
    IssueAndCompletionFailed {
        issue: Box<ExecutionError>,
        completion: Box<ExecutionError>,
    },
}

/// A driver's own reading of the memory it refused an allocation from
/// ([`ExecutionError::DeviceRefused`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalReading {
    /// Metal's working set: `recommendedMaxWorkingSetSize` and the
    /// process's `currentAllocatedSize`.
    WorkingSet { recommended: u64, allocated: u64 },
    /// CUDA's `cuMemGetInfo` of the device.
    DeviceFree { free: u64, total: u64 },
    /// Vulkan's `VK_EXT_memory_budget` over the device's own heaps.
    HeapBudget { budget: u64, usage: u64 },
    /// Vulkan's non-device-local submission-headroom guard on `heap`:
    /// `usage` (the greater of kernel `heapUsage` and tracked blocks) plus
    /// `reserve` leaves less than `required` of `budget`.
    HeapReserve {
        heap: u32,
        budget: u64,
        usage: u64,
        reserve: u64,
    },
    /// Host memory the driver takes for itself or pins for the device,
    /// which it reports no figure of.
    Host,
    /// Vulkan's `maxMemoryAllocationCount` reached: Seismic holds `held`
    /// of the device's `limit` memory objects.
    MemoryObjects { limit: u64, held: u64 },
    /// The driver's figure could not be read at the refusal.
    Unread,
}

impl RefusalReading {
    /// The bytes the driver's reading leaves free to allocate; none where
    /// it reports no figure.
    pub fn room(&self) -> u64 {
        match *self {
            Self::WorkingSet { recommended, allocated } => recommended.saturating_sub(allocated),
            Self::DeviceFree { free, .. } => free,
            Self::HeapBudget { budget, usage } => budget.saturating_sub(usage),
            Self::HeapReserve { budget, usage, reserve, .. } => {
                budget.saturating_sub(reserve).saturating_sub(usage)
            }
            Self::Host | Self::MemoryObjects { .. } | Self::Unread => 0,
        }
    }
}

impl ExecutionError {
    /// Whether a failed operation may still be touching the resources it
    /// acquired. A known fault after drain can release them. Failure to
    /// observe the end, including before a driver wait starts, cannot.
    pub fn is_unfenced(&self) -> bool {
        match self {
            Self::Unfenced(_) => true,
            Self::IssueAndCompletionFailed { issue, completion } => {
                issue.is_unfenced() || completion.is_unfenced()
            }
            _ => false,
        }
    }

    /// Attach the missing completion proof at the target observation site.
    pub fn unfenced(self) -> Self {
        if self.is_unfenced() {
            self
        } else {
            Self::Unfenced(Box::new(self))
        }
    }

    /// The capacity refusal this error is, as the bytes required and the
    /// bytes available: a ledger's ([`Self::AllocationCapacity`], a demand
    /// beyond u64 never free) or the driver's own
    /// ([`Self::DeviceRefused`], available as its reading's room when below
    /// `required`, or `0` when the driver refused `required` despite reporting
    /// nominal room >= `required`, e.g. under fragmentation or a contiguous
    /// allocation limit). Every caller that classifies a refusal reads it here
    /// alone, and `available < required` holds whenever `required > 0`.
    pub fn capacity_refusal(&self) -> Option<(u64, u64)> {
        // Running the same operation again is unsafe while its earlier
        // attempt may still touch the backing.
        if self.is_unfenced() {
            return None;
        }
        match self {
            Self::AllocationCapacity { required, available } => {
                let required = u64::try_from(required).unwrap_or(u64::MAX);
                let available = if *available < required { *available } else { 0 };
                Some((required, available))
            }
            Self::DeviceRefused { required, reading } => {
                let room = reading.room();
                let available = if room < *required { room } else { 0 };
                Some((*required, available))
            }
            Self::IssueAndCompletionFailed { issue, completion } => {
                issue.capacity_refusal().or_else(|| completion.capacity_refusal())
            }
            _ => None,
        }
    }

    /// Whether this failure is a terminal logical-device loss
    /// (`Self::DeviceLost`), either directly or inside a compound failure.
    pub fn is_device_lost(&self) -> bool {
        match self {
            Self::DeviceLost(_) => true,
            Self::Unfenced(error) => error.is_device_lost(),
            Self::IssueAndCompletionFailed { issue, completion } => {
                issue.is_device_lost() || completion.is_device_lost()
            }
            _ => false,
        }
    }
}

impl fmt::Display for RefusalReading {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WorkingSet { recommended, allocated } => {
                write!(f, "its working set holds {allocated} of the {recommended} bytes Metal recommends")
            }
            Self::DeviceFree { free, total } => write!(f, "the device has {free} of its {total} bytes free"),
            Self::HeapBudget { budget, usage } => write!(f, "its heaps use {usage} of a {budget}-byte budget"),
            Self::HeapReserve { heap, budget, usage, reserve } => write!(
                f,
                "shared heap {heap} uses {usage} of its {budget}-byte budget with {reserve} bytes reserved for submission"
            ),
            Self::Host => f.write_str("the driver's host memory was exhausted"),
            Self::MemoryObjects { limit, held } => write!(
                f,
                "Seismic holds {held} of the device's {limit} memory objects"
            ),
            Self::Unread => f.write_str("its memory could not be read"),
        }
    }
}

impl fmt::Display for TargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedDevice(s) => write!(f, "unsupported device: {s}"),
            Self::UnsupportedDriver(s) => write!(f, "unsupported driver: {s}"),
            Self::UnsupportedToolchain(s) => write!(f, "unsupported toolchain: {s}"),
            Self::DeviceUnavailable(s) | Self::DeviceBusy(s) => write!(f, "device unavailable: {s}"),
            Self::DeviceLost(s) => write!(f, "device lost: {s}"),
            Self::InvalidExecutionProfile(s) => write!(f, "invalid execution profile: {s}"),
        }
    }
}
impl std::error::Error for TargetError {}

impl fmt::Display for ExecutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AllocationFailed(s) => write!(f, "allocation failed: {s}"),
            Self::AllocationCapacity {
                required,
                available,
            } => write!(
                f,
                "allocation requires {required} bytes; {available} bytes available"
            ),
            Self::DeviceRefused { required: 0, reading } => {
                write!(
                    f,
                    "the driver refused a device operation due to memory pressure: {reading}"
                )
            }
            Self::DeviceRefused { required, reading } => {
                write!(f, "the driver refused an allocation of {required} bytes: {reading}")
            }
            Self::ConstructionContradiction(detail) => {
                write!(f, "closed executable construction contradiction: {detail}")
            }
            Self::SubmissionFailed(s) => write!(f, "submission failed: {s}"),
            Self::SynchronizationFailed(s) => write!(f, "synchronization failed: {s}"),
            Self::DeviceLost(s) => write!(f, "device lost: {s}"),
            Self::Unfenced(error) => write!(f, "physical completion is unknown ({error})"),
            Self::IssueAndCompletionFailed { issue, completion } => write!(
                f,
                "execution issue failed ({issue}); terminal completion also failed ({completion})"
            ),
        }
    }
}
/// An entry's refusal of an allocation's bytes: nothing was allocated.
impl From<seismic_memory::entry::Refused> for ExecutionError {
    fn from(refused: seismic_memory::entry::Refused) -> Self {
        Self::AllocationCapacity {
            required: refused.required.into(),
            available: refused.available,
        }
    }
}

impl std::error::Error for ExecutionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Unfenced(error) => Some(error.as_ref()),
            Self::IssueAndCompletionFailed { issue, .. } => Some(issue.as_ref()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_refusal_never_reports_available_at_or_above_required() {
        let fragmented = ExecutionError::DeviceRefused {
            required: 73_021_440,
            reading: RefusalReading::HeapBudget {
                budget: 13_589_544_960,
                usage: 10_033_353_600,
            },
        };
        assert_eq!(fragmented.capacity_refusal(), Some((73_021_440, 0)));

        let tight = ExecutionError::DeviceRefused {
            required: 73_021_440,
            reading: RefusalReading::HeapBudget {
                budget: 100_000_000,
                usage: 80_000_000,
            },
        };
        assert_eq!(tight.capacity_refusal(), Some((73_021_440, 20_000_000)));

        let ledger_over = ExecutionError::AllocationCapacity {
            required: 64u64.into(),
            available: 128,
        };
        assert_eq!(ledger_over.capacity_refusal(), Some((64, 0)));

        let ledger_under = ExecutionError::AllocationCapacity {
            required: 64u64.into(),
            available: 32,
        };
        assert_eq!(ledger_under.capacity_refusal(), Some((64, 32)));

        let reserve_tight = ExecutionError::DeviceRefused {
            required: 14_131_200,
            reading: RefusalReading::HeapReserve {
                heap: 0,
                budget: 1_000_000_000,
                usage: 950_000_000,
                reserve: 45_000_000,
            },
        };
        assert_eq!(reserve_tight.capacity_refusal(), Some((14_131_200, 5_000_000)));
        assert!(
            reserve_tight.to_string().contains("shared heap 0"),
            "{reserve_tight}"
        );

        let unsized_submit = ExecutionError::DeviceRefused {
            required: 0,
            reading: RefusalReading::HeapBudget {
                budget: 11_895_214_080,
                usage: 10_456_383_488,
            },
        };
        assert_eq!(unsized_submit.capacity_refusal(), Some((0, 0)));
        assert!(
            !unsized_submit.to_string().contains("0 bytes"),
            "unsized driver refusal must not claim 0 bytes: {unsized_submit}"
        );
    }
}
