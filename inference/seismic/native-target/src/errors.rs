//! The shared real-world error taxonomy for targets, invocations, and execution.
//!
//! Every variant names a condition expected from source, invocation, devices,
//! toolchains, capacity, or data-dependent safety.

use crate::NativeCompilationError;
use seismic_lang::checked::SourceError;
use std::fmt;

pub use seismic_lang::bundle::CheckedBundleError;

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
    /// Device/profile evidence was acquired, but could not certify the
    /// analytical contract. The immutable device description remains valid.
    InvalidExecutionProfile(String),
}

/// Preparation failures on the direct native route.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreparationError {
    NativeCompilation(NativeCompilationError),
    /// A direct native entry could not reserve its scalar-result slots.
    NativeScalarSlotAllocation(String),
    /// A direct native specialization does not match its declaration, or the
    /// entry has no native implementation for the device's backend.
    NativeSpecialization(String),
    /// A direct native implementation binds more buffers than the backend's
    /// argument table holds (Metal: 31).
    NativeBufferSlots {
        entry: String,
        slots: usize,
        limit: usize,
    },
    /// The preparation's deadline passed before it finished. Nothing it
    /// had constructed was published.
    Expired,
}

impl fmt::Display for PreparationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NativeCompilation(e) => write!(f, "native compilation failed: {e}"),
            Self::NativeScalarSlotAllocation(s) => write!(f, "native scalar-result slots: {s}"),
            Self::NativeBufferSlots {
                entry,
                slots,
                limit,
            } => write!(
                f,
                "native implementation of `{entry}` binds {slots} buffers; the backend admits {limit}"
            ),
            Self::NativeSpecialization(s) => write!(f, "native specialization: {s}"),
            Self::Expired => write!(f, "preparation's deadline passed before it finished"),
        }
    }
}
impl std::error::Error for PreparationError {}

/// Invocation rejections at the generated call boundary (§12.2). All occur
/// before allocation or launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InvocationError {
    WrongDevice {
        parameter: String,
    },
    WrongRepresentation {
        parameter: String,
    },
    ShapeMismatch {
        parameter: String,
        axis: u32,
    },
    InvalidTensorDescriptor {
        parameter: String,
    },
    ScalarOutOfDomain {
        parameter: String,
    },
    IllegalAliasing {
        first: String,
        second: String,
    },
    /// The invocation is outside the prepared target domain.
    OutsideTargetDomain,
    AllocationCapacity {
        required: seismic_lang::expr::BigUint,
        available: u64,
    },
    /// A call-time dimension that a native implementation's calls are held
    /// to a range of is outside it in this invocation.
    OutsideRange {
        dimension: String,
        low: u64,
        high: u64,
        actual: u64,
    },
    /// A dimension fixed when a native implementation was prepared has a
    /// different value in this invocation.
    StaticDimension {
        dimension: String,
        expected: u64,
        actual: seismic_lang::expr::BigUint,
    },
    /// A tensor parameter whose extents are all static renders constant
    /// canonical strides into its native source, so it must be bound with
    /// exactly those strides.
    NoncanonicalStaticTensor {
        parameter: String,
    },
    /// A slab view bound to a parameter a launch reads its grid from: a grid
    /// is read whole from its binding, which a slab view's is not.
    SlabGrid {
        parameter: String,
    },
}

/// Execution failures after a valid invocation was accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionError {
    DataCheckFailed(CheckFailure),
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
    /// Issuing the schedule failed after earlier work was accepted, and
    /// reaching that work's terminal boundary independently failed as well.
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
    /// The capacity refusal this error is, as the bytes required and the
    /// bytes available: a ledger's ([`Self::AllocationCapacity`], a demand
    /// beyond u64 never free) or the driver's own
    /// ([`Self::DeviceRefused`], available as its reading's room when below
    /// `required`, or `0` when the driver refused `required` despite reporting
    /// nominal room >= `required`, e.g. under fragmentation or a contiguous
    /// allocation limit). Every caller that classifies a refusal reads it here
    /// alone, and `available < required` holds whenever `required > 0`.
    pub fn capacity_refusal(&self) -> Option<(u64, u64)> {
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
            _ => None,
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

/// A checked source operation that stopped execution, with display location.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckFailure {
    pub failure: seismic_lang::failure::SourceFailure,
    /// Source location of the check.
    pub path: String,
    pub line: u32,
}

/// The one public compile-time error of a consumer build.
#[derive(Debug)]
pub enum BuildError {
    Source(SourceError),
    Io(std::io::Error),
}

impl fmt::Display for TargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedDevice(s) => write!(f, "unsupported device: {s}"),
            Self::UnsupportedDriver(s) => write!(f, "unsupported driver: {s}"),
            Self::UnsupportedToolchain(s) => write!(f, "unsupported toolchain: {s}"),
            Self::DeviceUnavailable(s) | Self::DeviceBusy(s) => write!(f, "device unavailable: {s}"),
            Self::InvalidExecutionProfile(s) => write!(f, "invalid execution profile: {s}"),
        }
    }
}
impl std::error::Error for TargetError {}

impl fmt::Display for InvocationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongDevice { parameter } => {
                write!(f, "parameter `{parameter}` is on the wrong device")
            }
            Self::WrongRepresentation { parameter } => {
                write!(
                    f,
                    "parameter `{parameter}` has the wrong element representation"
                )
            }
            Self::ShapeMismatch { parameter, axis } => {
                write!(
                    f,
                    "parameter `{parameter}` axis {axis} does not satisfy the call schema"
                )
            }
            Self::InvalidTensorDescriptor { parameter } => {
                write!(f, "parameter `{parameter}` has an invalid tensor descriptor")
            }
            Self::ScalarOutOfDomain { parameter } => {
                write!(f, "scalar `{parameter}` is outside its domain")
            }
            Self::IllegalAliasing { first, second } => {
                write!(f, "parameters `{first}` and `{second}` alias illegally")
            }
            Self::OutsideTargetDomain => {
                f.write_str("invocation is outside the prepared target domain")
            }
            Self::AllocationCapacity {
                required,
                available,
            } => {
                write!(
                    f,
                    "allocation needs {required} bytes but {available} are available"
                )
            }
            Self::OutsideRange {
                dimension,
                low,
                high,
                actual,
            } => write!(
                f,
                "dimension `{dimension}` is {actual}, outside the range {low}..={high} the native implementation was prepared for"
            ),
            Self::StaticDimension {
                dimension,
                expected,
                actual,
            } => write!(
                f,
                "dimension `{dimension}` is {actual}, but the native implementation was prepared for {expected}"
            ),
            Self::NoncanonicalStaticTensor { parameter } => write!(
                f,
                "`{parameter}` has static extents, so the native implementation requires its canonical strides"
            ),
            Self::SlabGrid { parameter } => write!(
                f,
                "`{parameter}` is a launch grid, which binds no slab view"
            ),
        }
    }
}
impl std::error::Error for InvocationError {}

impl fmt::Display for ExecutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DataCheckFailed(c) => {
                write!(f, "check failed at {}:{}: {}", c.path, c.line, c.failure)
            }
            Self::AllocationFailed(s) => write!(f, "allocation failed: {s}"),
            Self::AllocationCapacity {
                required,
                available,
            } => write!(
                f,
                "allocation requires {required} bytes; {available} bytes available"
            ),
            Self::DeviceRefused { required, reading } => {
                write!(f, "the driver refused an allocation of {required} bytes: {reading}")
            }
            Self::ConstructionContradiction(detail) => {
                write!(f, "closed executable construction contradiction: {detail}")
            }
            Self::SubmissionFailed(s) => write!(f, "submission failed: {s}"),
            Self::SynchronizationFailed(s) => write!(f, "synchronization failed: {s}"),
            Self::DeviceLost(s) => write!(f, "device lost: {s}"),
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
            Self::IssueAndCompletionFailed { issue, .. } => Some(issue.as_ref()),
            _ => None,
        }
    }
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source(e) => write!(f, "{e}"),
            Self::Io(e) => write!(f, "io: {e}"),
        }
    }
}
impl std::error::Error for BuildError {}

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
    }
}
