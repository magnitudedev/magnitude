//! Public Seismic v2 contracts, runtime bind-boundary handles, and `EntryV2` ABI
//! (Gate 0B interface lock).
//!
//! - Single-owner POD contracts (`BindObligation`, `ChannelAbiV2`, `StagedBindings`,
//!   `F32Bits`, etc.) are owned in `seismic-lang::v2` and re-exported here with zero
//!   duplication.
//! - Stateful runtime bind-boundary handles (`BufferCert`, `ValidatedIndexCache`,
//!   `CompletionOwner`, `DeviceReaper`, `RingHandle`, `LeaseHandle`, `PreparedKernelV2`)
//!   are owned in `seismic-runtime::v2` and re-exported here.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

pub use seismic_lang::v2::channel::*;
pub use seismic_lang::v2::contract::*;
pub use seismic_lang::v2::types::*;
pub use seismic_lang::v2::PrecisionPolicyV2;

pub use seismic_runtime::v2::{
    AtomicFence, BufferCert, CertError, CertValidationError, ChannelError, CompletionOwner,
    DeviceReaper, ExecutionHazardPin, ExecutionStatusRegistry, FanoutFence, FenceSignal,
    HostObligationData, InputGenSnapshot, LeaseHandle, LeaseId, ObligationKey, PinnedCertGuard,
    PreparedKernelV2, ProducerCompletion, ProducerEventStatus, ProjectionGuard, QueueSeq,
    ReaperError, ResolvedObligation, RingHandle, RingInstance, ValidatedIndexCache,
};

use crate::PrecisionContract;
use crate::Tensor;

/// Mismatch between `Spec`'s monomorphized optional-port presence flag and the
/// runtime `Option` passed in `Args<'a>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptionalPortMismatch {
    pub port: &'static str,
    pub spec_present: bool,
    pub arg_present: bool,
}

impl fmt::Display for OptionalPortMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "optional port `{}` presence mismatch: Spec has present={}, Args has present={}",
            self.port, self.spec_present, self.arg_present
        )
    }
}

impl std::error::Error for OptionalPortMismatch {}

/// Typed handle to a bound index/range/niche-enum tensor buffer carrying an
/// optional sealed [`BufferCert`] (e.g. `GpuProducerCertified` returned by an
/// earlier kernel, or `None` to trigger O(1) cached host validation in
/// [`ValidatedIndexCache`]).
#[derive(Clone)]
pub struct CertifiedTensor<'a> {
    pub tensor: &'a Tensor,
    pub cert: Option<BufferCert>,
}

impl<'a> CertifiedTensor<'a> {
    /// Wrap a host-written index/range buffer (validated once per `(geometry, write_gen)`).
    pub const fn host(tensor: &'a Tensor) -> Self {
        Self { tensor, cert: None }
    }

    /// Wrap a GPU-written index/range buffer with its sealed zero-host-sync
    /// producer certificate.
    pub fn certified(tensor: &'a Tensor, cert: BufferCert) -> Self {
        Self {
            tensor,
            cert: Some(cert),
        }
    }
}

/// Generated entry trait for Seismic v2 entries (Gate 0B Contract 4).
///
/// # Safety
/// Implemented exclusively by `seismic-build` generated code.
/// `BindObligation`s are derived ONCE from the prepared `PreparedKernelV2`
/// artifact (post-monomorphization), never duplicated as a static method here.
pub unsafe trait EntryV2: 'static {
    /// Runtime specialization struct for `<const, repr>`, deduplicated `Option`
    /// presence, and `precision`. Total `Eq + Hash` by construction (floats
    /// encoded via [`F32Bits`]).
    type Spec: Clone + Eq + std::hash::Hash;
    /// Typed invocation arguments.
    type Args<'a>;
    /// Typed results (including sealed `BufferCert`s for any GPU-written
    /// certified index outputs and `LeaseHandle`s for any returned leases).
    type Results;
    /// Caller-owned output tensor storage for zero-allocation dispatch.
    type OutputArgs<'a>;

    const NAME: &'static str;

    fn encode_spec(spec: &Self::Spec) -> StagedBindings;
    fn spec_precision(spec: &Self::Spec) -> &PrecisionContract;
    fn validate_optional_ports(
        spec: &Self::Spec,
        args: &Self::Args<'_>,
    ) -> Result<(), OptionalPortMismatch>;
}

/// Prepared v2 executable kernel bound to one `(Device, E::Spec)`.
/// Owns the single authoritative post-monomorphization [`BindObligation`] slice.
pub struct KernelV2<E: EntryV2> {
    inner: Arc<PreparedKernelV2>,
    _marker: PhantomData<fn() -> E>,
}

impl<E: EntryV2> KernelV2<E> {
    pub fn from_prepared(inner: Arc<PreparedKernelV2>) -> Self {
        Self {
            inner,
            _marker: PhantomData,
        }
    }

    /// Single authoritative bind obligations derived ONCE from the prepared
    /// `LogicalEntryV2` (post-monomorphization).
    pub fn bind_obligations(&self) -> &[BindObligation] {
        self.inner.bind_obligations()
    }

    pub fn bindings(&self) -> &StagedBindings {
        self.inner.bindings()
    }

    pub fn precision(&self) -> &PrecisionContract {
        self.inner.precision()
    }
}
