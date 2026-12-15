//! Typed kernel calls and graph bindings. The language owns the schema and
//! specialization. The runtime owns allocation, validation and completion.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

pub use seismic_lang::program::channel::*;
pub use seismic_lang::program::contract::*;
pub use seismic_lang::program::types::*;
pub use seismic_lang::program::NumericalPolicy;

pub use seismic_runtime::execution::{
    align_up_256, arena_backing_bytes, compile_for_device,
    compile_for_device_with_regime, constraints_for_contract,
    host_readback_count,
    reset_host_readback_count, thread_host_readback_count, AdmitStepOutcome, AdmittedStep,
    ArenaReusePlan, AtomicFence, BackingId, BackingLifetime, BackingRequirement,
    BindingGenerations, BoundArg, BufferCert, CertError, CertInputEdge, CertValidationError,
    ChannelError, ClaimSlice, CompilationError, CompiledStepPlan, CompletionOwner,
    ComposedStepGraph, ComposedStepGraphBuilder, DedicatedScratchBuffer, DeviceLeaseSlotId,
    DeviceLeaseTransition, DeviceReaper, DeviceSpec, DispatchArgs, DispatchDimSource,
    DispatchError, DispatchExternalPortBinding, DispatchLayout, DispatchMultiPlaneSpec,
    DispatchRegionBindings, DispatchRegionDimBinding, DispatchRegionScalarBinding, DispatchStepOp,
    DispatchTensorParam, EventOpKind, ExecutionHazardPin, ExecutionStatusRegistry, FanoutFence,
    FenceSignal, FormedCompiledKernel, FormedRegionCompileCache, FormedRegionNode,
    FormedRegionStepPlan, GraphCompatDigest, GraphScratchBacking, HostObligationData,
    IndirectGridSpec, InputGenSnapshot, LeaseHandle, LeaseId, LogicalScratchSlotDesc, MemoryLayout,
    NodeExecutionOutcome, NodeWorkloadMetrics, ObligationKey, PinnedCertGuard,
    PrefixMaskKind, PreparedCompiledKernel, PreparedKernelLaunch, PreparedLaunch, PreparedStep,
    PrivateSuffixSpan, ProducerCompletion, ProducerEventStatus, ProjectionGuard, QueueSeq,
    ReaperError, RegionBuildError, RegionCompileCache, RegionEntrySourceSpec, RegionPortWire,
    RegionStepGraphBuilder, RegionStepOpSpec, ResolvedGrid, ResolvedObligation, RevalidatedStepRun,
    RingHandle, RingInstance, RowRegime, ScratchEndpoint, ScratchSlotId, ScratchSlotSpec, ScratchWriteSpec,
    SharedPrefixGroup, StepCancellationToken, StepCertBindings, StepCompletion,
    StepExecutionMode, StepExecutionReceipt, StepGraphError, StepLaunchNode, StepNodeAction,
    StepNodeId, StepNodeKind, StepQuote, StepQuoteError, StepScratchArena, StoreLayoutSummary,
    TransferDirection, ValidatedIndexCache, WorkspacePlacement, ARENA_ALIGN_BYTES,
    ARENA_MIN_ALLOC_BYTES,
};

use seismic_lang::types::DType;
use seismic_runtime::execution::{compile::EntryContract, ScalarArg};

use crate::Device;
use crate::PrecisionContract;
use crate::Tensor;

pub use seismic_runtime::execution::dispatch::cpu_worker::{CpuWorkerArg, CpuWorkerPlan};

impl Device {
    /// Prepare a synchronous CPU grid on the host of this opening,
    /// calibrated for the caller alone, sharing this device's ledger.
    /// Specialize every dimension before the worker starts. Borrowed
    /// arguments follow the entry's declaration order, absent ports omitted.
    pub fn prepare_cpu_worker<E: KernelEntry>(
        &self,
        spec: &E::Spec,
        dims: &[(&str, u64)],
    ) -> Result<CpuWorkerPlan, DispatchError> {
        CpuWorkerPlan::prepare(&self.inner, E::SOURCE_MODULE, E::ENTRY_NAME,
            E::encode_spec(spec), E::spec_precision(spec).clone(), dims, false)
    }

    /// Allow the explicitly admitted quantized activation alternative.
    /// Measurement and subsequent execution must use the same admission.
    pub fn prepare_cpu_worker_with_quantized_activation<E: KernelEntry>(
        &self,
        spec: &E::Spec,
        dims: &[(&str, u64)],
    ) -> Result<CpuWorkerPlan, DispatchError> {
        CpuWorkerPlan::prepare(&self.inner, E::SOURCE_MODULE, E::ENTRY_NAME,
            E::encode_spec(spec), E::spec_precision(spec).clone(), dims, true)
    }
}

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

/// Runtime argument bag populated by generated [`KernelEntry::bind_args`] for
/// [`CompiledKernel::dispatch`] and [`CompiledKernel::enqueue`].
#[derive(Default)]
pub struct DispatchEncoder<'a> {
    inner: DispatchArgs<'a>,
}

impl<'a> DispatchEncoder<'a> {
    pub fn with_capacity(param_cap: usize, output_cap: usize) -> Self {
        Self {
            inner: DispatchArgs::with_capacity(param_cap, output_cap),
        }
    }

    pub fn push_dim(&mut self, name: &'static str, value: u64) {
        self.inner.params.push((name, BoundArg::Dim(value)));
    }

    pub fn push_tensor(&mut self, name: &'static str, tensor: &'a Tensor, mutable: bool) {
        self.push_tensor_with_cert(name, tensor, None, mutable);
    }

    pub fn push_tensor_with_cert(
        &mut self,
        name: &'static str,
        tensor: &'a Tensor,
        cert: Option<&'a BufferCert>,
        mutable: bool,
    ) {
        self.inner.params.push((
            name,
            BoundArg::Tensor {
                tensor: &tensor.inner,
                cert,
                mutable,
            },
        ));
    }

    pub fn push_opt_tensor(
        &mut self,
        name: &'static str,
        tensor: Option<&'a Tensor>,
        mutable: bool,
    ) {
        match tensor {
            Some(t) => self.push_tensor(name, t, mutable),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    /// Bind a multi-plane tensor argument (e.g. `AffineK8` / `AffineV4` KV cache
    /// planes `[codes, coeffs]`), where `planes[0]` is the primary (`codes`) plane
    /// and `planes[1..]` are auxiliary planes (`coeffs`, etc.) in ABI ordinal order.
    pub fn push_multi_plane_tensor(
        &mut self,
        name: &'static str,
        planes: &[&'a Tensor],
        mutable: bool,
    ) {
        self.inner.params.push((
            name,
            BoundArg::MultiPlaneTensor {
                planes: planes.iter().map(|t| &t.inner).collect(),
                mutable,
            },
        ));
    }

    /// Bind an optional multi-plane tensor argument (`Some(&[codes, coeffs])` or `None`).
    pub fn push_opt_multi_plane_tensor(
        &mut self,
        name: &'static str,
        planes: Option<&[&'a Tensor]>,
        mutable: bool,
    ) {
        match planes {
            Some(ps) => self.push_multi_plane_tensor(name, ps, mutable),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    /// Bind a 2-plane (`codes` + `coeffs`) KV cache tensor (`AffineK8` / `AffineV4`).
    pub fn push_kv_planes(
        &mut self,
        name: &'static str,
        codes: &'a Tensor,
        coeffs: &'a Tensor,
        mutable: bool,
    ) {
        self.push_multi_plane_tensor(name, &[codes, coeffs], mutable);
    }

    /// Bind an optional 2-plane (`codes` + `coeffs`) KV cache tensor (`AffineK8` / `AffineV4`).
    pub fn push_opt_kv_planes(
        &mut self,
        name: &'static str,
        planes: Option<(&'a Tensor, &'a Tensor)>,
        mutable: bool,
    ) {
        match planes {
            Some((codes, coeffs)) => self.push_kv_planes(name, codes, coeffs, mutable),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    pub fn push_certified_tensor<'b>(&mut self, name: &'static str, ct: &'a CertifiedTensor<'b>) {
        self.inner.params.push((
            name,
            BoundArg::Tensor {
                tensor: &ct.tensor.inner,
                cert: ct.cert.as_ref(),
                mutable: false,
            },
        ));
    }

    pub fn push_opt_certified_tensor<'b>(
        &mut self,
        name: &'static str,
        ct: Option<&'a CertifiedTensor<'b>>,
    ) {
        match ct {
            Some(c) => self.push_certified_tensor(name, c),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    pub fn push_scalar_f32(&mut self, name: &'static str, val: f32) {
        self.inner
            .params
            .push((name, BoundArg::Scalar(ScalarArg::F32(val))));
    }

    pub fn push_opt_scalar_f32(&mut self, name: &'static str, val: Option<f32>) {
        match val {
            Some(v) => self.push_scalar_f32(name, v),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    pub fn push_scalar_u16(&mut self, name: &'static str, val: u16) {
        self.inner
            .params
            .push((name, BoundArg::Scalar(ScalarArg::U16(val))));
    }

    pub fn push_opt_scalar_u16(&mut self, name: &'static str, val: Option<u16>) {
        match val {
            Some(v) => self.push_scalar_u16(name, v),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    pub fn push_scalar_i32(&mut self, name: &'static str, val: i32) {
        self.inner
            .params
            .push((name, BoundArg::Scalar(ScalarArg::I32(val))));
    }

    pub fn push_opt_scalar_i32(&mut self, name: &'static str, val: Option<i32>) {
        match val {
            Some(v) => self.push_scalar_i32(name, v),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    pub fn push_scalar_u32(&mut self, name: &'static str, val: u32) {
        self.inner
            .params
            .push((name, BoundArg::Scalar(ScalarArg::U32(val))));
    }

    pub fn push_opt_scalar_u32(&mut self, name: &'static str, val: Option<u32>) {
        match val {
            Some(v) => self.push_scalar_u32(name, v),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    pub fn push_scalar_u64(&mut self, name: &'static str, val: u64) {
        self.inner
            .params
            .push((name, BoundArg::Scalar(ScalarArg::U64(val))));
    }

    pub fn push_opt_scalar_u64(&mut self, name: &'static str, val: Option<u64>) {
        match val {
            Some(v) => self.push_scalar_u64(name, v),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    pub fn push_scalar_bool(&mut self, name: &'static str, val: bool) {
        self.inner
            .params
            .push((name, BoundArg::Scalar(ScalarArg::Bool(val))));
    }

    pub fn push_opt_scalar_bool(&mut self, name: &'static str, val: Option<bool>) {
        match val {
            Some(v) => self.push_scalar_bool(name, v),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    pub fn push_scalar_range(&mut self, name: &'static str, val: (u64, u64)) {
        self.inner
            .params
            .push((name, BoundArg::Scalar(ScalarArg::Range(val.0, val.1))));
    }

    pub fn push_opt_scalar_range(&mut self, name: &'static str, val: Option<(u64, u64)>) {
        match val {
            Some(v) => self.push_scalar_range(name, v),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    pub fn push_scalar_opt_index(&mut self, name: &'static str, val: Option<u64>) {
        self.inner
            .params
            .push((name, BoundArg::Scalar(ScalarArg::OptIndex(val))));
    }

    pub fn push_opt_scalar_opt_index(&mut self, name: &'static str, val: Option<Option<u64>>) {
        match val {
            Some(v) => self.push_scalar_opt_index(name, v),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    pub fn push_ring(&mut self, name: &'static str, ring: &'a RingHandle) {
        self.inner.params.push((name, BoundArg::Ring(ring)));
    }

    pub fn push_opt_ring(&mut self, name: &'static str, ring: Option<&'a RingHandle>) {
        match ring {
            Some(r) => self.push_ring(name, r),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    pub fn push_lease(&mut self, name: &'static str, lease: &'a LeaseHandle) {
        self.inner.params.push((name, BoundArg::Lease(lease)));
    }

    pub fn push_opt_lease(&mut self, name: &'static str, lease: Option<&'a LeaseHandle>) {
        match lease {
            Some(l) => self.push_lease(name, l),
            None => self.inner.params.push((name, BoundArg::Absent)),
        }
    }

    pub fn push_output(&mut self, name: &'static str, tensor: &'a Tensor) {
        self.inner.outputs.push((name, &tensor.inner));
    }

    pub(crate) fn as_runtime(&self) -> &DispatchArgs<'a> {
        &self.inner
    }

    /// Number of parameters encoded, including absent optional arguments.
    pub fn param_count(&self) -> usize {
        self.inner.params.len()
    }

    /// Geometry of writable tensor parameters in their binding order.
    pub fn writable_geometry(&self) -> impl Iterator<Item = ViewGeometryKey> + '_ {
        self.inner.params.iter().filter_map(|(_, argument)| match argument {
            BoundArg::Tensor { tensor, mutable: true, .. } => {
                Some(seismic_runtime::execution::dispatch::tensor_geometry(tensor))
            }
            _ => None,
        })
    }

    pub(crate) fn into_runtime(self) -> DispatchArgs<'a> {
        self.inner
    }
}

/// Bind one immutable set of planes to a live slot. Its completion owner
/// retains those views through the last producer and consumer.
pub fn bind_lease_payload_planes<'a>(
    lease: &LeaseHandle,
    ring: &RingHandle,
    planes: impl IntoIterator<Item = (String, &'a Tensor)>,
) -> Result<(), String> {
    let owned: Vec<(String, Arc<seismic_runtime::api::tensor::TensorInner>)> = planes
        .into_iter()
        .map(|(name, t)| (name, Arc::clone(&t.inner)))
        .collect();
    let device = owned
        .first()
        .map(|(_, t)| seismic_runtime::api::tensor::opening(t).clone())
        .ok_or_else(|| {
            "bind_lease_payload_planes requires at least one payload plane".to_owned()
        })?;
    seismic_runtime::execution::dispatch::bind_lease_payload_planes(lease, ring, &device, owned)
}

/// Pre-bind a [`RingHandle`]'s shared host-mapped header buffer on the device
/// using the caller's explicit [`crate::Charges`] (required for devices opened
/// in an embedder's ledger where `Charges::tally` is forbidden).
pub fn ensure_ring_header_buffer(
    ring: &RingHandle,
    charges: &crate::Charges,
) -> Result<(), String> {
    let inner = charges.inner();
    ring.instance()
        .ensure_device_header_buffer_with_charges(inner.device(), inner)
        .map(|_| ())
}

/// Generated interface for a checked Seismic entry.
///
/// # Safety
/// Implemented exclusively by `seismic-build` generated code.
/// Bind obligations come from the checked specialization and travel with
/// the selected executable. They are never duplicated by generated code.
pub unsafe trait KernelEntry: 'static {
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
    const ENTRY_NAME: &'static str = Self::NAME;
    /// Embedded `.seismic` module source text for hermetic runtime compilation
    /// via `Device::prepare_kernel` (no runtime disk reads).
    const SOURCE_MODULE: &'static str;
    /// Expanded shader assets declared for this entry, captured at build time.
    const NATIVE_SOURCES: &'static [(crate::BackendName, &'static str)] = &[];

    fn encode_spec(spec: &Self::Spec) -> StagedBindings;
    fn spec_precision(spec: &Self::Spec) -> &PrecisionContract;
    fn validate_optional_ports(
        spec: &Self::Spec,
        args: &Self::Args<'_>,
    ) -> Result<(), OptionalPortMismatch>;
    fn bind_args<'a>(
        args: &'a Self::Args<'_>,
        outputs: Option<&'a Self::OutputArgs<'_>>,
    ) -> DispatchEncoder<'a>;
}

/// Entries whose arguments may be borrowed for dispatch and whose results
/// all have caller-provided storage. Consuming inputs and returned scalars
/// require [`CompiledKernel::call`] or [`CompiledKernel::enqueue_call`].
pub trait DirectEntry: KernelEntry {}

/// Only results which can be reconstructed from device storage implement this
/// trait. A graph lease or a sealed producer certificate needs its own owner.
pub trait DecodeResults: Sized {
    fn decode(decoder: &mut ResultDecoder) -> Result<Self, DispatchError>;
}

/// Completed outputs in checked, depth-first leaf order. Tensor results stay on
/// the device. A scalar is read only when its value is requested after the wait.
pub struct ResultDecoder {
    outputs: std::vec::IntoIter<seismic_runtime::execution::dispatch::ReturnedLeaf>,
}

macro_rules! result_scalar {
    ($name:ident, $dtype:ident, $variant:ident, $ty:ty) => {
        pub fn $name(&mut self) -> Result<$ty, DispatchError> {
            match self.scalar(DType::$dtype)? {
                ScalarArg::$variant(value) => Ok(value),
                _ => unreachable!("scalar decoder disagrees with result type"),
            }
        }
    };
}

impl ResultDecoder {
    pub fn tensor(&mut self) -> Tensor {
        Tensor {
            inner: self.outputs.next().expect("missing checked result leaf").into_tensor(),
        }
    }

    result_scalar!(scalar_f32, F32, F32, f32);
    result_scalar!(scalar_f16, F16, U16, u16);
    result_scalar!(scalar_bf16, BF16, U16, u16);
    result_scalar!(scalar_i32, I32, I32, i32);
    result_scalar!(scalar_u32, U32, U32, u32);
    result_scalar!(scalar_u64, U64, U64, u64);
    result_scalar!(scalar_bool, Bool, Bool, bool);

    pub(crate) fn scalar(&mut self, dtype: DType) -> Result<ScalarArg, DispatchError> {
        scalar_from_bytes(dtype, &self.read_word()?)
    }

    pub fn range(&mut self) -> Result<(u64, u64), DispatchError> {
        let packed = u64::from_le_bytes(result_word(&self.read_word()?)?);
        Ok((packed & u64::from(u32::MAX), packed >> 32))
    }

    pub fn opt_index(&mut self) -> Result<Option<u64>, DispatchError> {
        let index = self.scalar_u32()?;
        Ok(seismic_lang::program::types::decode_optional_index(index))
    }

    fn read_word(&mut self) -> Result<Vec<u8>, DispatchError> {
        self.outputs.next().expect("missing checked result leaf").read_word()
    }
}

fn result_word<const N: usize>(bytes: &[u8]) -> Result<[u8; N], DispatchError> {
    bytes.try_into().map_err(|_| {
        DispatchError::HostRead(format!("expected {N} result bytes, got {}", bytes.len()))
    })
}

fn scalar_from_bytes(dtype: DType, bytes: &[u8]) -> Result<ScalarArg, DispatchError> {
    Ok(match dtype {
        DType::F32 => ScalarArg::F32(f32::from_le_bytes(result_word(bytes)?)),
        DType::F16 | DType::BF16 => ScalarArg::U16(u16::from_le_bytes(result_word(bytes)?)),
        DType::I32 => ScalarArg::I32(i32::from_le_bytes(result_word(bytes)?)),
        DType::U32 => ScalarArg::U32(u32::from_le_bytes(result_word(bytes)?)),
        DType::U64 => ScalarArg::U64(u64::from_le_bytes(result_word(bytes)?)),
        DType::Bool => ScalarArg::Bool(match result_word::<1>(bytes)? {
            [0] => false,
            [1] => true,
            [other] => {
                return Err(DispatchError::HostRead(format!(
                    "invalid bool result {other}"
                )))
            }
        }),
    })
}

/// Typed and dynamic calls share completion, storage transfer and leaf order.
pub(crate) fn decode_results<R, E: From<DispatchError>>(
    pending: seismic_runtime::execution::PendingDispatch,
    decode: impl FnOnce(&mut ResultDecoder) -> Result<R, E>,
) -> Result<R, E> {
    let mut decoder = ResultDecoder {
        outputs: pending.wait_leaves()?.into_iter(),
    };
    let value = decode(&mut decoder)?;
    assert_eq!(decoder.outputs.len(), 0, "unconsumed checked result leaves");
    Ok(value)
}

/// Completion of work with caller-owned destinations. Only typed calls
/// transfer result storage through their checked decoder.
pub struct PendingDispatch(pub(crate) seismic_runtime::execution::PendingDispatch);

impl PendingDispatch {
    /// The exact typed and encoded selections retained in submission order.
    pub fn selections(&self) -> &[Arc<FormedCompiledKernel>] {
        self.0.selections()
    }

    pub fn is_completed(&self) -> Result<bool, DispatchError> {
        self.0.is_completed()
    }

    pub fn wait(self) -> Result<(), DispatchError> {
        self.0.wait()
    }
}

/// A submitted typed call. The runtime retains arguments, scratch and result
/// storage until device completion, including when this handle is dropped.
#[must_use]
pub struct PendingCall<R> {
    pending: seismic_runtime::execution::PendingDispatch,
    _marker: PhantomData<fn() -> R>,
}

impl<R: DecodeResults> PendingCall<R> {
    pub fn is_completed(&self) -> Result<bool, DispatchError> {
        self.pending.is_completed()
    }

    pub fn wait(self) -> Result<R, DispatchError> {
        decode_results(self.pending, R::decode)
    }
}

/// Return the exact physical view geometry (including any typed [`SlabLeaseId`])
/// of `tensor`.
pub fn tensor_geometry(tensor: &Tensor) -> ViewGeometryKey {
    seismic_runtime::execution::dispatch::tensor_geometry(&tensor.inner)
}

/// Record exact host bytes for a freshly host-uploaded metadata/index tensor
/// in its device's [`ValidatedIndexCache`] so `prepare_launch` discharges
/// obligations in CPU RAM with zero GPU->host `read_to_host()` syncs.
pub fn record_host_tensor_shadow(tensor: &Tensor, bytes: &[u8]) {
    seismic_runtime::execution::record_host_tensor_shadow(&tensor.inner, bytes);
}

/// Validate a host-owned `u32` index slice in CPU RAM and stamp a sealed
/// [`BufferCert`] in the tensor's device [`ValidatedIndexCache`].
pub fn certify_host_indices_u32(
    tensor: &Tensor,
    values: &[u32],
    bound: u64,
    absent_sentinel: Option<u64>,
) -> Result<BufferCert, DispatchError> {
    seismic_runtime::execution::certify_host_indices_u32(
        &tensor.inner,
        values,
        bound,
        absent_sentinel,
    )
}

/// Validate a host-owned packed `u64` `(start | (end << 32))` range slice in
/// CPU RAM and stamp a sealed [`BufferCert`] in the tensor's device
/// [`ValidatedIndexCache`].
pub fn certify_host_ranges_u64(
    tensor: &Tensor,
    packed: &[u64],
    bound: u64,
) -> Result<BufferCert, DispatchError> {
    seismic_runtime::execution::certify_host_ranges_u64(&tensor.inner, packed, bound)
}

/// Validate a host-owned packed `u64` `(start | (end << 32))` disjoint segment
/// slice in CPU RAM and stamp a sealed [`BufferCert`] in the tensor's device
/// [`ValidatedIndexCache`].
pub fn certify_host_segments_u64(
    tensor: &Tensor,
    packed: &[u64],
    bound: u64,
) -> Result<BufferCert, DispatchError> {
    seismic_runtime::execution::certify_host_segments_u64(&tensor.inner, packed, bound)
}

/// Project logical dimensions from primary physical view extents before
/// allocating graph storage. Dispatch still validates the actual planes.
pub fn resolve_entry_shapes(
    source: &str,
    entry: &str,
    bindings: &StagedBindings,
    precision: &PrecisionContract,
    shapes: &[(&str, &[u64])],
    dims: &[(&str, u64)],
) -> Result<StagedBindings, DispatchError> {
    EntryContract::new(source, entry, bindings, precision)?.resolve_shapes(shapes, dims)
}

impl Device {
    /// Prepare an explicitly declared shader using this entry's checked ABI.
    /// The shader body is opaque, so an overriding precision requirement
    /// cannot be certified.
    pub fn prepare_native_kernel<E: KernelEntry>(
        &self,
        spec: &E::Spec,
    ) -> Result<CompiledKernel<E>, CompilationError> {
        use seismic_lang::program::{check_module, parse_module};

        let backend = self.backend();
        let unsupported = |reason| CompilationError::UnsupportedTarget { backend, reason };
        let source = E::NATIVE_SOURCES
            .iter()
            .find_map(|&(target, source)| (target == backend).then_some(source))
            .ok_or_else(|| {
                unsupported(format!(
                    "{} has no native asset for {backend:?}",
                    E::ENTRY_NAME
                ))
            })?;
        if E::spec_precision(spec) != &PrecisionContract::default() {
            return Err(unsupported(
                "opaque native source cannot certify a precision override".into(),
            ));
        }
        let ast = parse_module(E::SOURCE_MODULE).map_err(CompilationError::Parse)?;
        let program = check_module(E::SOURCE_MODULE, &ast).map_err(CompilationError::Check)?;
        let formed = seismic_runtime::execution::native::form_for_device(
            &self.inner,
            &program,
            E::ENTRY_NAME,
            source,
            &E::encode_spec(spec),
        )?;
        Ok(CompiledKernel::from_formed(
            self.clone(),
            spec.clone(),
            Arc::new(formed),
        ))
    }

    /// Collect ordered kernel dispatches for one submission on this device.
    pub fn batch(&self) -> DispatchBatch {
        DispatchBatch {
            inner: seismic_runtime::execution::dispatch::DispatchBatch::new(&self.inner),
        }
    }

    /// Prepare a fixed, unranked exact-precision entry (such as weight-import
    /// `packing_bound`) outside ranked inference step graphs, floor claims,
    /// and measurement batches.
    ///
    /// Structurally rejects any non-[`PrecisionContract::Exact`] specialization.
    pub fn prepare_fixed_exact_kernel<E: KernelEntry>(
        &self,
        spec: &E::Spec,
    ) -> Result<FixedExactKernel<E>, CompilationError> {
        let precision = E::spec_precision(spec);
        seismic_runtime::execution::step_graph::builder::require_fixed_exact_precision(
            E::ENTRY_NAME,
            precision,
        )?;
        let bindings = E::encode_spec(spec);
        let contract = EntryContract::new(E::SOURCE_MODULE, E::ENTRY_NAME, &bindings, precision)?;
        let mut formed = std::collections::HashMap::new();
        if contract.is_static() {
            let kernel = seismic_runtime::execution::step_graph::builder::form_fixed_exact_entry(
                &self.inner,
                E::SOURCE_MODULE,
                E::ENTRY_NAME,
                &bindings,
                precision,
            )?;
            formed.insert(bindings.stable_digest(), Arc::new(kernel));
        }
        Ok(FixedExactKernel {
            device: self.clone(),
            spec: spec.clone(),
            contract,
            formed: std::sync::Mutex::new(formed),
        })
    }

    /// Check an entry using [`RowRegime::General`]. Dynamic optimization
    /// waits for the concrete arguments to establish the served dimensions.
    pub fn prepare_kernel<E: KernelEntry>(
        &self,
        spec: &E::Spec,
    ) -> Result<CompiledKernel<E>, CompilationError> {
        self.prepare_kernel_with_regime(spec, RowRegime::General)
    }

    /// Compare two direct implementations admitted together for this exact
    /// shape. The first is the ordinary selection for the specialized request.
    /// Selection alone conveys no ranking. The scheduler can provide absolute
    /// times or an order conditional on a shared unknown service rate.
    /// Both must pass the usual argument checks and output qualification.
    pub fn kernel_challenge<E: DirectEntry>(
        &self,
        spec: &E::Spec,
        regime: RowRegime,
        dimensions: &[(&str, u64)],
    ) -> Result<KernelChallenge<E>, CompilationError> {
        let bindings = seismic_runtime::api::specialize_dimensions(
            E::ENTRY_NAME, E::encode_spec(spec), dimensions,
        )?;
        let pair = seismic_runtime::execution::step_graph::builder::form_kernel_challenge(
            &self.inner,
            E::SOURCE_MODULE,
            E::ENTRY_NAME,
            &bindings,
            E::spec_precision(spec),
            regime,
        )?;
        Ok(pair.map_kernels(|formed| {
            CompiledKernel::from_formed(self.clone(), spec.clone(), Arc::new(formed))
        }))
    }

    /// Prepare this entry on the current opening. A regime constrains
    /// scheduling, but cannot supply unknown workload dimensions.
    pub fn prepare_kernel_with_regime<E: KernelEntry>(
        &self,
        spec: &E::Spec,
        regime: RowRegime,
    ) -> Result<CompiledKernel<E>, CompilationError> {
        let bindings = E::encode_spec(spec);
        let precision = E::spec_precision(spec);
        let contract = EntryContract::new(E::SOURCE_MODULE, E::ENTRY_NAME, &bindings, precision)?;
        if !contract.is_static() && !self.is_qualification() {
            return Ok(CompiledKernel {
                state: KernelState::Deferred {
                    device: self.clone(),
                    spec: spec.clone(),
                    contract: Box::new(contract),
                    regime,
                },
            });
        }
        let formed = self.form_entry(E::SOURCE_MODULE, E::ENTRY_NAME, &bindings, precision.clone(), regime)?;
        Ok(CompiledKernel::from_formed(self.clone(), spec.clone(), formed))
    }

    /// Resolve arguments without forming an executable or reserving storage.
    pub fn resolve_entry_bindings(
        &self,
        source: &str,
        entry: &str,
        bindings: &StagedBindings,
        precision: &PrecisionContract,
        args: &DispatchEncoder<'_>,
    ) -> Result<StagedBindings, DispatchError> {
        EntryContract::new(source, entry, bindings, precision)?.resolve(&self.inner, args.as_runtime())
    }

    /// Form a source entry with the same specialization and precision policy
    /// as a generated kernel on this opened device.
    pub fn form_entry(
        &self,
        source: &str,
        entry: &str,
        bindings: &StagedBindings,
        precision: PrecisionContract,
        regime: RowRegime,
    ) -> Result<Arc<FormedCompiledKernel>, CompilationError> {
        self.form_entry_with_history(source, entry, bindings, precision, regime, None)
    }

    pub fn form_entry_with_history(
        &self,
        source: &str,
        entry: &str,
        bindings: &StagedBindings,
        precision: PrecisionContract,
        regime: RowRegime,
        history_tokens: Option<&crate::measure::pricing::ObservedHistory>,
    ) -> Result<Arc<FormedCompiledKernel>, CompilationError> {
        self.form_entry_with_workload(source, entry, bindings, precision, regime, history_tokens, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn form_entry_with_workload(
        &self,
        source: &str,
        entry: &str,
        bindings: &StagedBindings,
        precision: PrecisionContract,
        regime: RowRegime,
        history_tokens: Option<&crate::measure::pricing::ObservedHistory>,
        scan_visits: Option<&crate::measure::pricing::RecurrentScanVisits>,
    ) -> Result<Arc<FormedCompiledKernel>, CompilationError> {
        seismic_runtime::execution::form_for_device_with_regime_and_workload(
            &self.inner, source, entry, bindings, precision, regime, history_tokens, scan_visits,
        ).map(Arc::new)
    }
}

/// A fixed comparison of two admitted executables with their original evidence.
pub type KernelChallenge<E> =
    seismic_runtime::execution::step_graph::builder::KernelChallenge<CompiledKernel<E>>;

/// One admitted executable and the prediction from the search that chose it.
pub type KernelCandidate<E> =
    seismic_runtime::execution::step_graph::builder::KernelCandidate<CompiledKernel<E>>;

/// An inspection artifact, a checked request awaiting arguments, or a
/// program already formed on one opening. A request never stores a winner.
pub struct CompiledKernel<E: KernelEntry> {
    state: KernelState<E>,
}

enum KernelState<E: KernelEntry> {
    Prepared(Arc<PreparedCompiledKernel>),
    Deferred {
        device: Device,
        spec: E::Spec,
        contract: Box<EntryContract>,
        regime: RowRegime,
    },
    Formed {
        device: Device,
        spec: E::Spec,
        program: Arc<FormedCompiledKernel>,
    },
}

impl<E: KernelEntry> CompiledKernel<E> {
    pub fn from_prepared(inner: Arc<PreparedCompiledKernel>) -> Self {
        Self {
            state: KernelState::Prepared(inner),
        }
    }

    fn from_formed(device: Device, spec: E::Spec, program: Arc<FormedCompiledKernel>) -> Self {
        Self {
            state: KernelState::Formed {
                device,
                spec,
                program,
            },
        }
    }

    pub fn bind_obligations(&self) -> &[BindObligation] {
        match &self.state {
            KernelState::Prepared(prepared) => prepared.bind_obligations(),
            KernelState::Deferred { contract, .. } => contract.bind_obligations(),
            KernelState::Formed { program, .. } => program.prepared().bind_obligations(),
        }
    }

    pub fn bindings(&self) -> &StagedBindings {
        match &self.state {
            KernelState::Prepared(prepared) => prepared.bindings(),
            KernelState::Deferred { contract, .. } => contract.bindings(),
            KernelState::Formed { program, .. } => program.prepared().bindings(),
        }
    }

    pub fn precision(&self) -> &PrecisionContract {
        match &self.state {
            KernelState::Prepared(prepared) => prepared.precision(),
            KernelState::Deferred { spec, .. } => E::spec_precision(spec),
            KernelState::Formed { program, .. } => program.prepared().precision(),
        }
    }

    /// Physical metadata only exists after lowering.
    pub fn prepared(&self) -> Option<&PreparedCompiledKernel> {
        match &self.state {
            KernelState::Prepared(prepared) => Some(prepared),
            KernelState::Deferred { .. } => None,
            KernelState::Formed { program, .. } => Some(program.prepared()),
        }
    }

    /// Only eager selection has a fixed program before binding.
    pub fn formed(&self) -> Option<&Arc<FormedCompiledKernel>> {
        match &self.state {
            KernelState::Prepared(_) | KernelState::Deferred { .. } => None,
            KernelState::Formed { program, .. } => Some(program),
        }
    }

    /// Select the executable for these arguments. Issue checks the concrete
    /// bindings against that executable again, including its opening.
    pub fn bind_encoded(
        &self,
        args: &DispatchEncoder<'_>,
    ) -> Result<Arc<FormedCompiledKernel>, DispatchError> {
        self.bind_encoded_with_history(args, None)
    }

    pub fn bind_encoded_with_history(
        &self,
        args: &DispatchEncoder<'_>,
        history_tokens: Option<&crate::measure::pricing::ObservedHistory>,
    ) -> Result<Arc<FormedCompiledKernel>, DispatchError> {
        self.bind_encoded_with_workload(args, history_tokens, None)
    }

    pub fn bind_encoded_with_workload(
        &self,
        args: &DispatchEncoder<'_>,
        history_tokens: Option<&crate::measure::pricing::ObservedHistory>,
        scan_visits: Option<&crate::measure::pricing::RecurrentScanVisits>,
    ) -> Result<Arc<FormedCompiledKernel>, DispatchError> {
        match &self.state {
            KernelState::Prepared(_) => Err(DispatchError::NotFormed),
            KernelState::Formed { program, .. } => Ok(Arc::clone(program)),
            KernelState::Deferred { device, spec, contract, regime } => {
                let bindings = contract.resolve(&device.inner, args.as_runtime())?;
                Ok(device.form_entry_with_workload(
                    E::SOURCE_MODULE,
                    E::ENTRY_NAME,
                    &bindings,
                    E::spec_precision(spec).clone(),
                    *regime,
                    history_tokens,
                    scan_visits,
                )?)
            }
        }
    }

    /// Consume the argument aggregate, including any owned tensors, and
    /// allocate the result leaves from the caller's device budget.
    pub fn enqueue_call(
        &self,
        charges: &crate::Charges,
        args: E::Args<'_>,
    ) -> Result<PendingCall<E::Results>, DispatchError>
    where
        E::Results: DecodeResults,
    {
        self.enqueue_call_with_dims(charges, args, &[])
    }

    pub fn enqueue_call_with_dims(
        &self,
        charges: &crate::Charges,
        args: E::Args<'_>,
        dims: &[(&'static str, u64)],
    ) -> Result<PendingCall<E::Results>, DispatchError>
    where
        E::Results: DecodeResults,
    {
        let (device, formed, encoded) = self.encode(&args, None, dims)?;
        let pending = seismic_runtime::execution::dispatch::enqueue_selected(
            &device.inner, formed, encoded.as_runtime(), Some(charges.inner()),
        )?;
        Ok(PendingCall {
            pending,
            _marker: PhantomData,
        })
    }

    pub fn call(
        &self,
        charges: &crate::Charges,
        args: E::Args<'_>,
    ) -> Result<E::Results, DispatchError>
    where
        E::Results: DecodeResults,
    {
        self.enqueue_call(charges, args)?.wait()
    }

    /// Validate optional ports, encode the invocation and select its executable.
    pub fn encode<'a>(
        &self,
        args: &'a E::Args<'_>,
        outputs: Option<&'a E::OutputArgs<'_>>,
        dims: &[(&'static str, u64)],
    ) -> Result<(&Device, Arc<FormedCompiledKernel>, DispatchEncoder<'a>), DispatchError> {
        let (device, spec) = match &self.state {
            KernelState::Prepared(_) => return Err(DispatchError::NotFormed),
            KernelState::Deferred { device, spec, .. }
            | KernelState::Formed { device, spec, .. } => (device, spec),
        };
        let encoded = encode_invocation::<E>(spec, args, outputs, dims)?;
        let formed = self.bind_encoded(&encoded)?;
        Ok((device, formed, encoded))
    }
}

fn encode_invocation<'a, E: KernelEntry>(
    spec: &E::Spec,
    args: &'a E::Args<'_>,
    outputs: Option<&'a E::OutputArgs<'_>>,
    dims: &[(&'static str, u64)],
) -> Result<DispatchEncoder<'a>, DispatchError> {
    if let Err(mismatch) = E::validate_optional_ports(spec, args) {
        return Err(DispatchError::OptionalPortMismatch {
            port: mismatch.port,
            spec_present: mismatch.spec_present,
            arg_present: mismatch.arg_present,
        });
    }
    let mut encoded = E::bind_args(args, outputs);
    for &(name, value) in dims {
        encoded.push_dim(name, value);
    }
    Ok(encoded)
}

/// A fixed, unranked exact-precision kernel outside ranked inference step
/// graphs, floor claims, and measurements (e.g. one-time weight-import
/// `packing_bound`).
///
/// Structurally distinct from [`CompiledKernel`] and [`MeasurementKernel`], so
/// it cannot enter `StepGraph`, `MeasurementBatch`, or `kernel_challenge`.
pub struct FixedExactKernel<E: KernelEntry> {
    device: Device,
    spec: E::Spec,
    contract: EntryContract,
    formed: std::sync::Mutex<std::collections::HashMap<[u8; 32], Arc<FormedCompiledKernel>>>,
}

impl<E: KernelEntry> FixedExactKernel<E> {
    /// Validate optional ports, encode the invocation, and form or reuse the
    /// fixed unranked exact executable for the concrete argument shapes.
    pub fn encode<'a>(
        &self,
        args: &'a E::Args<'_>,
        outputs: Option<&'a E::OutputArgs<'_>>,
        dims: &[(&'static str, u64)],
    ) -> Result<(&Device, Arc<FormedCompiledKernel>, DispatchEncoder<'a>), DispatchError> {
        let encoded = encode_invocation::<E>(&self.spec, args, outputs, dims)?;
        let bindings = self.contract.resolve(&self.device.inner, encoded.as_runtime())?;
        let key = bindings.stable_digest();
        let cached = {
            let cache = self
                .formed
                .lock()
                .expect("fixed exact kernel cache poisoned");
            cache.get(&key).cloned()
        };
        let formed = match cached {
            Some(hit) => hit,
            None => {
                let built = Arc::new(
                    seismic_runtime::execution::step_graph::builder::form_fixed_exact_entry(
                        &self.device.inner,
                        E::SOURCE_MODULE,
                        E::ENTRY_NAME,
                        &bindings,
                        E::spec_precision(&self.spec),
                    )?,
                );
                let mut cache = self
                    .formed
                    .lock()
                    .expect("fixed exact kernel cache poisoned");
                Arc::clone(cache.entry(key).or_insert(built))
            }
        };
        Ok((&self.device, formed, encoded))
    }
}

impl<E: DirectEntry> FixedExactKernel<E> {
    /// Execute this fixed unranked exact kernel synchronously on the opened
    /// device for in-place entries (`OutputArgs: Default`).
    pub fn dispatch_in_place(&self, args: &E::Args<'_>) -> Result<(), DispatchError>
    where
        for<'a> E::OutputArgs<'a>: Default,
    {
        let outputs = E::OutputArgs::default();
        let (device, formed, encoded) = self.encode(args, Some(&outputs), &[])?;
        seismic_runtime::execution::dispatch::enqueue_selected(
            &device.inner,
            formed,
            encoded.as_runtime(),
            None,
        )?
        .wait()
    }
}

/// Concrete dispatch context for standing measurement formation: the active
/// batch row count (mapping `RowRegime` to `RegionDispatchRegime`) and any
/// observed KV-cache history depth for attention Split-KV selection.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MeasurementContext {
    /// Concrete active row count for `Decode` / `Verify` / `Prefill`
    /// (`RegionDispatchRegime::{Decode,Verify,Prefill} { batch_m }`).
    pub batch_m: Option<u32>,
    /// Observed attention KV-cache history traversal depth, supplying
    /// `ComposedSearchContext::history_tokens` so long-context attention
    /// measurements select Split-KV rather than compiling blind.
    pub history_tokens: Option<crate::measure::pricing::ObservedHistory>,
}

impl MeasurementContext {
    pub const fn new(
        batch_m: Option<u32>,
        history_tokens: Option<crate::measure::pricing::ObservedHistory>,
    ) -> Self {
        Self { batch_m, history_tokens }
    }

    pub const fn for_rows(batch_m: u32) -> Self {
        Self { batch_m: Some(batch_m), history_tokens: None }
    }

    pub fn for_attention(batch_m: u32, depth: u32) -> Self {
        Self {
            batch_m: Some(batch_m),
            history_tokens: Some(crate::measure::pricing::ObservedHistory::from(depth)),
        }
    }
}

/// A checked standing workload. Every distinct concrete binding and dispatch
/// context selects its own implementation, shared only within this measurement
/// on this device.
pub struct MeasurementKernel<E: KernelEntry> {
    device: Device,
    spec: E::Spec,
    contract: EntryContract,
    regime: RowRegime,
    default_context: MeasurementContext,
    selected: std::sync::Mutex<std::collections::HashMap<
        ([u8; 32], MeasurementContext),
        Arc<seismic_runtime::execution::step_graph::builder::MeasuredEntry>,
    >>,
}

impl<E: KernelEntry> MeasurementKernel<E> {
    /// Default dispatch context configured when this measurement kernel was
    /// prepared.
    pub fn default_context(&self) -> &MeasurementContext {
        &self.default_context
    }

    /// Resolve `shapes` and `dims` through this entry's contract and eagerly
    /// form and cache the selected measurement executable for `context`
    /// (defaulting to [`Self::default_context`]). Safe to invoke concurrently
    /// across worker threads without allocating GPU operand tensors.
    pub fn warm_shapes(
        &self,
        shapes: &[(&str, &[u64])],
        dims: &[(&str, u64)],
        context: Option<MeasurementContext>,
    ) -> Result<(), DispatchError> {
        let bindings = self.contract.resolve_shapes(shapes, dims)?;
        let context = context.unwrap_or_else(|| self.default_context.clone());
        self.resolve_entry(&bindings, context)?;
        Ok(())
    }

    fn resolve_entry(
        &self,
        bindings: &StagedBindings,
        context: MeasurementContext,
    ) -> Result<Arc<seismic_runtime::execution::step_graph::builder::MeasuredEntry>, CompilationError> {
        let key = (bindings.stable_digest(), context);
        {
            let selected = self.selected.lock().expect("measurement selection cache poisoned");
            if let Some(hit) = selected.get(&key) {
                return Ok(Arc::clone(hit));
            }
        }
        // Form outside the selection lock so parallel `warm_shapes` calls for
        // distinct shapes/contexts on the same kernel run concurrently.
        let entry = Arc::new(
            seismic_runtime::execution::step_graph::builder::form_measurement_entry(
                &self.device.inner,
                E::SOURCE_MODULE,
                E::ENTRY_NAME,
                bindings,
                E::spec_precision(&self.spec),
                self.regime,
                key.1.batch_m,
                key.1.history_tokens.as_ref(),
            )?,
        );
        let mut selected = self.selected.lock().expect("measurement selection cache poisoned");
        Ok(Arc::clone(selected.entry(key).or_insert(entry)))
    }
}

impl Device {
    pub fn prepare_measurement_kernel<E: KernelEntry>(
        &self,
        spec: &E::Spec,
        regime: RowRegime,
    ) -> Result<MeasurementKernel<E>, CompilationError> {
        self.prepare_measurement_kernel_with_context(spec, regime, MeasurementContext::default())
    }

    pub fn prepare_measurement_kernel_with_context<E: KernelEntry>(
        &self,
        spec: &E::Spec,
        regime: RowRegime,
        default_context: MeasurementContext,
    ) -> Result<MeasurementKernel<E>, CompilationError> {
        if self.is_qualification() {
            return Err(CompilationError::UnsupportedTarget {
                backend: self.backend(),
                reason: "numerical qualification cannot host a measurement".into(),
            });
        }
        let contract = EntryContract::new(
            E::SOURCE_MODULE, E::ENTRY_NAME, &E::encode_spec(spec), E::spec_precision(spec),
        )?;
        Ok(MeasurementKernel {
            device: self.clone(),
            spec: spec.clone(),
            contract,
            regime,
            default_context,
            selected: Default::default(),
        })
    }

    pub fn measurement_batch(&self) -> MeasurementBatch {
        MeasurementBatch {
            inner: seismic_runtime::execution::dispatch::MeasurementBatch::new(&self.inner),
        }
    }
}

/// A repeatable workload, never a general dispatch handle.
pub struct MeasurementBatch {
    inner: seismic_runtime::execution::dispatch::MeasurementBatch,
}

impl MeasurementBatch {
    pub fn launches(&self) -> impl Iterator<Item = &PreparedKernelLaunch> {
        self.inner.launches()
    }

    pub fn enqueue<E: DirectEntry>(
        &mut self,
        kernel: &MeasurementKernel<E>,
        args: &E::Args<'_>,
        outputs: &E::OutputArgs<'_>,
    ) -> Result<(), DispatchError> {
        let encoded = encode_invocation::<E>(&kernel.spec, args, Some(outputs), &[])?;
        self.enqueue_encoded(kernel, &encoded)
    }

    pub fn enqueue_encoded<E: KernelEntry>(
        &mut self,
        kernel: &MeasurementKernel<E>,
        args: &DispatchEncoder<'_>,
    ) -> Result<(), DispatchError> {
        self.enqueue_encoded_with_context(kernel, args, kernel.default_context.clone())
    }

    pub fn enqueue_encoded_with_context<E: KernelEntry>(
        &mut self,
        kernel: &MeasurementKernel<E>,
        args: &DispatchEncoder<'_>,
        context: MeasurementContext,
    ) -> Result<(), DispatchError> {
        let bindings = kernel.contract.resolve(&kernel.device.inner, args.as_runtime())?;
        let entry = kernel.resolve_entry(&bindings, context)?;
        self.inner.enqueue(&entry, args.as_runtime())
    }

    pub fn into_measurement(
        self,
        charges: &crate::Charges,
        timing: crate::GraphTiming,
        calls_per_pass: usize,
    ) -> Result<crate::Point, crate::CallError> {
        let replay = self.inner.into_replay(charges.inner()).map_err(crate::point::dispatch_error)?;
        crate::Point::from_replay(replay, charges, timing, calls_per_pass)
    }
}

/// A batch retains the prepared launches and their storage. Borrowed arguments
/// can be released after each enqueue. Submission consumes the batch.
#[must_use = "a dispatch batch does not run until submitted"]
pub struct DispatchBatch {
    inner: seismic_runtime::execution::dispatch::DispatchBatch,
}

impl DispatchBatch {
    /// Insert a timeline wait or signal at the current call boundary.
    /// Submission retires the prefix before the operation. A closed gate
    /// blocks the submitting thread until another host handle signals or drops.
    pub fn timeline(&mut self, operation: crate::timeline::TimelineOperation) -> Result<(), DispatchError> {
        self.inner.timeline(operation)
    }

    /// Resolved launch geometry in issue order, before any device submission.
    pub fn launches(&self) -> impl Iterator<Item = &PreparedKernelLaunch> {
        self.inner.launches()
    }

    pub fn enqueue<E: DirectEntry>(
        &mut self,
        kernel: &CompiledKernel<E>,
        args: &E::Args<'_>,
        outputs: &E::OutputArgs<'_>,
    ) -> Result<(), DispatchError> {
        let (_, formed, encoded) = kernel.encode(args, Some(outputs), &[])?;
        self.enqueue_encoded(&formed, &encoded)
    }

    /// Bind an explicitly encoded call, including multi-plane tensor storage.
    pub fn enqueue_encoded(
        &mut self,
        formed: &Arc<FormedCompiledKernel>,
        args: &DispatchEncoder<'_>,
    ) -> Result<(), DispatchError> {
        self.inner.enqueue(formed, args.as_runtime())
    }

    /// Retain this batch as a repeatable measured workload. The count
    /// normalizes the time of a complete pass over the bound calls.
    pub fn into_measurement(
        self,
        charges: &crate::Charges,
        timing: crate::GraphTiming,
        calls_per_pass: usize,
    ) -> Result<crate::Point, crate::CallError> {
        crate::Point::new(self.inner, charges, timing, calls_per_pass)
    }

    /// Submit the prepared launches in order to the compute queue.
    pub fn submit(self) -> Result<PendingDispatch, DispatchError> {
        self.inner.submit().map(PendingDispatch)
    }

    /// Charge launch scratch to the caller's ledger.
    pub fn submit_with_charges(
        self,
        charges: &crate::Charges,
    ) -> Result<PendingDispatch, DispatchError> {
        self.inner.submit_with_charges(charges.inner()).map(PendingDispatch)
    }

    /// Submit on the fill queue after the optional transfer dependency.
    /// The returned signal orders consumers without a host wait.
    pub fn submit_on_fill(
        self,
        charges: &crate::Charges,
        wait: Option<&crate::TransferSync>,
    ) -> Result<(PendingDispatch, crate::TransferSync), DispatchError> {
        let (dispatch, inner) = self
            .inner
            .submit_on_fill(charges.inner(), wait.map(|sync| &sync.inner))?;
        Ok((PendingDispatch(dispatch), crate::TransferSync { inner }))
    }
}

impl<E: DirectEntry> CompiledKernel<E> {
    /// Enqueue this prepared kernel onto the opened device, discharging all
    /// [`BindObligation`]s via the device-scoped [`ValidatedIndexCache`] and
    /// returning a [`PendingDispatch`] handle retaining execution hazard pins.
    pub fn enqueue(
        &self,
        args: &E::Args<'_>,
        outputs: &E::OutputArgs<'_>,
    ) -> Result<PendingDispatch, DispatchError> {
        self.enqueue_with_dims(args, outputs, &[])
    }

    /// Enqueue this prepared kernel onto the opened device with explicit
    /// logical dimension bindings (e.g. `V`, `R`, `TR`, `TB`, `U`).
    pub fn enqueue_with_dims(
        &self,
        args: &E::Args<'_>,
        outputs: &E::OutputArgs<'_>,
        dims: &[(&'static str, u64)],
    ) -> Result<PendingDispatch, DispatchError> {
        let (device, formed, encoded) = self.encode(args, Some(outputs), dims)?;
        seismic_runtime::execution::dispatch::enqueue_selected(&device.inner, formed, encoded.as_runtime(), None)
            .map(PendingDispatch)
    }

    /// Execute this prepared kernel synchronously on the opened device.
    pub fn dispatch(
        &self,
        args: &E::Args<'_>,
        outputs: &E::OutputArgs<'_>,
    ) -> Result<(), DispatchError> {
        self.enqueue(args, outputs)?.wait()
    }

    /// Execute this prepared kernel synchronously on the opened device with
    /// explicit logical dimension bindings.
    pub fn dispatch_with_dims(
        &self,
        args: &E::Args<'_>,
        outputs: &E::OutputArgs<'_>,
        dims: &[(&'static str, u64)],
    ) -> Result<(), DispatchError> {
        self.enqueue_with_dims(args, outputs, dims)?.wait()
    }

    /// Convenience wrapper around [`Self::dispatch`] for in-place entries whose
    /// `OutputArgs` has no tensor results (`OutputArgs: Default`).
    pub fn dispatch_in_place(&self, args: &E::Args<'_>) -> Result<(), DispatchError>
    where
        for<'a> E::OutputArgs<'a>: Default,
    {
        let outputs = E::OutputArgs::default();
        self.dispatch(args, &outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BackendName, Charges, Devices, Element, PrecisionContract, Tensor};

    #[test]
    fn scalar_result_words_preserve_precision_and_reject_invalid_layouts() {
        for dtype in [DType::F16, DType::BF16] {
            assert!(matches!(
                scalar_from_bytes(dtype, &[0x01, 0xff]),
                Ok(ScalarArg::U16(0xff01))
            ));
        }
        let nan = 0x7fc0_0011u32;
        assert!(
            matches!(scalar_from_bytes(DType::F32, &nan.to_le_bytes()), Ok(ScalarArg::F32(x)) if x.to_bits() == nan)
        );
        assert!(matches!(
            scalar_from_bytes(DType::U64, &u64::MAX.to_le_bytes()),
            Ok(ScalarArg::U64(u64::MAX))
        ));
        assert!(matches!(
            scalar_from_bytes(DType::Bool, &[1]),
            Ok(ScalarArg::Bool(true))
        ));
        assert!(scalar_from_bytes(DType::Bool, &[2]).is_err());
        assert!(scalar_from_bytes(DType::U64, &[1, 2, 3, 4]).is_err());
    }

    /// Real `computations/residual.seismic::post_norm_residual` binding matching
    /// `seismic-build::bindings` output, with embedded source module.
    mod post_norm_residual {
        use super::*;

        pub const SOURCE_MODULE: &str =
            include_str!("../../../engine/kernels/computations/residual.seismic");

        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        pub struct Spec {
            pub nw: Element,
            pub precision: PrecisionContract,
        }

        pub struct Args<'a> {
            pub residual: &'a Tensor,
            pub projected: &'a Tensor,
            pub norm: &'a Tensor,
            pub out_rows: CertifiedTensor<'a>,
            pub eps: f32,
            pub scale: f32,
            pub out: &'a mut Tensor,
        }

        pub struct Results {}

        #[derive(Default)]
        pub struct OutputArgs<'a> {
            pub _marker: core::marker::PhantomData<&'a ()>,
        }

        pub struct Entry;

        impl DirectEntry for Entry {}

        unsafe impl KernelEntry for Entry {
            type Spec = Spec;
            type Args<'a> = Args<'a>;
            type Results = Results;
            type OutputArgs<'a> = OutputArgs<'a>;

            const NAME: &'static str = "post_norm_residual";
            const ENTRY_NAME: &'static str = "post_norm_residual";
            const SOURCE_MODULE: &'static str = SOURCE_MODULE;

            fn encode_spec(spec: &Self::Spec) -> StagedBindings {
                let mut bindings = StagedBindings::default();
                bindings.reprs.insert("NW".to_owned(), spec.nw.id());
                bindings
            }

            fn spec_precision(spec: &Self::Spec) -> &PrecisionContract {
                &spec.precision
            }

            fn validate_optional_ports(
                _spec: &Self::Spec,
                _args: &Self::Args<'_>,
            ) -> Result<(), OptionalPortMismatch> {
                Ok(())
            }

            fn bind_args<'a>(
                args: &'a Self::Args<'_>,
                _outputs: Option<&'a Self::OutputArgs<'_>>,
            ) -> DispatchEncoder<'a> {
                let mut encoded = DispatchEncoder::with_capacity(7, 0);
                encoded.push_tensor("residual", args.residual, false);
                encoded.push_tensor("projected", args.projected, false);
                encoded.push_tensor("norm", args.norm, false);
                encoded.push_certified_tensor("out_rows", &args.out_rows);
                encoded.push_scalar_f32("eps", args.eps);
                encoded.push_scalar_f32("scale", args.scale);
                encoded.push_tensor("out", &*args.out, true);
                encoded
            }
        }
    }

    #[test]
    fn entry_shape_projection_scopes_each_workload_and_checks_assertions() {
        use post_norm_residual::{Entry, Spec};
        let spec = Spec { nw: Element::f32(), precision: PrecisionContract::Exact };
        let bindings = Entry::encode_spec(&spec);
        let project = |m, o, dims: &[(&str, u64)]| {
            resolve_entry_shapes(
                Entry::SOURCE_MODULE, Entry::ENTRY_NAME, &bindings, &spec.precision,
                &[
                    ("residual", &[m, 8]), ("projected", &[o, 8]), ("norm", &[8]),
                    ("out_rows", &[o]), ("out", &[o, 8]),
                ],
                dims,
            )
        };
        let first = project(4, 2, &[]).unwrap();
        assert_eq!(first.known_dims["M"], 4);
        assert_eq!(first.known_dims["O"], 2);
        assert_eq!(first.known_dims["D"], 8);
        assert_eq!(project(9, 0, &[]).unwrap().known_dims["O"], 0);
        assert!(matches!(
            project(4, 2, &[("M", 5)]),
            Err(DispatchError::DimensionMismatch { expected: 4, actual: 5, .. })
        ));
        assert!(project(4, 2, &[("missing", 4)]).is_err());
        assert_eq!(first.known_dims, project(4, 2, &[("M", 4)]).unwrap().known_dims);
        assert!(bindings.known_dims.is_empty());
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn u32_bytes(vals: &[u32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn read_f32(t: &Tensor) -> Vec<f32> {
        t.read_to_host()
            .expect("read f32 tensor to host")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn device_prepare_kernel_and_dispatch_executes_real_computations_post_norm_residual_on_cpu() {
        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = Charges::tally(&device);

        let f32_el = Element::f32();
        let u32_el = Element::u32();

        let spec = post_norm_residual::Spec {
            nw: f32_el,
            precision: PrecisionContract::Exact,
        };
        let kernel = device
            .prepare_kernel::<post_norm_residual::Entry>(&spec)
            .expect("prepare the post_norm_residual contract on CPU");
        assert!(kernel.prepared().is_none());
        assert!(
            !kernel.bind_obligations().is_empty(),
            "post_norm_residual must carry IndexBounds BindObligation for out_rows: &[O] Index<M>"
        );

        // Independent requests expose the same obligations before selection.
        let repeated = device
            .prepare_kernel::<post_norm_residual::Entry>(&spec)
            .expect("repeated preparation must succeed");
        assert_eq!(kernel.bind_obligations(), repeated.bind_obligations());

        // M = 3 residual rows, O = 2 output rows, D = 8 columns.
        let (m, o, d) = (3usize, 2usize, 8usize);
        let residual_data: Vec<f32> = (0..m * d).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let projected_data: Vec<f32> = (0..o * d).map(|i| ((i % 5) as f32) * 0.5 + 0.5).collect();
        let norm_data: Vec<f32> = (0..d).map(|c| 0.75 + (c as f32) * 0.1).collect();
        let out_rows_data: Vec<u32> = vec![2, 0];
        let eps = 1.0e-5f32;
        let scale = 1.25f32;

        let residual = Tensor::from_host(
            &charges,
            f32_el,
            &[m as u64, d as u64],
            &f32_bytes(&residual_data),
        )
        .expect("residual tensor");
        let projected = Tensor::from_host(
            &charges,
            f32_el,
            &[o as u64, d as u64],
            &f32_bytes(&projected_data),
        )
        .expect("projected tensor");
        let norm =
            Tensor::from_host(&charges, f32_el, &[d as u64], &f32_bytes(&norm_data)).expect("norm");
        let out_rows = Tensor::from_host(&charges, u32_el, &[o as u64], &u32_bytes(&out_rows_data))
            .expect("out_rows");
        let mut out = Tensor::from_host(
            &charges,
            f32_el,
            &[o as u64, d as u64],
            &f32_bytes(&vec![0.0f32; o * d]),
        )
        .expect("out tensor");

        kernel
            .dispatch_in_place(&post_norm_residual::Args {
                residual: &residual,
                projected: &projected,
                norm: &norm,
                out_rows: CertifiedTensor::host(&out_rows),
                eps,
                scale,
                out: &mut out,
            })
            .expect("post_norm_residual dispatch must succeed on CPU");

        let actual = read_f32(&out);
        for row in 0..o {
            let sq: f32 = (0..d)
                .map(|col| {
                    let p = projected_data[row * d + col];
                    p * p
                })
                .sum();
            let inv = 1.0f32 / (sq / (d as f32) + eps).sqrt();
            let src_row = out_rows_data[row] as usize;
            for col in 0..d {
                let expected = (residual_data[src_row * d + col]
                    + projected_data[row * d + col] * inv * norm_data[col])
                    * scale;
                let got = actual[row * d + col];
                let diff = (got - expected).abs();
                assert!(
                    diff <= 1.0e-5,
                    "row={row} col={col}: got {got}, expected {expected} (diff={diff})"
                );
            }
        }

        // Verify fail-closed BindObligation enforcement: out_rows = [2, 5] with M = 3 MUST fail!
        let bad_rows =
            Tensor::from_host(&charges, u32_el, &[o as u64], &u32_bytes(&[2, 5])).expect("bad");
        let err = kernel
            .dispatch_in_place(&post_norm_residual::Args {
                residual: &residual,
                projected: &projected,
                norm: &norm,
                out_rows: CertifiedTensor::host(&bad_rows),
                eps,
                scale,
                out: &mut out,
            })
            .expect_err(
                "out-of-bounds Index<M> must be rejected by ValidatedIndexCache before execution",
            );
        assert!(
            matches!(
                err,
                DispatchError::CertValidation {
                    ref entry,
                    ref param,
                    error: CertValidationError::IndexOutOfBounds {
                        index: 1,
                        value: 5,
                        bound: 3,
                    }
                } if entry == "post_norm_residual" && param == "out_rows"
            ),
            "expected CertValidation(post_norm_residual, out_rows, IndexOutOfBounds {{ index: 1, value: 5, bound: 3 }}), got {err:?}"
        );
    }

    #[test]
    fn element_named_resolves_affine_k8_and_v4_and_encodes_kv_planes() {
        let k8 = Element::named("AffineK8").expect("Element::named(\"AffineK8\") must resolve");
        let v4 = Element::named("AffineV4").expect("Element::named(\"AffineV4\") must resolve");
        assert_ne!(k8, v4);
        assert_eq!(k8.name(), "AffineK8");
        assert_eq!(v4.name(), "AffineV4");

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = Charges::tally(&device);
        let codes = Tensor::zeros(&charges, Element::u32(), &[2, 2, 16]).expect("codes");
        let coeffs = Tensor::zeros(&charges, Element::f16(), &[2, 2, 4]).expect("coeffs");

        let mut enc = DispatchEncoder::with_capacity(2, 0);
        enc.push_kv_planes("history_k", &codes, &coeffs, true);
        enc.push_opt_kv_planes("history_v", None, true);
        let rt = enc.into_runtime();
        assert_eq!(rt.params.len(), 2);
        assert!(matches!(
            rt.params[0],
            ("history_k", BoundArg::MultiPlaneTensor { ref planes, mutable: true })
            if planes.len() == 2
        ));
        assert!(matches!(rt.params[1], ("history_v", BoundArg::Absent)));
    }

    #[test]
    fn prepare_fixed_exact_kernel_rejects_non_exact_precision_and_dispatches_exact_on_cpu() {
        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        assert!(!device.is_qualification());

        // Negative control: non-Exact precision contract MUST be rejected at prepare time.
        let non_exact = post_norm_residual::Spec {
            nw: Element::f32(),
            precision: PrecisionContract::relative_rms(0.01).expect("valid relative_rms"),
        };
        let err = match device.prepare_fixed_exact_kernel::<post_norm_residual::Entry>(&non_exact) {
            Ok(_) => panic!("prepare_fixed_exact_kernel must reject non-Exact PrecisionContract"),
            Err(err) => err,
        };
        assert!(
            matches!(err, CompilationError::Schedule(_))
                && err.to_string().contains("PrecisionContract::Exact"),
            "expected Schedule(InvalidOption) naming PrecisionContract::Exact, got {err:?}"
        );

        // Positive control: Exact contract prepares and dispatches on an Optimize CPU device
        // without creating qualification log entries.
        let exact = post_norm_residual::Spec {
            nw: Element::f32(),
            precision: PrecisionContract::Exact,
        };
        let fixed = device
            .prepare_fixed_exact_kernel::<post_norm_residual::Entry>(&exact)
            .expect("Exact fixed kernel must prepare on Optimize CPU device");

        let charges = Charges::tally(&device);
        let (m, o, d) = (2usize, 1usize, 4usize);
        let residual_data = vec![1.0f32; m * d];
        let projected_data = vec![2.0f32; o * d];
        let norm_data = vec![1.0f32; d];
        let out_rows_data = vec![0u32];

        let residual = Tensor::from_host(
            &charges,
            Element::f32(),
            &[m as u64, d as u64],
            &f32_bytes(&residual_data),
        )
        .unwrap();
        let projected = Tensor::from_host(
            &charges,
            Element::f32(),
            &[o as u64, d as u64],
            &f32_bytes(&projected_data),
        )
        .unwrap();
        let norm = Tensor::from_host(&charges, Element::f32(), &[d as u64], &f32_bytes(&norm_data))
            .unwrap();
        let out_rows =
            Tensor::from_host(&charges, Element::u32(), &[o as u64], &u32_bytes(&out_rows_data))
                .unwrap();
        let mut out = Tensor::zeros(&charges, Element::f32(), &[o as u64, d as u64]).unwrap();

        fixed
            .dispatch_in_place(&post_norm_residual::Args {
                residual: &residual,
                projected: &projected,
                norm: &norm,
                out_rows: CertifiedTensor::host(&out_rows),
                eps: 0.0,
                scale: 1.0,
                out: &mut out,
            })
            .expect("fixed exact kernel dispatch must succeed");
        let actual = read_f32(&out);
        for &val in &actual {
            assert!((val - 2.0).abs() <= 1.0e-5, "expected 2.0, got {val}");
        }
        assert!(device.qualification_receipt().is_none());
    }
}
