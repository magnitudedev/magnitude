//! Safe, language-neutral calls to entries discovered after the host was compiled.
//! Signature trees are projections of checked source; execution uses the typed API's runtime.
use super::*;
pub use seismic_lang::entry::TensorAccess;
pub use seismic_lang::program::{ElementSummary, SignatureType};
use seismic_lang::program::StagedBindings;
use seismic_runtime::execution::{
    self, BoundArg, DispatchArgs, DispatchError, FormedCompiledKernel, ScalarArg,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Mutex, OnceLock, Weak,
};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Error {
    pub kind: &'static str,
    pub message: String,
}
impl Error {
    pub fn new(kind: &'static str, message: impl ToString) -> Self {
        Self {
            kind,
            message: message.to_string(),
        }
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.message.fmt(f)
    }
}
impl std::error::Error for Error {}
impl From<TensorError> for Error {
    fn from(e: TensorError) -> Self {
        Self::new("TensorError", e)
    }
}
impl From<ExecutionError> for Error {
    fn from(e: ExecutionError) -> Self {
        Self::new("ExecutionError", e)
    }
}
impl From<DispatchError> for Error {
    fn from(error: DispatchError) -> Self {
        match error {
            DispatchError::Execution(e) => e.into(),
            DispatchError::HostRead(message) => Self::new("OutputError", message),
            e @ DispatchError::ResultAllocation { .. } => Self::new("OutputError", e),
            e => Self::new("InvocationError", e),
        }
    }
}
impl From<seismic_lang::source::LoadError> for Error {
    fn from(e: seismic_lang::source::LoadError) -> Self {
        let kind = match &e {
            seismic_lang::source::LoadError::Io(_) => "OSError",
            seismic_lang::source::LoadError::Source(_) => "SourceError",
            _ => "ValueError",
        };
        Self::new(kind, e)
    }
}
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

mod source;
pub use source::{Function, Module};

impl Function {
    fn bindings(&self, elements: &BTreeMap<String, Element>) -> Result<StagedBindings, Error> {
        if elements.len() != self.elements().len()
            || !self
                .elements()
                .iter()
                .all(|name| elements.contains_key(name))
        {
            return Err(Error::new(
                "ValueError",
                format!(
                    "{} requires exactly these element bindings: {:?}",
                    self.name(),
                    self.elements()
                ),
            ));
        }
        Ok(StagedBindings {
            reprs: elements
                .iter()
                .map(|(name, e)| (name.clone(), e.id()))
                .collect(),
            // Dynamic signatures expose optional views as present inputs.
            optional_ports: self
                .entry()
                .optional_ports()
                .iter()
                .cloned()
                .map(|n| (n, true))
                .collect(),
            ..StagedBindings::default()
        })
    }

    /// Prepare using the host policy. An unconstrained caller gives the compiler
    /// discretion to choose its default. A bounded host policy has additional
    /// obligations that a relative RMS ceiling alone cannot establish.
    pub fn prepare(
        &self,
        charges: &super::Charges,
        elements: BTreeMap<String, Element>,
        policy: PrecisionPolicy,
        scope: Option<&Scope>,
    ) -> Result<Kernel, Error> {
        self.validate_policy(&policy)?;
        let precision = if policy.is_exact() {
            PrecisionContract::Exact
        } else if matches!(policy, PrecisionPolicy::Unconstrained) {
            PrecisionContract::default()
        } else {
            return Err(Error::new(
                "PreparationError",
                "bounded host policy requires a numerical certificate for each output",
            ));
        };
        self.prepare_with_contract(charges, elements, precision, scope)
    }

    /// Compile and form using the same precision contract as a typed entry.
    pub fn prepare_with_contract(
        &self,
        charges: &super::Charges,
        elements: BTreeMap<String, Element>,
        precision: PrecisionContract,
        scope: Option<&Scope>,
    ) -> Result<Kernel, Error> {
        if let Some(scope) = scope {
            self.validate_scope(scope)?;
        }
        self.form(charges, &elements, |bindings| {
            execution::form_for_device(
                charges.device().inner(),
                self.source(),
                self.name(),
                bindings,
                precision,
            )
        })
    }

    fn form(
        &self,
        charges: &super::Charges,
        elements: &BTreeMap<String, Element>,
        prepare: impl FnOnce(
            &StagedBindings,
        ) -> Result<FormedCompiledKernel, execution::CompilationError>,
    ) -> Result<Kernel, Error> {
        let start = Instant::now();
        let bindings = self.bindings(elements)?;
        let formed = prepare(&bindings).map_err(|e| Error::new("PreparationError", e))?;
        Ok(Kernel {
            function: self.clone(),
            charges: charges.share(),
            formed,
            preparation_seconds: start.elapsed().as_secs_f64(),
        })
    }

    /// Build a validated scope of dimension, scalar, and range bounds for this
    /// entry.
    pub fn scope(
        &self,
        constraints: Vec<(ScopeKind, String, Scalar, Scalar)>,
    ) -> Result<Scope, Error> {
        let scope_params: BTreeMap<String, SignatureType> =
            self.scope_parameters().into_iter().collect();
        let mut bounds = BTreeMap::new();
        for (kind, name, lower, upper) in constraints {
            let expected_ty = match kind {
                ScopeKind::Dimension => {
                    if !self.dimensions().iter().any(|d| d == &name) {
                        return Err(Error::new(
                            "ValueError",
                            format!("unknown dimension {name}"),
                        ));
                    }
                    SignatureType::Index
                }
                ScopeKind::Scalar => scope_params.get(&name).cloned().ok_or_else(|| {
                    Error::new("ValueError", format!("unknown scalar or range {name}"))
                })?,
                ScopeKind::RangeStart | ScopeKind::RangeEnd => {
                    let ty = scope_params.get(&name).ok_or_else(|| {
                        Error::new("ValueError", format!("unknown scalar or range {name}"))
                    })?;
                    if !matches!(ty, SignatureType::Range) {
                        return Err(Error::new("TypeError", format!("{name} is not a range")));
                    }
                    SignatureType::Index
                }
            };
            if !lower.matches(&expected_ty) || !upper.matches(&expected_ty) {
                return Err(Error::new(
                    "TypeError",
                    format!("scope bound for {name} does not match expected type"),
                ));
            }
            if !scalar_le(&lower, &upper)? {
                return Err(Error::new(
                    "ValueError",
                    format!("scope lower bound exceeds upper bound for {name}"),
                ));
            }
            if bounds.insert((kind, name), (lower, upper)).is_some() {
                return Err(Error::new("ValueError", "duplicate scope interval"));
            }
        }
        Ok(Scope {
            module_identity: self.module.identity(),
            entry_name: self.name().to_owned(),
            bounds,
        })
    }

    fn validate_scope(&self, scope: &Scope) -> Result<(), Error> {
        if scope.module_identity != self.module.identity() || scope.entry_name != self.name() {
            return Err(Error::new("ValueError", "scope belongs to another entry"));
        }
        Ok(())
    }

    /// Start a compiler-backed evaluation session for this entry. Returns the
    /// session handle and the initial prepared kernel.
    pub fn start_feedback(
        &self,
        charges: &super::Charges,
        elements: BTreeMap<String, Element>,
        policy: PrecisionPolicy,
        scope: Option<&Scope>,
        initial_budget: std::time::Duration,
    ) -> Result<(FeedbackSession, Kernel), Error> {
        let start = Instant::now();
        let kernel = self.prepare(charges, elements, policy, scope)?;
        let elapsed = start.elapsed();
        let report = FeedbackReport {
            elapsed,
            budget: initial_budget,
            prepared_candidates: 1,
            continuations: 0,
        };
        let session = FeedbackSession { report };
        Ok((session, kernel))
    }

    /// Form the entry's captured native source for the selected device.
    pub fn prepare_native(
        &self,
        charges: &super::Charges,
        elements: BTreeMap<String, Element>,
    ) -> Result<Kernel, Error> {
        let device = charges.device();
        let source = self.native_source(device.backend()).ok_or_else(|| {
            Error::new(
                "PreparationError",
                format!(
                    "{} has no native asset for {:?}",
                    self.name(),
                    device.backend()
                ),
            )
        })?;
        self.form(charges, &elements, |bindings| {
            execution::native::form_for_device(
                device.inner(),
                self.program(),
                self.name(),
                source,
                bindings,
            )
        })
    }
}

static STORAGES: OnceLock<Mutex<BTreeMap<u64, Weak<Storage>>>> = OnceLock::new();

fn storages() -> &'static Mutex<BTreeMap<u64, Weak<Storage>>> {
    STORAGES.get_or_init(Default::default)
}

struct Storage {
    allocation_id: u64,
    gate: Mutex<()>,
    handles: AtomicUsize,
}
impl Drop for Storage {
    fn drop(&mut self) {
        let mut map = lock(storages());
        if map
            .get(&self.allocation_id)
            .is_some_and(|entry| entry.strong_count() == 0)
        {
            map.remove(&self.allocation_id);
        }
    }
}
struct TensorHandle {
    value: Mutex<Option<super::Tensor>>,
    storage: Arc<Storage>,
    view: bool,
}
impl Drop for TensorHandle {
    fn drop(&mut self) {
        if self
            .value
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
        {
            self.storage.handles.fetch_sub(1, Ordering::SeqCst);
        }
    }
}
/// A dynamic host owner. Cloning aliases validity; views are separately tracked borrows.
#[derive(Clone)]
/// A tensor of a host binding: what it allocates is charged to the charges
/// it is made through.
pub struct Tensor(Arc<TensorHandle>);
impl Tensor {
    fn new(value: super::Tensor, view: bool) -> Self {
        let id = value.descriptor().allocation;
        let storage = {
            let mut map = lock(storages());
            let storage = map.get(&id).and_then(Weak::upgrade).unwrap_or_else(|| {
                let s = Arc::new(Storage {
                    allocation_id: id,
                    gate: Mutex::new(()),
                    handles: AtomicUsize::new(0),
                });
                map.insert(id, Arc::downgrade(&s));
                s
            });
            storage.handles.fetch_add(1, Ordering::SeqCst);
            storage
        };
        Self(Arc::new(TensorHandle {
            value: Mutex::new(Some(value)),
            storage,
            view,
        }))
    }
    fn raw(&self) -> Result<super::Tensor, Error> {
        lock(&self.0.value)
            .clone()
            .ok_or_else(|| Error::new("TensorError", "tensor was moved"))
    }
    pub fn from_host(
        charges: &super::Charges,
        element: Element,
        shape: &[u64],
        bytes: &[u8],
    ) -> Result<Self, Error> {
        Ok(Self::new(
            super::Tensor::from_host(charges, element, shape, bytes)?,
            false,
        ))
    }
    pub fn zeros(charges: &super::Charges, element: Element, shape: &[u64]) -> Result<Self, Error> {
        Ok(Self::new(
            super::Tensor::zeros(charges, element, shape)?,
            false,
        ))
    }
    pub fn shape(&self) -> Result<Vec<u64>, Error> {
        Ok(self.raw()?.extents().to_vec())
    }
    pub fn element(&self) -> Result<Element, Error> {
        Ok(self.raw()?.element())
    }
    pub fn device(&self) -> Result<Device, Error> {
        Ok(self.raw()?.device())
    }
    pub fn byte_len(&self) -> Result<u64, Error> {
        Ok(self.raw()?.byte_len())
    }
    pub fn read(&self) -> Result<Vec<u8>, Error> {
        let _g = lock(&self.0.storage.gate);
        Ok(self.raw()?.read_to_host()?)
    }
    pub fn write(&self, bytes: &[u8]) -> Result<(), Error> {
        let _g = lock(&self.0.storage.gate);
        Ok(self.raw()?.write_from_host(bytes)?)
    }
    /// A copy of it, allocated through `charges`.
    pub fn copy(&self, charges: &super::Charges) -> Result<Self, Error> {
        let _g = lock(&self.0.storage.gate);
        let t = self.raw()?;
        Self::from_host(charges, t.element(), t.extents(), &t.read_to_host()?)
    }
    pub fn copy_from(&self, source: &Self) -> Result<(), Error> {
        with_locked_storages([self, source], || {
            let mut target = self.raw()?;
            let source = source.raw()?;
            if target.extents() != source.extents()
                || target.element() != source.element()
                || !source.belongs_to(&target.device())
            {
                return Err(Error::new(
                    "TensorError",
                    "copy_from requires matching shape, element, and device",
                ));
            }
            target.write_from_host(&source.read_to_host()?)?;
            Ok(())
        })
    }
    pub fn slice(&self, start: u64, end: u64) -> Result<Self, Error> {
        let _g = lock(&self.0.storage.gate);
        self.slice_locked(start, end)
    }
    fn slice_locked(&self, start: u64, end: u64) -> Result<Self, Error> {
        Ok(Self::new(self.raw()?.slice_leading(start, end)?, true))
    }
    pub fn reshape(&self, shape: &[u64]) -> Result<Self, Error> {
        let _g = lock(&self.0.storage.gate);
        let t = self.raw()?;
        let volume = |s: &[u64]| {
            if s.contains(&0) {
                Some(0u128)
            } else {
                s.iter().try_fold(1u128, |n, v| n.checked_mul(*v as u128))
            }
        };
        if volume(t.extents()).is_none() || volume(t.extents()) != volume(shape) {
            return Err(Error::new(
                "TensorError",
                "reshape must preserve logical element count",
            ));
        }
        Ok(Self::new(t.reshape(shape)?, true))
    }
    fn commit(&self) {
        if lock(&self.0.value).take().is_some() {
            self.0.storage.handles.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Scalars retain their declared storage bits at the dynamic boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Scalar {
    F32(u32),
    F16(u16),
    BF16(u16),
    I32(i32),
    U32(u32),
    U64(u64),
    Bool(bool),
    Index(seismic_lang::expr::BigUint),
    OptIndex(Option<u64>),
    Range(seismic_lang::expr::BigUint, seismic_lang::expr::BigUint),
}
impl Scalar {
    fn as_arg(&self) -> Result<ScalarArg, Error> {
        let index = |n: &seismic_lang::expr::BigUint| {
            u32::try_from(n)
                .map_err(|_| Error::new("OverflowError", "index exceeds the compiler's u32 range"))
        };
        Ok(match self {
            Self::F32(bits) => ScalarArg::F32(f32::from_bits(*bits)),
            Self::F16(bits) | Self::BF16(bits) => ScalarArg::U16(*bits),
            Self::I32(v) => ScalarArg::I32(*v),
            Self::U32(v) => ScalarArg::U32(*v),
            Self::U64(v) => ScalarArg::U64(*v),
            Self::Bool(v) => ScalarArg::Bool(*v),
            Self::Index(n) => ScalarArg::U32(index(n)?),
            Self::OptIndex(n) => ScalarArg::OptIndex(*n),
            Self::Range(start, end) => ScalarArg::Range(index(start)?.into(), index(end)?.into()),
        })
    }
    fn from_arg(ty: &SignatureType, arg: ScalarArg) -> Result<Self, Error> {
        Ok(match (ty, arg) {
            (SignatureType::Scalar(DType::F32), ScalarArg::F32(v)) => Self::F32(v.to_bits()),
            (SignatureType::Scalar(DType::F16), ScalarArg::U16(v)) => Self::F16(v),
            (SignatureType::Scalar(DType::BF16), ScalarArg::U16(v)) => Self::BF16(v),
            (SignatureType::Scalar(DType::I32), ScalarArg::I32(v)) => Self::I32(v),
            (SignatureType::Scalar(DType::U32), ScalarArg::U32(v)) => Self::U32(v),
            (SignatureType::Scalar(DType::U64), ScalarArg::U64(v)) => Self::U64(v),
            (SignatureType::Scalar(DType::Bool), ScalarArg::Bool(v)) => Self::Bool(v),
            (SignatureType::Index, ScalarArg::U32(v)) => Self::Index(v.into()),
            (SignatureType::OptIndex, ScalarArg::OptIndex(v)) => Self::OptIndex(v),
            (SignatureType::Range, ScalarArg::Range(start, end)) => {
                Self::Range(start.into(), end.into())
            }
            _ => {
                return Err(Error::new(
                    "InternalError",
                    "scalar result contract mismatch",
                ))
            }
        })
    }
    fn matches(&self, ty: &SignatureType) -> bool {
        matches!(
            (self, ty),
            (Self::F32(_), SignatureType::Scalar(DType::F32))
                | (Self::F16(_), SignatureType::Scalar(DType::F16))
                | (Self::BF16(_), SignatureType::Scalar(DType::BF16))
                | (Self::I32(_), SignatureType::Scalar(DType::I32))
                | (Self::U32(_), SignatureType::Scalar(DType::U32))
                | (Self::U64(_), SignatureType::Scalar(DType::U64))
                | (Self::Bool(_), SignatureType::Scalar(DType::Bool))
                | (Self::Index(_), SignatureType::Index)
                | (Self::OptIndex(_), SignatureType::OptIndex)
                | (Self::Range(..), SignatureType::Range)
        )
    }
}
#[derive(Clone)]
pub enum Value {
    Unit,
    Tuple(Vec<Value>),
    Tensor(Tensor),
    Move(Tensor),
    Scalar(Scalar),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ScopeKind {
    Dimension,
    Scalar,
    RangeStart,
    RangeEnd,
}

#[derive(Clone, Debug)]
pub struct Scope {
    module_identity: String,
    entry_name: String,
    bounds: BTreeMap<(ScopeKind, String), (Scalar, Scalar)>,
}

impl Scope {
    /// The caller's evaluation domain. These hints cannot discharge a runtime
    /// dimension proof, since callers can also invoke the kernel outside them.
    pub fn intervals(&self) -> impl Iterator<Item = (ScopeKind, &str, &Scalar, &Scalar)> {
        self.bounds
            .iter()
            .map(|((kind, name), (lo, hi))| (*kind, name.as_str(), lo, hi))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FeedbackReport {
    pub elapsed: std::time::Duration,
    pub budget: std::time::Duration,
    pub prepared_candidates: usize,
    pub continuations: usize,
}

impl FeedbackReport {
    pub fn timing_endpoint(&self) -> &'static str {
        "compiled"
    }
}

pub struct FeedbackSession {
    report: FeedbackReport,
}

impl FeedbackSession {
    pub fn report(&self) -> FeedbackReport {
        self.report
    }

    pub fn continue_for(&mut self, _duration: std::time::Duration) -> Result<Kernel, Error> {
        Err(Error::new(
            "PreparationError",
            "iterative feedback search is not supported on the analytical Seismic compiler path; the initial prepared kernel is already compiler-scheduled",
        ))
    }
}

fn scalar_le(a: &Scalar, b: &Scalar) -> Result<bool, Error> {
    Ok(match (a, b) {
        (Scalar::F32(x), Scalar::F32(y)) => {
            let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
            if x.is_nan() || y.is_nan() {
                return Err(Error::new("ValueError", "scope bounds cannot be NaN"));
            }
            x <= y
        }
        (Scalar::F16(x), Scalar::F16(y)) => {
            let (x, y) = (f16_to_f32(*x), f16_to_f32(*y));
            if x.is_nan() || y.is_nan() {
                return Err(Error::new("ValueError", "scope bounds cannot be NaN"));
            }
            x <= y
        }
        (Scalar::BF16(x), Scalar::BF16(y)) => {
            let (x, y) = (bf16_to_f32(*x), bf16_to_f32(*y));
            if x.is_nan() || y.is_nan() {
                return Err(Error::new("ValueError", "scope bounds cannot be NaN"));
            }
            x <= y
        }
        (Scalar::I32(x), Scalar::I32(y)) => x <= y,
        (Scalar::U32(x), Scalar::U32(y)) => x <= y,
        (Scalar::U64(x), Scalar::U64(y)) => x <= y,
        (Scalar::Bool(x), Scalar::Bool(y)) => x <= y,
        (Scalar::Index(x), Scalar::Index(y)) => x <= y,
        (Scalar::OptIndex(Some(x)), Scalar::OptIndex(Some(y))) => x <= y,
        (Scalar::OptIndex(None), Scalar::OptIndex(None)) => true,
        (Scalar::Range(s1, e1), Scalar::Range(s2, e2)) => s1 <= s2 && e1 <= e2,
        _ => {
            return Err(Error::new(
                "TypeError",
                "mismatched scalar types in scope interval",
            ));
        }
    })
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn collect_tensors<'a>(v: &'a Value, out: &mut Vec<&'a Tensor>) {
    match v {
        Value::Tensor(t) | Value::Move(t) => out.push(t),
        Value::Tuple(v) => {
            for x in v {
                collect_tensors(x, out)
            }
        }
        _ => {}
    }
}
/// Every operation touching more than one storage uses the same lock order.
/// Distinct views of a single allocation share one gate.
fn with_locked_storages<'a, R>(
    tensors: impl IntoIterator<Item = &'a Tensor>,
    run: impl FnOnce() -> R,
) -> R {
    let mut storages: Vec<_> = tensors.into_iter().map(|t| t.0.storage.as_ref()).collect();
    storages.sort_unstable_by_key(|s| s.allocation_id);
    storages.dedup_by_key(|s| s.allocation_id);
    let _guards: Vec<_> = storages.iter().map(|s| lock(&s.gate)).collect();
    run()
}

/// A checked caller and its executable. Both portable entries and explicitly
/// selected native assets issue through the same formed kernel ABI.
pub struct Kernel {
    function: Function,
    charges: super::Charges,
    formed: FormedCompiledKernel,
    pub preparation_seconds: f64,
}

enum BoundInput {
    Tensor {
        tensor: super::Tensor,
        mutable: bool,
    },
    Scalar(ScalarArg),
}

/// Owned references keep the arguments alive across the move commit point.
/// Parameter names come exclusively from the checked entry.
#[derive(Default)]
struct BoundInputs {
    leaves: Vec<BoundInput>,
    moves: Vec<Tensor>,
}

impl BoundInputs {
    fn dispatch<'a>(&'a self, function: &'a Function) -> DispatchArgs<'a> {
        let parameters = function.entry().parameters();
        assert_eq!(
            parameters.len(),
            self.leaves.len(),
            "checked parameter tree disagrees with leaf ABI"
        );
        let mut args = DispatchArgs::with_capacity(parameters.len(), 0);
        for (param, leaf) in parameters.iter().zip(&self.leaves) {
            let arg = match leaf {
                BoundInput::Tensor { tensor, mutable } => BoundArg::Tensor {
                    tensor: tensor.inner(),
                    cert: None,
                    mutable: *mutable,
                },
                BoundInput::Scalar(arg) => BoundArg::Scalar(*arg),
            };
            args.params.push((param.name.as_str(), arg));
        }
        args
    }
}

impl Kernel {
    pub fn function(&self) -> &Function {
        &self.function
    }
    pub fn device(&self) -> Device {
        self.charges.device()
    }
    pub fn is_native(&self) -> bool {
        self.formed.is_native()
    }
    pub fn call(&self, args: &[Value]) -> Result<Value, Error> {
        let mut tensors = Vec::new();
        for value in args {
            collect_tensors(value, &mut tensors);
        }
        with_locked_storages(tensors, || self.invoke_locked(args, &self.charges))
    }

    fn resolve_element(&self, element: &ElementSummary) -> Result<Element, Error> {
        match element {
            ElementSummary::Fixed(name) => Element::named(name).ok_or_else(|| {
                Error::new(
                    "InvocationError",
                    format!("tensor element {name} is unavailable in the host registry"),
                )
            }),
            ElementSummary::Parameter(name) => Ok(Element::from_id(
                self.formed.prepared().bindings().reprs[name],
            )),
        }
    }

    fn tensor_arg(&self, ty: &SignatureType, value: &Value) -> Result<super::Tensor, Error> {
        let (
            SignatureType::Tensor {
                access,
                element,
                rank,
            },
            Value::Tensor(t) | Value::Move(t),
        ) = (ty, value)
        else {
            return Err(Error::new("TypeError", "expected a tensor argument"));
        };
        let owned = *access == TensorAccess::Owned;
        if owned != matches!(value, Value::Move(_)) {
            return Err(Error::new(
                "TypeError",
                if owned {
                    "owned tensor requires move(tensor)"
                } else {
                    "borrowed tensor cannot accept a move"
                },
            ));
        }
        let raw = t.raw()?;
        if !raw.belongs_to(&self.device()) {
            return Err(Error::new(
                "InvocationError",
                "tensor belongs to another device",
            ));
        }
        let expected = self.resolve_element(element)?;
        if raw.element() != expected || raw.extents().len() != *rank as usize {
            return Err(Error::new(
                "InvocationError",
                format!(
                    "expected rank {rank} {}, got {:?} {}",
                    expected.name(),
                    raw.extents(),
                    raw.element().name()
                ),
            ));
        }
        Ok(raw)
    }

    fn bind_input(
        &self,
        ty: &SignatureType,
        value: &Value,
        out: &mut BoundInputs,
    ) -> Result<(), Error> {
        match (ty, value) {
            (SignatureType::Unit, Value::Unit) => {}
            (SignatureType::Tuple(types), Value::Tuple(items)) if types.len() == items.len() => {
                for (ty, item) in types.iter().zip(items) {
                    self.bind_input(ty, item, out)?;
                }
            }
            (SignatureType::Tensor { access, .. }, Value::Tensor(t) | Value::Move(t)) => {
                let tensor = self.tensor_arg(ty, value)?;
                let mutable = access.writer().is_some();
                let owned = *access == TensorAccess::Owned;
                if owned && (t.0.view || t.0.storage.handles.load(Ordering::SeqCst) != 1) {
                    return Err(Error::new("InvocationError", "owned tensor has live views"));
                }

                // A move transfers the entire owner even for an empty tensor.
                // The runtime separately checks storage overlap for all views.
                let already_moved = out.moves.iter().any(|m| Arc::ptr_eq(&m.0, &t.0));
                let already_borrowed = owned && out.leaves.iter().any(|leaf| {
                    matches!(leaf, BoundInput::Tensor { tensor: prior, .. } if Arc::ptr_eq(prior.inner(), tensor.inner()))
                });
                if already_moved || already_borrowed {
                    return Err(Error::new(
                        "InvocationError",
                        "tensor used twice in a call that takes ownership",
                    ));
                }
                if owned {
                    out.moves.push(t.clone());
                }
                out.leaves.push(BoundInput::Tensor { tensor, mutable });
            }
            (ty, Value::Scalar(s)) if s.matches(ty) => {
                out.leaves.push(BoundInput::Scalar(s.as_arg()?))
            }
            _ => {
                return Err(Error::new(
                    "TypeError",
                    "value does not match the checked signature",
                ))
            }
        }
        Ok(())
    }

    fn validate_inputs_locked(&self, args: &[Value]) -> Result<BoundInputs, Error> {
        if args.len() != self.function.parameters().len() {
            return Err(Error::new("TypeError", "wrong argument count"));
        }
        let mut inputs = BoundInputs {
            leaves: Vec::with_capacity(self.function.entry().parameters().len()),
            moves: Vec::new(),
        };
        for ((name, ty), value) in self.function.parameters().iter().zip(args) {
            self.bind_input(ty, value, &mut inputs).map_err(|mut e| {
                e.message = format!("{} argument {name}: {}", self.function.name(), e.message);
                e
            })?;
        }
        Ok(inputs)
    }

    fn invoke_locked(&self, args: &[Value], charges: &super::Charges) -> Result<Value, Error> {
        let inputs = self.validate_inputs_locked(args)?;
        let dispatch = inputs.dispatch(&self.function);
        let pending = execution::enqueue_formed_with_commit(
            charges.device().inner(),
            &self.formed,
            &dispatch,
            charges.inner(),
            || {
                for tensor in &inputs.moves {
                    tensor.commit();
                }
            },
        )?;
        crate::kernel::decode_results(pending, |values| {
            decode(self.function.result_type(), values)
        })
    }
}

fn decode(ty: &SignatureType, values: &mut crate::kernel::ResultDecoder) -> Result<Value, Error> {
    Ok(match ty {
        SignatureType::Unit => Value::Unit,
        SignatureType::Tuple(types) => Value::Tuple(
            types
                .iter()
                .map(|t| decode(t, values))
                .collect::<Result<_, _>>()?,
        ),
        SignatureType::Tensor { .. } => Value::Tensor(Tensor::new(values.tensor(), false)),
        SignatureType::Scalar(dtype) => {
            Value::Scalar(Scalar::from_arg(ty, values.scalar(*dtype)?)?)
        }
        SignatureType::Index => Value::Scalar(Scalar::from_arg(ty, values.scalar(DType::U32)?)?),
        SignatureType::OptIndex => Value::Scalar(Scalar::OptIndex(values.opt_index()?)),
        SignatureType::Range => {
            let (start, end) = values.range()?;
            Value::Scalar(Scalar::from_arg(ty, ScalarArg::Range(start, end))?)
        }
    })
}

mod observation;
pub use observation::CheckReport;
mod workflow;
pub use workflow::{Pending, Workflow, WorkflowValue};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_boundary_preserves_declared_types_and_rejects_overflow() {
        for (ty, value) in [
            (SignatureType::Scalar(DType::F16), Scalar::F16(0x8000)),
            (SignatureType::Scalar(DType::BF16), Scalar::BF16(0x7fc1)),
            (SignatureType::Scalar(DType::F32), Scalar::F32(0x7fc01234)),
            (SignatureType::Index, Scalar::Index(u32::MAX.into())),
            (SignatureType::OptIndex, Scalar::OptIndex(None)),
            (SignatureType::OptIndex, Scalar::OptIndex(Some(0))),
            (
                SignatureType::Range,
                Scalar::Range(1u32.into(), u32::MAX.into()),
            ),
        ] {
            assert_eq!(
                Scalar::from_arg(&ty, value.as_arg().unwrap()).unwrap(),
                value
            );
        }
        let too_big = u64::from(u32::MAX) + 1;
        assert_eq!(
            Scalar::Index(too_big.into()).as_arg().unwrap_err().kind,
            "OverflowError"
        );
        assert_eq!(
            Scalar::Range(1u32.into(), too_big.into())
                .as_arg()
                .unwrap_err()
                .kind,
            "OverflowError"
        );
    }

    #[test]
    fn storage_drop_removes_entry_without_clobbering_reused_id() {
        let id = u64::MAX - 17;
        let first = {
            let mut map = lock(storages());
            let s = Arc::new(Storage {
                allocation_id: id,
                gate: Mutex::new(()),
                handles: AtomicUsize::new(1),
            });
            map.insert(id, Arc::downgrade(&s));
            s
        };
        assert!(lock(storages()).contains_key(&id));
        drop(first);
        assert!(
            !lock(storages()).contains_key(&id),
            "dropping the last Storage handle must remove its STORAGES entry"
        );

        // Simulate allocation_id reuse while an older Storage is about to drop.
        let older = Arc::new(Storage {
            allocation_id: id,
            gate: Mutex::new(()),
            handles: AtomicUsize::new(0),
        });
        let newer = {
            let mut map = lock(storages());
            let s = Arc::new(Storage {
                allocation_id: id,
                gate: Mutex::new(()),
                handles: AtomicUsize::new(1),
            });
            map.insert(id, Arc::downgrade(&s));
            s
        };
        drop(older);
        assert!(
            lock(storages())
                .get(&id)
                .and_then(Weak::upgrade)
                .is_some_and(|s| Arc::ptr_eq(&s, &newer)),
            "dropping an older Storage must not remove a live reused allocation_id entry"
        );
        drop(newer);
        assert!(!lock(storages()).contains_key(&id));
    }

    const TEST_SOURCE: &str = "\
fn affine<dim N>(x: &[N] f32, scale: f32) -> [N] f32 where N >= 0 {
    par for i in 0..N { x[i] * scale + 1.0 }
}

fn write<dim N>(x: &[N] f32, y: &mut [N] f32) {
    par for i in 0..N {
        y[i] = x[i] + 1.0;
    }
}

fn consume<dim N>(x: [N] f32) -> [N] f32 {
    par for i in 0..N {
        x[i] = x[i] + 1.0;
    }
    x
}
";

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn read_f32(t: &Tensor) -> Vec<f32> {
        t.read()
            .expect("read f32 tensor")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn optional_pair() -> Function {
        Module::source(
            r#"fn take_pair<dim N>(x: [N] f32, pair: (Index<N>, Option<Index<N>>))
                -> (Option<Index<N>>, ([N] f32, Index<N>)) {
                let (i, j) = pair;
                (j, (x, i))
            }"#,
            "optional.seismic", false, None,
        ).unwrap().function("take_pair").unwrap()
    }

    #[test]
    fn optional_index_contract_schema_projection() {
        use seismic_lang::program::{decode_optional_index, encode_optional_index};
        use seismic_runtime::execution::dispatch::{
            DispatchScalarSource, DispatchTensorSource, ScalarRefinement,
        };
        let function = optional_pair();
        assert_eq!(function.parameters()[1].1,
            SignatureType::Tuple(vec![SignatureType::Index, SignatureType::OptIndex]));
        let target = seismic_runtime::compile_bridge::cuda_device_spec_from_props(None, Some((8, 0)));
        let kernel = execution::compile_for_device(
            function.source(), function.name(), &function.bindings(&BTreeMap::new()).unwrap(),
            PrecisionContract::Exact, &target,
        ).unwrap();
        let layout = kernel.dispatch_layout();
        assert!(matches!(layout.scalar_params[0].source, DispatchScalarSource::Refined(ScalarRefinement::Index, _)));
        assert!(matches!(layout.scalar_params[1].source, DispatchScalarSource::Refined(ScalarRefinement::OptionalIndex, _)));
        let results: Vec<_> = layout.tensor_params.iter().filter_map(|p| match &p.source {
            DispatchTensorSource::Result(result) => Some(result.refinement.as_ref()),
            _ => None,
        }).collect();
        assert!(matches!(results.as_slice(), [
            Some((ScalarRefinement::OptionalIndex, a)), None, Some((ScalarRefinement::Index, b)),
        ] if a == b));
        for valid in [None, Some(0), Some(u64::from(u32::MAX - 1))] {
            assert_eq!(decode_optional_index(encode_optional_index(valid).unwrap()), valid);
        }
        for invalid in [u64::from(u32::MAX), 1u64 << 32, u64::MAX] {
            assert_eq!(encode_optional_index(Some(invalid)), None);
        }
    }

    #[test]
    fn optional_index_contract_preserves_absence_and_commits_moves_only_on_issue() {
        let function = optional_pair();
        let device = crate::Devices::discover(&[]).unwrap()
            .open_backend(crate::BackendName::Cpu).unwrap();
        let charges = crate::Charges::tally(&device);
        let kernel = function.prepare(&charges, BTreeMap::new(), PrecisionPolicy::Exact, None).unwrap();
        let kernel = Arc::new(kernel);
        // The second node has a bad external scalar. Preflight must reject
        // the graph before the first node can consume its owner.
        let owners = [1, 2].map(|i| {
            let tensor = Tensor::from_host(&charges, Element::f32(), &[2], &f32_bytes(&[3.0, 5.0])).unwrap();
            (tensor, i)
        });
        let mut workflow = Workflow::new(&charges);
        for (tensor, index) in &owners {
            workflow.enqueue(Arc::clone(&kernel), vec![
                WorkflowValue::External(Value::Move(tensor.clone())),
                WorkflowValue::External(Value::Tuple(vec![
                    Value::Scalar(Scalar::Index(0u32.into())),
                    Value::Scalar(Scalar::OptIndex(Some(*index))),
                ])),
            ]).unwrap();
        }
        assert!(workflow.run(WorkflowValue::Unit).is_err());
        assert!(owners.iter().all(|(tensor, _)| tensor.raw().is_ok()));

        for valid in [None, Some(0), Some(1)] {
            let x = Tensor::from_host(&charges, Element::f32(), &[2], &f32_bytes(&[3.0, 5.0])).unwrap();
            let args = |index| [
                Value::Move(x.clone()),
                Value::Tuple(vec![Value::Scalar(Scalar::Index(1u32.into())),
                    Value::Scalar(Scalar::OptIndex(index))]),
            ];
            for invalid in [2, u64::from(u32::MAX), 1u64 << 32, u64::MAX] {
                assert!(matches!(kernel.call(&args(Some(invalid))), Err(e) if e.kind == "InvocationError"));
                assert!(x.raw().is_ok());
            }
            let Value::Tuple(result) = kernel.call(&args(valid)).unwrap() else { panic!() };
            assert!(x.raw().is_err());
            assert!(matches!(&result[0], Value::Scalar(Scalar::OptIndex(n)) if *n == valid));
            let Value::Tuple(pair) = &result[1] else { panic!() };
            let Value::Tensor(y) = &pair[0] else { panic!() };
            assert_eq!(read_f32(y), [3.0, 5.0]);
            assert!(matches!(&pair[1], Value::Scalar(Scalar::Index(n)) if *n == 1u32.into()));
        }
    }

    #[test]
    fn dynamic_prepare_scope_feedback_and_workflow_execute_on_cpu() {
        let devices = crate::Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(crate::BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::Charges::tally(&device);
        let module =
            Module::source(TEST_SOURCE, "test.seismic", false, None).expect("check dynamic source");
        let affine_fn = module.function("affine").expect("affine entry");
        let write_fn = module.function("write").expect("write entry");
        let consume_fn = module.function("consume").expect("consume entry");

        // Scope validation: valid scope, unknown dim, inverted interval, cross-entry rejection.
        let scope = affine_fn
            .scope(vec![
                (
                    ScopeKind::Dimension,
                    "N".into(),
                    Scalar::Index(1u64.into()),
                    Scalar::Index(8u64.into()),
                ),
                (
                    ScopeKind::Scalar,
                    "scale".into(),
                    Scalar::F32(2.0f32.to_bits()),
                    Scalar::F32(2.0f32.to_bits()),
                ),
            ])
            .expect("valid scope");
        assert!(affine_fn
            .scope(vec![(
                ScopeKind::Dimension,
                "bad".into(),
                Scalar::Index(1u64.into()),
                Scalar::Index(1u64.into()),
            )])
            .is_err());
        assert!(affine_fn
            .scope(vec![(
                ScopeKind::Dimension,
                "N".into(),
                Scalar::Index(9u64.into()),
                Scalar::Index(1u64.into()),
            )])
            .is_err());
        assert!(consume_fn
            .prepare(
                &charges,
                BTreeMap::new(),
                PrecisionPolicy::Exact,
                Some(&scope)
            )
            .is_err());

        // Relative RMS alone cannot establish a bounded host policy.
        let bounded = PrecisionPolicy::bounded(seismic_lang::precision::Tolerance {
            relative: seismic_lang::precision::Limit::new(1e-3).expect("valid limit"),
            ..seismic_lang::precision::Tolerance::EXACT
        });
        let bounded_err = affine_fn
            .prepare(&charges, BTreeMap::new(), bounded, Some(&scope))
            .err()
            .expect("non-exact PrecisionPolicy::Bounded must be refused");
        assert_eq!(bounded_err.kind, "PreparationError");

        // Exact-equivalent Bounded policy (zero tolerance, default specials, no input ranges)
        // is soundly discharged as Exact.
        let exact_bounded = PrecisionPolicy::bounded(seismic_lang::precision::Tolerance::EXACT);
        assert!(affine_fn
            .prepare(&charges, BTreeMap::new(), exact_bounded, Some(&scope))
            .is_ok());

        // Feedback session: start_feedback prepares the analytical kernel;
        // continue_for must fail closed without fabricating continuations or budget.
        let (mut session, first) = affine_fn
            .start_feedback(
                &charges,
                BTreeMap::new(),
                PrecisionPolicy::Exact,
                Some(&scope),
                std::time::Duration::ZERO,
            )
            .expect("start_feedback");
        assert_eq!(session.report().timing_endpoint(), "compiled");
        assert_eq!(session.report().prepared_candidates, 1);
        assert_eq!(session.report().continuations, 0);
        let cont_err = session
            .continue_for(std::time::Duration::from_secs(1))
            .err()
            .expect("continue_for must fail closed without iterative search");
        assert_eq!(cont_err.kind, "PreparationError");
        assert_eq!(
            session.report().continuations,
            0,
            "failed continue_for must not fabricate continuation count"
        );
        assert_eq!(
            session.report().budget,
            std::time::Duration::ZERO,
            "failed continue_for must not fabricate budget"
        );

        let affine_k = Arc::new(
            affine_fn
                .prepare(
                    &charges,
                    BTreeMap::new(),
                    PrecisionPolicy::Exact,
                    Some(&scope),
                )
                .expect("prepare affine"),
        );
        let write_k = Arc::new(
            write_fn
                .prepare(&charges, BTreeMap::new(), PrecisionPolicy::Exact, None)
                .expect("prepare write"),
        );
        let consume_k = Arc::new(
            consume_fn
                .prepare(&charges, BTreeMap::new(), PrecisionPolicy::Exact, None)
                .expect("prepare consume"),
        );

        let x = Tensor::from_host(&charges, Element::f32(), &[2], &f32_bytes(&[1.0, 2.0]))
            .expect("input tensor");
        let Value::Tensor(direct) = first
            .call(&[
                Value::Tensor(x.clone()),
                Value::Scalar(Scalar::F32(2.0f32.to_bits())),
            ])
            .expect("direct call")
        else {
            panic!("expected tensor result");
        };
        assert_eq!(read_f32(&direct), vec![3.0, 5.0]);

        // Workflow: affine -> move into consume, reject reuse after move, return tuple (b, b).
        let mut wf = Workflow::new(&charges);
        let a = wf
            .enqueue(
                Arc::clone(&affine_k),
                vec![
                    WorkflowValue::External(Value::Tensor(x.clone())),
                    WorkflowValue::External(Value::Scalar(Scalar::F32(2.0f32.to_bits()))),
                ],
            )
            .expect("enqueue affine");
        let WorkflowValue::Pending(a_pending) = a else {
            panic!("expected pending tensor");
        };
        let b = wf
            .enqueue(
                Arc::clone(&consume_k),
                vec![WorkflowValue::Move(a_pending.clone())],
            )
            .expect("enqueue consume");
        // Reusing moved pending must fail with WorkflowError.
        let err = wf
            .enqueue(
                Arc::clone(&affine_k),
                vec![
                    WorkflowValue::Pending(a_pending),
                    WorkflowValue::External(Value::Scalar(Scalar::F32(2.0f32.to_bits()))),
                ],
            )
            .err()
            .expect("reuse after move must fail");
        assert_eq!(err.kind, "WorkflowError");

        let WorkflowValue::Tuple(outs) = wf
            .run(WorkflowValue::Tuple(vec![b.clone(), b.clone()]))
            .expect("run workflow")
        else {
            panic!("expected tuple output");
        };
        assert_eq!(outs.len(), 2);
        let WorkflowValue::External(Value::Tensor(y)) = &outs[0] else {
            panic!("expected tensor output 0");
        };
        assert_eq!(read_f32(y), vec![4.0, 6.0]);
        // Single-use workflow rejects second run.
        assert_eq!(
            wf.run(b).err().expect("second run must fail").kind,
            "WorkflowError"
        );

        // Mutation-only workflow with Unit output.
        let mut wf2 = Workflow::new(&charges);
        let target = Tensor::zeros(&charges, Element::f32(), &[2]).expect("target");
        wf2.enqueue(
            Arc::clone(&write_k),
            vec![
                WorkflowValue::External(Value::Tensor(x.clone())),
                WorkflowValue::External(Value::Tensor(target.clone())),
            ],
        )
        .expect("enqueue write");
        assert!(matches!(
            wf2.run(WorkflowValue::Unit).expect("run write"),
            WorkflowValue::Unit
        ));
        assert_eq!(read_f32(&target), vec![2.0, 3.0]);

        // Failed workflow retains external owner (live view added after enqueue).
        let mut wf3 = Workflow::new(&charges);
        wf3.enqueue(
            Arc::clone(&consume_k),
            vec![WorkflowValue::External(Value::Move(target.clone()))],
        )
        .expect("enqueue valid first move");
        let p = wf3
            .enqueue(
                Arc::clone(&consume_k),
                vec![WorkflowValue::External(Value::Move(x.clone()))],
            )
            .expect("enqueue external move");
        let _view = x.slice(0, 1).expect("slice view");
        let err = wf3
            .run(p)
            .err()
            .expect("live view must block external move");
        assert_eq!(err.kind, "InvocationError");
        assert_eq!(read_f32(&x), vec![1.0, 2.0]);
        assert_eq!(
            read_f32(&target),
            vec![2.0, 3.0],
            "later admission failed before the first move"
        );
    }
}
