//! Qualify a concrete invocation against its exact unscheduled reference.
use crate::api::{device::DeviceInner, tensor::TensorInner, TensorError};
use crate::execution::dispatch::{launch_requirements, LaunchRequirements};
use crate::execution::{BoundArg, DispatchArgs, DispatchError, FormedCompiledKernel};
use seismic_lang::entry::TensorAccess;
use seismic_lang::precision::{InputRange, PrecisionPolicy};
use seismic_lang::program::{
    CheckedKernelEntry, MonomorphizedKernelEntry, ParameterKind, RefinedIndexTy, ValueTreeShape,
    ViewBacking, ViewElem,
};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::{representation_info, RepresentationKind};
use seismic_lang::types::DType;
use seismic_loop_ir::compute::{
    lift_ast::lift_monomorphized_entry, to_loop_ir::lower_computation_to_loop_ir,
};
use seismic_loop_ir::interp::{
    eval_program_bounded, InterpArg, InterpBudget, InterpError, InterpOutcome, InterpTensor,
};
use seismic_loop_ir::{RegionParam, TensorId, TensorRole};
use seismic_native_target::numerics;
pub use seismic_native_target::numerics::{compare_element, ElementComparison};
use seismic_native_target::numerics::{compare_element_bits, input_in_range, input_subject};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

pub fn numerical_subjects(entry: &CheckedKernelEntry) -> Vec<String> {
    let mut names: BTreeSet<_> = entry
        .result_specs()
        .iter()
        .map(|leaf| result_subject(entry.result_tree(), &leaf.path))
        .collect();
    for (index, parameter) in entry.parameters().iter().enumerate() {
        let ParameterKind::View(view) = &parameter.kind else {
            continue;
        };
        let ViewBacking::Storage(storage) = &view.backing else {
            continue;
        };
        if matches!(storage.access, TensorAccess::Mutable | TensorAccess::Owned) {
            names.insert(numerics::input_subject(index));
        }
    }
    names.into_iter().collect()
}

pub fn validate_policy(entry: &CheckedKernelEntry, policy: &PrecisionPolicy) -> Result<(), String> {
    numerics::validate_subject_names(policy, || numerical_subjects(entry))
}

/// A non-tuple result occupies observable slot zero in the compiler. The
/// host names the unwrapped value directly and indexes only tuple members.
fn result_subject(tree: &ValueTreeShape, path: &[u32]) -> String {
    numerics::result_subject(match tree {
        ValueTreeShape::Leaf(_) => &[],
        _ => path,
    })
}

#[derive(Clone, Debug)]
pub struct CheckReport {
    pub status: &'static str,
    pub diagnostic: String,
    pub work_units: u64,
}

/// An invalid request or a failed transfer cannot produce a qualification.
#[derive(Debug)]
pub enum ObservationError {
    Tensor(TensorError),
    Dispatch(DispatchError),
    InvalidPolicy(&'static str),
}

#[derive(Debug)]
pub enum CheckError {
    Unsupported(String),
    Difference(String),
    ResourceLimit(&'static str),
    Invocation(ObservationError),
}

impl From<InterpError> for CheckError {
    fn from(error: InterpError) -> Self {
        match error {
            InterpError::CheckFailed(code) => Self::Unsupported(format!(
                "reference check {code} failed before producing a comparable result"
            )),
            InterpError::EncodedInput => {
                Self::Unsupported("encoded input snapshots require a bounded decode".into())
            }
            InterpError::MemoryLimit => {
                Self::ResourceLimit("observation exceeds tensor memory budget")
            }
            InterpError::WorkLimit => {
                Self::ResourceLimit("observation exceeds reference work budget")
            }
        }
    }
}
impl From<TensorError> for CheckError {
    fn from(error: TensorError) -> Self {
        Self::Invocation(ObservationError::Tensor(error))
    }
}

/// Measured dimensions and memory for the call admitted before copying.
pub struct Admission(LaunchRequirements);

fn snapshot_dtype(tensor: &TensorInner) -> Result<DType, InterpError> {
    match representation_info(tensor.representation()).kind {
        RepresentationKind::Dense(dtype) => Ok(dtype),
        _ => Err(InterpError::EncodedInput),
    }
}

pub struct Observation<'a> {
    policy: &'a PrecisionPolicy,
    work_limit: u64,
    budget: InterpBudget,
}

impl<'a> Observation<'a> {
    pub fn new(policy: &'a PrecisionPolicy, memory_bytes: u64, work_limit: u64) -> Self {
        Self {
            policy,
            work_limit,
            budget: InterpBudget {
                remaining_bytes: memory_bytes,
                remaining_work: work_limit,
            },
        }
    }

    pub fn finish(self, result: Result<(), CheckError>) -> Result<CheckReport, ObservationError> {
        let (status, diagnostic) = match result {
            Ok(()) => (
                "passed",
                "results and input states match exact reference execution".into(),
            ),
            Err(CheckError::Difference(e)) => ("failed", e),
            Err(CheckError::Unsupported(e)) => ("unsupported", e),
            Err(CheckError::ResourceLimit(e)) => ("resource_limit", e.into()),
            Err(CheckError::Invocation(e)) => return Err(e),
        };
        Ok(CheckReport {
            status,
            diagnostic,
            work_units: self.work_limit - self.budget.remaining_work,
        })
    }

    pub fn admit(
        &mut self,
        device: &Arc<DeviceInner>,
        formed: &FormedCompiledKernel,
        args: &DispatchArgs<'_>,
    ) -> Result<Admission, CheckError> {
        let requirements = launch_requirements(device, formed, args)
            .map_err(|e| CheckError::Invocation(ObservationError::Dispatch(e)))?;
        let budget = &mut self.budget;
        budget.charge_bytes(requirements.scratch_padded_bytes)?;
        // Device results plus their readback image.
        budget.charge_bytes(requirements.result_bytes)?;
        budget.charge_bytes(requirements.result_bytes)?;

        for (_, arg) in &args.params {
            let tensor = match arg {
                BoundArg::Scalar(_) => continue,
                BoundArg::Tensor { tensor, .. } => tensor,
                _ => {
                    return Err(CheckError::Unsupported(
                        "observation requires scalar or dense tensor inputs".into(),
                    ))
                }
            };
            let dtype = snapshot_dtype(tensor)?;
            let bytes = tensor.byte_len();
            // Snapshot, private device tensor, and final readback.
            for _ in 0..3 {
                budget.charge_bytes(bytes)?;
            }
            budget.charge_tensor(
                usize::try_from(bytes / dtype.bytes() as u64)
                    .map_err(|_| InterpError::MemoryLimit)?,
            )?;
        }
        Ok(Admission(requirements))
    }

    pub fn reference<'b>(
        &'b mut self,
        mono: &'b MonomorphizedKernelEntry,
        Admission(requirements): Admission,
        inputs: Vec<Snapshot>,
    ) -> Result<Reference<'b>, CheckError> {
        let policy = self.policy;
        let budget = &mut self.budget;
        let lifted =
            lift_monomorphized_entry(mono).map_err(|e| CheckError::Unsupported(e.to_string()))?;
        let program = lower_computation_to_loop_ir(&lifted.program)
            .map_err(|e| CheckError::Unsupported(e.to_string()))?;

        // The checked schema indexes source leaves. The IR lists scalars,
        // dimensions, views and return buffers in its own order.
        let schema = &mono.entry.schema;
        assert_eq!(schema.parameters.len(), inputs.len());
        if lifted.result_tensors.len() != schema.results.len() {
            return Err(CheckError::Unsupported(
                "protocol results require an external observer".into(),
            ));
        }
        if let PrecisionPolicy::Bounded { inputs: ranges, .. } = policy {
            let mut resolved = 0;
            for (ordinal, input) in inputs.iter().enumerate() {
                if resolved == ranges.len() {
                    break;
                }
                let subject = input_subject(ordinal);
                let Some(range) = ranges.get(&subject) else {
                    continue;
                };
                resolved += 1;
                // A packed range or optional sentinel is not a numeric coordinate.
                let numeric = match &schema.parameters[ordinal].kind {
                    ParameterKind::Scalar { .. }
                    | ParameterKind::Refined(RefinedIndexTy::Index { .. }) => true,
                    ParameterKind::View(view) => matches!(
                        view.elem,
                        ViewElem::Scalar(_) | ViewElem::Refined(RefinedIndexTy::Index { .. })
                    ),
                    _ => false,
                };
                if !numeric {
                    return Err(CheckError::Unsupported(format!(
                        "{subject} has no scalar numeric input range"
                    )));
                }
                let values = match &input.0 {
                    Input::Scalar(value) => std::slice::from_ref(value),
                    Input::Tensor { reference, .. } => &reference.data,
                };
                check_input_range(&subject, *range, values, budget)?;
            }
            if resolved != ranges.len() {
                return Err(CheckError::Invocation(ObservationError::InvalidPolicy(
                    "unknown numerical input range subject",
                )));
            }
        }
        let mut scalars = HashMap::new();
        let mut views = HashMap::new();
        let mut observed = Vec::new();
        for (ordinal, (param, input)) in schema.parameters.iter().zip(inputs).enumerate() {
            match input.0 {
                Input::Scalar(scalar) => {
                    scalars.insert(lifted.param_scalars[&param.id], scalar);
                }
                Input::Tensor {
                    reference,
                    actual,
                    original,
                } => {
                    let tid = lifted.param_tensors[&param.id];
                    views.insert(tid, reference);
                    // Shared input identity holds even if a lowering bug also
                    // writes the interpreter's backing or the policy is relaxed.
                    let shared = program.tensors[tid.0 as usize].role == TensorRole::Input;
                    observed.push((ordinal, tid, actual, shared.then_some(original)));
                }
            }
        }
        let mut oracle_args = Vec::with_capacity(program.params.len());
        for param in &program.params {
            oracle_args.push(match *param {
                RegionParam::Scalar(id, dtype) => {
                    let scalar = match scalars.remove(&id) {
                        Some(scalar) => scalar,
                        None => {
                            let value = requirements.val_env.get(&id).ok_or_else(|| {
                                CheckError::Unsupported(format!("unbound dimension {id:?}"))
                            })?;
                            ReferenceScalar::from_bits(dtype, *value as u64)
                        }
                    };
                    Some(InterpArg::Scalar(scalar))
                }
                RegionParam::Tensor(id) if lifted.result_tensors.contains(&id) => None,
                RegionParam::Tensor(id) => {
                    let tensor = views.remove(&id).ok_or_else(|| {
                        CheckError::Unsupported(format!("missing tensor input {id:?}"))
                    })?;
                    Some(InterpArg::Tensor(tensor))
                }
            });
        }
        let oracle = eval_program_bounded(&program, &oracle_args, budget)?;

        Ok(Reference {
            mono,
            oracle,
            observed,
            results: lifted.result_tensors,
            policy,
            budget,
        })
    }
}

pub struct Reference<'a> {
    mono: &'a MonomorphizedKernelEntry,
    oracle: InterpOutcome,
    observed: Vec<(usize, TensorId, Arc<TensorInner>, Option<Vec<u8>>)>,
    results: Vec<TensorId>,
    policy: &'a PrecisionPolicy,
    budget: &'a mut InterpBudget,
}

pub enum ResultLeaf {
    Tensor(Arc<TensorInner>),
    Scalar(ReferenceScalar),
    Range(u64),
    Invalid,
}
impl Reference<'_> {
    pub fn compare_inputs(&mut self) -> Result<(), CheckError> {
        let oracle = &self.oracle;
        let budget = &mut *self.budget;
        let policy = self.policy;
        for (ordinal, tid, raw, shared) in self.observed.drain(..) {
            let subject = input_subject(ordinal);
            let expected = &oracle.tensors[tid.0 as usize];
            if let Some(bytes) = shared {
                budget.charge_work(expected.data.len() as u64)?;
                if bytes != raw.read_to_host()? {
                    return Err(CheckError::Difference(format!(
                        "{subject} read-only bytes changed"
                    )));
                }
            } else {
                compare_tensor(&subject, expected, &raw, policy, budget)?;
            }
        }

        Ok(())
    }
    pub fn compare_result(&mut self, index: usize, leaf: ResultLeaf) -> Result<(), CheckError> {
        let schema = &self.mono.entry.schema;
        let subject = result_subject(&schema.result_tree, &schema.results[index].path);
        let expected = &self.oracle.tensors[self.results[index].0 as usize];
        match leaf {
            ResultLeaf::Tensor(raw) => {
                compare_tensor(&subject, expected, &raw, self.policy, self.budget)
            }
            ResultLeaf::Scalar(actual) => compare_bits(
                &subject,
                expected,
                actual.dtype(),
                std::iter::once(actual.bits()),
                self.policy,
                self.budget,
            ),
            ResultLeaf::Range(bits) => compare_bits(
                &subject,
                expected,
                DType::U32,
                [bits & u64::from(u32::MAX), bits >> 32].into_iter(),
                self.policy,
                self.budget,
            ),
            ResultLeaf::Invalid => Err(CheckError::Difference(format!(
                "{subject} has an invalid result kind"
            ))),
        }
    }
}
// Check the snapshot before mutating it. A successful observation concerns
// this call alone, even when the caller supplied a wider input domain.
fn check_input_range(
    subject: &str,
    range: InputRange,
    values: &[ReferenceScalar],
    budget: &mut InterpBudget,
) -> Result<(), CheckError> {
    budget.charge_work(values.len() as u64)?;
    for (i, &value) in values.iter().enumerate() {
        if !input_in_range(range, value) {
            let (min, max) = (range.minimum.get(), range.maximum.get());
            return Err(CheckError::Unsupported(format!(
                "{subject}[{i}] outside declared input range [{min}, {max}]"
            )));
        }
    }
    Ok(())
}

pub struct Snapshot(Input);
enum Input {
    Scalar(ReferenceScalar),
    Tensor {
        reference: InterpTensor,
        // Keep the raw private tensor alive even after its handle is moved.
        actual: Arc<TensorInner>,
        original: Vec<u8>,
    },
}

impl Snapshot {
    pub fn scalar(value: ReferenceScalar) -> Self {
        Self(Input::Scalar(value))
    }
    pub fn tensor(actual: Arc<TensorInner>, original: Vec<u8>) -> Self {
        let dtype = snapshot_dtype(&actual).expect("admitted dense input");
        let data = payloads(&original, dtype).map(|bits| ReferenceScalar::from_bits(dtype, bits));
        let reference = InterpTensor::from_scalars(
            actual.representation(),
            actual.extents().iter().map(|&n| n as usize).collect(),
            data.collect(),
        );
        Self(Input::Tensor {
            actual,
            reference,
            original,
        })
    }
}

fn payloads(bytes: &[u8], dtype: DType) -> impl ExactSizeIterator<Item = u64> + '_ {
    let width = dtype.bytes() as usize;
    bytes.chunks_exact(width).map(move |chunk| {
        let mut bits = [0; 8];
        bits[..width].copy_from_slice(chunk);
        u64::from_le_bytes(bits)
    })
}

fn compare_tensor(
    subject: &str,
    expected: &InterpTensor,
    actual: &TensorInner,
    policy: &PrecisionPolicy,
    budget: &mut InterpBudget,
) -> Result<(), CheckError> {
    if expected.repr != actual.representation()
        || !expected
            .shape
            .iter()
            .map(|&n| n as u64)
            .eq(actual.extents().iter().copied())
    {
        return Err(CheckError::Difference(format!(
            "{subject} representation or shape differs"
        )));
    }
    let bytes = actual.read_to_host()?;
    compare_bits(
        subject,
        expected,
        expected.dtype,
        payloads(&bytes, expected.dtype),
        policy,
        budget,
    )
}

fn compare_bits(
    subject: &str,
    expected: &InterpTensor,
    dtype: DType,
    actual: impl ExactSizeIterator<Item = u64>,
    policy: &PrecisionPolicy,
    budget: &mut InterpBudget,
) -> Result<(), CheckError> {
    if expected.dtype != dtype || expected.data.len() != actual.len() {
        return Err(CheckError::Difference(format!(
            "{subject} dtype or element count differs"
        )));
    }
    budget.charge_work(actual.len() as u64)?;
    for (i, (reference, bits)) in expected.data.iter().zip(actual).enumerate() {
        let reference = reference.bits();
        if !compare_element_bits(policy, subject, dtype, reference, bits).accepted {
            return Err(CheckError::Difference(format!(
                "{subject}[{i}] expected {dtype:?} bits {reference:#x}, got {bits:#x}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_observation_preserves_wide_and_exceptional_payloads() {
        let mut budget = InterpBudget {
            remaining_bytes: 1024,
            remaining_work: 3,
        };
        let value = (1u64 << 63) + 7;
        let expected = InterpTensor::from_scalars(
            seismic_lang::registry::dense(DType::U64),
            vec![1],
            vec![ReferenceScalar::U64(value)],
        );
        assert!(compare_bits(
            "wide",
            &expected,
            DType::U64,
            payloads(&value.to_le_bytes(), DType::U64),
            &PrecisionPolicy::Exact,
            &mut budget,
        )
        .is_ok());
        let expected = InterpTensor::from_f32(vec![2], &[-0.0, f32::from_bits(0x7fc00001)]);
        assert!(matches!(
            compare_bits(
                "floats",
                &expected,
                DType::F32,
                [0x8000_0000, 0x7fc0_0002].into_iter(),
                &PrecisionPolicy::Exact,
                &mut budget,
            ),
            Err(CheckError::Difference(_))
        ));
        assert_eq!(budget.remaining_work, 0);
    }

    #[test]
    fn bounded_observation_checks_input_ranges_without_rounding_u64() {
        let mut budget = InterpBudget {
            remaining_bytes: 1024,
            remaining_work: 5,
        };
        let high = 1_u64 << 53;
        let range = InputRange::new(1.5, high as f64).unwrap();
        assert!(check_input_range(
            "i0",
            range,
            &[ReferenceScalar::U64(2), ReferenceScalar::U64(high)],
            &mut budget,
        )
        .is_ok());
        for value in [
            ReferenceScalar::U64(1),
            ReferenceScalar::U64(high + 1),
            ReferenceScalar::F32(f32::NAN.to_bits()),
        ] {
            assert!(matches!(
                check_input_range("i0", range, &[value], &mut budget),
                Err(CheckError::Unsupported(_))
            ));
        }
        assert_eq!(budget.remaining_work, 0);
    }

    #[test]
    fn bounded_observation_checks_each_element_and_preserves_nan_bits() {
        use seismic_lang::precision::{Limit, Tolerance};
        let policy = PrecisionPolicy::bounded(Tolerance {
            relative: Limit::from_finite(0.01),
            ulps: None,
            ..Tolerance::EXACT
        });
        let mut budget = InterpBudget {
            remaining_bytes: 1024,
            remaining_work: 6,
        };
        // The RMS ratio 1 / sqrt(1 + 128²) is below 1%, but the first
        // element differs by 100%. The pointwise policy must remain intact.
        assert!(1.0 / (1.0 + 128.0_f64.powi(2)).sqrt() < 0.01);
        assert!(policy.to_precision_contract().is_err());
        assert!(!policy.allows_i8_activation_quant());
        for (reference, actual, accepted) in [
            ([1., 128.], [2., 128.], false),
            ([1., 128.], [1., 129.], true),
            (
                [1., f32::from_bits(0x7fc0_0001)],
                [1., f32::from_bits(0x7fc0_0002)],
                false,
            ),
        ] {
            let expected = InterpTensor::from_f32(vec![2], &reference);
            let result = compare_bits(
                "value",
                &expected,
                DType::F32,
                actual.into_iter().map(|x| u64::from(x.to_bits())),
                &policy,
                &mut budget,
            );
            if accepted {
                assert!(result.is_ok());
            } else {
                assert!(matches!(result, Err(CheckError::Difference(_))));
            }
        }
        assert_eq!(budget.remaining_work, 0);
    }

    #[test]
    fn failed_observations_distinguish_limits_from_incomparable_results() {
        for (error, status, diagnostic) in [
            (InterpError::MemoryLimit, "resource_limit", "tensor memory"),
            (InterpError::WorkLimit, "resource_limit", "reference work"),
            (InterpError::EncodedInput, "unsupported", "bounded decode"),
            (
                InterpError::CheckFailed(517),
                "unsupported",
                "reference check 517",
            ),
        ] {
            let policy = PrecisionPolicy::Exact;
            let mut observation = Observation::new(&policy, 1024, 10);
            observation.budget.charge_work(4).unwrap();
            let report = observation.finish(Err(error.into())).unwrap();
            assert_eq!(report.status, status);
            assert!(report.diagnostic.contains(diagnostic));
            assert_eq!(report.work_units, 4);
        }
    }

    #[test]
    fn checked_dynamic_entries_lower_to_the_declared_tensor_roles() {
        use seismic_lang::program::monomorphize_entry;
        use seismic_loop_ir::TensorRole::{InOut, Input, Output};

        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{check_module, parse_module, StagedBindings};
        let source = "
fn affine<dim N>(x: &[N] f32, scale: f32) -> [N] f32 { par for i in 0..N { x[i] * scale } }
fn write<dim N>(x: &[N] f32, y: &mut [N] f32) { par for i in 0..N { y[i] = x[i]; } }
fn consume<dim N>(x: [N] f32) -> [N] f32 { par for i in 0..N { x[i] = x[i] + 1.0; } x }
";
        let module = check_module(source, &parse_module(source).unwrap()).unwrap();
        for (name, inputs, results) in [
            ("affine", vec![Input], 1),
            ("write", vec![Input, InOut], 0),
            ("consume", vec![InOut], 1),
        ] {
            let mono = monomorphize_entry(
                &module,
                name,
                StagedBindings::default(),
                PrecisionContract::Exact,
            )
            .unwrap();
            let lifted = lift_monomorphized_entry(&mono).unwrap();
            let program = lower_computation_to_loop_ir(&lifted.program).unwrap();
            assert_eq!(lifted.result_tensors.len(), results, "{name}");
            for id in &lifted.result_tensors {
                assert_eq!(program.tensors[id.0 as usize].role, Output, "{name}");
            }
            let roles: Vec<_> = lifted
                .param_tensors
                .values()
                .map(|id| program.tensors[id.0 as usize].role)
                .collect();
            assert_eq!(roles, inputs, "{name}");
        }
    }
}
