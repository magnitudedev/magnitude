//! Caller-side invocation contract and validation at the call boundary (§12).

use crate::errors::InvocationError;
use seismic_lang::entry::{CallSchema, CompiledDimensionInferencePlan, ParameterKind};
use seismic_lang::expr::compiled::{CompiledNat, CompiledPredicate, InvocationValues};
use seismic_lang::expr::{PartialAssignment, SymbolValue};
use seismic_lang::ids::{ModuleHash, RepresentationId, StableEntryId};
use std::sync::Arc;

/// A caller-side tensor descriptor, as generated bindings present it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDescriptor {
    pub device: DeviceIdentity,
    pub representation: RepresentationId,
    pub extents: Vec<u64>,
    pub strides: Vec<u64>,
    /// The identity of the storage the view lies in, and its byte range
    /// there: what identifies the tensor's storage to its holders (a host
    /// binding's validity gate keys on it). Binding is checked by the
    /// bytes the runtime binds, not by this.
    pub allocation: u64,
    pub byte_offset: u64,
    pub byte_len: u64,
}

/// Opaque device identity for `WrongDevice` checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceIdentity(pub u64);

/// A caller-side argument.
#[derive(Clone, Debug, PartialEq)]
pub enum ArgumentValue {
    Tensor(TensorDescriptor),
    F32(f32),
    /// IEEE-754 binary16 bits.  The public crate supplies the typed wrapper;
    /// this private ABI does not silently widen a source `f16` argument.
    F16(u16),
    /// bfloat16 bits.  The public crate supplies the typed wrapper.
    BF16(u16),
    I32(i32),
    U32(u32),
    U64(u64),
    Bool(bool),
    Index(seismic_lang::expr::BigUint),
    Range {
        start: seismic_lang::expr::BigUint,
        end: seismic_lang::expr::BigUint,
    },
}

/// The complete executable invocation contract. Symbolic schema expressions
/// are compiled exactly once while the entry arena still exists; runtime
/// never retains an arena or attempts to reconstruct shape equations.
#[derive(Debug)]
#[doc(hidden)]
pub struct InvocationContract {
    entry: StableEntryId,
    module: ModuleHash,
    schema: Arc<CallSchema>,
    dimension_inference: CompiledDimensionInferencePlan,
    target_domain: CompiledPredicate,
    parameters: Vec<ParameterContract>,
}

#[derive(Debug)]
#[doc(hidden)]
pub enum ParameterContract {
    /// Its extents are checked by the contract's dimension inference.
    Tensor,
    Scalar,
    Index { bound: CompiledNat },
    Range { bound: CompiledNat },
}

impl InvocationContract {
    pub fn schema(&self) -> &CallSchema {
        &self.schema
    }
    pub fn entry(&self) -> StableEntryId {
        self.entry
    }
    pub fn module(&self) -> ModuleHash {
        self.module
    }

    #[doc(hidden)]
    pub fn from_parts(
        entry: StableEntryId,
        module: ModuleHash,
        schema: Arc<CallSchema>,
        dimension_inference: CompiledDimensionInferencePlan,
        target_domain: CompiledPredicate,
        parameters: Vec<ParameterContract>,
    ) -> Self {
        Self {
            entry,
            module,
            schema,
            dimension_inference,
            target_domain,
            parameters,
        }
    }

    /// Compiles the public invocation contract of an entry without creating a
    /// candidate domain. Direct native entry points use this path: they still get
    /// the ordinary Seismic call-boundary validation, but perform no
    /// implementation search, solving, scheduling, or portfolio construction.
    #[doc(hidden)]
    pub fn compile_entry(entry: &seismic_lang::entry::LogicalEntry) -> Self {
        let fixed = PartialAssignment::new();
        let arena = entry.arena();
        let schema = entry.schema();
        let parameters = schema
            .parameters()
            .iter()
            .map(|parameter| match &parameter.kind {
                ParameterKind::Tensor { .. } => ParameterContract::Tensor,
                ParameterKind::Scalar { .. } => ParameterContract::Scalar,
                ParameterKind::Index { bound, .. } => ParameterContract::Index {
                    bound: arena.compile_nat(*bound),
                },
                ParameterKind::Range { bound, .. } => ParameterContract::Range {
                    bound: arena.compile_nat(*bound),
                },
            })
            .collect();
        Self {
            entry: entry.identity(),
            module: entry.module_hash(),
            schema: entry.shared_schema(),
            dimension_inference: schema.compile_dimension_inference(arena, &fixed),
            target_domain: arena.compile_bool(entry.domain().predicate().node()),
            parameters,
        }
    }
}

/// Validates one invocation against the schema and target domain, binding
/// every call dimension and scalar symbol. This is the single validator
/// generated bindings call; it runs before any allocation (§12.2).
pub fn validate_invocation(
    contract: &InvocationContract,
    device: DeviceIdentity,
    arguments: &[ArgumentValue],
) -> Result<InvocationValues, InvocationError> {
    internals::validate_invocation(contract, device, arguments)
}

mod internals {
    use super::*;

    pub(super) fn validate_invocation(
        contract: &InvocationContract,
        device: DeviceIdentity,
        arguments: &[ArgumentValue],
    ) -> Result<InvocationValues, InvocationError> {
        let schema = contract.schema();
        if arguments.len() != schema.parameters().len() {
            panic!("generated argument arity does not match its content-addressed call schema");
        }

        let mut values = InvocationValues::new();

        // Observe every input tensor axis in the schema's canonical order,
        // then execute the sealed construction-time elimination plan, which
        // checks every axis against its extent. There is no runtime search
        // and no caller-supplied shape metadata.
        let mut observations = Vec::new();
        for (parameter, argument) in schema.parameters().iter().zip(arguments) {
            match (&parameter.kind, argument) {
                (ParameterKind::Tensor { axes, .. }, ArgumentValue::Tensor(tensor)) => {
                    if tensor.extents.len() != axes.len() {
                        return Err(InvocationError::ShapeMismatch {
                            parameter: parameter_label(parameter),
                            axis: u32::try_from(tensor.extents.len().min(axes.len()))
                                .unwrap_or(u32::MAX),
                        });
                    }
                    observations.extend_from_slice(&tensor.extents);
                }
                (ParameterKind::Tensor { .. }, _) => {
                    panic!("generated tensor Rust type disagrees with its checked schema")
                }
                _ => {}
            }
        }
        if observations.len() != contract.dimension_inference.observation_count() {
            panic!("sealed dimension observation count disagrees with its call schema");
        }
        if let Err(failure) = contract
            .dimension_inference
            .infer(&observations, &mut values)
        {
            let (parameter, axis) = observation_location(schema, failure.observation())
                .unwrap_or_else(|| panic!("sealed dimension plan names an absent observation"));
            return Err(InvocationError::ShapeMismatch {
                parameter: parameter_label(parameter),
                axis: u32::try_from(axis).unwrap_or(u32::MAX),
            });
        }

        // Bind source scalar symbols with their exact sorts.
        for (parameter, argument) in schema.parameters().iter().zip(arguments) {
            match (&parameter.kind, argument) {
                (ParameterKind::Tensor { .. }, ArgumentValue::Tensor(_)) => {}
                (ParameterKind::Scalar { dtype, symbol }, value) => {
                    let value = scalar_value(*dtype, value).unwrap_or_else(|| {
                        panic!("generated scalar Rust type disagrees with its checked schema")
                    });
                    values.bind(*symbol, value);
                }
                (ParameterKind::Index { symbol, .. }, ArgumentValue::Index(value)) => {
                    values.bind(*symbol, SymbolValue::Nat(value.clone()));
                }
                (
                    ParameterKind::Range { start, end, .. },
                    ArgumentValue::Range {
                        start: first,
                        end: last,
                    },
                ) => {
                    values.bind(*start, SymbolValue::Nat(first.clone()));
                    values.bind(*end, SymbolValue::Nat(last.clone()));
                }
                _ => panic!("generated argument kind disagrees with its checked schema"),
            }
        }

        for ((parameter, argument), expected) in schema
            .parameters()
            .iter()
            .zip(arguments)
            .zip(&contract.parameters)
        {
            match (&parameter.kind, argument, expected) {
                (
                    ParameterKind::Tensor { representation, .. },
                    ArgumentValue::Tensor(tensor),
                    ParameterContract::Tensor,
                ) => {
                    if tensor.device != device {
                        return Err(InvocationError::WrongDevice {
                            parameter: parameter_label(parameter),
                        });
                    }
                    if tensor.representation != *representation {
                        return Err(InvocationError::WrongRepresentation {
                            parameter: parameter_label(parameter),
                        });
                    }
                    if !valid_tensor_descriptor(tensor) {
                        return Err(InvocationError::InvalidTensorDescriptor {
                            parameter: parameter_label(parameter),
                        });
                    }
                }
                (ParameterKind::Scalar { .. }, _, ParameterContract::Scalar) => {}
                (
                    ParameterKind::Index { .. },
                    ArgumentValue::Index(value),
                    ParameterContract::Index { bound },
                ) => {
                    let bound = bound.evaluate(&values).unwrap_or_else(|error| {
                        panic!("checked index bound is not total after argument binding: {error:?}")
                    });
                    if value >= &bound {
                        return Err(InvocationError::ScalarOutOfDomain {
                            parameter: parameter_label(parameter),
                        });
                    }
                }
                (
                    ParameterKind::Range { .. },
                    ArgumentValue::Range { start, end },
                    ParameterContract::Range { bound },
                ) => {
                    let bound = bound.evaluate(&values).unwrap_or_else(|error| {
                        panic!("checked range bound is not total after argument binding: {error:?}")
                    });
                    if start > end || end > &bound {
                        return Err(InvocationError::ScalarOutOfDomain {
                            parameter: parameter_label(parameter),
                        });
                    }
                }
                _ => panic!("compiled invocation contract disagrees with its call schema"),
            }
        }

        match contract.target_domain.evaluate(&values) {
            Ok(true) => Ok(values),
            Ok(false) | Err(_) => Err(InvocationError::OutsideTargetDomain),
        }
    }

    /// The public descriptor's range is the exact affine footprint that the
    /// invocation will bind. This is checked before any reached schedule step;
    /// execution may then treat its tensor geometry as an admitted value.
    pub(super) fn valid_tensor_descriptor(tensor: &TensorDescriptor) -> bool {
        seismic_lang::registry::valid_concrete_view(
            tensor.representation,
            &tensor.extents,
            &tensor.strides,
            tensor.byte_offset,
            tensor.byte_len,
        )
    }

    fn parameter_label(parameter: &seismic_lang::entry::Parameter) -> String {
        let mut label = parameter.name.clone();
        for child in &parameter.path {
            label.push('.');
            label.push_str(&child.to_string());
        }
        label
    }

    fn observation_location(
        schema: &CallSchema,
        mut observation: usize,
    ) -> Option<(&seismic_lang::entry::Parameter, usize)> {
        for parameter in schema.parameters() {
            let ParameterKind::Tensor { axes, .. } = &parameter.kind else {
                continue;
            };
            if observation < axes.len() {
                return Some((parameter, observation));
            }
            observation -= axes.len();
        }
        None
    }

    fn scalar_value(
        dtype: seismic_lang::types::DType,
        value: &ArgumentValue,
    ) -> Option<SymbolValue> {
        match (dtype, value) {
            (seismic_lang::types::DType::F32, ArgumentValue::F32(value)) => {
                Some(SymbolValue::F32(*value))
            }
            (seismic_lang::types::DType::F16, ArgumentValue::F16(value)) => {
                Some(SymbolValue::F16(*value))
            }
            (seismic_lang::types::DType::BF16, ArgumentValue::BF16(value)) => {
                Some(SymbolValue::BF16(*value))
            }
            (seismic_lang::types::DType::I32, ArgumentValue::I32(value)) => {
                Some(SymbolValue::I32(*value))
            }
            (seismic_lang::types::DType::U32, ArgumentValue::U32(value)) => {
                Some(SymbolValue::U32(*value))
            }
            (seismic_lang::types::DType::U64, ArgumentValue::U64(value)) => {
                Some(SymbolValue::U64(*value))
            }
            (seismic_lang::types::DType::Bool, ArgumentValue::Bool(value)) => {
                Some(SymbolValue::Bool(*value))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod descriptor_tests {
    use super::*;

    #[test]
    fn admitted_strided_descriptor_has_an_exact_aligned_footprint() {
        let descriptor = TensorDescriptor {
            device: DeviceIdentity(1),
            representation: seismic_lang::registry::dense(seismic_lang::types::DType::F32),
            extents: vec![2, 3],
            strides: vec![1, 2],
            allocation: 7,
            byte_offset: 4,
            byte_len: 24,
        };
        assert!(internals::valid_tensor_descriptor(&descriptor));
        assert!(!internals::valid_tensor_descriptor(&TensorDescriptor {
            byte_len: 20,
            ..descriptor.clone()
        }));
        assert!(!internals::valid_tensor_descriptor(&TensorDescriptor {
            byte_offset: 2,
            ..descriptor.clone()
        }));
        assert!(!internals::valid_tensor_descriptor(&TensorDescriptor {
            strides: vec![u64::MAX, 2],
            ..descriptor.clone()
        }));
        assert!(!internals::valid_tensor_descriptor(&TensorDescriptor {
            byte_offset: u64::MAX - 3,
            ..descriptor
        }));
    }
}
