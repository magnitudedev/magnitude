//! Check a concrete call on private copies. The reference is the exact,
//! unscheduled program, before target scheduling, emission and dispatch.
use super::*;
use seismic_lang::program::{monomorphize_entry, ValueTreeShape};
use seismic_lang::reference_math::ReferenceScalar;
pub use seismic_runtime::observation::CheckReport;
use seismic_runtime::observation::{
    CheckError, Observation, ObservationError, ResultLeaf, Snapshot,
};

enum Failure {
    Invocation(Error),
    Check(CheckError),
}

impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        Self::Invocation(error)
    }
}
impl From<CheckError> for Failure {
    fn from(error: CheckError) -> Self {
        Self::Check(error)
    }
}

impl Kernel {
    pub fn check(
        &self,
        args: &[Value],
        policy: PrecisionPolicy,
        memory_bytes: u64,
        work_limit: u64,
    ) -> Result<CheckReport, Error> {
        self.function.validate_policy(&policy)?;
        if matches!(policy, PrecisionPolicy::Unconstrained) {
            return Err(Error::new(
                "ValueError",
                "a correctness check requires exact or bounded comparison",
            ));
        }

        let mut observation = Observation::new(&policy, memory_bytes, work_limit);
        let outcome = match self.check_private(args, &mut observation) {
            Ok(()) => Ok(()),
            Err(Failure::Invocation(error)) => return Err(error),
            Err(Failure::Check(error)) => Err(error),
        };
        observation.finish(outcome).map_err(|error| match error {
            ObservationError::Tensor(e) => e.into(),
            ObservationError::Dispatch(e) => e.into(),
            ObservationError::InvalidPolicy(e) => Error::new("ValueError", e),
        })
    }
    fn check_private(
        &self,
        args: &[Value],
        observation: &mut Observation<'_>,
    ) -> Result<(), Failure> {
        if self.is_native() {
            return Err(CheckError::Unsupported(
                "direct-native preparation has no bounded observation admission".into(),
            )
            .into());
        }

        let mut tensors = Vec::new();
        for value in args {
            collect_tensors(value, &mut tensors);
        }
        // Validate originals, admit all concrete copies and take one consistent
        // image under the ordinary invocation locks. The common validator
        // excludes overlapping writers and aliased moves. Repeated reads and
        // disjoint slices can be copied independently.
        let mut inputs = Vec::new();
        let (private, admission) = with_locked_storages(tensors, || -> Result<_, Failure> {
            let bound = self.validate_inputs_locked(args)?;
            let admission = observation.admit(
                self.device().inner(),
                &self.formed,
                &bound.dispatch(&self.function),
            )?;
            let private = args
                .iter()
                .map(|value| snapshot(&self.charges, value, &mut inputs))
                .collect::<Result<Vec<_>, _>>()?;
            Ok((private, admission))
        })?;

        let mono = monomorphize_entry(
            self.function.program(),
            self.function.name(),
            self.formed.prepared().bindings().clone(),
            PrecisionContract::Exact,
        )
        .map_err(|e| Error::new("SourceError", e))?;

        let mut reference = observation.reference(&mono, admission, inputs)?;
        let actual = self.call(&private)?;
        reference.compare_inputs()?;
        compare_results(
            &mono.entry.schema.result_tree,
            &actual,
            &mut |index, value| {
                let leaf = match value {
                    Value::Tensor(t) => ResultLeaf::Tensor(t.raw()?.inner().clone()),
                    Value::Scalar(s @ Scalar::Range(..)) => {
                        ResultLeaf::Range(scalar_payload(s)?.bits())
                    }
                    Value::Scalar(s) => ResultLeaf::Scalar(scalar_payload(s)?),
                    _ => ResultLeaf::Invalid,
                };
                Ok(reference.compare_result(index, leaf)?)
            },
        )
    }
}

fn snapshot(
    charges: &crate::Charges,
    v: &Value,
    inputs: &mut Vec<Snapshot>,
) -> Result<Value, Error> {
    Ok(match v {
        Value::Unit => Value::Unit,
        Value::Tuple(items) => Value::Tuple(
            items
                .iter()
                .map(|item| snapshot(charges, item, inputs))
                .collect::<Result<_, _>>()?,
        ),
        Value::Tensor(t) | Value::Move(t) => {
            let raw = t.raw()?;
            let bytes = raw.read_to_host()?;
            let private = Tensor::from_host(charges, raw.element(), raw.extents(), &bytes)?;

            inputs.push(Snapshot::tensor(private.raw()?.inner().clone(), bytes));
            if matches!(v, Value::Move(_)) {
                Value::Move(private)
            } else {
                Value::Tensor(private)
            }
        }
        Value::Scalar(scalar) => {
            // Optional inputs use signed storage, while scalar results use
            // unsigned cells. Preserve all bits of the reserved absent code.
            let payload = scalar_payload(scalar)?;
            inputs.push(Snapshot::scalar(match scalar {
                Scalar::OptIndex(_) => ReferenceScalar::I32(payload.bits() as i32),
                _ => payload,
            }));
            v.clone()
        }
    })
}

fn scalar_payload(value: &Scalar) -> Result<ReferenceScalar, Error> {
    Ok(match value.as_arg()? {
        ScalarArg::F32(x) => ReferenceScalar::F32(x.to_bits()),
        ScalarArg::U16(x) if matches!(value, Scalar::BF16(_)) => ReferenceScalar::BF16(x),
        ScalarArg::U16(x) => ReferenceScalar::F16(x),
        ScalarArg::I32(x) => ReferenceScalar::I32(x),
        ScalarArg::U32(x) => ReferenceScalar::U32(x),
        ScalarArg::U64(x) => ReferenceScalar::U64(x),
        ScalarArg::Bool(x) => ReferenceScalar::Bool(x),
        ScalarArg::Range(start, end) => ReferenceScalar::U64((end << 32) | start),
        ScalarArg::OptIndex(index) => ReferenceScalar::U32(
            seismic_lang::program::types::encode_optional_index(index)
                .ok_or_else(|| Error::new("InvocationError", "invalid optional index"))?,
        ),
    })
}

fn compare_results(
    tree: &ValueTreeShape,
    value: &Value,
    compare: &mut impl FnMut(usize, &Value) -> Result<(), Failure>,
) -> Result<(), Failure> {
    match (tree, value) {
        (ValueTreeShape::Unit, Value::Unit) => Ok(()),
        (ValueTreeShape::Leaf(i), leaf) => compare(*i, leaf),
        (ValueTreeShape::Tuple(children), Value::Tuple(items)) if children.len() == items.len() => {
            for (child, item) in children.iter().zip(items) {
                compare_results(child, item, compare)?;
            }
            Ok(())
        }
        _ => Err(CheckError::Difference("result structure differs".into()).into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_flat_counts_do_not_hide_a_wrong_result_tree() {
        let tree = ValueTreeShape::Tuple(vec![
            ValueTreeShape::Leaf(0),
            ValueTreeShape::Tuple(vec![ValueTreeShape::Leaf(1)]),
        ]);
        let leaf = Value::Scalar(Scalar::U32(1));
        let flat = Value::Tuple(vec![leaf.clone(), leaf.clone()]);
        assert!(matches!(
            compare_results(&tree, &flat, &mut |_, _| Ok(())),
            Err(Failure::Check(CheckError::Difference(_)))
        ));
        let nested = Value::Tuple(vec![leaf.clone(), Value::Tuple(vec![leaf])]);
        let mut indices = Vec::new();
        assert!(compare_results(&tree, &nested, &mut |index, _| {
            indices.push(index);
            Ok(())
        })
        .is_ok());
        assert_eq!(indices, [0, 1]);
    }
}
