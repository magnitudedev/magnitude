//! Name precision-policy subjects and compare individual tensor elements.

use seismic_lang::precision::PrecisionPolicy;

mod comparison;
pub use comparison::{compare_element, compare_element_bits, input_in_range, ElementComparison};

/// Canonical result and writable-input subjects shared by compilation and native validation.
pub fn result_subject(path: &[u32]) -> String {
    if path.is_empty() {
        "value".to_owned()
    } else {
        format!(
            "r{}",
            path.iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join("_")
        )
    }
}

pub fn input_subject(ordinal: usize) -> String {
    format!("i{ordinal}")
}

pub fn validate_subject_names(
    policy: &PrecisionPolicy,
    names: impl FnOnce() -> Vec<String>,
) -> Result<(), String> {
    if let PrecisionPolicy::Bounded { outputs, .. } = policy {
        let names = names();
        for name in outputs.keys() {
            if !names.contains(name) {
                return Err(format!(
                    "unknown numerical subject {name}; available subjects: {names:?}"
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::precision::Tolerance;

    #[test]
    fn policy_subjects_resolve_to_the_declared_results_and_writable_parameters() {
        let mut policy = PrecisionPolicy::bounded(Tolerance::EXACT);
        let PrecisionPolicy::Bounded { outputs, .. } = &mut policy else {
            unreachable!()
        };
        outputs.insert(result_subject(&[0, 1]), Tolerance::EXACT);
        outputs.insert(input_subject(2), Tolerance::EXACT);

        let subjects = || vec![result_subject(&[0, 1]), input_subject(2)];
        assert_eq!(validate_subject_names(&policy, subjects), Ok(()));
        let error = validate_subject_names(&policy, || vec![result_subject(&[0, 1])]).unwrap_err();
        assert!(error.contains("unknown numerical subject i2"));
    }
}
