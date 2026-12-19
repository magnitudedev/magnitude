//! Recognition over the registered model families (integration spec §4.3;
//! the list is `magnitude_family_registry::FAMILIES`). Exactly one family
//! must claim a package's architecture. Whether that family admits the
//! file's feature set is its inspection's decision, which names every
//! feature it refuses.

use crate::error::{UnsupportedModel, UnsupportedReason};
use magnitude_artifacts::gguf::{Directory, Value};
use magnitude_family_contracts::ModelFamily;
use magnitude_family_registry::FAMILIES;

/// The architectures a separate drafter's GGUF may declare: a DFlash-family
/// block drafter, a Gemma 4 assistant, a Qwen4 prediction head, and a
/// NemoChonk MTP head ([`crate::host::bind_draft`] interprets each).
const DRAFTER_ARCHITECTURES: &[&str] = &[
    magnitude_family_dflash::ARCHITECTURE,
    magnitude_family_gemma4::ASSISTANT_ARCHITECTURE,
    magnitude_family_qwen4exp::FAMILY_ID,
    magnitude_family_registry::NEMOCHONK_ARCHITECTURE,
    magnitude_family_registry::MISTRAL5_ARCHITECTURE,
];

/// The `general.architecture` values the engine recognizes, as targets and
/// as separate drafters. Recognition is not admission: a recognized file
/// may still be refused for its feature set. `withheld` are the target
/// architectures whose family is withheld from serving, each with why
/// ([`ModelFamily::withheld`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Architectures {
    pub targets: Vec<&'static str>,
    pub drafters: Vec<&'static str>,
    pub withheld: Vec<(&'static str, &'static str)>,
}

pub fn architectures() -> Architectures {
    Architectures {
        targets: FAMILIES
            .iter()
            .flat_map(|family| family.architectures().iter().copied())
            .collect(),
        drafters: DRAFTER_ARCHITECTURES.to_vec(),
        withheld: FAMILIES
            .iter()
            .filter_map(|family| Some((family.architectures(), family.withheld()?)))
            .flat_map(|(architectures, reason)| {
                architectures
                    .iter()
                    .map(move |architecture| (*architecture, reason))
            })
            .collect(),
    }
}

/// The one family that claims `target`'s architecture.
pub fn recognize(target: &Directory) -> Result<&'static dyn ModelFamily, UnsupportedModel> {
    let Some(architecture) = target
        .value("general.architecture")
        .and_then(Value::string)
        .filter(|architecture| !architecture.is_empty())
    else {
        return Err(UnsupportedModel::unreadable(
            "the header names no architecture",
        ));
    };
    let mut matches = FAMILIES
        .iter()
        .copied()
        .filter(|family| family.recognizes(target));
    match (matches.next(), matches.next()) {
        (Some(family), None) => Ok(family),
        (None, _) => Err(UnsupportedModel::reason(
            UnsupportedReason::Architecture {
                architecture: architecture.to_owned(),
            },
            format!("no registered model family recognizes architecture {architecture:?}"),
        )),
        (Some(first), Some(second)) => Err(UnsupportedModel::reason(
            UnsupportedReason::Architecture {
                architecture: architecture.to_owned(),
            },
            format!(
                "architecture {architecture:?} is claimed by both the {} and {} families",
                first.name(),
                second.name()
            ),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_artifacts::gguf::{ByteOrder, Metadata, Scalar};

    fn declaring(architecture: &str) -> Directory {
        Directory {
            version: 3,
            byte_order: ByteOrder::Little,
            alignment: 32,
            data_offset: 0,
            metadata: vec![Metadata {
                name: "general.architecture".into(),
                value: Value::Scalar(Scalar::String(architecture.into())),
            }],
            tensors: Vec::new(),
        }
    }

    /// DeepSeek V4.1 (`deepseek41`) has a family; V4 (`deepseek4`) has
    /// none.
    #[test]
    fn deepseek_v41_is_recognized() {
        let Ok(family) = recognize(&declaring("deepseek41")) else {
            panic!("a family recognizes deepseek41");
        };
        assert_eq!(family.name(), "deepseek41");
    }

    #[test]
    fn an_unrecognized_architecture_is_named() {
        for architecture in ["deepseek4", "qwen3"] {
            let Err(unsupported) = recognize(&declaring(architecture)) else {
                panic!("no family recognizes {architecture}");
            };
            assert_eq!(
                unsupported.reasons,
                [UnsupportedReason::Architecture {
                    architecture: architecture.into()
                }]
            );
        }
    }

    #[test]
    fn a_header_naming_no_architecture_is_unreadable_never_an_empty_architecture() {
        let mut silent = declaring("");
        for metadata in [silent.metadata.clone(), Vec::new()] {
            silent.metadata = metadata;
            let Err(unsupported) = recognize(&silent) else {
                panic!("nothing recognizes a header without an architecture");
            };
            assert_eq!(unsupported.reasons, [UnsupportedReason::Unreadable]);
        }
    }

    #[test]
    fn every_listed_architecture_is_recognized_by_exactly_one_family() {
        let architectures = architectures();
        for architecture in &architectures.targets {
            assert!(
                recognize(&declaring(architecture)).is_ok(),
                "{architecture}"
            );
        }
        assert!(architectures.targets.contains(&"llama"));
        assert!(architectures.targets.contains(&"nemochonk"));
        assert!(architectures.targets.contains(&"mistral5"));
        assert!(architectures.drafters.contains(&"nemochonk"));
        assert!(architectures.drafters.contains(&"mistral5"));
        assert!(architectures.drafters.contains(&"dflash"));
        assert!(!architectures.targets.contains(&"dflash"));
    }
}
