//! Which lab develops a model, from the catalog's lab table. A catalog model names its lab. Any
//! other model is attributed by what it carries: the organization of its Hugging Face repository,
//! else the organization of a repository its GGUF declares as a base model, else the lab of the
//! catalog model whose shape it has, else the lab of the catalog family whose architecture it
//! declares. Without any of them its developer is unknown.

use std::collections::BTreeMap;

use magnitude_service_contracts::models::{
    LabId, ModelDeveloper, ModelId, ParsedModelId,
};

pub struct ModelDevelopers {
    labs: Vec<Lab>,
    catalog_repositories: BTreeMap<String, LabId>,
    architecture_labs: BTreeMap<String, LabId>,
}

struct Lab {
    developer: ModelDeveloper,
    organizations: Vec<String>,
}

/// What a model shows of its origin. `base_repositories` are the
/// `owner/repository` names its GGUF declares as base models.
#[derive(Clone, Copy, Default)]
pub struct DeveloperEvidence<'a> {
    pub repository: Option<&'a str>,
    pub base_repositories: &'a [String],
    pub variant_of: Option<&'a ModelId>,
    pub architecture: Option<&'a str>,
}

impl ModelDevelopers {
    /// `labs` pairs each developer with its Hugging Face organizations; `catalog_repositories` maps
    /// each curated target repository (lowercased) to its lab, and `architecture_labs` maps each
    /// catalog family's declared GGUF architecture (lowercased) to its lab, both of which `labs`
    /// holds.
    pub(crate) fn new(
        labs: impl IntoIterator<Item = (ModelDeveloper, Vec<String>)>,
        catalog_repositories: BTreeMap<String, LabId>,
        architecture_labs: BTreeMap<String, LabId>,
    ) -> Self {
        Self {
            labs: labs
                .into_iter()
                .map(|(developer, organizations)| Lab {
                    developer,
                    organizations: organizations
                        .iter()
                        .map(|organization| organization.to_lowercase())
                        .collect(),
                })
                .collect(),
            catalog_repositories,
            architecture_labs,
        }
    }

    fn lab_developer(&self, lab: &LabId) -> Option<ModelDeveloper> {
        self.labs
            .iter()
            .find(|candidate| candidate.developer.lab == *lab)
            .map(|lab| lab.developer.clone())
    }

    #[must_use]
    pub fn resolve(&self, evidence: DeveloperEvidence<'_>) -> Option<ModelDeveloper> {
        evidence
            .repository
            .and_then(|repository| self.repository(repository))
            .or_else(|| {
                evidence
                    .base_repositories
                    .iter()
                    .find_map(|repository| self.repository(repository))
            })
            .or_else(|| match evidence.variant_of?.parsed() {
                ParsedModelId::HuggingFace { repository_id, .. } => self
                    .catalog_repositories
                    .get(&repository_id.as_str().to_lowercase())
                    .and_then(|lab| self.lab_developer(lab)),
                ParsedModelId::Local { .. } => None,
            })
            .or_else(|| {
                let architecture = evidence.architecture?.to_lowercase();
                self.architecture_labs
                    .get(&architecture)
                    .and_then(|lab| self.lab_developer(lab))
            })
    }

    fn repository(&self, repository: &str) -> Option<ModelDeveloper> {
        let (organization, _) = repository.split_once('/')?;
        let organization = organization.to_lowercase();
        self.labs
            .iter()
            .find(|lab| lab.organizations.contains(&organization))
            .map(|lab| lab.developer.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn developers() -> &'static ModelDevelopers {
        crate::catalog::model_developers()
    }

    fn lab(developer: Option<ModelDeveloper>) -> Option<String> {
        developer.map(|developer| developer.lab.0)
    }

    #[test]
    fn a_repository_organization_decides_first_ignoring_case() {
        let gemma = "hf:unsloth/gemma-4-12B-it-qat-GGUF/gemma-4-12b-it-qat-UD-Q4_K_XL.gguf"
            .parse::<ModelId>()
            .unwrap();
        let bases = ["google/gemma-4-12b-it".to_owned()];
        assert_eq!(
            lab(developers().resolve(DeveloperEvidence {
                repository: Some("qwen/Qwen3.5-4B"),
                base_repositories: &bases,
                variant_of: Some(&gemma),
                architecture: Some("ergo"),
            })),
            Some("alibaba".to_owned())
        );
    }

    #[test]
    fn a_quant_uploader_falls_back_to_its_base_model_then_its_explore_shape() {
        let gemma = "hf:unsloth/gemma-4-12B-it-qat-GGUF/gemma-4-12b-it-qat-UD-Q4_K_XL.gguf"
            .parse::<ModelId>()
            .unwrap();
        let bases = ["someone/merge".to_owned(), "nvidia/nemotron-3.5".to_owned()];
        assert_eq!(
            lab(developers().resolve(DeveloperEvidence {
                repository: Some("unsloth/Nemotron-GGUF"),
                base_repositories: &bases,
                variant_of: Some(&gemma),
                architecture: Some("ergo"),
            })),
            Some("nvidia".to_owned())
        );
        assert_eq!(
            lab(developers().resolve(DeveloperEvidence {
                repository: Some("unsloth/gemma-GGUF"),
                base_repositories: &[],
                variant_of: Some(&gemma),
                architecture: Some("ergo"),
            })),
            Some("google".to_owned())
        );
        assert_eq!(
            lab(developers().resolve(DeveloperEvidence {
                repository: Some("magnitudedev/Ergo-GGUF"),
                architecture: Some("ergo"),
                ..DeveloperEvidence::default()
            })),
            Some("amazon".to_owned())
        );
        assert_eq!(
            lab(developers().resolve(DeveloperEvidence {
                repository: Some("antirez/ergo-gguf"),
                architecture: Some("ERGO"),
                ..DeveloperEvidence::default()
            })),
            Some("amazon".to_owned())
        );
        assert_eq!(
            lab(developers().resolve(DeveloperEvidence {
                repository: Some("unsloth/unknown-GGUF"),
                ..DeveloperEvidence::default()
            })),
            None
        );
    }
}
