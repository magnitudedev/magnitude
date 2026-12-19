//! Qwen4 experimental as a registered model family.

use crate::{FAMILY_ID, FAMILY_IDS, inspect_components};
use magnitude_artifacts::{PackageIdentity, gguf::Directory};
use magnitude_family_contracts::{
    FamilyError, FamilyInputAdapter, MarkerTokens, ModelDefinition, ModelFamily, SublayerIndex,
    TapPoint,
};
use magnitude_family_qwen::inputs::{QwenImageTokens, QwenInputAdapter};

/// The text one image renders as in the Qwen chat template: the image pad
/// between the vision delimiters, which input preparation expands to the
/// image's merged patch rows.
const IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

pub struct Qwen4ExpFamily;

impl ModelFamily for Qwen4ExpFamily {
    fn name(&self) -> &'static str {
        FAMILY_ID
    }

    fn architectures(&self) -> &'static [&'static str] {
        FAMILY_IDS
    }

    fn inspect(
        &self,
        target: &Directory,
        projector: Option<&Directory>,
        identity: PackageIdentity,
    ) -> Result<ModelDefinition, FamilyError> {
        inspect_components(target, projector, identity)
    }

    fn input_adapter(
        &self,
        definition: &ModelDefinition,
        markers: &dyn MarkerTokens,
    ) -> Result<FamilyInputAdapter, FamilyError> {
        let image_tokens = definition
            .vision
            .as_ref()
            .map(|_| {
                QwenImageTokens::new(
                    markers.marker("<|image_pad|>")?,
                    markers.marker("<|vision_start|>")?,
                    markers.marker("<|vision_end|>")?,
                )
                .map_err(|error| FamilyError::invalid(error.to_string()))
            })
            .transpose()?;
        Ok(Box::new(QwenInputAdapter::new(FAMILY_IDS, image_tokens)))
    }

    fn media_placeholder(&self, definition: &ModelDefinition) -> Option<&'static str> {
        definition.vision.as_ref().map(|_| IMAGE_PLACEHOLDER)
    }

    /// Qwen4 drafts (converted from HF/SGLang `dflash_config.target_layer_ids`)
    /// name target layers by 0-based completed layer index: `layer < blocks`
    /// taps the mixed sublayer input entering layer `layer + 1` (or `Exit`
    /// when `layer + 1 == blocks`), and `layer == blocks` taps `Exit`.
    fn layer_entry(
        &self,
        definition: &ModelDefinition,
        layer: u64,
    ) -> Result<TapPoint, FamilyError> {
        let blocks = definition.decoder.blocks.len() as u64;
        match layer.cmp(&blocks) {
            std::cmp::Ordering::Less => {
                let next = layer + 1;
                if next == blocks {
                    Ok(TapPoint::Exit)
                } else {
                    Ok(TapPoint::Sublayer(SublayerIndex {
                        block: u32::try_from(next).map_err(|_| {
                            FamilyError::mismatch(format!("target layer {layer} exceeds u32"))
                        })?,
                        sublayer: 0,
                    }))
                }
            }
            std::cmp::Ordering::Equal => Ok(TapPoint::Exit),
            std::cmp::Ordering::Greater => Err(FamilyError::mismatch(format!(
                "target layer {layer} is beyond the target's {blocks} layers"
            ))),
        }
    }
}
