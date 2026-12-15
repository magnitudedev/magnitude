//! DeepSeek V4.1 Flash as a registered model family.

use crate::{inspect_components, FAMILY_ID};
use magnitude_artifacts::{BoundaryRule, PackageIdentity, gguf::Directory};
use magnitude_family_common::TextInput;
use magnitude_family_contracts::{
    FamilyError, FamilyInputAdapter, ImageMarkers, MarkerTokens, ModelDefinition, ModelFamily,
    SequentialImageInput, patch_raster_controls,
};

/// Single-token placeholder the DeepSeek V4.1 chat template emits for each
/// image (`<｜deepseek_image｜>`, raw id `129264`). Its expanded span holds
/// the projector's learned start, per-row newline, and end vectors alongside
/// its merged cell features.
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";

pub struct DeepSeek41Family;

impl ModelFamily for DeepSeek41Family {
    fn name(&self) -> &'static str {
        FAMILY_ID
    }

    fn architectures(&self) -> &'static [&'static str] {
        &[FAMILY_ID]
    }

    fn inspect(
        &self,
        target: &Directory,
        projector: Option<&Directory>,
        identity: PackageIdentity,
    ) -> Result<ModelDefinition, FamilyError> {
        inspect_components(target, projector, identity)
    }

    /// Every token sits at its absolute position on the decoder's single rotary
    /// axis; when a vision projector is attached, each `<｜deepseek_image｜>`
    /// placeholder expands in place to the projector's framed feature span
    /// (`H_c * (W_c + 1) + 2` rows), read causally.
    fn input_adapter(
        &self,
        definition: &ModelDefinition,
        markers: &dyn MarkerTokens,
    ) -> Result<FamilyInputAdapter, FamilyError> {
        if definition.vision.is_none() {
            return Ok(Box::new(TextInput::new(definition)));
        }
        let marker = ImageMarkers::single(markers.marker(IMAGE_PLACEHOLDER)?)
            .map_err(|error| FamilyError::invalid(error.to_string()))?;
        Ok(Box::new(SequentialImageInput::new(
            FAMILY_ID,
            Some(marker),
            BoundaryRule::Causal,
            patch_raster_controls,
        )))
    }

    fn media_placeholder(&self, definition: &ModelDefinition) -> Option<&'static str> {
        definition.vision.as_ref().map(|_| IMAGE_PLACEHOLDER)
    }
}
