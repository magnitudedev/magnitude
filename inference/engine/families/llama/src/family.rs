//! The strict `llama` feature set as a registered model family.

use crate::{
    inspect_components, inspect_qwen3_components, inspect_qwen3vl_components, FAMILY_ID,
    QWEN3_ARCHITECTURE, QWEN3VL_ARCHITECTURE,
};
use magnitude_artifacts::{BoundaryRule, gguf::Directory, PackageIdentity};
use magnitude_family_common::TextInput;
use magnitude_family_contracts::{
    AudioMarkers, FamilyError, FamilyInputAdapter, MarkerTokens, ModelDefinition, ModelFamily,
    SequentialAudioInput,
};

pub struct LlamaFamily;

impl ModelFamily for LlamaFamily {
    fn name(&self) -> &'static str {
        "llama"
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
        inspect_components(target, projector, identity).map_err(FamilyError::from)
    }

    /// Text-only input: every token sits at its absolute position.
    fn input_adapter(
        &self,
        definition: &ModelDefinition,
        _markers: &dyn MarkerTokens,
    ) -> Result<FamilyInputAdapter, FamilyError> {
        Ok(Box::new(TextInput::new(definition)))
    }

    fn media_placeholder(&self, _definition: &ModelDefinition) -> Option<&'static str> {
        None
    }
}


/// The dense Qwen3 decoder family, admitted experimentally for Soprano's
/// codec-token backbone.
pub struct Qwen3Family;

impl ModelFamily for Qwen3Family {
    fn name(&self) -> &'static str {
        "qwen3"
    }

    fn architectures(&self) -> &'static [&'static str] {
        &[QWEN3_ARCHITECTURE]
    }

    fn inspect(
        &self,
        target: &Directory,
        projector: Option<&Directory>,
        identity: PackageIdentity,
    ) -> Result<ModelDefinition, FamilyError> {
        inspect_qwen3_components(target, projector, identity).map_err(FamilyError::from)
    }

    fn input_adapter(
        &self,
        definition: &ModelDefinition,
        _markers: &dyn MarkerTokens,
    ) -> Result<FamilyInputAdapter, FamilyError> {
        Ok(Box::new(TextInput::new(definition)))
    }

    fn media_placeholder(&self, _definition: &ModelDefinition) -> Option<&'static str> {
        None
    }
}

/// The dense Qwen3-VL decoder family, currently admitted for the Qwen3-ASR
/// text backbone while the audio projector remains experimental.
pub struct Qwen3VlFamily;

impl ModelFamily for Qwen3VlFamily {
    fn name(&self) -> &'static str {
        "qwen3vl"
    }

    fn architectures(&self) -> &'static [&'static str] {
        &[QWEN3VL_ARCHITECTURE]
    }

    fn inspect(
        &self,
        target: &Directory,
        projector: Option<&Directory>,
        identity: PackageIdentity,
    ) -> Result<ModelDefinition, FamilyError> {
        inspect_qwen3vl_components(target, projector, identity).map_err(FamilyError::from)
    }

    fn input_adapter(
        &self,
        definition: &ModelDefinition,
        markers: &dyn MarkerTokens,
    ) -> Result<FamilyInputAdapter, FamilyError> {
        if definition.audio.is_none() {
            return Ok(Box::new(TextInput::new(definition)));
        }
        Ok(Box::new(SequentialAudioInput::new(
            QWEN3VL_ARCHITECTURE,
            AudioMarkers::new(
                markers.marker("<|audio_start|>")?,
                markers.marker("<|audio_pad|>")?,
                markers.marker("<|audio_end|>")?,
            )
            .map_err(|error| FamilyError::invalid(error.to_string()))?,
            BoundaryRule::Causal,
        )))
    }

    fn media_placeholder(&self, _definition: &ModelDefinition) -> Option<&'static str> {
        None
    }

    fn audio_placeholder(&self, definition: &ModelDefinition) -> Option<&'static str> {
        definition
            .audio
            .is_some()
            .then_some("<|audio_start|><|audio_pad|><|audio_end|>")
    }
}
