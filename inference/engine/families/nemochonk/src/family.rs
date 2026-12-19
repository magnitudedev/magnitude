//! Mistral 5 ("NemoChonk") as a registered model family.

use crate::{inspect_components, ARCHITECTURES, FAMILY_ID};
use magnitude_artifacts::{
    gguf::Directory, media::PreparedMedia, BoundaryRule, InputLayout, InputSpan, PackageIdentity,
    TokenId,
};
use magnitude_family_common::TextInput;
use magnitude_family_contracts::{
    cell_raster_controls, image_crop_identity, image_crops, FamilyError, FamilyInputAdapter,
    ImageMarkers, InputPreparationError, MarkerTokens, ModelDefinition, ModelFamily,
    ModelInputAdapter, PreparedModelInput, PreparedVisionInput, SequentialImageInput, TokenPlan,
};
use std::collections::{btree_map::Entry, BTreeMap};

/// Single-token placeholder the Mistral v15 chat template emits for each image
/// (`[IMG]`, id 10) when the projector bundles both `[IMG_BREAK]` and
/// `[IMG_END]` framing vectors.
pub const IMAGE_PLACEHOLDER: &str = "[IMG]";

/// Trailing image-end token (`[IMG_END]`, id 13).
pub const IMAGE_END_TOKEN: &str = "[IMG_END]";

/// Placeholder emitted when the Pixtral `mmproj` bundles `[IMG_BREAK]` only
/// (upstream `llama.cpp` `pixtral.py`) so `[IMG_END]` stays a real text token
/// looked up from the decoder's `token_embd.weight`.
pub const IMAGE_WITH_END_PLACEHOLDER: &str = "[IMG][IMG_END]";

pub struct NemochonkFamily;

fn bundles_end_feature(definition: &ModelDefinition) -> bool {
    definition
        .vision
        .as_ref()
        .and_then(|v| v.merger.framing.as_ref())
        .is_some_and(|f| f.end.is_some())
}

/// Expands each `[IMG][IMG_END]` media slot into `output_rows` copies of
/// `[IMG]` (filled by the projector's `[cell]*W_c [IMG_BREAK] ...` span)
/// followed by the literal `[IMG_END]` text token.
struct TrailingEndImageInput {
    row: TokenId,
    end: TokenId,
}

impl ModelInputAdapter for TrailingEndImageInput {
    fn prepare(
        &self,
        definition: &ModelDefinition,
        token_plan: TokenPlan,
        media: &[PreparedMedia],
    ) -> Result<PreparedModelInput, InputPreparationError> {
        if definition.family.0 != FAMILY_ID || !token_plan.layout().spans().is_empty() {
            return Err(InputPreparationError::InputAlignment);
        }
        let (tokens, _, media_slots) = token_plan.into_parts();
        let (processor, images) = match media {
            [] => (String::new(), Vec::new()),
            [prepared] => image_crops(definition, prepared)?,
            _ => return Err(InputPreparationError::UnsupportedMedia),
        };
        if images.is_empty() {
            if !media_slots.is_empty() {
                return Err(InputPreparationError::InputAlignment);
            }
            let continuation = tokens.len();
            if continuation > i32::MAX as usize {
                return Err(InputPreparationError::InputAlignment);
            }
            let coordinates = (0..continuation)
                .map(|position| [position as i32; 3])
                .collect();
            let layout = InputLayout::new(continuation, Vec::new())
                .map_err(|_| InputPreparationError::InputAlignment)?;
            return PreparedModelInput::new(
                definition,
                TokenPlan::new(tokens, layout)?,
                coordinates,
                continuation,
                (0..=continuation).collect(),
                BTreeMap::new(),
            );
        }
        if media_slots.len() != images.len() {
            return Err(InputPreparationError::InputAlignment);
        }
        let vision = definition
            .vision
            .as_ref()
            .ok_or(InputPreparationError::UnsupportedMedia)?;
        let mut expanded = Vec::with_capacity(tokens.len());
        let mut source_boundaries = Vec::with_capacity(tokens.len() + 1);
        let mut spans = Vec::with_capacity(images.len());
        let mut vision_inputs = BTreeMap::new();
        let mut source = 0usize;
        for (slot, image) in media_slots.iter().zip(images) {
            while source < slot.start {
                source_boundaries.push(expanded.len());
                expanded.push(tokens[source]);
                source += 1;
            }
            if tokens.get(slot.clone()) != Some(&[self.row, self.end][..]) {
                return Err(InputPreparationError::InputAlignment);
            }
            let rows = vision
                .output_rows(image.grid)
                .map_err(|_| InputPreparationError::VisionGeometry)?;
            let start = expanded.len();
            source_boundaries.push(start);
            expanded.extend(std::iter::repeat_n(self.row, rows));
            source_boundaries.push(expanded.len());
            expanded.push(self.end);

            let identity = image_crop_identity(&processor, &image);
            spans.push(InputSpan {
                start,
                end: start + rows,
                identity: identity.clone(),
                boundaries: BoundaryRule::Causal,
                language_history: false,
            });
            if let Entry::Vacant(entry) = vision_inputs.entry(identity) {
                entry.insert(PreparedVisionInput::new(
                    definition,
                    image.grid,
                    image.pixels,
                    cell_raster_controls(definition, image.grid)?,
                )?);
            }
            source = slot.end;
        }
        while source < tokens.len() {
            source_boundaries.push(expanded.len());
            expanded.push(tokens[source]);
            source += 1;
        }
        source_boundaries.push(expanded.len());
        let continuation = expanded.len();
        if continuation > i32::MAX as usize {
            return Err(InputPreparationError::InputAlignment);
        }
        let coordinates = (0..continuation)
            .map(|position| [position as i32; 3])
            .collect();
        let layout =
            InputLayout::new(continuation, spans).map_err(|_| InputPreparationError::InputAlignment)?;
        PreparedModelInput::new(
            definition,
            TokenPlan::new(expanded, layout)?,
            coordinates,
            continuation,
            source_boundaries,
            vision_inputs,
        )
    }
}

impl ModelFamily for NemochonkFamily {
    fn name(&self) -> &'static str {
        FAMILY_ID
    }

    fn architectures(&self) -> &'static [&'static str] {
        ARCHITECTURES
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
        if definition.vision.is_none() {
            return Ok(Box::new(TextInput::new(definition)));
        }
        let row = markers.marker(IMAGE_PLACEHOLDER)?;
        if bundles_end_feature(definition) {
            let marker = ImageMarkers::single(row)
                .map_err(|error| FamilyError::invalid(error.to_string()))?;
            Ok(Box::new(SequentialImageInput::new(
                FAMILY_ID,
                Some(marker),
                BoundaryRule::Causal,
                cell_raster_controls,
            )))
        } else {
            let end = markers.marker(IMAGE_END_TOKEN)?;
            if row == end {
                return Err(FamilyError::invalid(
                    "image row and end markers must be distinct tokens",
                ));
            }
            Ok(Box::new(TrailingEndImageInput { row, end }))
        }
    }

    fn media_placeholder(&self, definition: &ModelDefinition) -> Option<&'static str> {
        definition.vision.as_ref().map(|_| {
            if bundles_end_feature(definition) {
                IMAGE_PLACEHOLDER
            } else {
                IMAGE_WITH_END_PLACEHOLDER
            }
        })
    }
}
