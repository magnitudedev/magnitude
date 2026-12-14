//! Closed numerical input after family interpretation.

use crate::{ModelDefinition, VisionPositions};
use magnitude_artifacts::{
    media::{DType, PreparedMedia, PreparedTensor},
    InputLayout, PromptCoordinates, TokenId,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, error, fmt, ops::Range};

/// Tokenized host input before a model family assigns numerical coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenPlan {
    tokens: Vec<TokenId>,
    layout: InputLayout,
    /// Ordered, disjoint, non-empty token index ranges in `tokens` that
    /// correspond to real attached media placements. Empty for text-only or
    /// already-expanded plans.
    media_slots: Vec<Range<usize>>,
}

impl TokenPlan {
    pub fn new(tokens: Vec<TokenId>, layout: InputLayout) -> Result<Self, InputPreparationError> {
        Self::with_media_slots(tokens, layout, Vec::new())
    }

    pub fn with_media_slots(
        tokens: Vec<TokenId>,
        layout: InputLayout,
        media_slots: Vec<Range<usize>>,
    ) -> Result<Self, InputPreparationError> {
        if tokens.iter().any(|token| token.0 > i32::MAX as u32) {
            return Err(InputPreparationError::TokenDomain);
        }
        if layout.count() != tokens.len() {
            return Err(InputPreparationError::InputAlignment);
        }
        if !media_slots.is_empty() && !layout.spans().is_empty() {
            return Err(InputPreparationError::InputAlignment);
        }
        let mut prev_end = 0usize;
        for slot in &media_slots {
            if slot.start >= slot.end || slot.end > tokens.len() || slot.start < prev_end {
                return Err(InputPreparationError::InputAlignment);
            }
            prev_end = slot.end;
        }
        Ok(Self {
            tokens,
            layout,
            media_slots,
        })
    }

    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    pub fn layout(&self) -> &InputLayout {
        &self.layout
    }

    pub fn media_slots(&self) -> &[Range<usize>] {
        &self.media_slots
    }

    pub fn into_parts(self) -> (Vec<TokenId>, InputLayout, Vec<Range<usize>>) {
        (self.tokens, self.layout, self.media_slots)
    }
}

/// Patch order and spatial controls supplied by the model family, not derived
/// by an encoder stage, one entry per tower row. Tower row `r` holds the
/// processor's patch row `patch_order[r]` (the identity unless the tower
/// attends within windows); its rotary coordinates are
/// `attention_coordinates[r]`; its position-table value, when the tower has a
/// table, is `position_blend`'s blend for row `r`; a windowed layer lets it
/// attend to the tower rows `window_ranges[r]` (`[start, end)`, empty without
/// windows).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VisionSpatialControls {
    patch_order: Vec<usize>,
    attention_coordinates: Vec<[i32; 2]>,
    position_blend: Option<VisionPositionBlend>,
    window_ranges: Vec<[i32; 2]>,
}

/// The position-table value of each tower row: the blend of the four table
/// rows `indices[·][r]` with the matching `coefficients[·][r]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VisionPositionBlend {
    pub indices: [Vec<i32>; 4],
    pub coefficients: [Vec<f32>; 4],
}

impl VisionSpatialControls {
    pub fn new(
        patch_order: Vec<usize>,
        attention_coordinates: Vec<[i32; 2]>,
        position_blend: Option<VisionPositionBlend>,
        window_ranges: Vec<[i32; 2]>,
    ) -> Result<Self, InputPreparationError> {
        let rows = patch_order.len();
        let mut seen = vec![false; rows];
        for &index in &patch_order {
            let Some(occupied) = seen.get_mut(index) else {
                return Err(InputPreparationError::VisionGeometry);
            };
            if *occupied {
                return Err(InputPreparationError::VisionGeometry);
            }
            *occupied = true;
        }
        if rows == 0
            || attention_coordinates.len() != rows
            || attention_coordinates
                .iter()
                .any(|coordinate| coordinate.iter().any(|value| *value < 0))
            || position_blend.as_ref().is_some_and(|blend| {
                blend
                    .indices
                    .iter()
                    .any(|indices| indices.len() != rows || indices.iter().any(|index| *index < 0))
                    || blend.coefficients.iter().any(|coefficients| {
                        coefficients.len() != rows
                            || coefficients
                                .iter()
                                .any(|coefficient| !coefficient.is_finite() || *coefficient < 0.0)
                    })
            })
            || (!window_ranges.is_empty() && window_ranges.len() != rows)
            || window_ranges.iter().enumerate().any(|(row, &[start, end])| {
                start < 0
                    || start as usize > row
                    || end as usize <= row
                    || end as usize > rows
            })
        {
            return Err(InputPreparationError::VisionGeometry);
        }
        Ok(Self {
            patch_order,
            attention_coordinates,
            position_blend,
            window_ranges,
        })
    }

    pub fn patch_order(&self) -> &[usize] {
        &self.patch_order
    }

    pub fn attention_coordinates(&self) -> &[[i32; 2]] {
        &self.attention_coordinates
    }

    pub fn position_blend(&self) -> Option<&VisionPositionBlend> {
        self.position_blend.as_ref()
    }

    pub fn window_ranges(&self) -> &[[i32; 2]] {
        &self.window_ranges
    }

    pub fn rows(&self) -> usize {
        self.patch_order.len()
    }
}

/// One image's encoder input. Which image it is (its content identity) is
/// the key it is held under in [`PreparedModelInput`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedVisionInput {
    grid: [usize; 3],
    pixels: PreparedTensor,
    spatial: VisionSpatialControls,
}

impl PreparedVisionInput {
    pub fn new(
        definition: &ModelDefinition,
        grid: [usize; 3],
        pixels: PreparedTensor,
        spatial: VisionSpatialControls,
    ) -> Result<Self, InputPreparationError> {
        let vision = definition
            .vision
            .as_ref()
            .ok_or(InputPreparationError::UnsupportedMedia)?;
        let patch_width = vision
            .patch_row_width()
            .ok()
            .and_then(|width| usize::try_from(width).ok())
            .ok_or(InputPreparationError::VisionGeometry)?;
        let table_rows = vision.stem.positions().map(VisionPositions::rows);
        let merge = usize::try_from(vision.preprocessing.merge)
            .ok()
            .filter(|merge| *merge > 0)
            .ok_or(InputPreparationError::VisionGeometry)?;
        let rows = grid
            .into_iter()
            .try_fold(1usize, |product, extent| product.checked_mul(extent))
            .ok_or(InputPreparationError::VisionGeometry)?;
        let windowed = vision.window.is_some();
        if grid.contains(&0)
            || pixels.dtype() != DType::F32
            || pixels.shape().len() != 2
            || pixels.shape()[0] != rows
            || pixels.shape()[1] != patch_width
            || spatial.rows() != rows
            || grid[1] % merge != 0
            || grid[2] % merge != 0
            || windowed == spatial.window_ranges().is_empty()
            || (!windowed
                && spatial
                    .patch_order()
                    .iter()
                    .enumerate()
                    .any(|(row, source)| row != *source))
            || match (table_rows, spatial.position_blend()) {
                (Some(table_rows), Some(blend)) => blend
                    .indices
                    .iter()
                    .any(|indices| indices.iter().any(|index| *index as u64 >= table_rows)),
                (None, None) => false,
                (Some(_), None) | (None, Some(_)) => true,
            }
        {
            return Err(InputPreparationError::VisionGeometry);
        }
        Ok(Self {
            grid,
            pixels,
            spatial,
        })
    }

    pub fn grid(&self) -> [usize; 3] {
        self.grid
    }

    pub fn pixels(&self) -> &PreparedTensor {
        &self.pixels
    }

    pub fn spatial(&self) -> &VisionSpatialControls {
        &self.spatial
    }
}

/// The only numerical input value accepted after model-family preparation.
///
/// Each layout span is one placement of an image; `vision` holds each
/// distinct image once, keyed by the content identity its spans name. An
/// image placed repeatedly (within one message or across turns) is one
/// entry, encoded once.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedModelInput {
    tokens: Vec<TokenId>,
    layout: InputLayout,
    coordinates: Vec<[i32; 3]>,
    continuation: usize,
    source_boundaries: Vec<usize>,
    vision: BTreeMap<String, PreparedVisionInput>,
}

impl PreparedModelInput {
    /// Close a text-only token plan whose numerical coordinates have already
    /// been supplied by the model family. No coordinate semantics are derived
    /// at this boundary.
    pub fn from_text_coordinates(
        plan: TokenPlan,
        coordinates: Vec<[i32; 3]>,
    ) -> Result<Self, InputPreparationError> {
        let (tokens, layout, media_slots) = plan.into_parts();
        if !layout.spans().is_empty()
            || !media_slots.is_empty()
            || coordinates.len() != tokens.len()
            || tokens.len() > i32::MAX as usize
            || coordinates
                .iter()
                .any(|axes| axes.iter().any(|value| *value < 0))
        {
            return Err(InputPreparationError::InputAlignment);
        }
        let continuation = tokens.len();
        let source_boundaries = (0..=tokens.len()).collect();
        Ok(Self {
            tokens,
            layout,
            coordinates,
            continuation,
            source_boundaries,
            vision: BTreeMap::new(),
        })
    }

    /// An input with no prompt rows: every row a request forwards is a
    /// continuation row, at the coordinates [`Self::coordinates_at`] gives
    /// continuation rows.
    pub fn continuation_only() -> Self {
        Self {
            tokens: Vec::new(),
            layout: InputLayout::new(0, Vec::new()).expect("an empty layout is valid"),
            coordinates: Vec::new(),
            continuation: 0,
            source_boundaries: vec![0],
            vision: BTreeMap::new(),
        }
    }

    pub fn new(
        definition: &ModelDefinition,
        tokens: TokenPlan,
        coordinates: Vec<[i32; 3]>,
        continuation: usize,
        source_boundaries: Vec<usize>,
        vision: BTreeMap<String, PreparedVisionInput>,
    ) -> Result<Self, InputPreparationError> {
        let (tokens, layout, media_slots) = tokens.into_parts();
        if !media_slots.is_empty() {
            return Err(InputPreparationError::InputAlignment);
        }
        if tokens
            .iter()
            .any(|token| u64::from(token.0) >= definition.decoder.vocabulary)
        {
            return Err(InputPreparationError::TokenDomain);
        }
        let spans = layout.spans();
        if coordinates.len() != tokens.len()
            || continuation > i32::MAX as usize
            || coordinates
                .iter()
                .any(|axes| axes.iter().any(|coordinate| *coordinate < 0))
            || source_boundaries.first() != Some(&0)
            || source_boundaries.last() != Some(&tokens.len())
            || source_boundaries
                .windows(2)
                .any(|pair| pair[0] > pair[1])
            || spans.iter().any(|span| !vision.contains_key(&span.identity))
            || vision
                .keys()
                .any(|identity| !spans.iter().any(|span| span.identity == *identity))
        {
            return Err(InputPreparationError::InputAlignment);
        }
        if let Some(description) = &definition.vision {
            let merge_area = usize::try_from(description.cell_rows())
                .ok()
                .filter(|area| *area > 0)
                .ok_or(InputPreparationError::VisionGeometry)?;
            if spans.iter().any(|span| {
                let [t, h, w] = vision[&span.identity].grid();
                t.checked_mul(h)
                    .and_then(|patches| patches.checked_mul(w))
                    .map(|patches| patches / merge_area != span.end - span.start)
                    .unwrap_or(true)
            }) {
                return Err(InputPreparationError::InputAlignment);
            }
        } else if !vision.is_empty() {
            return Err(InputPreparationError::UnsupportedMedia);
        }
        Ok(Self {
            tokens,
            layout,
            coordinates,
            continuation,
            source_boundaries,
            vision,
        })
    }

    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    pub fn layout(&self) -> &InputLayout {
        &self.layout
    }

    pub fn coordinates(&self) -> &[[i32; 3]] {
        &self.coordinates
    }

    pub fn continuation(&self) -> usize {
        self.continuation
    }

    /// The numerical prompt coordinates and continuation origin owned by this
    /// prepared input, for prefix identity and cache matching.
    pub fn prompt_coordinates(&self) -> PromptCoordinates {
        PromptCoordinates::new(self.coordinates.clone(), self.continuation)
            .expect("prepared input coordinates are validated at construction")
    }

    /// The distinct images, keyed by the identity their spans name.
    pub fn vision(&self) -> &BTreeMap<String, PreparedVisionInput> {
        &self.vision
    }

    /// The prepared row index at source prompt token boundary `position`,
    /// recorded directly by the expanding [`ModelInputAdapter`].
    pub fn prompt_position_row(&self, position: usize) -> Option<usize> {
        self.source_boundaries.get(position).copied()
    }

    pub fn source_boundaries(&self) -> &[usize] {
        &self.source_boundaries
    }

    /// Re-establish every construction invariant against `definition`. A
    /// value decoded from another process is accepted only through this.
    pub fn validated(self, definition: &ModelDefinition) -> Result<Self, InputPreparationError> {
        let vision = self
            .vision
            .into_iter()
            .map(|(identity, image)| {
                let VisionSpatialControls {
                    patch_order,
                    attention_coordinates,
                    position_blend,
                    window_ranges,
                } = image.spatial;
                let image = PreparedVisionInput::new(
                    definition,
                    image.grid,
                    image.pixels,
                    VisionSpatialControls::new(
                        patch_order,
                        attention_coordinates,
                        position_blend,
                        window_ranges,
                    )?,
                )?;
                Ok((identity, image))
            })
            .collect::<Result<_, InputPreparationError>>()?;
        Self::new(
            definition,
            TokenPlan::new(self.tokens, self.layout)?,
            self.coordinates,
            self.continuation,
            self.source_boundaries,
            vision,
        )
    }

    /// Resolve prompt and continuation coordinates from the closed family input.
    pub fn coordinates_at(
        &self,
        position: usize,
        count: usize,
    ) -> Result<Vec<[i32; 3]>, InputPreparationError> {
        let end = position
            .checked_add(count)
            .filter(|end| *end <= i32::MAX as usize)
            .ok_or(InputPreparationError::InputAlignment)?;
        (position..end)
            .map(|index| {
                if let Some(coordinates) = self.coordinates.get(index) {
                    Ok(*coordinates)
                } else {
                    let continuation = self
                        .continuation
                        .checked_add(index - self.tokens.len())
                        .and_then(|value| i32::try_from(value).ok())
                        .ok_or(InputPreparationError::InputAlignment)?;
                    Ok([continuation; 3])
                }
            })
            .collect()
    }
}

/// Prepares a family's numerical input from prompt tokens and media. Every
/// prompt token is one input row, in order, except each image's placeholder
/// token, which expands to its span's rows: an input's layout alone maps
/// prompt positions to rows ([`PreparedModelInput::prompt_position_row`]).
pub trait ModelInputAdapter {
    fn prepare(
        &self,
        definition: &ModelDefinition,
        tokens: TokenPlan,
        media: &[PreparedMedia],
    ) -> Result<PreparedModelInput, InputPreparationError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputPreparationError {
    TokenDomain,
    InputAlignment,
    VisionGeometry,
    UnsupportedMedia,
}

impl fmt::Display for InputPreparationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TokenDomain => formatter.write_str("tokens exceed the model input domain"),
            Self::InputAlignment => formatter.write_str("model input fields are misaligned"),
            Self::VisionGeometry => formatter.write_str("model vision controls are invalid"),
            Self::UnsupportedMedia => formatter.write_str("model does not support this media"),
        }
    }
}

impl error::Error for InputPreparationError {}
