//! Closed numerical input after family interpretation.

use crate::{ModelDefinition, VisionPositions};
use magnitude_artifacts::{
    media::{DType, PreparedMedia, PreparedTensor},
    InputLayout, PromptCoordinates, TokenId,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, error, fmt};

/// Tokenized host input before a model family assigns numerical coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenPlan {
    tokens: Vec<TokenId>,
    layout: InputLayout,
}

impl TokenPlan {
    pub fn new(tokens: Vec<TokenId>, layout: InputLayout) -> Result<Self, InputPreparationError> {
        if tokens.iter().any(|token| token.0 > i32::MAX as u32) {
            return Err(InputPreparationError::TokenDomain);
        }
        if layout.count() != tokens.len() {
            return Err(InputPreparationError::InputAlignment);
        }
        Ok(Self { tokens, layout })
    }

    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    pub fn layout(&self) -> &InputLayout {
        &self.layout
    }

    pub fn into_parts(self) -> (Vec<TokenId>, InputLayout) {
        (self.tokens, self.layout)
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

/// One audio clip's encoder input. Which clip it is (its content identity)
/// is the key it is held under in [`PreparedModelInput`]. Features are the
/// host preprocessor's mel-major rows for this clip alone.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedAudioInput {
    features: PreparedTensor,
    window_lengths: Vec<usize>,
    /// Experimental host-encoded decoder-width rows. Native execution does
    /// not require them; when present they are the same numerical output the
    /// audio tower would produce for `features`.
    #[serde(default)]
    decoder_features: Option<PreparedTensor>,
}

impl PreparedAudioInput {
    pub fn new(
        definition: &ModelDefinition,
        features: PreparedTensor,
        window_lengths: Vec<usize>,
    ) -> Result<Self, InputPreparationError> {
        let audio = definition
            .audio
            .as_ref()
            .ok_or(InputPreparationError::UnsupportedMedia)?;
        let mel_bins = usize::try_from(audio.preprocessing.mel_bins)
            .map_err(|_| InputPreparationError::AudioGeometry)?;
        let window_frames = usize::try_from(audio.preprocessing.window_frames)
            .map_err(|_| InputPreparationError::AudioGeometry)?;
        if window_frames == 0
            || features.dtype() != DType::F32
            || features.shape().len() != 2
            || features.shape()[0] != mel_bins
            || features
                .data()
                .chunks_exact(4)
                .any(|bytes| !f32::from_le_bytes(bytes.try_into().expect("f32 chunk")).is_finite())
            || window_lengths.is_empty()
            || window_lengths
                .iter()
                .any(|length| *length == 0 || *length > window_frames)
            || window_lengths
                .iter()
                .take(window_lengths.len().saturating_sub(1))
                .any(|length| *length != window_frames)
            || window_lengths.iter().sum::<usize>() != features.shape()[1]
        {
            return Err(InputPreparationError::AudioGeometry);
        }
        let input = Self {
            features,
            window_lengths,
            decoder_features: None,
        };
        input.output_rows(definition)?;
        Ok(input)
    }

    pub fn features(&self) -> &PreparedTensor {
        &self.features
    }

    pub fn window_lengths(&self) -> &[usize] {
        &self.window_lengths
    }

    /// Attach host-encoded decoder-width rows to this clip.
    pub fn with_decoder_features(
        mut self,
        definition: &ModelDefinition,
        decoder_features: PreparedTensor,
    ) -> Result<Self, InputPreparationError> {
        let audio = definition
            .audio
            .as_ref()
            .ok_or(InputPreparationError::UnsupportedMedia)?;
        let rows = self.output_rows(definition)?;
        let hidden = usize::try_from(audio.output_hidden)
            .map_err(|_| InputPreparationError::AudioGeometry)?;
        if decoder_features.dtype() != DType::F32
            || decoder_features.shape() != [rows, hidden]
            || decoder_features
                .data()
                .chunks_exact(4)
                .any(|bytes| !f32::from_le_bytes(bytes.try_into().expect("f32 chunk")).is_finite())
        {
            return Err(InputPreparationError::AudioGeometry);
        }
        self.decoder_features = Some(decoder_features);
        Ok(self)
    }

    /// Host-encoded decoder-width rows, when the experimental host encoder
    /// produced them during preparation.
    pub fn decoder_features(&self) -> Option<&PreparedTensor> {
        self.decoder_features.as_ref()
    }

    /// Decoder input rows this clip's encoder output occupies. Windows are
    /// independent qwen3a inference windows; because the window length is a
    /// convolution-chunk multiple, their sum is also the whole clip's row
    /// count.
    pub fn output_rows(
        &self,
        definition: &ModelDefinition,
    ) -> Result<usize, InputPreparationError> {
        let audio = definition
            .audio
            .as_ref()
            .ok_or(InputPreparationError::UnsupportedMedia)?;
        self.window_lengths.iter().try_fold(0usize, |rows, frames| {
            let window = audio
                .output_rows(*frames)
                .map_err(|_| InputPreparationError::AudioGeometry)?;
            rows.checked_add(window)
                .ok_or(InputPreparationError::AudioGeometry)
        })
    }
}

/// The only numerical input value accepted after model-family preparation.
///
/// Each layout span is one placement of one medium; `vision` and `audio`
/// hold each distinct image or clip once, keyed by the content identity its
/// spans name. Media placed repeatedly (within one message or across turns)
/// are one entry, encoded once.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedModelInput {
    tokens: Vec<TokenId>,
    layout: InputLayout,
    coordinates: Vec<[i32; 3]>,
    continuation: usize,
    source_boundaries: Vec<usize>,
    vision: BTreeMap<String, PreparedVisionInput>,
    #[serde(default)]
    audio: BTreeMap<String, PreparedAudioInput>,
}

impl PreparedModelInput {
    /// Close a text-only token plan whose numerical coordinates have already
    /// been supplied by the model family. No coordinate semantics are derived
    /// at this boundary.
    pub fn from_text_coordinates(
        plan: TokenPlan,
        coordinates: Vec<[i32; 3]>,
    ) -> Result<Self, InputPreparationError> {
        let (tokens, layout) = plan.into_parts();
        if !layout.spans().is_empty()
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
            audio: BTreeMap::new(),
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
            audio: BTreeMap::new(),
        }
    }

    pub fn new(
        definition: &ModelDefinition,
        tokens: TokenPlan,
        coordinates: Vec<[i32; 3]>,
        continuation: usize,
        source_boundaries: Vec<usize>,
        vision: BTreeMap<String, PreparedVisionInput>,
        audio: BTreeMap<String, PreparedAudioInput>,
    ) -> Result<Self, InputPreparationError> {
        let (tokens, layout) = tokens.into_parts();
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
            || spans.iter().any(|span| {
                vision.contains_key(&span.identity) == audio.contains_key(&span.identity)
            })
            || vision
                .keys()
                .chain(audio.keys())
                .any(|identity| !spans.iter().any(|span| span.identity == *identity))
        {
            return Err(InputPreparationError::InputAlignment);
        }
        for span in spans {
            if let Some(image) = vision.get(&span.identity) {
                let description = definition
                    .vision
                    .as_ref()
                    .ok_or(InputPreparationError::UnsupportedMedia)?;
                let merge_area = usize::try_from(description.cell_rows())
                    .ok()
                    .filter(|area| *area > 0)
                    .ok_or(InputPreparationError::VisionGeometry)?;
                let [t, h, w] = image.grid();
                let rows = t
                    .checked_mul(h)
                    .and_then(|patches| patches.checked_mul(w))
                    .map(|patches| patches / merge_area)
                    .ok_or(InputPreparationError::InputAlignment)?;
                if rows != span.end - span.start {
                    return Err(InputPreparationError::InputAlignment);
                }
            } else if let Some(clip) = audio.get(&span.identity) {
                if definition.audio.is_none() {
                    return Err(InputPreparationError::UnsupportedMedia);
                }
                if clip.output_rows(definition)? != span.end - span.start {
                    return Err(InputPreparationError::InputAlignment);
                }
            } else {
                return Err(InputPreparationError::InputAlignment);
            }
        }
        if (definition.vision.is_none() && !vision.is_empty())
            || (definition.audio.is_none() && !audio.is_empty())
        {
            return Err(InputPreparationError::UnsupportedMedia);
        }
        Ok(Self {
            tokens,
            layout,
            coordinates,
            continuation,
            source_boundaries,
            vision,
            audio,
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

    /// The distinct audio clips, keyed by the identity their spans name.

    /// Transform each distinct audio entry, preserving span identities.
    pub fn map_audio(
        mut self,
        mut transform: impl FnMut(&str, PreparedAudioInput) -> Result<PreparedAudioInput, InputPreparationError>,
    ) -> Result<Self, InputPreparationError> {
        let keys: Vec<String> = self.audio.keys().cloned().collect();
        for key in keys {
            let value = self.audio.remove(&key).expect("key collected from map");
            self.audio.insert(key.clone(), transform(&key, value)?);
        }
        Ok(self)
    }

    pub fn audio(&self) -> &BTreeMap<String, PreparedAudioInput> {
        &self.audio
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
        let audio = self
            .audio
            .into_iter()
            .map(|(identity, clip)| {
                let decoder_features = clip.decoder_features;
                let clip = PreparedAudioInput::new(definition, clip.features, clip.window_lengths)?;
                let clip = match decoder_features {
                    Some(features) => clip.with_decoder_features(definition, features)?,
                    None => clip,
                };
                Ok((identity, clip))
            })
            .collect::<Result<_, InputPreparationError>>()?;
        Self::new(
            definition,
            TokenPlan::new(self.tokens, self.layout)?,
            self.coordinates,
            self.continuation,
            self.source_boundaries,
            vision,
            audio,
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
    AudioGeometry,
    UnsupportedMedia,
}

impl fmt::Display for InputPreparationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TokenDomain => formatter.write_str("tokens exceed the model input domain"),
            Self::InputAlignment => formatter.write_str("model input fields are misaligned"),
            Self::VisionGeometry => formatter.write_str("model vision controls are invalid"),
            Self::AudioGeometry => formatter.write_str("model audio geometry is invalid"),
            Self::UnsupportedMedia => formatter.write_str("model does not support this media"),
        }
    }
}

impl error::Error for InputPreparationError {}
