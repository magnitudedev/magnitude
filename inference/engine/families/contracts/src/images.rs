//! Image input of a family whose rows, text and media alike, take their
//! absolute position on one rotary axis: each image's placeholder (its
//! start, row and end markers) expands to one row per merged cell between
//! the start and end markers, and the family supplies the image's spatial
//! controls.

use crate::{
    InputPreparationError, ModelDefinition, ModelInputAdapter, PreparedModelInput,
    PreparedVisionInput, TokenPlan, VisionSpatialControls,
};
use magnitude_artifacts::{
    BoundaryRule, ImageProcessor, InputLayout, InputSpan, TokenId,
    media::{DType, PreparedMedia, PreparedTensor},
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, btree_map::Entry};

/// How one image appears in the tokenized prompt before expansion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageMarkers {
    /// Three distinct text tokens `[start, row, end]`: `start` and `end`
    /// remain text tokens around the `InputSpan` of `row` tokens.
    Delimited {
        start: TokenId,
        row: TokenId,
        end: TokenId,
    },
    /// One placeholder token `[token]`: expands in place to an `InputSpan`
    /// of `output_rows` copies of `token` (boundaries are learned projector
    /// features inside the span).
    Single(TokenId),
}

impl ImageMarkers {
    pub fn new(start: TokenId, row: TokenId, end: TokenId) -> Result<Self, InputPreparationError> {
        if [start, row, end]
            .iter()
            .any(|token| token.0 > i32::MAX as u32)
            || start == row
            || start == end
            || row == end
        {
            return Err(InputPreparationError::TokenDomain);
        }
        Ok(Self::Delimited { start, row, end })
    }

    pub fn single(token: TokenId) -> Result<Self, InputPreparationError> {
        if token.0 > i32::MAX as u32 {
            return Err(InputPreparationError::TokenDomain);
        }
        Ok(Self::Single(token))
    }
}

/// The spatial controls of one image of patch grid `[t, h, w]`.
pub type SpatialControls =
    fn(&ModelDefinition, [usize; 3]) -> Result<VisionSpatialControls, InputPreparationError>;

/// The spatial controls of a tower that places patches by rotary alone: the
/// patch rows cell by cell (the `merge`² cells in raster order), each cell's
/// patches in raster order, as the processor flattens them and the tower
/// holds them, each row's rotary coordinates its patch's grid row and
/// column.
pub fn cell_raster_controls(
    definition: &ModelDefinition,
    grid: [usize; 3],
) -> Result<VisionSpatialControls, InputPreparationError> {
    let vision = definition
        .vision
        .as_ref()
        .ok_or(InputPreparationError::UnsupportedMedia)?;
    let merge = usize::try_from(vision.preprocessing.merge)
        .map_err(|_| InputPreparationError::VisionGeometry)?;
    let [t, h, w] = grid;
    if t != 1 || merge == 0 || h == 0 || w == 0 || h % merge != 0 || w % merge != 0 {
        return Err(InputPreparationError::VisionGeometry);
    }
    let coordinate =
        |value: usize| i32::try_from(value).map_err(|_| InputPreparationError::VisionGeometry);
    let rows = h * w;
    let mut coordinates = Vec::with_capacity(rows);
    for cell_row in 0..h / merge {
        for cell_col in 0..w / merge {
            for inner_row in 0..merge {
                for inner_col in 0..merge {
                    coordinates.push([
                        coordinate(cell_row * merge + inner_row)?,
                        coordinate(cell_col * merge + inner_col)?,
                    ]);
                }
            }
        }
    }
    VisionSpatialControls::new((0..rows).collect(), coordinates, None, Vec::new())
}

/// The spatial controls of a patch-raster tower placing patches by 2-D rotary
/// alone: patch rows `0..h * w` in raster order, each row's rotary coordinates
/// its patch's `[row, col]`.
pub fn patch_raster_controls(
    definition: &ModelDefinition,
    grid: [usize; 3],
) -> Result<VisionSpatialControls, InputPreparationError> {
    let vision = definition
        .vision
        .as_ref()
        .ok_or(InputPreparationError::UnsupportedMedia)?;
    vision
        .cell_grid(grid)
        .map_err(|_| InputPreparationError::VisionGeometry)?;
    let [_, h, w] = grid;
    let coordinate =
        |value: usize| i32::try_from(value).map_err(|_| InputPreparationError::VisionGeometry);
    let rows = h
        .checked_mul(w)
        .ok_or(InputPreparationError::VisionGeometry)?;
    let mut coordinates = Vec::with_capacity(rows);
    for row in 0..h {
        for col in 0..w {
            coordinates.push([coordinate(row)?, coordinate(col)?]);
        }
    }
    VisionSpatialControls::new((0..rows).collect(), coordinates, None, Vec::new())
}

/// Rows at their absolute positions; images expanded between their markers.
#[derive(Clone, Debug)]
pub struct SequentialImageInput {
    family: &'static str,
    markers: Option<ImageMarkers>,
    /// How a span of image rows may be split across launches: `Causal` when
    /// media rows attend causally, `Indivisible` when they see each other.
    boundaries: BoundaryRule,
    spatial: SpatialControls,
}

impl SequentialImageInput {
    pub fn new(
        family: &'static str,
        markers: Option<ImageMarkers>,
        boundaries: BoundaryRule,
        spatial: SpatialControls,
    ) -> Self {
        Self {
            family,
            markers,
            boundaries,
            spatial,
        }
    }
}

/// One image's patch grid and pixel rows.
pub struct ImageCrop {
    pub grid: [usize; 3],
    pub pixels: PreparedTensor,
}

/// The images of one prepared media item, in processor order.
pub fn image_crops(
    definition: &ModelDefinition,
    media: &PreparedMedia,
) -> Result<(String, Vec<ImageCrop>), InputPreparationError> {
    let vision = definition
        .vision
        .as_ref()
        .ok_or(InputPreparationError::UnsupportedMedia)?;
    let processor = ImageProcessor::new(
        vision
            .image_processor_config()
            .map_err(|_| InputPreparationError::VisionGeometry)?,
    )
    .map_err(|_| InputPreparationError::VisionGeometry)?;
    if media.processor() != processor.identity()
        || media.tensors().len()
            != if matches!(
                vision.preprocessing.resize,
                crate::VisionResize::Slices { .. }
            ) {
                3
            } else {
                2
            }
    {
        return Err(InputPreparationError::UnsupportedMedia);
    }
    let width = vision
        .patch_row_width()
        .ok()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(InputPreparationError::VisionGeometry)?;
    let tensor = |name: &str| {
        media
            .tensors()
            .iter()
            .find(|tensor| tensor.name() == name)
            .ok_or(InputPreparationError::VisionGeometry)
    };
    let (pixels, grids) = (tensor("pixel_values")?, tensor("image_grid_thw")?);
    if pixels.dtype() != DType::F32
        || pixels.shape().len() != 2
        || pixels.shape()[1] != width
        || grids.dtype() != DType::I64
        || grids.shape().len() != 2
        || grids.shape()[1] != 3
        || pixels
            .data()
            .chunks_exact(4)
            .any(|bytes| !f32::from_le_bytes(bytes.try_into().expect("f32 chunk")).is_finite())
    {
        return Err(InputPreparationError::VisionGeometry);
    }
    let mut images = Vec::with_capacity(grids.shape()[0]);
    let mut first = 0usize;
    for row in grids.data().chunks_exact(24) {
        let mut grid = [0usize; 3];
        for (index, bytes) in row.chunks_exact(8).enumerate() {
            grid[index] = usize::try_from(i64::from_le_bytes(bytes.try_into().expect("i64 chunk")))
                .map_err(|_| InputPreparationError::VisionGeometry)?;
        }
        vision
            .cell_grid(grid)
            .map_err(|_| InputPreparationError::VisionGeometry)?;
        let [_, h, w] = grid;
        let rows = h
            .checked_mul(w)
            .ok_or(InputPreparationError::VisionGeometry)?;
        let bytes = |row: usize| {
            row.checked_mul(width)
                .and_then(|value| value.checked_mul(4))
                .ok_or(InputPreparationError::VisionGeometry)
        };
        let end = first
            .checked_add(rows)
            .ok_or(InputPreparationError::VisionGeometry)?;
        let values = pixels
            .data()
            .get(bytes(first)?..bytes(end)?)
            .ok_or(InputPreparationError::VisionGeometry)?
            .to_vec();
        images.push(ImageCrop {
            grid,
            pixels: PreparedTensor::new(
                "pixel_values".into(),
                DType::F32,
                vec![rows, width],
                values,
            )
            .map_err(|_| InputPreparationError::VisionGeometry)?,
        });
        first = end;
    }
    if first != pixels.shape()[0] {
        return Err(InputPreparationError::VisionGeometry);
    }
    Ok((processor.identity().to_owned(), images))
}

/// The content identity of one image: its processor, grid and pixels.
pub fn image_crop_identity(processor: &str, image: &ImageCrop) -> String {
    let mut digest = Sha256::new();
    digest.update(processor.as_bytes());
    for value in image.grid {
        digest.update((value as i64).to_le_bytes());
    }
    digest.update(image.pixels.data());
    digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

impl ModelInputAdapter for SequentialImageInput {
    fn prepare(
        &self,
        definition: &ModelDefinition,
        token_plan: TokenPlan,
        media: &[PreparedMedia],
    ) -> Result<PreparedModelInput, InputPreparationError> {
        if definition.family.0 != self.family || !token_plan.layout().spans().is_empty() {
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
        let markers = self
            .markers
            .ok_or(InputPreparationError::UnsupportedMedia)?;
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
            let rows = vision
                .output_rows(image.grid)
                .map_err(|_| InputPreparationError::VisionGeometry)?;
            let start = match markers {
                ImageMarkers::Delimited {
                    start: start_tok,
                    row: row_tok,
                    end: end_tok,
                } => {
                    if tokens.get(slot.clone()) != Some(&[start_tok, row_tok, end_tok][..]) {
                        return Err(InputPreparationError::InputAlignment);
                    }
                    source_boundaries.push(expanded.len());
                    expanded.push(start_tok);
                    let start = expanded.len();
                    source_boundaries.push(start);
                    expanded.extend(std::iter::repeat_n(row_tok, rows));
                    source_boundaries.push(expanded.len());
                    expanded.push(end_tok);
                    start
                }
                ImageMarkers::Single(token) => {
                    if tokens.get(slot.clone()) != Some(&[token][..]) {
                        return Err(InputPreparationError::InputAlignment);
                    }
                    let start = expanded.len();
                    source_boundaries.push(start);
                    expanded.extend(std::iter::repeat_n(token, rows));
                    start
                }
            };
            let identity = image_crop_identity(&processor, &image);
            spans.push(InputSpan {
                start,
                end: start + rows,
                identity: identity.clone(),
                boundaries: self.boundaries,
                language_history: false,
            });
            if let Entry::Vacant(entry) = vision_inputs.entry(identity) {
                entry.insert(PreparedVisionInput::new(
                    definition,
                    image.grid,
                    image.pixels,
                    (self.spatial)(definition, image.grid)?,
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
        if expanded.len() > i32::MAX as usize {
            return Err(InputPreparationError::InputAlignment);
        }
        let continuation = expanded.len();
        let coordinates = (0..continuation)
            .map(|position| [position as i32; 3])
            .collect();
        let layout = InputLayout::new(continuation, spans)
            .map_err(|_| InputPreparationError::InputAlignment)?;
        let plan = TokenPlan::new(expanded, layout)?;
        PreparedModelInput::new(
            definition,
            plan,
            coordinates,
            continuation,
            source_boundaries,
            vision_inputs,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::ImageMarkers;
    use crate::InputPreparationError;
    use magnitude_artifacts::TokenId;

    #[test]
    fn image_markers_require_three_distinct_in_domain_tokens() {
        let start = TokenId(200005);
        let row = TokenId(200054);
        let end = TokenId(200010);

        assert!(ImageMarkers::new(start, row, end).is_ok());
        assert_eq!(
            ImageMarkers::new(start, start, end),
            Err(InputPreparationError::TokenDomain)
        );
        assert_eq!(
            ImageMarkers::new(start, row, start),
            Err(InputPreparationError::TokenDomain)
        );
        assert_eq!(
            ImageMarkers::new(start, row, row),
            Err(InputPreparationError::TokenDomain)
        );
    }
}
