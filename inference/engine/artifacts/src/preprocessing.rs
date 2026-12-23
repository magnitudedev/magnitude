//! Family-neutral host image preprocessing. Model adapters supply the numeric
//! processor contract; this module owns decoding and tensor construction.

use crate::media::{DType, MAX_PREPARED_BYTES, PreparedMedia, PreparedTensor};
use image::{ImageDecoder, ImageReader};
use sha2::{Digest, Sha256};
use std::io::Cursor;

mod slicing;

/// Maximum images admitted by one prepared request. Resource planning uses
/// the same bound for output leases retained across a request's lifetime.
pub const MAX_IMAGES_PER_REQUEST: usize = 16;
const ASPECT_LIMIT: usize = 200;
const MAX_IMAGE_DIMENSION: u32 = 32_768;

/// How an image is resized before it is cut into patches. Sides are
/// multiples of the cell side, `patch · merge` pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageResize {
    /// Aspect-preserving overview followed by row-major detail crops.
    Slices {
        resolution: usize,
        max_slices: usize,
    },
    /// Sides rounded half to even to cell multiples, then scaled into the
    /// pixel bounds (Qwen3-VL `smart_resize`).
    PixelBounds {
        min_pixels: usize,
        max_pixels: usize,
    },
    /// Aspect preserved: the largest cell-multiple sides with at most
    /// `max_patches` patches (Gemma 4 `get_aspect_ratio_preserving_size`).
    PatchBudget { max_patches: usize },
    /// The cell grid closest to the image's aspect with at most `max_cells`
    /// cells (Muse Glimmer `smart_resize`).
    CellBudget { max_cells: usize },
    /// One tile of between `min_patches` and `max_patches` patches, the
    /// aspect kept (Nemotron Omni `_compute_target_patches`).
    PatchBounds {
        min_patches: usize,
        max_patches: usize,
    },
    /// The aspect-kept content scaled into a canvas of cell-multiple sides
    /// within the pixel bounds, the rest of the canvas black before
    /// normalization (GLM-5 `smart_resize`, whose canvas rounds sides up).
    PaddedCanvas {
        min_pixels: usize,
        max_pixels: usize,
    },
    /// Aspect-preserving resize onto a patch-aligned canvas within a framed
    /// decoder-token budget (`H_c * (W_c + 1) + 2 <= max_tokens` where
    /// `H_c = ceil(H_p / merge)`, `W_c = ceil(W_p / merge)`), upscaling
    /// smaller images to `min_pixels` first, centered on gray 127 (`[127/255; 3]`),
    /// emitting patches in patch raster order rounded to BF16 (DeepSeek-V4.1).
    FramedTokenBudget {
        min_pixels: usize,
        max_tokens: usize,
    },
    /// Aspect-preserving resize capping the longest edge at `max_size` pixels
    /// and aligning both sides to whole cells `patch · merge` (Pixtral / Mistral 5).
    LongestEdge { max_size: usize },
}

/// The separable resampling filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resampling {
    /// PIL bicubic (a = −0.5, support 2, scale-aware antialiasing, RGB8 rounding).
    Bicubic,
    /// PIL Lanczos (a = 3, support 3, scale-aware antialiasing, RGB8 rounding).
    Lanczos,
    /// OpenCV `INTER_CUBIC` on float32 pixels (a = −0.75, 4 taps, replicated
    /// borders, no antialiasing, unclipped float output; Pixtral / Mistral 5).
    BicubicF32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ImageProcessorConfig {
    pub resize: ImageResize,
    pub resampling: Resampling,
    pub patch: usize,
    /// Side of one merged cell in patches: patch rows are emitted cell by cell.
    pub merge: usize,
    /// Copies of each patch's pixels in one patch row.
    pub frames: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl ImageProcessorConfig {
    pub fn validate(&self) -> Result<(), String> {
        let factor = self
            .patch
            .checked_mul(self.merge)
            .ok_or("image processor factor overflows")?;
        self.patch
            .checked_mul(self.patch)
            .ok_or("image processor patch area overflows")?;
        let merge_area = self
            .merge
            .checked_mul(self.merge)
            .ok_or("image processor merge area overflows")?;
        let resize_invalid = match self.resize {
            ImageResize::Slices {
                resolution,
                max_slices,
            } => {
                let min_resolution = 4usize
                    .checked_mul(self.patch)
                    .ok_or("image processor slice alignment overflows")?;
                resolution
                    .checked_mul(resolution)
                    .ok_or("image processor slice resolution overflows")?;
                resolution < min_resolution || max_slices == 0 || max_slices > 9
            }
            ImageResize::PixelBounds {
                min_pixels,
                max_pixels,
            }
            | ImageResize::PaddedCanvas {
                min_pixels,
                max_pixels,
            } => min_pixels == 0 || min_pixels > max_pixels,
            ImageResize::PatchBudget { max_patches } => max_patches < merge_area,
            ImageResize::CellBudget { max_cells } => max_cells == 0,
            ImageResize::PatchBounds {
                min_patches,
                max_patches,
            } => min_patches == 0 || min_patches > max_patches || max_patches < merge_area,
            ImageResize::FramedTokenBudget { max_tokens, .. } => max_tokens < 4,
            ImageResize::LongestEdge { max_size } => max_size < factor,
        };
        if factor == 0
            || self.frames == 0
            || resize_invalid
            || self.mean.iter().any(|value| !value.is_finite())
            || self
                .std
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err("invalid image processor configuration".into());
        }
        Ok(())
    }

    fn identity(&self) -> String {
        let mut digest = Sha256::new();
        let (resize, bounds): (&[u8], [usize; 2]) = match self.resize {
            ImageResize::Slices {
                resolution,
                max_slices,
            } => (b"slices:half-even:4-patch-align", [resolution, max_slices]),
            ImageResize::PixelBounds {
                min_pixels,
                max_pixels,
            } => (b"pixel-bounds:half-even", [min_pixels, max_pixels]),
            ImageResize::PatchBudget { max_patches } => (b"patch-budget", [max_patches, 0]),
            ImageResize::CellBudget { max_cells } => {
                (b"cell-budget:closest-aspect", [max_cells, 0])
            }
            ImageResize::PatchBounds {
                min_patches,
                max_patches,
            } => (b"patch-bounds:one-tile", [min_patches, max_patches]),
            ImageResize::PaddedCanvas {
                min_pixels,
                max_pixels,
            } => (b"padded-canvas:ceil-align:black", [min_pixels, max_pixels]),
            ImageResize::FramedTokenBudget {
                min_pixels,
                max_tokens,
            } => (
                b"framed-token-budget:patch-raster:gray127:bf16",
                [min_pixels, max_tokens],
            ),
            ImageResize::LongestEdge { max_size } => (b"longest-edge:ceil-cell", [max_size, 0]),
        };
        let resampling: &[u8] = match self.resampling {
            Resampling::Bicubic => b"bicubic:a=-0.5:scale-aware-antialias:rgb8",
            Resampling::Lanczos => b"lanczos:a=3:scale-aware-antialias:rgb8",
            Resampling::BicubicF32 => b"bicubic:a=-0.75:opencv-f32:unclipped",
        };
        for field in [
            resize,
            resampling,
            b"rescale:1/255",
            &self.patch.to_le_bytes(),
            &self.merge.to_le_bytes(),
            &self.frames.to_le_bytes(),
            &bounds[0].to_le_bytes(),
            &bounds[1].to_le_bytes(),
            &MAX_IMAGES_PER_REQUEST.to_le_bytes(),
            &ASPECT_LIMIT.to_le_bytes(),
        ] {
            digest.update((field.len() as u64).to_le_bytes());
            digest.update(field);
        }
        for values in [&self.mean, &self.std] {
            for value in values {
                digest.update(value.to_bits().to_le_bytes());
            }
        }
        digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct ImageProcessor {
    config: ImageProcessorConfig,
    identity: String,
}

impl ImageProcessor {
    pub fn new(config: ImageProcessorConfig) -> Result<Self, String> {
        config.validate()?;
        let identity = config.identity();
        Ok(Self { config, identity })
    }

    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// The `(height, width)` an image of the given size is resized to.
    pub fn resized_size(&self, height: usize, width: usize) -> Result<(usize, usize), String> {
        Ok(self.target(height, width)?.canvas)
    }

    /// The canvas an image of the given size becomes, and the content size
    /// its pixels are resampled to: the canvas itself unless the canvas is
    /// padded.
    fn target(&self, height: usize, width: usize) -> Result<Target, String> {
        validate_dimensions(height, width)?;
        let cell = self.config.patch * self.config.merge;
        let whole = |canvas| Target {
            canvas,
            content: canvas,
            offset: (0, 0),
            fill: [0.0; 3],
        };
        match self.config.resize {
            ImageResize::Slices { resolution, .. } => slicing::best_size(
                height as f64,
                width as f64,
                resolution,
                self.config.patch,
                true,
            )
            .map(whole),
            ImageResize::PixelBounds {
                min_pixels,
                max_pixels,
            } => pixel_bounds_size(height, width, cell, min_pixels, max_pixels).map(whole),
            ImageResize::PatchBudget { max_patches } => patch_budget_size(
                height,
                width,
                self.config.patch,
                self.config.merge,
                max_patches,
            )
            .map(whole),
            ImageResize::CellBudget { max_cells } => {
                cell_budget_size(height, width, cell, max_cells).map(whole)
            }
            ImageResize::PatchBounds {
                min_patches,
                max_patches,
            } => patch_bounds_size(
                height,
                width,
                self.config.patch,
                self.config.merge,
                min_patches,
                max_patches,
            )
            .map(whole),
            ImageResize::PaddedCanvas {
                min_pixels,
                max_pixels,
            } => padded_canvas(height, width, cell, min_pixels, max_pixels),
            ImageResize::FramedTokenBudget {
                min_pixels,
                max_tokens,
            } => framed_token_budget(
                height,
                width,
                self.config.patch,
                self.config.merge,
                min_pixels,
                max_tokens,
            ),
            ImageResize::LongestEdge { max_size } => {
                longest_edge_size(height, width, cell, max_size).map(whole)
            }
        }
    }

    pub fn prepare(&self, encoded_images: &[Vec<u8>]) -> Result<PreparedMedia, String> {
        if encoded_images.is_empty() || encoded_images.len() > MAX_IMAGES_PER_REQUEST {
            return Err("image count is outside processor limits".into());
        }
        let width = 3usize
            .checked_mul(self.config.frames)
            .and_then(|value| value.checked_mul(self.config.patch))
            .and_then(|value| value.checked_mul(self.config.patch))
            .ok_or("image patch width overflows")?;
        let mut pixels = Vec::new();
        let mut grids = Vec::with_capacity(encoded_images.len() * 3 * 8);
        let mut rows = 0usize;
        let mut slice_grids = Vec::new();
        let sliced = matches!(self.config.resize, ImageResize::Slices { .. });
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
        limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
        limits.max_alloc = Some(MAX_PREPARED_BYTES as u64);
        for encoded in encoded_images {
            let mut reader = ImageReader::new(Cursor::new(encoded))
                .with_guessed_format()
                .map_err(|error| format!("image format detection failed: {error}"))?;
            reader.limits(limits.clone());
            let mut decoder = reader
                .into_decoder()
                .map_err(|error| format!("image decode setup failed: {error}"))?;
            let (decoded_width, decoded_height) = decoder.dimensions();
            let decoded_width = usize::try_from(decoded_width)
                .map_err(|_| "image width exceeds processor domain")?;
            let decoded_height = usize::try_from(decoded_height)
                .map_err(|_| "image height exceeds processor domain")?;
            validate_dimensions(decoded_height, decoded_width)?;
            let color = decoder.color_type();
            let bytes_per_pixel =
                usize::from(color.bytes_per_pixel()).max(if color.has_alpha() { 16 } else { 12 });
            decoded_width
                .checked_mul(decoded_height)
                .and_then(|pixels| pixels.checked_mul(bytes_per_pixel))
                .filter(|bytes| *bytes <= MAX_PREPARED_BYTES)
                .ok_or("decoded image exceeds capacity")?;
            let orientation = decoder
                .orientation()
                .map_err(|error| format!("image orientation failed: {error}"))?;
            let mut image = image::DynamicImage::from_decoder(decoder)
                .map_err(|error| format!("image decode failed: {error}"))?;
            image.apply_orientation(orientation);
            let source = opaque_rgb(&image);
            let crops = match self.config.resize {
                ImageResize::Slices {
                    resolution,
                    max_slices,
                } => {
                    let (grid, crops) = self.slices(&source, resolution, max_slices, rows)?;
                    for extent in grid {
                        slice_grids.extend_from_slice(&(extent as i64).to_le_bytes());
                    }
                    crops
                }
                _ => {
                    let Target {
                        canvas: (h, w),
                        content: (content_h, content_w),
                        offset,
                        fill,
                    } = self.target(image.height() as usize, image.width() as usize)?;
                    self.prepared_rows(rows, h, w)?;
                    let content = resize(&source, content_w, content_h, self.config.resampling)?;
                    vec![pad(content, w, h, offset, fill)]
                }
            };
            for crop in crops {
                let grid_height = crop.height() as usize / self.config.patch;
                let grid_width = crop.width() as usize / self.config.patch;
                rows = self.prepared_rows(rows, crop.height() as usize, crop.width() as usize)?;
                for value in [1i64, grid_height as i64, grid_width as i64] {
                    grids.extend_from_slice(&value.to_le_bytes());
                }
                self.patchify(&crop, grid_height, grid_width, &mut pixels)?;
            }
        }
        let pixel_values =
            PreparedTensor::new("pixel_values".into(), DType::F32, vec![rows, width], pixels)?;
        let image_grid_thw = PreparedTensor::new(
            "image_grid_thw".into(),
            DType::I64,
            vec![grids.len() / 24, 3],
            grids,
        )?;
        let mut tensors = vec![pixel_values, image_grid_thw];
        if sliced {
            tensors.push(PreparedTensor::new(
                "image_slice_grid".into(),
                DType::I64,
                vec![encoded_images.len(), 2],
                slice_grids,
            )?);
        }
        PreparedMedia::new(self.identity.clone(), tensors)
    }

    /// Check aggregate patch storage before allocating resized pixels or crops.
    fn prepared_rows(&self, prior: usize, height: usize, width: usize) -> Result<usize, String> {
        u32::try_from(height).map_err(|_| "resized image height exceeds decoder domain")?;
        u32::try_from(width).map_err(|_| "resized image width exceeds decoder domain")?;
        let patch_width = 3usize
            .checked_mul(self.config.frames)
            .and_then(|n| n.checked_mul(self.config.patch))
            .and_then(|n| n.checked_mul(self.config.patch))
            .ok_or("image patch width overflows")?;
        let rows = (height / self.config.patch)
            .checked_mul(width / self.config.patch)
            .and_then(|n| prior.checked_add(n))
            .ok_or("image row count overflows")?;
        rows.checked_mul(patch_width)
            .and_then(|n| n.checked_mul(4))
            .filter(|n| *n <= MAX_PREPARED_BYTES)
            .ok_or("prepared image pixels exceed capacity")?;
        Ok(rows)
    }

    fn patchify(
        &self,
        image: &image::Rgb32FImage,
        grid_height: usize,
        grid_width: usize,
        output: &mut Vec<u8>,
    ) -> Result<(), String> {
        let patch = self.config.patch;
        let merge = self.config.merge;
        let write_patch = |patch_y: usize, patch_x: usize, bf16: bool, output: &mut Vec<u8>| {
            for channel in 0..3 {
                for _frame in 0..self.config.frames {
                    for y in 0..patch {
                        for x in 0..patch {
                            let pixel = image.get_pixel(
                                (patch_x * patch + x) as u32,
                                (patch_y * patch + y) as u32,
                            )[channel];
                            let mut normalized =
                                (pixel - self.config.mean[channel]) / self.config.std[channel];
                            if bf16 {
                                normalized = round_f32_to_bf16(normalized);
                            }
                            output.extend_from_slice(&normalized.to_le_bytes());
                        }
                    }
                }
            }
        };
        if matches!(self.config.resize, ImageResize::FramedTokenBudget { .. }) {
            for patch_y in 0..grid_height {
                for patch_x in 0..grid_width {
                    write_patch(patch_y, patch_x, true, output);
                }
            }
            return Ok(());
        }
        if grid_height % merge != 0 || grid_width % merge != 0 {
            return Err("image grid is not merge aligned".into());
        }
        for block_y in 0..grid_height / merge {
            for block_x in 0..grid_width / merge {
                for merge_y in 0..merge {
                    for merge_x in 0..merge {
                        let patch_y = block_y * merge + merge_y;
                        let patch_x = block_x * merge + merge_x;
                        write_patch(patch_y, patch_x, false, output);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Round an F32 value to nearest-even BF16, represented back as F32.
fn round_f32_to_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    if bits & 0x7fff_ffff > 0x7f80_0000 {
        return value;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
    f32::from_bits(rounded)
}

/// A resized image's canvas, content size, paste offset `(y, x)`, and pad fill.
#[derive(Clone, Copy, Debug)]
struct Target {
    canvas: (usize, usize),
    content: (usize, usize),
    offset: (i64, i64),
    fill: [f32; 3],
}

/// `content` on a `fill`-colored canvas of `width` by `height` at `offset = (y, x)`.
fn pad(
    content: image::Rgb32FImage,
    width: usize,
    height: usize,
    (offset_y, offset_x): (i64, i64),
    fill: [f32; 3],
) -> image::Rgb32FImage {
    if content.width() as usize == width
        && content.height() as usize == height
        && offset_x == 0
        && offset_y == 0
    {
        return content;
    }
    let mut canvas = image::Rgb32FImage::from_pixel(width as u32, height as u32, image::Rgb(fill));
    image::imageops::replace(&mut canvas, &content, offset_x, offset_y);
    canvas
}

fn validate_dimensions(height: usize, width: usize) -> Result<(), String> {
    if height == 0 || width == 0 {
        return Err("image dimensions must be nonzero".into());
    }
    let short = height.min(width);
    let long = height.max(width);
    if long > short.saturating_mul(ASPECT_LIMIT) {
        return Err("image aspect ratio exceeds processor limit".into());
    }
    Ok(())
}

/// GLM-5's `smart_resize` and `resize` for one frame of an image (the
/// released processor's two-frame budgets are these pixel bounds): the sides
/// rounded up to cell multiples; scaled up to the minimum or, past the
/// maximum, fitted by bisection on the content height; the content scaled by
/// the canvas's tighter ratio, never up once the image holds the minimum.
fn padded_canvas(
    height: usize,
    width: usize,
    cell: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<Target, String> {
    let align = |value: usize| -> Result<usize, String> {
        value
            .div_ceil(cell)
            .checked_mul(cell)
            .ok_or_else(|| String::from("resized image extent overflows"))
    };
    let cell_pixels = cell.checked_mul(cell).ok_or("image cell area overflows")?;
    if max_pixels < cell_pixels {
        return Err("the pixel bound holds no cell".into());
    }
    let (mut canvas_height, mut canvas_width) = (align(height)?, align(width)?);
    let canvas_pixels = canvas_height
        .checked_mul(canvas_width)
        .ok_or("resized image extent overflows")?;
    if canvas_pixels < min_pixels {
        let scale = (min_pixels as f64 / (height as f64 * width as f64)).sqrt();
        canvas_height = align(((height as f64 * scale).ceil() as usize).max(1))?;
        canvas_width = align(((width as f64 * scale).ceil() as usize).max(1))?;
    }
    let canvas_pixels = canvas_height
        .checked_mul(canvas_width)
        .ok_or("resized image extent overflows")?;
    if canvas_pixels > max_pixels {
        let (mut low, mut high) = (1usize, height);
        (canvas_height, canvas_width) = (cell, cell);
        while low <= high {
            let content_height = low + (high - low) / 2;
            let content_width = (width
                .checked_mul(content_height)
                .ok_or("resized image extent overflows")?
                / height)
                .max(1);
            let candidate = (align(content_height)?, align(content_width)?);
            let candidate_pixels = candidate
                .0
                .checked_mul(candidate.1)
                .ok_or("resized image extent overflows")?;
            if candidate_pixels <= max_pixels {
                (canvas_height, canvas_width) = candidate;
                low = content_height + 1;
            } else {
                high = content_height - 1;
            }
        }
    }
    let mut scale = (canvas_height as f64 / height as f64).min(canvas_width as f64 / width as f64);
    let input_pixels = height
        .checked_mul(width)
        .ok_or("image pixel count overflows")?;
    if input_pixels >= min_pixels {
        scale = scale.min(1.0);
    }
    let content =
        |side: usize, canvas: usize| ((side as f64 * scale).floor() as usize).clamp(1, canvas);
    Ok(Target {
        canvas: (canvas_height, canvas_width),
        content: (content(height, canvas_height), content(width, canvas_width)),
        offset: (0, 0),
        fill: [0.0; 3],
    })
}

/// DeepSeek-V4.1 `plan_image_grid` + `ImageOps.pad(color=(127, 127, 127))`:
/// upscale images below `min_pixels` while preserving aspect, ceil-align both
/// sides to `patch`, shrink via `solve_resize_ratio` if the framed token block
/// `H_c * (W_c + 1) + 2` exceeds `max_tokens` (where `H_c = ceil(H_p / merge)`,
/// `W_c = ceil(W_p / merge)`), then contain and center-pad onto gray 127.
fn framed_token_budget(
    orig_height: usize,
    orig_width: usize,
    patch: usize,
    merge: usize,
    min_pixels: usize,
    max_tokens: usize,
) -> Result<Target, String> {
    if max_tokens < 4 {
        return Err("framed token budget holds no cell".into());
    }
    let cell = patch
        .checked_mul(merge)
        .ok_or("image cell side overflows")?;
    let align_patch = |value: usize| -> Result<usize, String> {
        value
            .div_ceil(patch)
            .checked_mul(patch)
            .ok_or_else(|| String::from("resized image extent overflows"))
    };
    let mut width = orig_width;
    let mut height = orig_height;
    let orig_pixels = width
        .checked_mul(height)
        .ok_or("image pixel count overflows")?;
    if min_pixels > 0 && orig_pixels > 0 && orig_pixels < min_pixels {
        let ratio = (min_pixels as f64 / orig_pixels as f64).sqrt();
        width = ((width as f64 * ratio) as usize).max(1);
        height = ((height as f64 * ratio) as usize).max(1);
    }
    let mut best_width = align_patch(width)?;
    let mut best_height = align_patch(height)?;
    let framed_tokens = |bh: usize, bw: usize| -> Result<usize, String> {
        let llm_h = (bh / patch).div_ceil(merge);
        let llm_w = (bw / patch).div_ceil(merge);
        llm_w
            .checked_add(1)
            .and_then(|row| llm_h.checked_mul(row))
            .and_then(|grid| grid.checked_add(2))
            .ok_or_else(|| String::from("framed token count overflows"))
    };
    if framed_tokens(best_height, best_width)? > max_tokens {
        let ratio = height as f64 / width as f64;
        let max_w_f = ((max_tokens - 2) as f64 / ratio + 0.25).sqrt() - 0.5;
        let max_h_f = max_w_f * ratio;
        if max_w_f < 1.0 {
            best_height = ((max_tokens - 2) / 2)
                .checked_mul(cell)
                .ok_or("resized image extent overflows")?;
            best_width = cell;
        } else if max_h_f < 1.0 {
            best_height = cell;
            best_width = (max_tokens - 3)
                .checked_mul(cell)
                .ok_or("resized image extent overflows")?;
        } else {
            let beta = (max_w_f.floor() * cell as f64 / width as f64)
                .min(max_h_f.floor() * cell as f64 / height as f64);
            best_height = ((height as f64 * beta / patch as f64).floor() as usize)
                .max(1)
                .checked_mul(patch)
                .ok_or("resized image extent overflows")?;
            best_width = ((width as f64 * beta / patch as f64).floor() as usize)
                .max(1)
                .checked_mul(patch)
                .ok_or("resized image extent overflows")?;
        }
        if best_height == 0
            || best_width == 0
            || framed_tokens(best_height, best_width)? > max_tokens
        {
            return Err("resized image exceeds framed token budget".into());
        }
    }
    let im_ratio = orig_width as f64 / orig_height as f64;
    let dest_ratio = best_width as f64 / best_height as f64;
    let (content_height, content_width) = if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            (
                ((orig_height as f64 / orig_width as f64 * best_width as f64).round_ties_even()
                    as usize)
                    .clamp(1, best_height),
                best_width,
            )
        } else {
            (
                best_height,
                ((orig_width as f64 / orig_height as f64 * best_height as f64).round_ties_even()
                    as usize)
                    .clamp(1, best_width),
            )
        }
    } else {
        (best_height, best_width)
    };
    let offset_x = ((best_width - content_width) as f64 * 0.5).round_ties_even() as i64;
    let offset_y = ((best_height - content_height) as f64 * 0.5).round_ties_even() as i64;
    Ok(Target {
        canvas: (best_height, best_width),
        content: (content_height, content_width),
        offset: (offset_y, offset_x),
        fill: [127.0 / 255.0; 3],
    })
}

/// The image as RGB, with any transparency composited over white as the reference processors'
/// `convert_to_rgb` does; dropping alpha instead turns transparent pixels black.
fn opaque_rgb(image: &image::DynamicImage) -> image::Rgb32FImage {
    if !image.color().has_alpha() {
        return image.to_rgb32f();
    }
    let rgba = image.to_rgba32f();
    image::Rgb32FImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [r, g, b, a] = rgba.get_pixel(x, y).0;
        image::Rgb([r * a + 1.0 - a, g * a + 1.0 - a, b * a + 1.0 - a])
    })
}

/// Qwen3-VL `smart_resize`: sides rounded half to even to multiples of
/// `cell`, then scaled into `[min_pixels, max_pixels]`.
fn pixel_bounds_size(
    height: usize,
    width: usize,
    cell: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), String> {
    let scale_cells = |cells: usize| -> Result<usize, String> {
        cells
            .max(1)
            .checked_mul(cell)
            .ok_or_else(|| String::from("resized image extent overflows"))
    };
    let round_even = |value: usize| -> Result<usize, String> {
        let quotient = value / cell;
        let remainder = value % cell;
        let complement = cell - remainder;
        let rounded = if remainder < complement {
            quotient
        } else if remainder > complement || quotient % 2 == 1 {
            quotient
                .checked_add(1)
                .ok_or_else(|| String::from("resized image extent overflows"))?
        } else {
            quotient
        };
        scale_cells(rounded)
    };
    let mut output_height = round_even(height)?;
    let mut output_width = round_even(width)?;
    let pixels = output_height
        .checked_mul(output_width)
        .ok_or("resized image extent overflows")?;
    if pixels > max_pixels {
        let beta = ((height as f64 * width as f64) / max_pixels as f64).sqrt();
        output_height = scale_cells(((height as f64 / beta) / cell as f64).floor() as usize)?;
        output_width = scale_cells(((width as f64 / beta) / cell as f64).floor() as usize)?;
    } else if pixels < min_pixels {
        let beta = (min_pixels as f64 / (height as f64 * width as f64)).sqrt();
        output_height = scale_cells((height as f64 * beta / cell as f64).ceil() as usize)?;
        output_width = scale_cells((width as f64 * beta / cell as f64).ceil() as usize)?;
    }
    output_height
        .checked_mul(output_width)
        .filter(|pixels| *pixels <= max_pixels)
        .ok_or_else(|| String::from("resized image extent exceeds processor capacity"))?;
    Ok((output_height, output_width))
}

/// Gemma 4 `get_aspect_ratio_preserving_size`: the largest sides that are
/// multiples of `patch · merge` with at most `max_patches` patches, the
/// image's aspect preserved (in f64, as the released processor computes it).
fn patch_budget_size(
    height: usize,
    width: usize,
    patch: usize,
    merge: usize,
    max_patches: usize,
) -> Result<(usize, usize), String> {
    let patch_area = patch.checked_mul(patch).ok_or("patch budget overflows")?;
    let target_pixels = max_patches
        .checked_mul(patch_area)
        .ok_or("patch budget overflows")?;
    let factor = (target_pixels as f64 / (height as f64 * width as f64)).sqrt();
    let side = merge
        .checked_mul(patch)
        .ok_or("resized image extent overflows")?;
    let merge_area = merge.checked_mul(merge).ok_or("patch budget overflows")?;
    let mut output_height = ((factor * height as f64 / side as f64).floor() as usize)
        .checked_mul(side)
        .ok_or("resized image extent overflows")?;
    let mut output_width = ((factor * width as f64 / side as f64).floor() as usize)
        .checked_mul(side)
        .ok_or("resized image extent overflows")?;
    if output_height == 0 && output_width == 0 {
        return Err("image resizes to no patch".into());
    }
    let max_cells = max_patches / merge_area;
    if output_height == 0 {
        output_height = side;
        output_width = ((width as f64 / height as f64).floor() as usize)
            .min(max_cells)
            .checked_mul(side)
            .ok_or("resized image extent overflows")?;
    } else if output_width == 0 {
        output_width = side;
        output_height = ((height as f64 / width as f64).floor() as usize)
            .min(max_cells)
            .checked_mul(side)
            .ok_or("resized image extent overflows")?;
    }
    if output_height == 0 || output_width == 0 {
        return Err("image resizes to no patch".into());
    }
    let output_pixels = output_height
        .checked_mul(output_width)
        .ok_or("resized image extent overflows")?;
    if output_pixels > target_pixels {
        return Err("resized image exceeds the patch budget".into());
    }
    Ok((output_height, output_width))
}

/// Muse Glimmer `smart_resize`: the grid of `cell`-pixel cells whose aspect
/// is closest to the image's among the floor/ceil neighbours of the ideal
/// grid, with at most `max_cells` cells. Ties keep the first candidate in
/// the order CPython iterates the released code's `set` of candidates.
fn cell_budget_size(
    height: usize,
    width: usize,
    cell: usize,
    max_cells: usize,
) -> Result<(usize, usize), String> {
    let mut ideal_height = height as f64 / cell as f64;
    let mut ideal_width = width as f64 / cell as f64;
    let ratio = ideal_width / ideal_height;
    if ideal_height * ideal_width > max_cells as f64 {
        ideal_height = (max_cells as f64 / ratio).powf(0.5);
        ideal_width = ideal_height * ratio;
    }
    let rows = [ideal_height.floor() as u64, ideal_height.ceil() as u64];
    let columns = [ideal_width.floor() as u64, ideal_width.ceil() as u64];
    let product = rows
        .iter()
        .flat_map(|&row| columns.iter().map(move |&column| (row, column)));
    let mut candidates = python_set_order(product)
        .into_iter()
        .filter(|&(row, column)| {
            row >= 1
                && column >= 1
                && row
                    .checked_mul(column)
                    .is_some_and(|cells| cells <= max_cells as u64)
        })
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        candidates.push((
            (ideal_height.round_ties_even() as u64).max(1),
            (ideal_width.round_ties_even() as u64).max(1),
        ));
    }
    let aspect = height as f64 / width as f64;
    let mut best = candidates[0];
    for &candidate in &candidates[1..] {
        let error = |(row, column): (u64, u64)| (row as f64 / column as f64 - aspect).abs();
        if error(candidate) < error(best) {
            best = candidate;
        }
    }
    let side = |cells: u64| {
        usize::try_from(cells)
            .ok()
            .and_then(|cells| cells.checked_mul(cell))
            .ok_or_else(|| String::from("resized image extent overflows"))
    };
    Ok((side(best.0)?, side(best.1)?))
}

/// Nemotron Omni `_compute_target_patches` (image path), in f64 as the
/// released processor computes it: each side's patch count rounded up (by
/// Python's half-to-even `round(n + 0.5)`), scaled down into `max_patches`
/// (the processor's per-image token budget), scaled up to `min_patches` when
/// the budget exceeds it, then each side moved to a multiple of `merge`: up
/// when the tile stays within the budget, down otherwise.
fn patch_bounds_size(
    height: usize,
    width: usize,
    patch: usize,
    merge: usize,
    min_patches: usize,
    max_patches: usize,
) -> Result<(usize, usize), String> {
    let closest = |side: usize| (side as f64 / patch as f64 + 0.5).round_ties_even();
    let (closest_height, closest_width) = (closest(height), closest(width));
    let factor = (max_patches as f64 / (closest_height * closest_width))
        .sqrt()
        .min(1.0);
    let mut rows = (factor * closest_height).floor() as usize;
    let mut columns = (factor * closest_width).floor() as usize;
    let patches = rows
        .checked_mul(columns)
        .ok_or("resized image extent overflows")?;
    if max_patches > min_patches && patches < min_patches {
        if patches == 0 {
            return Err("image resizes to no patch".into());
        }
        let up = (min_patches as f64 / patches as f64).sqrt();
        rows = (up * rows as f64).ceil() as usize;
        columns = (up * columns as f64).ceil() as usize;
    }
    let fits = |rows: usize, columns: usize| {
        rows.checked_mul(columns)
            .is_some_and(|patches| patches <= max_patches)
    };
    let remainder = rows % merge;
    if remainder != 0 {
        rows = match rows.checked_add(merge - remainder) {
            Some(up) if fits(up, columns) => up,
            _ => merge.max(rows - remainder),
        };
    }
    let remainder = columns % merge;
    if remainder != 0 {
        columns = match columns.checked_add(merge - remainder) {
            Some(up) if fits(rows, up) => up,
            _ => merge.max(columns - remainder),
        };
    }
    if rows == 0 || columns == 0 || !fits(rows, columns) {
        return Err("resized image is outside the patch bounds".into());
    }
    let side = |patches: usize| {
        patches
            .checked_mul(patch)
            .ok_or_else(|| String::from("resized image extent overflows"))
    };
    Ok((side(rows)?, side(columns)?))
}

/// Pixtral / Mistral 5 longest-edge resize: scale down proportionally if either
/// side exceeds `max_size`, then align both sides up to multiples of `cell`
/// (`patch · merge`) without exceeding `floor(max_size / cell) * cell`.
fn longest_edge_size(
    height: usize,
    width: usize,
    cell: usize,
    max_size: usize,
) -> Result<(usize, usize), String> {
    if max_size < cell {
        return Err("longest edge limit holds no cell".into());
    }
    let ratio = (height as f64 / max_size as f64).max(width as f64 / max_size as f64);
    let (h, w) = if ratio > 1.0 {
        (
            (height as f64 / ratio).floor().max(1.0) as usize,
            (width as f64 / ratio).floor().max(1.0) as usize,
        )
    } else {
        (height, width)
    };
    let cap = (max_size / cell)
        .checked_mul(cell)
        .ok_or_else(|| String::from("resized image extent overflows"))?;
    let align = |side: usize| -> Result<usize, String> {
        let aligned = side
            .div_ceil(cell)
            .max(1)
            .checked_mul(cell)
            .ok_or_else(|| String::from("resized image extent overflows"))?;
        Ok(aligned.min(cap))
    };
    Ok((align(h)?, align(w)?))
}

/// CPython's `hash((a, b))` of two small non-negative integers
/// (`tupleobject.c`, xxHash lanes).
fn python_pair_hash(a: u64, b: u64) -> u64 {
    const PRIME_1: u64 = 11_400_714_785_074_694_791;
    const PRIME_2: u64 = 14_029_467_366_897_019_727;
    const PRIME_5: u64 = 2_870_177_450_012_600_261;
    let mut accumulator = PRIME_5;
    for lane in [a, b] {
        accumulator = accumulator.wrapping_add(lane.wrapping_mul(PRIME_2));
        accumulator = accumulator.rotate_left(31);
        accumulator = accumulator.wrapping_mul(PRIME_1);
    }
    accumulator = accumulator.wrapping_add(2 ^ (PRIME_5 ^ 3_527_539));
    if accumulator == u64::MAX {
        1_546_275_796
    } else {
        accumulator
    }
}

/// The iteration order of a CPython `set` built by adding at most four
/// pairs in order (`setobject.c`: an 8-slot table, one probe per step,
/// `i = 5i + 1 + perturb` with `perturb >>= 5`).
fn python_set_order(pairs: impl Iterator<Item = (u64, u64)>) -> Vec<(u64, u64)> {
    let mut table = [None::<(u64, u64)>; 8];
    for pair in pairs {
        let hash = python_pair_hash(pair.0, pair.1);
        let mut slot = (hash & 7) as usize;
        let mut perturb = hash;
        loop {
            match table[slot] {
                None => {
                    table[slot] = Some(pair);
                    break;
                }
                Some(existing) if existing == pair => break,
                Some(_) => {
                    perturb >>= 5;
                    slot = ((slot as u64)
                        .wrapping_mul(5)
                        .wrapping_add(1)
                        .wrapping_add(perturb)
                        & 7) as usize;
                }
            }
        }
    }
    table.into_iter().flatten().collect()
}

#[derive(Clone, Debug)]
struct FilterSpan {
    first: usize,
    weights: Vec<f32>,
}

/// PIL's cubic kernel (a = −0.5).
fn cubic(value: f64) -> f64 {
    let value = value.abs();
    if value < 1.0 {
        ((1.5 * value - 2.5) * value) * value + 1.0
    } else if value < 2.0 {
        ((-0.5 * value + 2.5) * value - 4.0) * value + 2.0
    } else {
        0.0
    }
}

/// PIL's `sinc_filter`.
fn sinc(value: f64) -> f64 {
    if value == 0.0 {
        1.0
    } else {
        let value = value * std::f64::consts::PI;
        value.sin() / value
    }
}

/// PIL's truncated-sinc Lanczos kernel (a = 3).
fn lanczos(value: f64) -> f64 {
    if (-3.0..3.0).contains(&value) {
        sinc(value) * sinc(value / 3.0)
    } else {
        0.0
    }
}

impl Resampling {
    fn support(self) -> f64 {
        match self {
            Self::Bicubic => 2.0,
            Self::Lanczos => 3.0,
            Self::BicubicF32 => unreachable!("BicubicF32 uses resize_bicubic_f32"),
        }
    }

    fn kernel(self, value: f64) -> f64 {
        match self {
            Self::Bicubic => cubic(value),
            Self::Lanczos => lanczos(value),
            Self::BicubicF32 => unreachable!("BicubicF32 uses resize_bicubic_f32"),
        }
    }
}

/// The same center-addressed, scale-aware filter spans PIL's resampler
/// builds. Downscaling widens the kernel's support before normalizing each
/// destination sample, which is the antialiasing step.
fn filter_spans(
    input: usize,
    output: usize,
    resampling: Resampling,
) -> Result<Vec<FilterSpan>, String> {
    if input == 0 || output == 0 {
        return Err("resize dimensions must be nonzero".into());
    }
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = resampling.support() * filter_scale;
    let mut spans = Vec::with_capacity(output);
    for destination in 0..output {
        let center = (destination as f64 + 0.5) * scale;
        let first = (center - support + 0.5).floor().max(0.0) as usize;
        let end = (center + support + 0.5).floor().min(input as f64) as usize;
        if first >= end {
            return Err("resize produced an empty filter span".into());
        }
        let mut weights = (first..end)
            .map(|source| resampling.kernel((source as f64 + 0.5 - center) / filter_scale))
            .collect::<Vec<_>>();
        let sum = weights.iter().sum::<f64>();
        if !sum.is_finite() || sum == 0.0 {
            return Err("resize produced invalid filter weights".into());
        }
        let weights = weights
            .drain(..)
            .map(|weight| (weight / sum) as f32)
            .collect();
        spans.push(FilterSpan { first, weights });
    }
    Ok(spans)
}

fn resize_bicubic_f32(
    source: &image::Rgb32FImage,
    output_width: usize,
    output_height: usize,
) -> Result<image::Rgb32FImage, String> {
    let source_width = source.width() as usize;
    let source_height = source.height() as usize;
    if source_width == 0 || source_height == 0 || output_width == 0 || output_height == 0 {
        return Err("resize dimensions must be nonzero".into());
    }
    struct Taps {
        idx: [usize; 4],
        w: [f32; 4],
    }
    let make_taps = |n_dst: usize, n_src: usize| -> Vec<Taps> {
        const A: f32 = -0.75;
        let scale = n_src as f64 / n_dst as f64;
        let max_src = (n_src - 1) as isize;
        let mut res = Vec::with_capacity(n_dst);
        for i in 0..n_dst {
            let mut f = ((i as f64 + 0.5) * scale - 0.5) as f32;
            let i0 = f.floor() as isize;
            f -= i0 as f32;
            let w0 = ((A * (f + 1.0) - 5.0 * A) * (f + 1.0) + 8.0 * A) * (f + 1.0) - 4.0 * A;
            let w1 = ((A + 2.0) * f - (A + 3.0)) * f * f + 1.0;
            let one_minus_f = 1.0 - f;
            let w2 = ((A + 2.0) * one_minus_f - (A + 3.0)) * one_minus_f * one_minus_f + 1.0;
            let w3 = 1.0 - w0 - w1 - w2;
            let idx = [
                (i0 - 1).clamp(0, max_src) as usize,
                i0.clamp(0, max_src) as usize,
                (i0 + 1).clamp(0, max_src) as usize,
                (i0 + 2).clamp(0, max_src) as usize,
            ];
            res.push(Taps {
                idx,
                w: [w0, w1, w2, w3],
            });
        }
        res
    };
    let tx = make_taps(output_width, source_width);
    let ty = make_taps(output_height, source_height);
    let intermediate_len = output_width
        .checked_mul(source_height)
        .and_then(|value| value.checked_mul(3))
        .ok_or("bicubic intermediate extent overflows")?;
    let mut intermediate = vec![0.0f32; intermediate_len];
    for y in 0..source_height {
        for (x, taps) in tx.iter().enumerate() {
            let mut acc = [0.0f32; 3];
            for k in 0..4 {
                let pixel = source.get_pixel(taps.idx[k] as u32, y as u32);
                let w = taps.w[k];
                for c in 0..3 {
                    acc[c] += pixel[c] * w;
                }
            }
            let base = (y * output_width + x) * 3;
            intermediate[base..base + 3].copy_from_slice(&acc);
        }
    }
    let mut resized = image::Rgb32FImage::new(output_width as u32, output_height as u32);
    for (y, taps) in ty.iter().enumerate() {
        for x in 0..output_width {
            let mut acc = [0.0f32; 3];
            for k in 0..4 {
                let base = (taps.idx[k] * output_width + x) * 3;
                let w = taps.w[k];
                for c in 0..3 {
                    acc[c] += intermediate[base + c] * w;
                }
            }
            resized.put_pixel(x as u32, y as u32, image::Rgb(acc));
        }
    }
    Ok(resized)
}

fn resize(
    source: &image::Rgb32FImage,
    output_width: usize,
    output_height: usize,
    resampling: Resampling,
) -> Result<image::Rgb32FImage, String> {
    let source_width = source.width() as usize;
    let source_height = source.height() as usize;
    if source_width == output_width && source_height == output_height {
        return Ok(source.clone());
    }
    if matches!(resampling, Resampling::BicubicF32) {
        return resize_bicubic_f32(source, output_width, output_height);
    }
    let horizontal = filter_spans(source_width, output_width, resampling)?;
    let vertical = filter_spans(source_height, output_height, resampling)?;
    let intermediate_len = output_width
        .checked_mul(source_height)
        .and_then(|value| value.checked_mul(3))
        .ok_or("bicubic intermediate extent overflows")?;
    let mut intermediate = vec![0.0f32; intermediate_len];
    for source_y in 0..source_height {
        for (destination_x, span) in horizontal.iter().enumerate() {
            for (offset, weight) in span.weights.iter().enumerate() {
                let pixel = source.get_pixel((span.first + offset) as u32, source_y as u32);
                let base = (source_y * output_width + destination_x) * 3;
                for channel in 0..3 {
                    intermediate[base + channel] += pixel[channel] * weight;
                }
            }
        }
    }
    let mut resized = image::Rgb32FImage::new(output_width as u32, output_height as u32);
    for (destination_y, span) in vertical.iter().enumerate() {
        for destination_x in 0..output_width {
            let mut value = [0.0f32; 3];
            for (offset, weight) in span.weights.iter().enumerate() {
                let base = ((span.first + offset) * output_width + destination_x) * 3;
                for channel in 0..3 {
                    value[channel] += intermediate[base + channel] * weight;
                }
            }
            // PIL keeps an RGB image after resize: overshoot is clipped and
            // each channel is rounded back to 8-bit before rescaling. Matching
            // that quantization is necessary for the 1e-3 normalized-pixel
            // fixture tolerance.
            for channel in &mut value {
                *channel = (channel.clamp(0.0, 1.0) * 255.0).round() / 255.0;
            }
            resized.put_pixel(
                destination_x as u32,
                destination_y as u32,
                image::Rgb(value),
            );
        }
    }
    Ok(resized)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn png_header(width: u32, height: u32, color_type: u8) -> Vec<u8> {
        let mut out = Vec::from(*b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::with_capacity(17);
        ihdr.extend_from_slice(b"IHDR");
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(&ihdr);
        out.extend_from_slice(&png_crc32(&ihdr).to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(b"IDAT");
        out.extend_from_slice(&png_crc32(b"IDAT").to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(b"IEND");
        out.extend_from_slice(&png_crc32(b"IEND").to_be_bytes());
        out
    }

    fn test_processor() -> ImageProcessor {
        ImageProcessor::new(ImageProcessorConfig {
            resize: ImageResize::PixelBounds {
                min_pixels: 28 * 28,
                max_pixels: 256 * 256,
            },
            resampling: Resampling::Bicubic,
            patch: 14,
            merge: 2,
            frames: 1,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
        })
        .unwrap()
    }

    #[test]
    fn prepare_rejects_oversized_image_headers_before_decoding() {
        let processor = test_processor();

        let over_dimension = png_header(MAX_IMAGE_DIMENSION + 1, 16, 2);
        let err = processor.prepare(&[over_dimension]).unwrap_err();
        assert!(
            err.contains("image decode setup failed"),
            "unexpected error for oversized dimension header: {err}"
        );

        let over_capacity = png_header(20_000, 20_000, 0);
        let err = processor.prepare(&[over_capacity]).unwrap_err();
        assert_eq!(err, "decoded image exceeds capacity");

        let over_aspect = png_header(10_000, 10, 2);
        let err = processor.prepare(&[over_aspect]).unwrap_err();
        assert_eq!(err, "image aspect ratio exceeds processor limit");
    }

    #[test]
    fn padded_canvas_rejects_overflowing_arithmetic() {
        let half_bits = 1usize << (usize::BITS / 2);
        assert!(padded_canvas(16, 16, usize::MAX, 16, 64).is_err());
        assert!(padded_canvas(usize::MAX, 16, 16, 16, 64).is_err());
        assert!(padded_canvas(half_bits, half_bits, 16, 16, 64).is_err());
    }

    #[test]
    fn validate_rejects_overflows_and_under_sized_patch_budgets() {
        let half_bits = 1usize << (usize::BITS / 2);
        let base = |resize, patch, merge| ImageProcessorConfig {
            resize,
            resampling: Resampling::Bicubic,
            patch,
            merge,
            frames: 1,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
        };
        assert!(base(ImageResize::CellBudget { max_cells: 4 }, half_bits, 1).validate().is_err());
        assert!(base(ImageResize::CellBudget { max_cells: 4 }, 1, half_bits).validate().is_err());
        assert!(
            base(
                ImageResize::Slices {
                    resolution: 448,
                    max_slices: 4,
                },
                usize::MAX / 2,
                1,
            )
            .validate()
            .is_err()
        );
        assert!(
            base(
                ImageResize::Slices {
                    resolution: half_bits,
                    max_slices: 4,
                },
                14,
                1,
            )
            .validate()
            .is_err()
        );
        assert!(
            base(ImageResize::PatchBudget { max_patches: 3 }, 14, 2)
                .validate()
                .is_err()
        );
        assert!(
            base(
                ImageResize::PatchBounds {
                    min_patches: 1,
                    max_patches: 3,
                },
                14,
                2,
            )
            .validate()
            .is_err()
        );
    }

    #[test]
    fn sizing_helpers_reject_zero_extents_and_overflowing_arithmetic() {
        let half_bits = 1usize << (usize::BITS / 2);
        // PatchBudget with max_patches < merge * merge would previously yield (side, 0).
        assert!(patch_budget_size(10, 100, 14, 2, 2).is_err());
        assert!(patch_budget_size(100, 10, 14, 2, 2).is_err());
        assert!(patch_budget_size(16, 16, half_bits, 1, 4).is_err());
        assert!(patch_budget_size(16, 16, 1, half_bits, 4).is_err());

        assert!(pixel_bounds_size(usize::MAX, 16, 16, 16, 64).is_err());
        assert!(pixel_bounds_size(usize::MAX - 2, 16, usize::MAX - 1, 16, 64).is_err());

        assert!(cell_budget_size(usize::MAX, usize::MAX, half_bits, usize::MAX).is_err());
        assert!(patch_bounds_size(usize::MAX, usize::MAX, 1, 2, 1, usize::MAX).is_err());
        assert!(patch_bounds_size(usize::MAX, 1, 1, usize::MAX / 2, 1, usize::MAX).is_err());
    }
}
