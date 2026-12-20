//! The vision component: a projector described as data (plan §3.11).
//!
//! A projector is a stem that turns patch rows into the tower's F32 residual
//! stream, a list of transformer blocks and a merger that turns the tower rows
//! into image features of the decoder's width. Every form a catalog projector
//! uses is a value here; the executor composes the vision operators from it.
//!
//! Rotary layout: a head row of width W = 4P rotates column i < 2P with
//! column i + 2P, at the coordinate of axis i / P and the frequency
//! base^(−(i mod P) / P). A projector stored in another layout reaches this
//! one through a row permutation of its query and key projections (and their
//! biases and head norms) at import.

use crate::{
    ActivationDType, DefinitionError, RmsNorm, UnweightedRms, WeightDescriptor, WeightKind,
    WeightRole, WeightScope, checked_product, expect_shape,
};
use magnitude_artifacts::{ImageProcessorConfig, ImageResize, Resampling};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionActivation {
    /// `0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))`.
    GeluTanh,
    /// `0.5 x (1 + erf(x / √2))`.
    GeluErf,
    /// `x σ(1.702 x)`.
    GeluQuick,
    /// `max(x, 0)²`.
    ReluSquared,
    /// `x σ(x)`.
    Silu,
}

/// How an image is resized before it is cut into patches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionResize {
    /// One overview and a bounded grid of detail crops, each near the given pixel resolution.
    Slices { resolution: u64, max_slices: u64 },
    /// Sides rounded half to even to multiples of patch · merge, then scaled
    /// into the pixel bounds (Qwen3-VL).
    PixelBounds { min_pixels: u64, max_pixels: u64 },
    /// Aspect preserved: the largest sides that are multiples of
    /// patch · merge with at most `max_patches` patches (Inkling 2).
    PatchBudget { max_patches: u64 },
    /// [`Self::PatchBudget`] of `cells · merge²` patches, where `cells` is one
    /// of the processor's budgets doubling from `min_cells` to `max_cells`
    /// (Gemma 4's `max_soft_tokens`).
    PatchBudgetSteps {
        cells: u64,
        min_cells: u64,
        max_cells: u64,
    },
    /// The grid of merged cells (patch · merge pixels) closest to the image's
    /// aspect with at most `max_cells` cells (Muse Glimmer).
    CellBudget { max_cells: u64 },
    /// One tile of between `min_patches` and `max_patches` patches, the
    /// aspect kept and each side a whole number of cells (Nemotron Omni's
    /// dynamic resolution).
    PatchBounds { min_patches: u64, max_patches: u64 },
    /// The aspect-kept content in a canvas of whole cells within the pixel
    /// bounds, black elsewhere (GLM-5).
    PaddedCanvas { min_pixels: u64, max_pixels: u64 },
    /// Aspect-preserving resize to a patch-aligned canvas within a framed
    /// decoder-token budget (`H_c * (W_c + 1) + 2 <= max_tokens` where
    /// `H_c = ceil(H_p / merge)`, `W_c = ceil(W_p / merge)`), upscaling
    /// smaller images to `min_pixels` first, centered on gray 127
    /// (DeepSeek-V4.1).
    FramedTokenBudget { min_pixels: u64, max_tokens: u64 },
    /// Aspect-preserving resize capping the longest edge at `max_size` pixels
    /// and aligning both sides to multiples of `patch · merge` (Pixtral / Mistral 5).
    LongestEdge { max_size: u64 },
}

impl VisionResize {
    /// The most merged cells of `merge × merge` patches of `patch` pixels a
    /// resized image holds.
    pub fn max_cells(self, patch: u64, merge: u64) -> Result<u64, DefinitionError> {
        let cell = checked_product(&[patch, merge])?;
        let cell_pixels = checked_product(&[cell, cell])?;
        let cell_rows = checked_product(&[merge, merge])?;
        if cell_pixels == 0 {
            return Err(DefinitionError::new("a vision cell holds no pixels"));
        }
        Ok(match self {
            Self::Slices { resolution, .. } => {
                // Four-patch alignment adds at most two patches to each side.
                // At the processor's aspect limit of 200, this square bound
                // covers that added area, including very thin overviews.
                checked_product(&[resolution / patch + 16, resolution / patch + 16])? / cell_rows
            }
            Self::PixelBounds { max_pixels, .. } | Self::PaddedCanvas { max_pixels, .. } => {
                max_pixels / cell_pixels
            }
            Self::PatchBudget { max_patches } => max_patches / cell_rows,
            Self::PatchBudgetSteps { cells, .. } => cells,
            Self::CellBudget { max_cells } => max_cells,
            Self::PatchBounds { max_patches, .. } => max_patches / cell_rows,
            // H_c * (W_c + 1) + 2 <= max_tokens with H_c >= 1 => H_c * W_c <= max_tokens - 3.
            Self::FramedTokenBudget { max_tokens, .. } => max_tokens.saturating_sub(3),
            Self::LongestEdge { max_size } => {
                let side_cells = max_size / cell;
                checked_product(&[side_cells, side_cells])?
            }
        })
    }

    /// This resize admitting at most `cells` merged cells per image.
    pub fn bounded_to_cells(
        self,
        cells: u64,
        patch: u64,
        merge: u64,
    ) -> Result<Self, DefinitionError> {
        let cell_rows = checked_product(&[merge, merge])?;
        let patches = checked_product(&[cells, merge, merge])?;
        Ok(match self {
            Self::Slices {
                resolution,
                max_slices,
            } => {
                let side = (cells as f64 * cell_rows as f64).sqrt() as u64;
                let resolution = resolution.min(side.saturating_sub(16) * patch);
                if resolution < 4 * patch {
                    return Err(DefinitionError::new("image budget cannot hold a slice"));
                }
                Self::Slices {
                    resolution,
                    max_slices,
                }
            }
            Self::PixelBounds {
                min_pixels,
                max_pixels,
            } => {
                let max_pixels = max_pixels.min(checked_product(&[patches, patch, patch])?);
                Self::PixelBounds {
                    min_pixels: min_pixels.min(max_pixels),
                    max_pixels,
                }
            }
            Self::PaddedCanvas {
                min_pixels,
                max_pixels,
            } => {
                let max_pixels = max_pixels.min(checked_product(&[patches, patch, patch])?);
                Self::PaddedCanvas {
                    min_pixels: min_pixels.min(max_pixels),
                    max_pixels,
                }
            }
            Self::PatchBudget { max_patches } => Self::PatchBudget {
                max_patches: max_patches.min(patches),
            },
            Self::PatchBudgetSteps {
                cells: budget,
                min_cells,
                max_cells,
            } => Self::PatchBudgetSteps {
                cells: budget_step(min_cells, max_cells, budget.min(cells))?,
                min_cells,
                max_cells,
            },
            Self::CellBudget { max_cells } => Self::CellBudget {
                max_cells: max_cells.min(cells),
            },
            Self::PatchBounds {
                min_patches,
                max_patches,
            } => {
                let max_patches = max_patches.min(patches);
                Self::PatchBounds {
                    min_patches: min_patches.min(max_patches),
                    max_patches,
                }
            }
            Self::FramedTokenBudget {
                min_pixels,
                max_tokens,
            } => {
                if cells == 0 {
                    return Err(DefinitionError::new("image budget cannot hold a cell"));
                }
                let max_tokens = max_tokens.min(cells.saturating_add(3));
                let max_pixels = checked_product(&[patches, patch, patch])?;
                Self::FramedTokenBudget {
                    min_pixels: min_pixels.min(max_pixels),
                    max_tokens,
                }
            }
            Self::LongestEdge { max_size } => {
                if cells == 0 {
                    return Err(DefinitionError::new("image budget cannot hold a cell"));
                }
                let cell = checked_product(&[patch, merge])?;
                let side_cells = (cells as f64).sqrt().floor().max(1.0) as u64;
                Self::LongestEdge {
                    max_size: max_size.min(checked_product(&[side_cells, cell])?),
                }
            }
        })
    }

    pub fn selected_for_cells(
        self,
        cells: u64,
        patch: u64,
        merge: u64,
    ) -> Result<Self, DefinitionError> {
        match self {
            Self::PatchBudgetSteps {
                min_cells,
                max_cells,
                ..
            } => Ok(Self::PatchBudgetSteps {
                cells: budget_step(min_cells, max_cells, cells)?,
                min_cells,
                max_cells,
            }),
            _ => self.bounded_to_cells(cells, patch, merge),
        }
    }
}

fn budget_step(min_cells: u64, max_cells: u64, cells: u64) -> Result<u64, DefinitionError> {
    if min_cells == 0 || min_cells > max_cells || cells < min_cells {
        return Err(DefinitionError::new("image budget cannot hold the smallest budget step"));
    }
    let mut step = min_cells;
    while let Some(next) = step.checked_mul(2).filter(|&next| next <= max_cells.min(cells)) {
        step = next;
    }
    Ok(step)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionResampling {
    Bicubic,
    Lanczos,
    BicubicF32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionPreprocessing {
    pub resize: VisionResize,
    pub resampling: VisionResampling,
    pub mean: [f64; 3],
    pub std: [f64; 3],
    pub channels: u64,
    /// Side of one patch in pixels.
    pub patch: u64,
    /// Side of one merged (or pooled) cell in patches. Patch rows arrive cell
    /// by cell in raster order of the cells, each cell's patches in raster
    /// order.
    pub merge: u64,
}

/// How a patch row finds its rows of a learned position table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionSampling {
    /// Each patch selects its fractional-position bucket in a square learned table (NaViT).
    Buckets { side: u64 },
    /// A square table of `side`² rows, bilinearly resampled to the patch grid
    /// with aligned corners (Qwen3-VL).
    AlignedCorners { side: u64 },
    /// A square table of `side`² rows, bilinearly sampled at the patch
    /// centres with zero padding outside the table (Muse Glimmer's
    /// `grid_sample`).
    PixelCenters { side: u64 },
    /// Two tables `[2, length, H]`: row `column` of the first plus row `row`
    /// of the second (Gemma 4).
    Axes { length: u64 },
    /// A square table of `side`² rows, bilinearly resampled (half-pixel
    /// centres, edges clamped) to a square of the grid's longer side, whose
    /// top-left rows and columns the grid takes (C-RADIO's cropped position
    /// embedding).
    CroppedSquare { side: u64 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionPositions {
    /// `[side², H]` for a square table, `[2, length, H]` for axis tables.
    pub table: WeightDescriptor,
    pub sampling: PositionSampling,
}

impl VisionPositions {
    /// Rows of the table as the stem addresses them.
    pub fn rows(&self) -> u64 {
        match self.sampling {
            PositionSampling::Buckets { side }
            | PositionSampling::AlignedCorners { side }
            | PositionSampling::PixelCenters { side }
            | PositionSampling::CroppedSquare { side } => side * side,
            PositionSampling::Axes { length } => 2 * length,
        }
    }

    fn validate(&self, hidden: u64) -> Result<(), DefinitionError> {
        match self.sampling {
            PositionSampling::Buckets { side }
            | PositionSampling::AlignedCorners { side }
            | PositionSampling::PixelCenters { side }
            | PositionSampling::CroppedSquare { side } => {
                if side == 0 {
                    return Err(DefinitionError::new("vision position table has no rows"));
                }
                expect_shape(
                    &self.table,
                    &[checked_product(&[side, side])?, hidden],
                    "vision position table",
                )
            }
            PositionSampling::Axes { length } => {
                if length == 0 {
                    return Err(DefinitionError::new("vision position table has no rows"));
                }
                expect_shape(&self.table, &[2, length, hidden], "vision position table")
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VisionNorm {
    /// Centered statistics, weight and bias.
    Layer {
        weight: WeightDescriptor,
        bias: WeightDescriptor,
        epsilon: f64,
    },
    /// Root-mean-square statistics, an optional weight, no bias.
    Rms {
        weight: Option<WeightDescriptor>,
        epsilon: f64,
    },
}

impl VisionNorm {
    pub fn epsilon(&self) -> f64 {
        match self {
            Self::Layer { epsilon, .. } | Self::Rms { epsilon, .. } => *epsilon,
        }
    }

    fn validate(&self, width: u64, role: &str) -> Result<(), DefinitionError> {
        let epsilon = self.epsilon();
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(DefinitionError::new(format!(
                "{role} epsilon must be finite and positive"
            )));
        }
        match self {
            Self::Layer { weight, bias, .. } => {
                expect_shape(weight, &[width], role)?;
                expect_shape(bias, &[width], role)
            }
            Self::Rms { weight, .. } => weight
                .as_ref()
                .map_or(Ok(()), |weight| expect_shape(weight, &[width], role)),
        }
    }

    fn weights<'a>(&'a self, scope: WeightScope, site: VisionNormSite, out: &mut Roles<'a>) {
        let role = |part| role(scope, VisionWeight::Norm { site, part });
        match self {
            Self::Layer { weight, bias, .. } => {
                out.push((role(NormPart::Weight), weight));
                out.push((role(NormPart::Bias), bias));
            }
            Self::Rms { weight, .. } => {
                if let Some(weight) = weight {
                    out.push((role(NormPart::Weight), weight));
                }
            }
        }
    }
}

/// The bounds of a clippable linear: its input is clamped to
/// `[input_minimum, input_maximum]`, its output to
/// `[output_minimum, output_maximum]` (each a stored `[1]` F32 value).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinearClamp {
    pub input_minimum: WeightDescriptor,
    pub input_maximum: WeightDescriptor,
    pub output_minimum: WeightDescriptor,
    pub output_maximum: WeightDescriptor,
}

/// `y = x · weightᵀ (+ bias)`, optionally clamped on both sides.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionLinear {
    /// `[outputs, inputs]`.
    pub weight: WeightDescriptor,
    pub bias: Option<WeightDescriptor>,
    pub clamp: Option<LinearClamp>,
}

impl VisionLinear {
    pub fn outputs(&self) -> u64 {
        self.weight.shape.first().copied().unwrap_or(0)
    }

    fn validate(&self, outputs: u64, inputs: u64, role: &str) -> Result<(), DefinitionError> {
        expect_shape(&self.weight, &[outputs, inputs], role)?;
        if let Some(bias) = &self.bias {
            expect_shape(bias, &[outputs], role)?;
        }
        if let Some(clamp) = &self.clamp {
            for bound in [
                &clamp.input_minimum,
                &clamp.input_maximum,
                &clamp.output_minimum,
                &clamp.output_maximum,
            ] {
                expect_shape(bound, &[1], role)?;
            }
        }
        Ok(())
    }

    fn weights<'a>(&'a self, scope: WeightScope, site: VisionLinearSite, out: &mut Roles<'a>) {
        let role = |part| role(scope, VisionWeight::Linear { site, part });
        out.push((role(LinearPart::Weight), &self.weight));
        if let Some(bias) = &self.bias {
            out.push((role(LinearPart::Bias), bias));
        }
        if let Some(clamp) = &self.clamp {
            out.push((role(LinearPart::InputMinimum), &clamp.input_minimum));
            out.push((role(LinearPart::InputMaximum), &clamp.input_maximum));
            out.push((role(LinearPart::OutputMinimum), &clamp.output_minimum));
            out.push((role(LinearPart::OutputMaximum), &clamp.output_maximum));
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VisionStem {
    /// A convolution of each frame's pixels (Qwen3-VL: two frames of one
    /// still image), an optional bias, the position table when the tower has
    /// one (LFM3-VL places patches by rotary alone), then an optional norm of
    /// the result (Muse Glimmer's pre-norm).
    Patch {
        /// `[H, C, patch, patch]` per frame.
        frames: Vec<WeightDescriptor>,
        bias: Option<WeightDescriptor>,
        positions: Option<VisionPositions>,
        norm: Option<VisionNorm>,
        /// Learned rows `[R, H]` (or `[H]` for a single CLS token) ahead of
        /// the image's patch rows: every block attends over them with the
        /// patches, and the merger reads only the patch rows.
        registers: Option<WeightDescriptor>,
        /// Optional learned position embeddings `[R, H]` (or `[H]` for a single
        /// CLS token) added to `registers` before any stem norm (e.g. Inkling 2's
        /// `v.class_position_embd.weight`).
        #[serde(default)]
        register_positions: Option<WeightDescriptor>,
    },
    /// A norm of the flattened patch pixels, a linear to the tower width, a
    /// norm, the position table and a norm (Gemma 4 unified).
    NormalizedPatch {
        input_norm: VisionNorm,
        projection: VisionLinear,
        projection_norm: VisionNorm,
        positions: VisionPositions,
        position_norm: VisionNorm,
    },
}

impl VisionStem {
    /// Copies of each patch's pixels in one patch row.
    pub fn frames(&self) -> u64 {
        match self {
            Self::Patch { frames, .. } => frames.len() as u64,
            Self::NormalizedPatch { .. } => 1,
        }
    }

    /// The learned position table, when the tower has one.
    pub fn positions(&self) -> Option<&VisionPositions> {
        match self {
            Self::Patch { positions, .. } => positions.as_ref(),
            Self::NormalizedPatch { positions, .. } => Some(positions),
        }
    }

    /// Learned rows the tower holds ahead of each image's patch rows.
    pub fn registers(&self) -> u64 {
        match self {
            Self::Patch {
                registers: Some(registers),
                ..
            } => match registers.shape.as_slice() {
                [_] => 1,
                [rows, _] => *rows,
                _ => 0,
            },
            Self::Patch { .. } | Self::NormalizedPatch { .. } => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionAttentionScale {
    /// `1 / √W`.
    InverseSqrtWidth,
    Unit,
}

/// The keys a patch row attends to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionAttentionSpan {
    /// Every patch row of the image.
    Full,
    /// The patch rows of the row's own window (the tower's `window`).
    Window,
}

/// 2D rotary position embedding for vision self-attention.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionRotary {
    pub base: f64,
    /// When true (Pixtral), height and width frequencies are interleaved along
    /// the shared `base^(-2k / D)` sequence: height takes `base^(-f / P)` and
    /// width takes `base^(-(f + 0.5) / P)`. When false, both axes use
    /// `base^(-f / P)`.
    pub interleaved_axes: bool,
}

impl VisionRotary {
    pub const fn standard(base: f64) -> Self {
        Self {
            base,
            interleaved_axes: false,
        }
    }

    pub const fn interleaved(base: f64) -> Self {
        Self {
            base,
            interleaved_axes: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionAttention {
    pub heads: u64,
    /// Key and value heads; query head `h` reads head `h / (heads / kv_heads)`.
    pub kv_heads: u64,
    /// Head width W, a multiple of 4.
    pub width: u64,
    pub query: VisionLinear,
    pub key: VisionLinear,
    pub value: VisionLinear,
    /// Weighted RMS norms of each query and key head, both or neither.
    pub query_norm: Option<RmsNorm>,
    pub key_norm: Option<RmsNorm>,
    /// Weightless RMS norm of each value head.
    pub value_norm: Option<UnweightedRms>,
    /// Absent for learned-position-only towers such as SigLIP.
    pub rotary: Option<VisionRotary>,
    pub scale: VisionAttentionScale,
    pub span: VisionAttentionSpan,
    pub output: VisionLinear,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VisionUp {
    Plain(VisionLinear),
    /// `activation(gate(x)) ⊙ up(x)`; under a `limit` L the gate is clamped
    /// to at most L and the up to `[−L, L]` before they combine.
    Gated {
        gate: VisionLinear,
        up: VisionLinear,
        limit: Option<f64>,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionFeedForward {
    pub up: VisionUp,
    pub activation: VisionActivation,
    pub down: VisionLinear,
}

impl VisionFeedForward {
    pub fn intermediate(&self) -> u64 {
        match &self.up {
            VisionUp::Plain(up) | VisionUp::Gated { up, .. } => up.outputs(),
        }
    }

    fn weights<'a>(&'a self, scope: WeightScope, out: &mut Roles<'a>) {
        match &self.up {
            VisionUp::Plain(up) => up.weights(scope, VisionLinearSite::Up, out),
            VisionUp::Gated { gate, up, .. } => {
                gate.weights(scope, VisionLinearSite::Gate, out);
                up.weights(scope, VisionLinearSite::Up, out);
            }
        }
        self.down.weights(scope, VisionLinearSite::Down, out);
    }
}

/// A gated depthwise 2-D convolution over each image's patch grid (LFM3-VL):
/// `y = output(C ⊙ conv(B ⊙ X))` with `B`, `C`, `X` the three input
/// projections, `conv` the `k × k` per-channel kernel over the raster grid
/// with zero padding `k / 2` (a cross-correlation, PyTorch's `conv2d`), no
/// biases.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionGatedConvolution {
    /// `B`, `[H, H]`.
    pub input_gate: VisionLinear,
    /// `C`, `[H, H]`.
    pub output_gate: VisionLinear,
    /// `X`, `[H, H]`.
    pub value: VisionLinear,
    /// `[H, 1, k, k]`, `k` odd.
    pub kernel: WeightDescriptor,
    /// `[H, H]`.
    pub output: VisionLinear,
}

impl VisionGatedConvolution {
    /// The kernel side `k`.
    pub fn side(&self) -> u64 {
        self.kernel.shape.last().copied().unwrap_or(0)
    }
}

/// The token mixer of a vision block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VisionOperator {
    Attention(VisionAttention),
    GatedConvolution(VisionGatedConvolution),
}

/// One tower block: `x += ls1 ⊙ post(operator(norm(x)))`, then
/// `x += ls2 ⊙ post(feed_forward(norm(x)))`; an absent post-norm or layer
/// scale passes the sublayer's output through unchanged.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionBlock {
    pub operator_norm: VisionNorm,
    pub operator: VisionOperator,
    pub operator_post_norm: Option<VisionNorm>,
    /// Optional per-channel LayerScale gamma `[hidden]` on the operator branch.
    #[serde(default)]
    pub ls1: Option<WeightDescriptor>,
    pub feedforward_norm: VisionNorm,
    pub feedforward: VisionFeedForward,
    pub feedforward_post_norm: Option<VisionNorm>,
    /// Optional per-channel LayerScale gamma `[hidden]` on the feed-forward branch.
    #[serde(default)]
    pub ls2: Option<WeightDescriptor>,
}

/// How the G = `merge`² tower rows of one cell become one row.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellReduction {
    /// The rows side by side in the cell's raster order: value `c` of row
    /// `s` lands at `s · H + c`.
    Concatenate,
    /// The rows interleaved channel by channel (a channel-outer pixel
    /// shuffle): value `c` of row `s` lands at `c · G + s`.
    Interleave,
    /// The mean of the rows times `scale`.
    Average { scale: f64 },
}

/// `(x − bias) ⊙ scale`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Standardize {
    pub bias: WeightDescriptor,
    pub scale: WeightDescriptor,
}

/// `activation(norm(linear(x)))`, each step optional after the linear.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MergerStage {
    pub linear: VisionLinear,
    pub norm: Option<VisionNorm>,
    pub activation: Option<VisionActivation>,
}

/// How a tower's `[H_p, W_p]` patch grid maps to its `[H_c, W_c]` merged cell
/// grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellGridPadding {
    /// Both sides of the patch grid are multiples of `merge`; patches arrive
    /// cell by cell and every cell slot is a real patch.
    #[default]
    Exact,
    /// Patch sides need not be multiples of `merge`; patches arrive in patch
    /// raster order, and the merger zero-pads partial right/bottom cells to
    /// `ceil(H_p / merge) × ceil(W_p / merge)` after its norm.
    ZeroPad,
}

fn default_true() -> bool {
    true
}

/// Learned decoder-width feature rows spliced around the projector's merged
/// `[H_c, W_c]` cell grid: `[start?] ([cell]*W_c [row_end?])*H_c [end?]`.
/// When `row_end_on_last_row` is false (Pixtral / Mistral 5 `[IMG_BREAK]` +
/// `[IMG_END]`), `row_end` is emitted only between rows (`0..H_c - 1`), not
/// after the final row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionFeatureFraming {
    /// Learned `[output_hidden]` vector prepended before the cell grid.
    pub start: Option<WeightDescriptor>,
    /// Learned `[output_hidden]` vector appended after cell rows.
    pub row_end: Option<WeightDescriptor>,
    /// Learned `[output_hidden]` vector appended after the grid.
    pub end: Option<WeightDescriptor>,
    /// Whether `row_end` is emitted after the last cell row as well (true for
    /// DeepSeek V4.1; false for Pixtral `[IMG_BREAK]` between rows).
    #[serde(default = "default_true")]
    pub row_end_on_last_row: bool,
}

/// Layout code of a feature row produced by `vision_frame`:
/// non-negative values index a projected cell (`0..H_c * W_c`); negative codes
/// select learned framing vectors or class padding.
pub const FEATURE_LAYOUT_START: i32 = -1;
pub const FEATURE_LAYOUT_ROW_END: i32 = -2;
pub const FEATURE_LAYOUT_END: i32 = -3;
pub const FEATURE_LAYOUT_PAD: i32 = -4;

fn framed_output_rows(
    [grid_h, grid_w]: [usize; 2],
    has_start: bool,
    has_row_end: bool,
    has_end: bool,
    row_end_on_last_row: bool,
) -> Result<usize, DefinitionError> {
    let cells = grid_h
        .checked_mul(grid_w)
        .ok_or_else(|| DefinitionError::new("vision cell count overflows"))?;
    let row_delimiters = if has_row_end {
        if row_end_on_last_row {
            grid_h
        } else {
            grid_h.saturating_sub(1)
        }
    } else {
        0
    };
    let boundaries = usize::from(has_start) + usize::from(has_end);
    cells
        .checked_add(row_delimiters)
        .and_then(|rows| rows.checked_add(boundaries))
        .ok_or_else(|| DefinitionError::new("vision framed feature row count overflows"))
}

impl VisionFeatureFraming {
    /// Exact number of decoder feature rows produced for a `[grid_h, grid_w]`
    /// merged cell grid.
    pub fn output_rows(&self, grid: [usize; 2]) -> Result<usize, DefinitionError> {
        framed_output_rows(
            grid,
            self.start.is_some(),
            self.row_end.is_some(),
            self.end.is_some(),
            self.row_end_on_last_row,
        )
    }

    /// Upper bound on decoder feature rows for any `[grid_h, grid_w]` cell
    /// grid with `grid_h * grid_w <= cells`.
    pub fn max_output_rows_for_cells(&self, cells: u64) -> Result<u64, DefinitionError> {
        let row_delimiters = if self.row_end.is_some() {
            if self.row_end_on_last_row {
                cells
            } else {
                cells.saturating_sub(1)
            }
        } else {
            0
        };
        let boundaries = u64::from(self.start.is_some()) + u64::from(self.end.is_some());
        cells
            .checked_add(row_delimiters)
            .and_then(|rows| rows.checked_add(boundaries))
            .ok_or_else(|| DefinitionError::new("vision framed feature row bound overflows"))
    }

    /// The single-owner source layout vector of length [`Self::output_rows`]
    /// for a `[grid_h, grid_w]` merged cell grid.
    pub fn layout(&self, [grid_h, grid_w]: [usize; 2]) -> Result<Vec<i32>, DefinitionError> {
        let total = self.output_rows([grid_h, grid_w])?;
        let cells = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| DefinitionError::new("vision cell count overflows"))?;
        if cells > i32::MAX as usize {
            return Err(DefinitionError::new("vision cell count exceeds i32"));
        }
        let mut out = Vec::with_capacity(total);
        if self.start.is_some() {
            out.push(FEATURE_LAYOUT_START);
        }
        for row in 0..grid_h {
            for col in 0..grid_w {
                out.push((row * grid_w + col) as i32);
            }
            if self.row_end.is_some() && (self.row_end_on_last_row || row + 1 < grid_h) {
                out.push(FEATURE_LAYOUT_ROW_END);
            }
        }
        if self.end.is_some() {
            out.push(FEATURE_LAYOUT_END);
        }
        debug_assert_eq!(out.len(), total);
        Ok(out)
    }

    fn validate(&self, output_hidden: u64) -> Result<(), DefinitionError> {
        if self.start.is_none() && self.row_end.is_none() && self.end.is_none() {
            return Err(DefinitionError::new(
                "vision feature framing must specify at least one learned vector",
            ));
        }
        for (descriptor, role) in [
            (&self.start, "vision feature start"),
            (&self.row_end, "vision feature row end"),
            (&self.end, "vision feature end"),
        ] {
            if let Some(weight) = descriptor {
                expect_shape(weight, &[output_hidden], role)?;
            }
        }
        Ok(())
    }

    fn weights<'a>(&'a self, scope: WeightScope, out: &mut Roles<'a>) {
        if let Some(weight) = &self.start {
            out.push((role(scope, VisionWeight::FeatureStart), weight));
        }
        if let Some(weight) = &self.row_end {
            out.push((role(scope, VisionWeight::FeatureRowEnd), weight));
        }
        if let Some(weight) = &self.end {
            out.push((role(scope, VisionWeight::FeatureEnd), weight));
        }
    }
}

/// Tower rows to image features: an optional norm of each tower row, the
/// cell reduction, an optional standardization, an optional norm, the linear
/// stages, an optional feed-forward of the last stage's rows, an optional
/// norm of the feature row, then optional learned framing around the merged
/// cell grid. Features enter the decoder as they are: the decoder's entry
/// transform applies to text rows only.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionMerger {
    pub norm: Option<VisionNorm>,
    pub reduction: CellReduction,
    #[serde(default)]
    pub padding: CellGridPadding,
    pub standardize: Option<Standardize>,
    pub projection_norm: Option<VisionNorm>,
    pub stages: Vec<MergerStage>,
    /// Applied to the last stage's rows; its width is the stage's.
    pub feed_forward: Option<VisionFeedForward>,
    pub output_norm: Option<VisionNorm>,
    #[serde(default)]
    pub framing: Option<VisionFeatureFraming>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionDescription {
    /// Element of the tower's published intermediates. The residual stream
    /// and the image features are F32.
    pub activation_dtype: ActivationDType,
    /// Width of the tower's residual stream.
    pub hidden: u64,
    /// Width of the image features (the decoder's hidden width).
    pub output_hidden: u64,
    pub preprocessing: VisionPreprocessing,
    pub stem: VisionStem,
    /// Side, in patches, of the windows `Window` attention spans. The tower
    /// then holds its rows window by window; the merger gathers them back
    /// into cell order.
    pub window: Option<u64>,
    pub blocks: Vec<VisionBlock>,
    pub merger: VisionMerger,
}

/// A structural site of a vision norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VisionNormSite {
    Stem,
    StemProjection,
    StemPosition,
    OperatorInput,
    OperatorOutput,
    FeedForwardInput,
    FeedForwardOutput,
    Merger,
    MergerProjection,
    /// A merger stage's norm (scope `VisionMerger(stage)`).
    MergerStage,
    Output,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NormPart {
    Weight,
    Bias,
}

/// A structural site of a vision linear.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VisionLinearSite {
    Patch,
    Query,
    Key,
    Value,
    AttentionOutput,
    ConvolutionInputGate,
    ConvolutionOutputGate,
    ConvolutionValue,
    ConvolutionOutput,
    Gate,
    Up,
    Down,
    /// A merger stage (scope `VisionMerger(stage)`).
    Merger,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LinearPart {
    Weight,
    Bias,
    InputMinimum,
    InputMaximum,
    OutputMinimum,
    OutputMaximum,
}

/// The semantic role of a vision weight within its scope (`Vision`,
/// `VisionPatch(frame)`, `VisionBlock(block)` or `VisionMerger(stage)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VisionWeight {
    /// One frame's patch convolution (scope `VisionPatch(frame)`).
    PatchFrame,
    /// The patch convolution's bias.
    PatchBias,
    Position,
    /// The learned rows ahead of the patch rows.
    Registers,
    /// Optional learned position embeddings added to the register rows.
    RegisterPosition,
    Norm {
        site: VisionNormSite,
        part: NormPart,
    },
    Linear {
        site: VisionLinearSite,
        part: LinearPart,
    },
    QueryNorm,
    KeyNorm,
    /// Per-channel LayerScale gammas (`ls1`, `ls2`) on a vision block.
    OperatorLayerScale,
    FeedForwardLayerScale,
    /// A gated convolution's per-channel kernel.
    ConvolutionKernel,
    StandardizeBias,
    StandardizeScale,
    /// Learned decoder-width feature framing vectors spliced around the merged cell grid.
    FeatureStart,
    FeatureRowEnd,
    FeatureEnd,
}

type Roles<'a> = Vec<(WeightRole, &'a WeightDescriptor)>;

fn role(scope: WeightScope, weight: VisionWeight) -> WeightRole {
    WeightRole {
        scope,
        kind: WeightKind::Vision(weight),
    }
}

fn u32_index(index: usize) -> u32 {
    u32::try_from(index).expect("vision component counts fit u32")
}

/// Compact, copyable single-owner geometry & framing contract derived from a
/// [`VisionDescription`]. Shared by input preparation, vision graph sizing,
/// native vision execution, and sharded feature broadcast so every stage
/// computes identical cell grids, output row counts, gather orders, and
/// framing layouts by construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionGridLayout {
    pub merge: u64,
    pub padding: CellGridPadding,
    pub has_start: bool,
    pub has_row_end: bool,
    pub has_end: bool,
    pub row_end_on_last_row: bool,
    pub max_tokens: Option<u64>,
}

impl VisionGridLayout {
    pub fn cell_rows(self) -> u64 {
        self.merge * self.merge
    }

    pub fn is_framed(self) -> bool {
        self.has_start || self.has_row_end || self.has_end
    }

    pub fn cell_grid(self, patch_grid: [usize; 3]) -> Result<[usize; 2], DefinitionError> {
        let merge = usize::try_from(self.merge)
            .ok()
            .filter(|&m| m > 0)
            .ok_or_else(|| DefinitionError::new("invalid vision merge size"))?;
        let [t, h, w] = patch_grid;
        if t != 1 || h == 0 || w == 0 {
            return Err(DefinitionError::new("invalid vision patch grid"));
        }
        match self.padding {
            CellGridPadding::Exact => {
                if h < merge || w < merge || h % merge != 0 || w % merge != 0 {
                    return Err(DefinitionError::new(
                        "vision patch grid is not merge aligned",
                    ));
                }
                Ok([h / merge, w / merge])
            }
            CellGridPadding::ZeroPad => Ok([h.div_ceil(merge), w.div_ceil(merge)]),
        }
    }

    pub fn cell_count(self, patch_grid: [usize; 3]) -> Result<usize, DefinitionError> {
        let [ch, cw] = self.cell_grid(patch_grid)?;
        ch.checked_mul(cw)
            .ok_or_else(|| DefinitionError::new("vision cell count overflows"))
    }

    pub fn output_rows(self, patch_grid: [usize; 3]) -> Result<usize, DefinitionError> {
        let grid = self.cell_grid(patch_grid)?;
        framed_output_rows(
            grid,
            self.has_start,
            self.has_row_end,
            self.has_end,
            self.row_end_on_last_row,
        )
    }

    pub fn class_output_rows(self, class_cells: u64) -> Result<u64, DefinitionError> {
        if !self.is_framed() {
            return Ok(class_cells);
        }
        let row_delimiters = if self.has_row_end {
            if self.row_end_on_last_row {
                class_cells
            } else {
                class_cells.saturating_sub(1)
            }
        } else {
            0
        };
        let boundaries = u64::from(self.has_start) + u64::from(self.has_end);
        let worst = class_cells
            .checked_add(row_delimiters)
            .and_then(|rows| rows.checked_add(boundaries))
            .ok_or_else(|| DefinitionError::new("vision framed feature row bound overflows"))?;
        Ok(match self.max_tokens {
            Some(cap) => worst.min(cap),
            None => worst,
        })
    }

    pub fn feature_layout(self, patch_grid: [usize; 3]) -> Result<Option<Vec<i32>>, DefinitionError> {
        if !self.is_framed() {
            return Ok(None);
        }
        let [grid_h, grid_w] = self.cell_grid(patch_grid)?;
        let total = self.output_rows(patch_grid)?;
        let cells = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| DefinitionError::new("vision cell count overflows"))?;
        if cells > i32::MAX as usize {
            return Err(DefinitionError::new("vision cell count exceeds i32"));
        }
        let mut out = Vec::with_capacity(total);
        if self.has_start {
            out.push(FEATURE_LAYOUT_START);
        }
        for row in 0..grid_h {
            for col in 0..grid_w {
                out.push((row * grid_w + col) as i32);
            }
            if self.has_row_end && (self.row_end_on_last_row || row + 1 < grid_h) {
                out.push(FEATURE_LAYOUT_ROW_END);
            }
        }
        if self.has_end {
            out.push(FEATURE_LAYOUT_END);
        }
        debug_assert_eq!(out.len(), total);
        Ok(Some(out))
    }

    pub fn merge_order(
        self,
        patch_grid: [usize; 3],
        patch_order: &[usize],
        class_cells: usize,
    ) -> Result<Vec<i32>, DefinitionError> {
        let merge = usize::try_from(self.merge)
            .ok()
            .filter(|&m| m > 0)
            .ok_or_else(|| DefinitionError::new("invalid vision merge size"))?;
        let cell_rows = merge
            .checked_mul(merge)
            .ok_or_else(|| DefinitionError::new("vision merge area overflows"))?;
        let class_patches = class_cells
            .checked_mul(cell_rows)
            .ok_or_else(|| DefinitionError::new("vision class patches overflow"))?;
        match self.padding {
            CellGridPadding::Exact => {
                let mut order = (0..class_patches)
                    .map(|row| {
                        i32::try_from(row)
                            .map_err(|_| DefinitionError::new("vision rows exceed i32"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                for (tower_row, &source) in patch_order.iter().enumerate() {
                    let slot = order
                        .get_mut(source)
                        .ok_or_else(|| DefinitionError::new("vision patch order out of range"))?;
                    *slot = i32::try_from(tower_row)
                        .map_err(|_| DefinitionError::new("vision rows exceed i32"))?;
                }
                Ok(order)
            }
            CellGridPadding::ZeroPad => {
                let [_, h, w] = patch_grid;
                let [cell_h, cell_w] = self.cell_grid(patch_grid)?;
                let n_patches = h
                    .checked_mul(w)
                    .ok_or_else(|| DefinitionError::new("vision patch count overflows"))?;
                if patch_order.len() != n_patches {
                    return Err(DefinitionError::new("vision patch order length mismatch"));
                }
                let mut inv = vec![0i32; n_patches];
                for (tower_row, &source) in patch_order.iter().enumerate() {
                    let slot = inv
                        .get_mut(source)
                        .ok_or_else(|| DefinitionError::new("vision patch order out of range"))?;
                    *slot = i32::try_from(tower_row)
                        .map_err(|_| DefinitionError::new("vision rows exceed i32"))?;
                }
                let mut order = vec![-1i32; class_patches];
                for cy in 0..cell_h {
                    for cx in 0..cell_w {
                        let cell = cy * cell_w + cx;
                        for dy in 0..merge {
                            let py = cy * merge + dy;
                            if py >= h {
                                continue;
                            }
                            for dx in 0..merge {
                                let px = cx * merge + dx;
                                if px >= w {
                                    continue;
                                }
                                let slot = cell * cell_rows + dy * merge + dx;
                                *order.get_mut(slot).ok_or_else(|| {
                                    DefinitionError::new("vision cell exceeds class capacity")
                                })? = inv[py * w + px];
                            }
                        }
                    }
                }
                Ok(order)
            }
        }
    }
}

impl VisionDescription {
    /// Compact copyable geometry & framing contract owned by this vision description.
    pub fn grid_layout(&self) -> VisionGridLayout {
        let (has_start, has_row_end, has_end, row_end_on_last_row) = match &self.merger.framing {
            Some(f) => (
                f.start.is_some(),
                f.row_end.is_some(),
                f.end.is_some(),
                f.row_end_on_last_row,
            ),
            None => (false, false, false, true),
        };
        let max_tokens = match self.preprocessing.resize {
            VisionResize::FramedTokenBudget { max_tokens, .. } => Some(max_tokens),
            _ => None,
        };
        VisionGridLayout {
            merge: self.preprocessing.merge,
            padding: self.merger.padding,
            has_start,
            has_row_end,
            has_end,
            row_end_on_last_row,
            max_tokens,
        }
    }

    /// The patch row width the processor produces: `frames · C · patch²`.
    pub fn patch_row_width(&self) -> Result<u64, DefinitionError> {
        let p = &self.preprocessing;
        checked_product(&[self.stem.frames(), p.channels, p.patch, p.patch])
    }

    /// Tower rows of one merged cell.
    pub fn cell_rows(&self) -> u64 {
        self.preprocessing.merge * self.preprocessing.merge
    }

    /// The most merged cells, one cell projection row each, the declared resize
    /// admits for one image.
    pub fn max_cells(&self) -> Result<u64, DefinitionError> {
        let p = &self.preprocessing;
        p.resize.max_cells(p.patch, p.merge)
    }

    /// The merged `[cell_h, cell_w]` grid produced from a `[t, h, w]` patch grid.
    pub fn cell_grid(&self, patch_grid: [usize; 3]) -> Result<[usize; 2], DefinitionError> {
        self.grid_layout().cell_grid(patch_grid)
    }

    /// Number of merged visual cells (`cell_h * cell_w`) for a `[t, h, w]`
    /// patch grid.
    pub fn cell_count(&self, patch_grid: [usize; 3]) -> Result<usize, DefinitionError> {
        self.grid_layout().cell_count(patch_grid)
    }

    /// Exact number of decoder feature positions emitted for a `[t, h, w]`
    /// patch grid.
    pub fn output_rows(&self, patch_grid: [usize; 3]) -> Result<usize, DefinitionError> {
        self.grid_layout().output_rows(patch_grid)
    }

    /// Maximum decoder feature positions admitted by the declared resize for
    /// one image.
    pub fn max_output_rows(&self) -> Result<u64, DefinitionError> {
        self.grid_layout().class_output_rows(self.max_cells()?)
    }

    /// Output row capacity `O` of a vision graph compiled for `class_cells`
    /// merged cells.
    pub fn class_output_rows(&self, class_cells: u64) -> Result<u64, DefinitionError> {
        self.grid_layout().class_output_rows(class_cells)
    }

    /// Source row layout vector of length [`Self::output_rows`] for
    /// `vision_frame`, or `None` when unframed.
    pub fn feature_layout(&self, patch_grid: [usize; 3]) -> Result<Option<Vec<i32>>, DefinitionError> {
        self.grid_layout().feature_layout(patch_grid)
    }

    /// Merger gather order of length `class_cells * merge * merge` for
    /// `vision_norm` (`NO = 1`).
    pub fn merge_order(
        &self,
        patch_grid: [usize; 3],
        patch_order: &[usize],
        class_cells: usize,
    ) -> Result<Vec<i32>, DefinitionError> {
        self.grid_layout()
            .merge_order(patch_grid, patch_order, class_cells)
    }

    /// Bound the resize to at most `cells` merged cells per image.
    pub fn bound_cells(&mut self, cells: u64) -> Result<(), DefinitionError> {
        let p = &mut self.preprocessing;
        p.resize = p.resize.bounded_to_cells(cells, p.patch, p.merge)?;
        self.validate()
    }

    pub fn select_cells(&mut self, cells: u64) -> Result<(), DefinitionError> {
        let p = &mut self.preprocessing;
        p.resize = p.resize.selected_for_cells(cells, p.patch, p.merge)?;
        self.validate()
    }

    pub fn image_processor_config(&self) -> Result<ImageProcessorConfig, DefinitionError> {
        self.validate()?;
        let p = &self.preprocessing;
        let size = |value: u64, what: &str| {
            usize::try_from(value)
                .map_err(|_| DefinitionError::new(format!("image {what} exceeds host domain")))
        };
        let resize = match p.resize {
            VisionResize::Slices {
                resolution,
                max_slices,
            } => ImageResize::Slices {
                resolution: size(resolution, "slice resolution")?,
                max_slices: size(max_slices, "slice limit")?,
            },
            VisionResize::PixelBounds {
                min_pixels,
                max_pixels,
            } => ImageResize::PixelBounds {
                min_pixels: size(min_pixels, "minimum pixels")?,
                max_pixels: size(max_pixels, "maximum pixels")?,
            },
            VisionResize::PatchBudget { max_patches } => ImageResize::PatchBudget {
                max_patches: size(max_patches, "patch budget")?,
            },
            VisionResize::PatchBudgetSteps { cells, .. } => ImageResize::PatchBudget {
                max_patches: size(checked_product(&[cells, p.merge, p.merge])?, "patch budget")?,
            },
            VisionResize::CellBudget { max_cells } => ImageResize::CellBudget {
                max_cells: size(max_cells, "cell budget")?,
            },
            VisionResize::PatchBounds {
                min_patches,
                max_patches,
            } => ImageResize::PatchBounds {
                min_patches: size(min_patches, "minimum patches")?,
                max_patches: size(max_patches, "maximum patches")?,
            },
            VisionResize::PaddedCanvas {
                min_pixels,
                max_pixels,
            } => ImageResize::PaddedCanvas {
                min_pixels: size(min_pixels, "minimum pixels")?,
                max_pixels: size(max_pixels, "maximum pixels")?,
            },
            VisionResize::FramedTokenBudget {
                min_pixels,
                max_tokens,
            } => ImageResize::FramedTokenBudget {
                min_pixels: size(min_pixels, "minimum pixels")?,
                max_tokens: size(max_tokens, "maximum tokens")?,
            },
            VisionResize::LongestEdge { max_size } => ImageResize::LongestEdge {
                max_size: size(max_size, "maximum edge size")?,
            },
        };
        let config = ImageProcessorConfig {
            resize,
            resampling: match p.resampling {
                VisionResampling::Bicubic => Resampling::Bicubic,
                VisionResampling::Lanczos => Resampling::Lanczos,
                VisionResampling::BicubicF32 => Resampling::BicubicF32,
            },
            patch: size(p.patch, "patch size")?,
            merge: size(p.merge, "merge size")?,
            frames: size(self.stem.frames(), "frame count")?,
            mean: p.mean.map(|value| value as f32),
            std: p.std.map(|value| value as f32),
        };
        config.validate().map_err(DefinitionError::new)?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), DefinitionError> {
        let p = &self.preprocessing;
        if self.hidden == 0
            || self.output_hidden == 0
            || p.channels != 3
            || p.patch == 0
            || p.merge == 0
            || p.mean.iter().any(|value| !value.is_finite())
            || p.std
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            || match p.resize {
                VisionResize::Slices {
                    resolution,
                    max_slices,
                } => resolution < 4 * p.patch || max_slices == 0 || max_slices > 9,
                VisionResize::PixelBounds {
                    min_pixels,
                    max_pixels,
                }
                | VisionResize::PaddedCanvas {
                    min_pixels,
                    max_pixels,
                } => min_pixels == 0 || min_pixels > max_pixels,
                VisionResize::PatchBudget { max_patches } => max_patches == 0,
                VisionResize::PatchBudgetSteps {
                    cells,
                    min_cells,
                    max_cells,
                } => budget_step(min_cells, max_cells, cells).ok() != Some(cells),
                VisionResize::CellBudget { max_cells } => max_cells == 0,
                VisionResize::PatchBounds {
                    min_patches,
                    max_patches,
                } => min_patches == 0 || min_patches > max_patches,
                VisionResize::FramedTokenBudget { max_tokens, .. } => max_tokens < 4,
                VisionResize::LongestEdge { max_size } => max_size < p.patch.saturating_mul(p.merge),
            }
            || self.window == Some(0)
        {
            return Err(DefinitionError::new("invalid vision preprocessing"));
        }
        let hidden = self.hidden;
        let patch_pixels = checked_product(&[p.channels, p.patch, p.patch])?;
        match &self.stem {
            VisionStem::Patch {
                frames,
                bias,
                positions,
                norm,
                registers,
                register_positions,
            } => {
                if frames.is_empty() || frames.len() > 2 {
                    return Err(DefinitionError::new(
                        "a vision patch stem convolves one or two frames",
                    ));
                }
                for frame in frames {
                    expect_shape(
                        frame,
                        &[hidden, p.channels, p.patch, p.patch],
                        "vision patch convolution",
                    )?;
                }
                if let Some(bias) = bias {
                    expect_shape(bias, &[hidden], "vision patch bias")?;
                }
                if let Some(positions) = positions {
                    positions.validate(hidden)?;
                }
                if let Some(norm) = norm {
                    norm.validate(hidden, "vision stem norm")?;
                }
                let register_rows = if let Some(registers) = registers {
                    match registers.shape.as_slice() {
                        [cols] if *cols == hidden => 1,
                        [rows, cols] if *rows > 0 && *cols == hidden => *rows,
                        _ => {
                            return Err(DefinitionError::new(
                                "vision register table shape does not match [H] or [R, H]",
                            ));
                        }
                    }
                } else {
                    0
                };
                if let Some(reg_pos) = register_positions {
                    if register_rows == 0 {
                        return Err(DefinitionError::new(
                            "vision register positions require register rows",
                        ));
                    }
                    let valid = match reg_pos.shape.as_slice() {
                        [cols] => register_rows == 1 && *cols == hidden,
                        [rows, cols] => *rows == register_rows && *cols == hidden,
                        _ => false,
                    };
                    if !valid {
                        return Err(DefinitionError::new(
                            "vision register position table shape disagrees with registers",
                        ));
                    }
                }
            }
            VisionStem::NormalizedPatch {
                input_norm,
                projection,
                projection_norm,
                positions,
                position_norm,
            } => {
                input_norm.validate(patch_pixels, "vision patch norm")?;
                projection.validate(hidden, patch_pixels, "vision patch projection")?;
                projection_norm.validate(hidden, "vision patch projection norm")?;
                positions.validate(hidden)?;
                position_norm.validate(hidden, "vision position norm")?;
            }
        }
        for block in &self.blocks {
            self.validate_block(block)?;
        }
        let merger = &self.merger;
        if let Some(norm) = &merger.norm {
            norm.validate(hidden, "vision merger norm")?;
        }
        let mut width = match merger.reduction {
            CellReduction::Concatenate | CellReduction::Interleave => {
                checked_product(&[self.cell_rows(), hidden])?
            }
            CellReduction::Average { scale } => {
                if !scale.is_finite() || scale == 0.0 {
                    return Err(DefinitionError::new("invalid vision cell average scale"));
                }
                hidden
            }
        };
        if let Some(standardize) = &merger.standardize {
            expect_shape(&standardize.bias, &[width], "vision standardization")?;
            expect_shape(&standardize.scale, &[width], "vision standardization")?;
        }
        if let Some(norm) = &merger.projection_norm {
            norm.validate(width, "vision merger projection norm")?;
        }
        if merger.stages.is_empty() {
            return Err(DefinitionError::new("a vision merger needs a linear stage"));
        }
        for stage in &merger.stages {
            stage
                .linear
                .validate(stage.linear.outputs(), width, "vision merger stage")?;
            width = stage.linear.outputs();
            if let Some(norm) = &stage.norm {
                norm.validate(width, "vision merger stage norm")?;
            }
        }
        if let Some(feed_forward) = &merger.feed_forward {
            Self::validate_feed_forward(feed_forward, width)?;
        }
        if width != self.output_hidden {
            return Err(DefinitionError::new(
                "the last vision merger stage must produce the decoder width",
            ));
        }
        if let Some(norm) = &merger.output_norm {
            norm.validate(width, "vision feature norm")?;
        }
        if let Some(framing) = &merger.framing {
            framing.validate(width)?;
        }
        if matches!(p.resize, VisionResize::FramedTokenBudget { .. })
            != (merger.padding == CellGridPadding::ZeroPad)
        {
            // FramedTokenBudget produces patch-aligned grids that require ZeroPad.
            if matches!(p.resize, VisionResize::FramedTokenBudget { .. }) {
                return Err(DefinitionError::new(
                    "framed token budget resize requires zero-padded cell grids",
                ));
            }
        }
        Ok(())
    }

    fn validate_attention(&self, attention: &VisionAttention) -> Result<(), DefinitionError> {
        let hidden = self.hidden;
        let inner = checked_product(&[attention.heads, attention.width])?;
        let kv_inner = checked_product(&[attention.kv_heads, attention.width])?;
        if attention.heads == 0
            || attention.kv_heads == 0
            || attention.heads % attention.kv_heads != 0
            || attention.width == 0
            || attention.width % 4 != 0
            || attention
                .rotary
                .is_some_and(|rotary| !rotary.base.is_finite() || rotary.base <= 1.0)
            || attention.query_norm.is_some() != attention.key_norm.is_some()
            || (attention.span == VisionAttentionSpan::Window && self.window.is_none())
        {
            return Err(DefinitionError::new("invalid vision attention"));
        }
        attention.query.validate(inner, hidden, "vision query")?;
        attention.key.validate(kv_inner, hidden, "vision key")?;
        attention.value.validate(kv_inner, hidden, "vision value")?;
        for norm in [&attention.query_norm, &attention.key_norm]
            .into_iter()
            .flatten()
        {
            crate::decoder::validate_rms(norm, attention.width, "vision head norm")?;
        }
        if let Some(norm) = &attention.value_norm {
            if !norm.epsilon.is_finite() || norm.epsilon <= 0.0 {
                return Err(DefinitionError::new("invalid vision value norm"));
            }
        }
        attention
            .output
            .validate(hidden, inner, "vision attention output")?;
        Ok(())
    }

    /// A feed-forward of rows of `width`, back to `width`.
    fn validate_feed_forward(
        feedforward: &VisionFeedForward,
        width: u64,
    ) -> Result<(), DefinitionError> {
        let intermediate = feedforward.intermediate();
        if intermediate == 0 {
            return Err(DefinitionError::new("invalid vision feed-forward width"));
        }
        match &feedforward.up {
            VisionUp::Plain(up) => up.validate(intermediate, width, "vision up projection")?,
            VisionUp::Gated { gate, up, limit } => {
                if limit.is_some_and(|limit| !limit.is_finite() || limit <= 0.0) {
                    return Err(DefinitionError::new("invalid vision feed-forward limit"));
                }
                gate.validate(intermediate, width, "vision gate projection")?;
                up.validate(intermediate, width, "vision up projection")?;
            }
        }
        feedforward
            .down
            .validate(width, intermediate, "vision down projection")
    }

    fn validate_block(&self, block: &VisionBlock) -> Result<(), DefinitionError> {
        let hidden = self.hidden;
        block
            .operator_norm
            .validate(hidden, "vision operator norm")?;
        match &block.operator {
            VisionOperator::Attention(attention) => self.validate_attention(attention)?,
            VisionOperator::GatedConvolution(convolution) => {
                for (linear, role) in [
                    (&convolution.input_gate, "vision convolution input gate"),
                    (&convolution.output_gate, "vision convolution output gate"),
                    (&convolution.value, "vision convolution value"),
                ] {
                    linear.validate(hidden, hidden, role)?;
                }
                let side = convolution.side();
                if side % 2 == 0 {
                    return Err(DefinitionError::new(
                        "a vision convolution kernel has an odd side",
                    ));
                }
                expect_shape(
                    &convolution.kernel,
                    &[hidden, 1, side, side],
                    "vision convolution kernel",
                )?;
                convolution
                    .output
                    .validate(hidden, hidden, "vision convolution output")?;
            }
        }
        if let Some(norm) = &block.operator_post_norm {
            norm.validate(hidden, "vision operator post-norm")?;
        }
        if let Some(ls1) = &block.ls1 {
            expect_shape(ls1, &[hidden], "vision operator layer scale")?;
        }
        block
            .feedforward_norm
            .validate(hidden, "vision feed-forward norm")?;
        Self::validate_feed_forward(&block.feedforward, hidden)?;
        if let Some(norm) = &block.feedforward_post_norm {
            norm.validate(hidden, "vision feed-forward post-norm")?;
        }
        if let Some(ls2) = &block.ls2 {
            expect_shape(ls2, &[hidden], "vision feed-forward layer scale")?;
        }
        Ok(())
    }

    /// Every weight of the projector with its structural role, in model
    /// order.
    pub fn weights(&self) -> Vec<(WeightRole, &WeightDescriptor)> {
        let mut out = Vec::new();
        let vision = WeightScope::Vision;
        match &self.stem {
            VisionStem::Patch {
                frames,
                bias,
                positions,
                norm,
                registers,
                register_positions,
            } => {
                for (index, frame) in frames.iter().enumerate() {
                    out.push((
                        role(
                            WeightScope::VisionPatch(u32_index(index)),
                            VisionWeight::PatchFrame,
                        ),
                        frame,
                    ));
                }
                if let Some(bias) = bias {
                    out.push((role(vision, VisionWeight::PatchBias), bias));
                }
                if let Some(positions) = positions {
                    out.push((role(vision, VisionWeight::Position), &positions.table));
                }
                if let Some(norm) = norm {
                    norm.weights(vision, VisionNormSite::Stem, &mut out);
                }
                if let Some(registers) = registers {
                    out.push((role(vision, VisionWeight::Registers), registers));
                }
                if let Some(register_positions) = register_positions {
                    out.push((
                        role(vision, VisionWeight::RegisterPosition),
                        register_positions,
                    ));
                }
            }
            VisionStem::NormalizedPatch {
                input_norm,
                projection,
                projection_norm,
                positions,
                position_norm,
            } => {
                input_norm.weights(vision, VisionNormSite::Stem, &mut out);
                projection.weights(vision, VisionLinearSite::Patch, &mut out);
                projection_norm.weights(vision, VisionNormSite::StemProjection, &mut out);
                out.push((role(vision, VisionWeight::Position), &positions.table));
                position_norm.weights(vision, VisionNormSite::StemPosition, &mut out);
            }
        }
        for (index, block) in self.blocks.iter().enumerate() {
            let scope = WeightScope::VisionBlock(u32_index(index));
            block
                .operator_norm
                .weights(scope, VisionNormSite::OperatorInput, &mut out);
            match &block.operator {
                VisionOperator::Attention(attention) => {
                    attention
                        .query
                        .weights(scope, VisionLinearSite::Query, &mut out);
                    attention
                        .key
                        .weights(scope, VisionLinearSite::Key, &mut out);
                    attention
                        .value
                        .weights(scope, VisionLinearSite::Value, &mut out);
                    if let Some(norm) = &attention.query_norm {
                        out.push((role(scope, VisionWeight::QueryNorm), &norm.weight));
                    }
                    if let Some(norm) = &attention.key_norm {
                        out.push((role(scope, VisionWeight::KeyNorm), &norm.weight));
                    }
                    attention
                        .output
                        .weights(scope, VisionLinearSite::AttentionOutput, &mut out);
                }
                VisionOperator::GatedConvolution(convolution) => {
                    convolution.input_gate.weights(
                        scope,
                        VisionLinearSite::ConvolutionInputGate,
                        &mut out,
                    );
                    convolution.output_gate.weights(
                        scope,
                        VisionLinearSite::ConvolutionOutputGate,
                        &mut out,
                    );
                    convolution
                        .value
                        .weights(scope, VisionLinearSite::ConvolutionValue, &mut out);
                    out.push((
                        role(scope, VisionWeight::ConvolutionKernel),
                        &convolution.kernel,
                    ));
                    convolution
                        .output
                        .weights(scope, VisionLinearSite::ConvolutionOutput, &mut out);
                }
            }
            if let Some(norm) = &block.operator_post_norm {
                norm.weights(scope, VisionNormSite::OperatorOutput, &mut out);
            }
            if let Some(ls1) = &block.ls1 {
                out.push((role(scope, VisionWeight::OperatorLayerScale), ls1));
            }
            block
                .feedforward_norm
                .weights(scope, VisionNormSite::FeedForwardInput, &mut out);
            block.feedforward.weights(scope, &mut out);
            if let Some(norm) = &block.feedforward_post_norm {
                norm.weights(scope, VisionNormSite::FeedForwardOutput, &mut out);
            }
            if let Some(ls2) = &block.ls2 {
                out.push((role(scope, VisionWeight::FeedForwardLayerScale), ls2));
            }
        }
        let merger = &self.merger;
        if let Some(norm) = &merger.norm {
            norm.weights(vision, VisionNormSite::Merger, &mut out);
        }
        if let Some(standardize) = &merger.standardize {
            out.push((
                role(vision, VisionWeight::StandardizeBias),
                &standardize.bias,
            ));
            out.push((
                role(vision, VisionWeight::StandardizeScale),
                &standardize.scale,
            ));
        }
        if let Some(norm) = &merger.projection_norm {
            norm.weights(vision, VisionNormSite::MergerProjection, &mut out);
        }
        for (index, stage) in merger.stages.iter().enumerate() {
            let scope = WeightScope::VisionMerger(u32_index(index));
            stage
                .linear
                .weights(scope, VisionLinearSite::Merger, &mut out);
            if let Some(norm) = &stage.norm {
                norm.weights(scope, VisionNormSite::MergerStage, &mut out);
            }
        }
        if let Some(feed_forward) = &merger.feed_forward {
            let scope = WeightScope::VisionMerger(u32_index(merger.stages.len()));
            feed_forward.weights(scope, &mut out);
        }
        if let Some(norm) = &merger.output_norm {
            norm.weights(vision, VisionNormSite::Output, &mut out);
        }
        if let Some(framing) = &merger.framing {
            framing.weights(vision, &mut out);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::VisionResize;

    #[test]
    fn a_resize_admits_its_declared_cells_and_bounds_to_fewer() {
        let qwen = VisionResize::PixelBounds {
            min_pixels: 65_536,
            max_pixels: 16_777_216,
        };
        assert_eq!(qwen.max_cells(16, 2).unwrap(), 16_384);
        assert_eq!(
            qwen.bounded_to_cells(4096, 16, 2).unwrap(),
            VisionResize::PixelBounds {
                min_pixels: 65_536,
                max_pixels: 4_194_304,
            }
        );
        assert_eq!(
            qwen.bounded_to_cells(32, 16, 2).unwrap(),
            VisionResize::PixelBounds {
                min_pixels: 32_768,
                max_pixels: 32_768,
            }
        );
        assert_eq!(qwen.bounded_to_cells(1 << 20, 16, 2).unwrap(), qwen);

        let stepped = |cells| VisionResize::PatchBudgetSteps {
            cells,
            min_cells: 70,
            max_cells: 1_120,
        };
        assert_eq!(stepped(280).max_cells(16, 3).unwrap(), 280);
        assert_eq!(stepped(280).bounded_to_cells(256, 16, 3).unwrap(), stepped(140));
        assert_eq!(stepped(280).bounded_to_cells(4_096, 16, 3).unwrap(), stepped(280));
        assert_eq!(stepped(280).selected_for_cells(1_024, 16, 3).unwrap(), stepped(560));
        assert_eq!(stepped(280).selected_for_cells(4_096, 16, 3).unwrap(), stepped(1_120));
        assert_eq!(stepped(280).selected_for_cells(100, 16, 3).unwrap(), stepped(70));
        assert!(stepped(280).selected_for_cells(64, 16, 3).is_err());
        assert_eq!(
            qwen.selected_for_cells(32, 16, 2).unwrap(),
            qwen.bounded_to_cells(32, 16, 2).unwrap()
        );

        let gemma = VisionResize::PatchBudget { max_patches: 2_520 };
        assert_eq!(gemma.max_cells(16, 3).unwrap(), 280);
        assert_eq!(
            gemma.bounded_to_cells(100, 16, 3).unwrap(),
            VisionResize::PatchBudget { max_patches: 900 }
        );

        let glimmer = VisionResize::CellBudget { max_cells: 4_096 };
        assert_eq!(glimmer.max_cells(14, 2).unwrap(), 4_096);
        assert_eq!(
            glimmer.bounded_to_cells(512, 14, 2).unwrap(),
            VisionResize::CellBudget { max_cells: 512 }
        );

        let nemotron = VisionResize::PatchBounds {
            min_patches: 1_024,
            max_patches: 13_312,
        };
        assert_eq!(nemotron.max_cells(16, 2).unwrap(), 3_328);
        assert_eq!(
            nemotron.bounded_to_cells(2_048, 16, 2).unwrap(),
            VisionResize::PatchBounds {
                min_patches: 1_024,
                max_patches: 8_192,
            }
        );
        assert_eq!(
            nemotron.bounded_to_cells(128, 16, 2).unwrap(),
            VisionResize::PatchBounds {
                min_patches: 512,
                max_patches: 512,
            }
        );
        assert_eq!(nemotron.bounded_to_cells(4_096, 16, 2).unwrap(), nemotron);
    }
}
