//! Numerical model-family variation described as data.
//!
//! This crate deliberately contains no loading, execution, batching, state,
//! generation, serving, chat, or template implementation. A family adapter
//! recognizes an artifact and assembles these contracts; common engine crates
//! consume them without depending on that family.

// The closed input contract carries these generic values across the service
// boundary; consumers need not depend on artifact preparation itself.
pub use magnitude_artifacts::{
    ArtifactIdentity, BoundaryRule, InputLayout, InputSpan, PackageIdentity, PromptCoordinates,
    TokenId,
};
use serde::{Deserialize, Serialize};
use std::{error, fmt};

mod decoder;
mod draft;
mod family;
mod images;
mod inputs;
mod vision;
pub use decoder::{
    ActivationFunction, Attention, AttentionGate, AttentionSinks, Block, BlockAttentionInput,
    BlockAttentionNorm, BlockAttentionQueries, BlockElement, BlockRounding, BlockScale,
    BlockTransition, Branch, BranchOutput, Candidates, CausalShortConv, CrossPassInput,
    CrossPassMessage, DecayGate, Decoder, DeferredForm, DenseFfn, DynamicConvTap, EmbeddingScale,
    EntryForm, EntryNorm, ExitForm, ExitNorm, ExitSite, ExpertSelection, FeedForwardUp,
    GateFunction, GateGranularity, GateNormOrder, GateProjection, GatedDelta, GluCap, GluLimit,
    HeadNorm, HeadWeights, HistoryDomain, HistoryReads, HistoryRows, HistorySource,
    HyperConnectionExit, HyperConnectionInput, HyperConnectionMixing, HyperConnectionWeights,
    HyperConnections, Indexer, IndexerInput, IndexerKeys, IndexerQuery, InputBasis, InputNorm,
    LatentExperts,
    LayerNorm, LogScale, LowRank, LowRankGatedSite, MediaRowAttention, MessageController,
    NGramConvolution, NGramGate, NGramHash, NGramInput, NGramMedia, Operator, OutputForm,
    OutputProjection, OutputRotary, PerLayerEntry, PerLayerInput, Pool, PoolNorm, PooledRows,
    ProjectedRows, QueryKeys, QueryProjection, RecurrentDecay, RecurrentGate,
    RecurrentHeadMapping, RelativeBias, ResidualForm, RmsNorm, Rotary, RotaryDivisors,
    RotaryLayout, RotaryPair, RotaryPairing, RotaryPlacement, RouteNormalization, RoutedFfn,
    RoutedInputBasis, Router, RouterBiasSpace, RouterInput, RowProducer, RowRounding,
    ScoreFunction, Selection, SharedExpert, SharedExpertGate, ShortConv, ShortcutInput,
    SinkhornInput, SinkhornSite, StateSpace, StaticSite, Sublayer, SublayerIndex, TokenDomain,
    TokenMap, UnweightedRms, ValueNorm, ValueSource, grouped_output_columns,
};
pub use draft::{
    Affine, AffinePart, BlockAttention, BlockConvolutions, BlockLayout, CORRECTOR_FEATURES,
    CandidateCorrector, CandidateSelector, CenteredNorm, ConfidenceHead, CorrectorLayer,
    CorrectorSite, CorrectorWeight, DraftContextProjection, DraftDefinition, DraftEmbedding,
    DraftFusion, DraftMask, DraftMethod, DraftVariant, DynamicConvolution, LayerConvolutions,
    MarkovHead, RnnMarkovHead, SelectorSoftcapMode, TapPoint,
};
pub use family::{FamilyError, FamilyInputAdapter, MarkerTokens, ModelFamily};
pub use images::{
    ImageCrop, ImageMarkers, SequentialImageInput, SpatialControls, cell_raster_controls,
    image_crop_identity, image_crops, patch_raster_controls,
};
pub use inputs::{
    InputPreparationError, ModelInputAdapter, PreparedModelInput, PreparedVisionInput, TokenPlan,
    VisionPositionBlend, VisionSpatialControls,
};
pub use vision::{
    CellGridPadding, CellReduction, FEATURE_LAYOUT_END, FEATURE_LAYOUT_PAD,
    FEATURE_LAYOUT_ROW_END, FEATURE_LAYOUT_START, LinearClamp, LinearPart, MergerStage, NormPart,
    PositionSampling, Standardize, VisionActivation, VisionAttention, VisionAttentionScale,
    VisionAttentionSpan, VisionBlock, VisionDescription, VisionFeatureFraming, VisionFeedForward,
    VisionGatedConvolution, VisionGridLayout, VisionLinear, VisionLinearSite, VisionMerger,
    VisionNorm, VisionNormSite, VisionOperator, VisionPositions, VisionPreprocessing, VisionResampling,
    VisionResize, VisionRotary, VisionStem, VisionUp, VisionWeight,
};

/// Stable identity selected by a family adapter after artifact recognition.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FamilyId(pub String);

/// Compact activation storage chosen by a model family.
///
/// Runtime-specific dtype objects are intentionally excluded from this
/// contract; an executor translates this value at its implementation seam.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationDType {
    F16,
    BF16,
}

impl ActivationDType {
    /// Bytes of one stored activation element.
    pub const fn bytes(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
        }
    }
}

/// One family-bound tensor role, independent of its container encoding.
///
/// `shape` is the logical shape the engine consumes. When `transforms` is
/// empty it is the stored shape; otherwise the stored tensor becomes the
/// logical one through exact import-time operations, applied in order.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WeightDescriptor {
    pub name: String,
    pub shape: Vec<u64>,
    pub transforms: Vec<ImportTransform>,
}

impl WeightDescriptor {
    /// A stored tensor consumed as it is.
    pub fn stored(name: impl Into<String>, shape: impl Into<Vec<u64>>) -> Self {
        Self {
            name: name.into(),
            shape: shape.into(),
            transforms: Vec::new(),
        }
    }

    /// Slice `rows` rows starting at `start` along the logical row axis,
    /// preserving every prior import transform (companion scales, flatten,
    /// etc.).
    pub fn slice_rows(&self, start: u64, rows: u64) -> Result<Self, DefinitionError> {
        let axis = row_axis(&self.shape).ok_or_else(|| {
            DefinitionError::new(format!("{:?} has no row axis to slice", self.name))
        })?;
        let end = start.checked_add(rows);
        if rows == 0 || end.is_none_or(|end| end > self.shape[axis]) {
            return Err(DefinitionError::new(format!(
                "row range of {:?} exceeds its rows",
                self.name
            )));
        }
        let mut shape = self.shape.clone();
        shape[axis] = rows;
        let mut transforms = self.transforms.clone();
        transforms.push(ImportTransform::Rows(RowRange { start, rows }));
        Ok(Self {
            name: self.name.clone(),
            shape,
            transforms,
        })
    }

    /// The progressive plane and code depth the descriptor places: its
    /// sole transform's, if that is `ImportTransform::Progressive`.
    pub fn progressive(&self) -> Option<(ProgressivePlane, ProgressiveCodeDepth)> {
        match self.transforms[..] {
            [ImportTransform::Progressive { plane, depth }] => Some((plane, depth)),
            _ => None,
        }
    }

    /// Whether the descriptor places a narrow coarse shortlist projection
    /// (`ImportTransform::Shortlist`), either as its sole transform or
    /// immediately following a single row slice (`[Rows(_), Shortlist]`).
    pub fn is_shortlist(&self) -> bool {
        matches!(
            self.transforms[..],
            [ImportTransform::Shortlist] | [ImportTransform::Rows(_), ImportTransform::Shortlist]
        )
    }

    /// Whether the descriptor requantizes a draft-head weight to `gguf_q4_0`
    /// on import (`ImportTransform::DraftQ4_0`), as its sole transform.
    pub fn is_draft_q4_0(&self) -> bool {
        matches!(self.transforms[..], [ImportTransform::DraftQ4_0])
    }

    /// Whether the descriptor requantizes a dense draft weight to `gguf_q8_0`
    /// on import (`ImportTransform::DraftQ8_0`), as its sole transform.
    pub fn is_draft_q8_0(&self) -> bool {
        matches!(self.transforms[..], [ImportTransform::DraftQ8_0])
    }

    /// The logical shape `transforms` make of a stored tensor of `stored`
    /// shape.
    pub fn transformed_shape(&self, stored: &[u64]) -> Result<Vec<u64>, DefinitionError> {
        let mut shape = stored.to_vec();
        for (index, transform) in self.transforms.iter().enumerate() {
            let axis = row_axis(&shape).ok_or_else(|| {
                DefinitionError::new(format!("{:?} has no row axis to transform", self.name))
            })?;
            match transform {
                ImportTransform::Rows(range) => {
                    let end = range.start.checked_add(range.rows);
                    if range.rows == 0 || end.is_none_or(|end| end > shape[axis]) {
                        return Err(DefinitionError::new(format!(
                            "row range of {:?} exceeds its rows",
                            self.name
                        )));
                    }
                    shape[axis] = range.rows;
                }
                ImportTransform::PermuteRows { order } => {
                    let period = order.len() as u64;
                    let mut seen = vec![false; order.len()];
                    let bijective = order.iter().all(|&row| {
                        usize::try_from(row)
                            .ok()
                            .and_then(|row| seen.get_mut(row))
                            .is_some_and(|seen| !std::mem::replace(seen, true))
                    });
                    if period == 0 || !bijective || !shape[axis].is_multiple_of(period) {
                        return Err(DefinitionError::new(format!(
                            "row permutation of {:?} is not a bijection over its row groups",
                            self.name
                        )));
                    }
                }
                ImportTransform::Scale { factor } => {
                    if !factor.is_finite() || *factor == 0.0 {
                        return Err(DefinitionError::new(format!(
                            "scale of {:?} is not a finite nonzero factor",
                            self.name
                        )));
                    }
                }
                ImportTransform::Flatten => {
                    shape = vec![checked_product(&shape)?];
                }
                ImportTransform::MergeLeadingAxes => {
                    let Some((&columns, leading)) = shape.split_last().filter(|(_, leading)| !leading.is_empty())
                    else {
                        return Err(DefinitionError::new(format!(
                            "{:?} {shape:?} is no matrix or stack of matrices",
                            self.name
                        )));
                    };
                    shape = vec![checked_product(leading)?, columns];
                }
                ImportTransform::MergeTrailingAxes => {
                    let Some((&rows, rest)) = shape.split_first().filter(|(_, rest)| rest.len() > 1)
                    else {
                        return Err(DefinitionError::new(format!(
                            "{:?} {shape:?} has no trailing axes to merge",
                            self.name
                        )));
                    };
                    shape = vec![rows, checked_product(rest)?];
                }
                ImportTransform::ScaleByTensor { tensor, activations } => {
                    if tensor.is_empty() || *tensor == self.name {
                        return Err(DefinitionError::new(format!(
                            "scale tensor of {:?} must name another stored tensor",
                            self.name
                        )));
                    }
                    if matches!(activations, ScaledActivations::Mxfp8) {
                        return Err(DefinitionError::new(format!(
                            "scale tensor of {:?} cannot take MXFP8 activations",
                            self.name
                        )));
                    }
                }
                ImportTransform::ScaleByRow { tensor } => {
                    if tensor.is_empty() || *tensor == self.name {
                        return Err(DefinitionError::new(format!(
                            "row scale tensor of {:?} must name another stored tensor",
                            self.name
                        )));
                    }
                    if !matches!(shape.len(), 2 | 3) {
                        return Err(DefinitionError::new(format!(
                            "row scale tensor of {:?} requires a matrix or stack of matrices, not {shape:?}",
                            self.name
                        )));
                    }
                }
                ImportTransform::ScaleBlocks {
                    tensor,
                    tile,
                    codes,
                    activations,
                } => {
                    if tensor.is_empty() || *tensor == self.name {
                        return Err(DefinitionError::new(format!(
                            "scale grid of {:?} must name another stored tensor",
                            self.name
                        )));
                    }
                    if !ImportTransform::tiles(&shape, *tile) {
                        return Err(DefinitionError::new(format!(
                            "{:?} {shape:?} is no matrix, or stack of matrices, of whole \
                             power-of-two {tile:?} tiles",
                            self.name
                        )));
                    }
                    match activations {
                        ScaledActivations::Rounded => {}
                        ScaledActivations::Mxfp8
                            if *codes == ScaleCodes::Ue8m0 && tile[1] == 32 => {}
                        _ => {
                            return Err(DefinitionError::new(format!(
                                "scale grid of {:?} ({codes:?} {tile:?}) is incompatible with \
                                 {activations:?} activations",
                                self.name
                            )));
                        }
                    }
                }
                ImportTransform::AppendRows { parts } => {
                    let refused = |reason: &str| {
                        DefinitionError::new(format!("rows appended to {:?}: {reason}", self.name))
                    };
                    // The parts are read as the tensor is: only its grid of
                    // block scales, each part under its own, and its unit
                    // axes' removal come before them.
                    let mut named = std::collections::HashSet::from([self.name.as_str()]);
                    let mut grid = None;
                    for read in &self.transforms[..index] {
                        match read {
                            ImportTransform::ScaleBlocks { tensor, tile, .. } => {
                                named.insert(tensor.as_str());
                                grid = Some(*tile);
                            }
                            ImportTransform::MergeLeadingAxes => {}
                            _ => {
                                return Err(refused(
                                    "they follow a transform other than a scale grid or a merge of leading axes",
                                ));
                            }
                        }
                    }
                    if shape.len() > 2 {
                        return Err(refused("a stack of matrices takes no appended rows"));
                    }
                    if parts.is_empty() {
                        return Err(refused("no part is named"));
                    }
                    for part in parts {
                        if part.tensor.is_empty() || !named.insert(part.tensor.as_str()) {
                            return Err(refused(&format!(
                                "part {:?} must name another stored tensor",
                                part.tensor
                            )));
                        }
                        let tiled = match (grid, &part.grid) {
                            (None, None) => true,
                            (Some(tile), Some(name)) => {
                                !name.is_empty()
                                    && named.insert(name.as_str())
                                    && part.rows.is_multiple_of(tile[0])
                            }
                            _ => false,
                        };
                        if part.rows == 0 || !tiled {
                            return Err(refused(&format!(
                                "part {:?} is no whole rows read as the tensor is, under its \
                                 own grid exactly when the tensor is under one",
                                part.tensor
                            )));
                        }
                        shape[axis] = shape[axis]
                            .checked_add(part.rows)
                            .ok_or_else(|| refused("the rows overflow"))?;
                    }
                }
                ImportTransform::Progressive { plane, depth } => {
                    let whole = || {
                        DefinitionError::new(format!(
                            "{:?} is not a matrix of whole {}-value groups",
                            self.name,
                            ProgressivePlane::GROUP
                        ))
                    };
                    let [rows, columns] = shape[..] else {
                        return Err(whole());
                    };
                    if !columns.is_multiple_of(ProgressivePlane::GROUP) {
                        return Err(whole());
                    }
                    shape = plane.shape(rows, columns, *depth);
                }
                ImportTransform::Shortlist => {
                    if shape.len() != 2 || !shape[1].is_multiple_of(64) {
                        return Err(DefinitionError::new(format!(
                            "{:?} is not a matrix of whole 64-value groups",
                            self.name
                        )));
                    }
                }
                ImportTransform::DraftQ4_0 | ImportTransform::DraftQ8_0 => {
                    let cols = shape.last().copied().unwrap_or(0);
                    if !(shape.len() == 2 || shape.len() == 3) || !cols.is_multiple_of(32) {
                        return Err(DefinitionError::new(format!(
                            "{:?} is not a 2D/3D weight of whole 32-value groups",
                            self.name
                        )));
                    }
                }
                ImportTransform::SphericalResidualSkip => {
                    if shape.len() != 1 {
                        return Err(DefinitionError::new(format!(
                            "spherical residual skip of {:?} requires a 1D vector, not {shape:?}",
                            self.name
                        )));
                    }
                }
                ImportTransform::MultiplyBySigmoid { tensor } => {
                    if shape.len() != 1 {
                        return Err(DefinitionError::new(format!(
                            "sigmoid gate of {:?} requires a 1D vector, not {shape:?}",
                            self.name
                        )));
                    }
                    if tensor.is_empty() || *tensor == self.name {
                        return Err(DefinitionError::new(format!(
                            "sigmoid gate tensor of {:?} must name another stored tensor",
                            self.name
                        )));
                    }
                }
                ImportTransform::SigmoidScale { scale } => {
                    if shape.len() != 1 {
                        return Err(DefinitionError::new(format!(
                            "sigmoid scale of {:?} requires a 1D vector, not {shape:?}",
                            self.name
                        )));
                    }
                    if !scale.is_finite() || *scale <= 0.0 {
                        return Err(DefinitionError::new(format!(
                            "sigmoid scale of {:?} must be finite and positive, not {scale}",
                            self.name
                        )));
                    }
                }
                ImportTransform::DiagonalRetention { max_forget } => {
                    let [streams] = shape[..] else {
                        return Err(DefinitionError::new(format!(
                            "diagonal retention of {:?} requires a 1D vector, not {shape:?}",
                            self.name
                        )));
                    };
                    if streams == 0 {
                        return Err(DefinitionError::new(format!(
                            "diagonal retention of {:?} requires at least one stream",
                            self.name
                        )));
                    }
                    if !max_forget.is_finite() || !(0.0..=1.0).contains(max_forget) {
                        return Err(DefinitionError::new(format!(
                            "diagonal retention max_forget of {:?} must be in [0, 1], not {max_forget}",
                            self.name
                        )));
                    }
                    shape = vec![streams, streams];
                }
            }
        }
        Ok(shape)
    }
}

/// The axis import transforms address: a vector's elements, or the rows of
/// a matrix (of each matrix of a stack).
fn row_axis(shape: &[u64]) -> Option<usize> {
    match shape.len() {
        0 => None,
        1 => Some(0),
        rank => Some(rank - 2),
    }
}

/// An exact import-time operation on a stored tensor (model-family plan §2.3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ImportTransform {
    /// Keep rows `[start, start + rows)`.
    Rows(RowRange),
    /// Within every consecutive group of `order.len()` rows, logical row `i`
    /// is stored row `order[i]`.
    PermuteRows { order: Vec<u64> },
    /// Multiply every element by `factor` (dense encodings only).
    Scale { factor: f64 },
    /// Read the stored tensor as one vector of all its elements in storage
    /// order (a parameter vector stored as `[1, n]` or `[groups, n/groups]`).
    Flatten,
    /// Read the stored stack of matrices `[.., rows, columns]` as the one
    /// matrix `[stack·rows, columns]` of every matrix's rows in stack order:
    /// a per-head weight stored as `[heads, rows, columns]`, or a matrix
    /// stored with unit GGML dimensions, as a projector's table `[1, rows,
    /// columns]` or a depthwise convolution `[1, channels, 1, taps]`.
    /// Storage order is unchanged, so its bytes are too; a matrix reads as
    /// itself, and a vector is refused.
    MergeLeadingAxes,
    /// Read the stored tensor `[rows, ..]` as the matrix of its rows'
    /// elements `[rows, columns]`, `columns` the product of the other axes:
    /// a convolution kernel `[out, in, height, width]` as the linear over
    /// its flattened windows (`in`-major). Storage order is unchanged. Dense
    /// storage only, and the weight's only transform.
    MergeTrailingAxes,
    /// Multiply every matrix of a stack (the whole tensor when it is not a
    /// stack) by the matching element of the stored F32 tensor `tensor`,
    /// shaped `[1]` or `[stack]`. A container format's second-level scale
    /// (NVFP4, Elastic `tscale`) stays a separate factor of the resident
    /// weight, so it is exact for block encodings too. `activations` is how
    /// the weight's producer calibrated its products' activations.
    ScaleByTensor {
        tensor: String,
        activations: ScaledActivations,
    },
    /// Multiply each output row of a matrix (`[rows, columns]`) or each
    /// matrix of a stack (`[stack, rows, columns]`) by the matching element
    /// of the stored F16 tensor `tensor` (`<stem>.row_scale`), shaped
    /// `[rows]` or `[stack, rows]` (GGUF on-disk `ne = [rows]` or
    /// `[rows, stack]`). Applied strictly in the epilogue in F32 (fused with
    /// any `ScaleByTensor` F32 scale at import time to avoid FP16 overflow or
    /// underflow).
    ScaleByRow { tensor: String },
    /// Read the stored matrix, or stack of matrices, (of single-value
    /// blocks) under the stored grid `tensor` of block scales: one scale of
    /// `codes` per `tile` (`[rows, columns]`, [`Self::tiles`]) of each
    /// matrix, the grid shaped `[rows / tile[0], columns / tile[1]]` (with
    /// the stack's leading extent). The importer reads the two planar, as
    /// the file stores them, each matrix's codes then its grid: the source
    /// of the grid's scale and tile (`seismic::GgufScales::Grid`), which a
    /// weight under an unregistered tile has none of.
    ScaleBlocks {
        tensor: String,
        tile: [u64; 2],
        codes: ScaleCodes,
        #[serde(default)]
        activations: ScaledActivations,
    },
    /// Append the rows of further stored tensors, in order, after the
    /// stored tensor's own: one weight stored in parts (a projection whose
    /// q, k and v are kept apart). A vector's parts append elements. Each
    /// part is stored as the tensor is, in its encoding and with its row
    /// width, and is read as it is: only the tensor's grid of block scales
    /// (`ScaleBlocks`), each part under its own `grid` of the same tile and
    /// codes, and the merge of its leading axes (`MergeLeadingAxes`) come before, and
    /// `rows` are the part's as they leave them.
    AppendRows { parts: Vec<RowPart> },
    /// One plane of a symmetric 32-value code matrix (the last
    /// transform; `ProgressivePlane`).
    Progressive {
        plane: ProgressivePlane,
        depth: ProgressiveCodeDepth,
    },
    /// A narrow 2-bit coarse copy of a vocabulary projection matrix for
    /// draft-head shortlist candidate generation (exact refinement still
    /// reads the target's full-precision `Output`).
    Shortlist,
    /// Requantize an oversized draft-head weight (e.g., `q8_0` routed experts
    /// in an MTP head) to `gguf_q4_0` on import: verified proposals spend zero
    /// target fidelity while reclaiming DRAM and speeding up draft passes.
    DraftQ4_0,
    /// Requantize a dense floating-point draft projection (e.g., `bf16`/`f16`
    /// attention, FFN, or selector projection in a separate draft) to
    /// `gguf_q8_0` on import: verified proposals spend zero target fidelity
    /// while cutting draft DRAM traffic nearly in half.
    DraftQ8_0,
    /// Map each element `g` of a 1D dense vector to `sqrt(1 - sigmoid(g)^2)`
    /// in F64, rounded to F32, so the spherical residual skip gate is derived
    /// once at import time rather than per row in the kernel.
    SphericalResidualSkip,
    /// Multiply each element `w` of a 1D dense vector by `sigmoid(g)` from the
    /// named 1D dense tensor `tensor` in the same container in F64, rounded to
    /// F32, so the spherical branch gate is folded into the post-norm weight
    /// once at import time.
    MultiplyBySigmoid { tensor: String },
    /// Map each element `x` of a 1D dense vector to `scale * sigmoid(x)` in
    /// F64, rounded to F32, turning stored wide-residual read/write logits
    /// into pre-activated static weights once at import time.
    SigmoidScale { scale: f64 },
    /// Map a 1D dense vector `[s]` of wide-residual retention logits to the
    /// `[s, s]` diagonal F32 matrix `diag(1 - max_forget * sigmoid(-x))` in
    /// F64, rounded to F32, once at import time.
    DiagonalRetention { max_forget: f64 },
}

impl ImportTransform {
    /// The stored companion scale of weight `<stem>.weight`: `<stem>.scale`
    /// (`ScaleByTensor`'s tensor, or `ScaleBlocks`' grid).
    pub fn companion_scale(weight: &str) -> Option<String> {
        weight
            .strip_suffix(".weight")
            .map(|stem| format!("{stem}.scale"))
    }

    /// The stored companion per-row scale of weight `<stem>.weight`:
    /// `<stem>.row_scale` (`ScaleByRow`'s tensor).
    pub fn companion_row_scale(weight: &str) -> Option<String> {
        weight
            .strip_suffix(".weight")
            .map(|stem| format!("{stem}.row_scale"))
    }

    /// The stored grid of block scales (`ScaleBlocks`) a weight `weight` of
    /// `encoding` is read under: the companion scale
    /// ([`Self::companion_scale`]) of an F8_E4M3 weight, whose blocks carry
    /// no scale of their own; `None` for a weight read under its own blocks'
    /// scales. The one rule the binder binds a grid by and weight planning
    /// classifies a component's tensors by.
    pub fn scale_grid(
        weight: &str,
        encoding: magnitude_artifacts::gguf::Encoding,
    ) -> Option<String> {
        match encoding {
            magnitude_artifacts::gguf::Encoding::F8E4M3 => Self::companion_scale(weight),
            _ => None,
        }
    }

    /// The tile a stored grid `grid` of block scales gives a `shape` matrix
    /// or stack of matrices, when the grid tiles it ([`Self::tiles`]):
    /// `[rows / g, columns / h]` for a `[g, h]` grid (`[matrices, g, h]` of a
    /// `[matrices, rows, columns]` stack, the same tile for every matrix)
    /// dividing it exactly.
    pub fn grid_tile(shape: &[u64], grid: &[u64]) -> Option<[u64; 2]> {
        let ([rows, columns], stack) = Self::matrices(shape)?;
        let ([grid_rows, grid_columns], grid_stack) = Self::matrices(grid).or_else(|| {
            // A `[1, grid_columns]` scale grid loses its leading unit axis
            // when GGML's trailing unit dimensions are canonicalized.
            let [grid_columns] = *grid else {
                return None;
            };
            (stack.is_none() && grid_columns > 1).then_some(([1, grid_columns], None))
        })?;
        if stack != grid_stack
            || grid_rows == 0
            || grid_columns == 0
            || !rows.is_multiple_of(grid_rows)
            || !columns.is_multiple_of(grid_columns)
        {
            return None;
        }
        let tile = [rows / grid_rows, columns / grid_columns];
        Self::tiles(shape, tile).then_some(tile)
    }

    /// Whether `tile` tiles every matrix of a `shape` matrix or stack of
    /// matrices exactly, each extent a power of two dividing the matrix's.
    ///
    /// A file stores no tile, only its grid, so the tile is inferred from
    /// the shapes, and this rule is what makes the inferred tile the true
    /// one. Producers tile by powers of two, `T`, with `g = ceil(n / T)`
    /// tiles over an extent `n`; the inferred `t = n / g` is admitted only
    /// when `g` divides `n` and `t` is a power of two. If `t < T`, then
    /// `t <= T / 2`, so `n = g t <= g T / 2`, while `n > (g - 1) T`: that
    /// holds only for `g = 1`, where every row (column) is in the one tile
    /// under either. If `t > T`, then `t >= 2 T` and `n = g t >= 2 g T > n`.
    /// So `t = T` whenever the extent has more than one tile, and a grid
    /// over a partial last tile (`300 = 10 x 30`) is refused, not misread.
    pub fn tiles(shape: &[u64], tile: [u64; 2]) -> bool {
        let Some(([rows, columns], _)) = Self::matrices(shape) else {
            return false;
        };
        tile[0].is_power_of_two()
            && tile[1].is_power_of_two()
            && rows.is_multiple_of(tile[0])
            && columns.is_multiple_of(tile[1])
    }

    /// The `[rows, columns]` of a matrix (`[rows, columns]`) or of each
    /// matrix of a stack (`[matrices, rows, columns]`), with the stack's
    /// matrices (`None` for a matrix); `None` for any other rank.
    fn matrices(shape: &[u64]) -> Option<([u64; 2], Option<u64>)> {
        match *shape {
            [rows, columns] => Some(([rows, columns], None)),
            [stack, rows, columns] => Some(([rows, columns], Some(stack))),
            _ => None,
        }
    }
}

/// The codes of a stored block-scale grid (`ImportTransform::ScaleBlocks`),
/// named by the type the grid is stored as ([`Self::of_stored`]): a
/// block's value is its code times its tile's scale, one F32 product.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScaleCodes {
    /// UE8M0 bytes, `2^(b - 127)`, 0xff NaN (OCP E8M0), stored as I8.
    Ue8m0,
    /// F32 values, stored as F32: an FP8 checkpoint's `weight_scale_inv`,
    /// each finite, and zero or of magnitude at least 2^-117, which the
    /// importer checks.
    F32,
}

impl ScaleCodes {
    pub const ALL: [Self; 2] = [Self::Ue8m0, Self::F32];

    /// The artifact encoding a grid of them is stored as.
    pub const fn stored(self) -> magnitude_artifacts::gguf::Encoding {
        match self {
            Self::Ue8m0 => magnitude_artifacts::gguf::Encoding::I8,
            Self::F32 => magnitude_artifacts::gguf::Encoding::F32,
        }
    }

    /// The codes of a grid stored as `encoding`, if it is any codes' type:
    /// each codes' stored type is theirs alone, so the type names them.
    pub fn of_stored(encoding: magnitude_artifacts::gguf::Encoding) -> Option<Self> {
        Self::ALL.into_iter().find(|codes| codes.stored() == encoding)
    }
}

/// The exact symmetric 32-value code representation a progressive placement
/// preserves. The coarse view owns half its bits, then one refinement bit;
/// the remaining planes complete the original codes without duplicated weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ProgressiveCodeDepth {
    Four,
    Eight,
}

impl ProgressiveCodeDepth {
    pub const fn bits(self) -> u8 {
        match self {
            Self::Four => 4,
            Self::Eight => 8,
        }
    }
    pub const fn coarse_bits(self) -> u8 {
        self.bits() / 2
    }
    /// The bit planes of `ProgressivePlane::Rest`: the bits below the coarse
    /// ones and the next.
    pub const fn rest_planes(self) -> u8 {
        self.bits() - self.coarse_bits() - 1
    }
}

/// The activations a quantized weight's products take, as its producer
/// calibrated them (docs/precision.md, "NVFP4 operands"; `<arch>.operand_recipe.*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScaledActivations {
    /// The activation as it is rounded (W4A16 / W8A16).
    #[default]
    Rounded,
    /// The activation's rows as NVFP4 operands with amax/6 block scales (W4A4).
    Nvfp4,
    /// The activation's rows as NVFP4 operands choosing per 16-value block
    /// between amax/6 and amax/4 by lower MAE (W4A4).
    Nvfp4FourOverSixMae,
    /// The activation's rows as OCP MXFP8 operands: E4M3 codes with per-32
    /// UE8M0 power-of-two block scales, nearest-to-even (W8A8).
    Mxfp8,
}

impl ScaledActivations {
    /// Typed v1 `<arch>.operand_recipe.recipes` identifier for [`Self::Nvfp4`].
    pub const V1_NVFP4_AMAX6: &'static str = "nvfp4_e2m1_b16_ue4m3_per_token_pow2_amax6";
    /// Typed v1 `<arch>.operand_recipe.recipes` identifier for [`Self::Nvfp4FourOverSixMae`].
    pub const V1_NVFP4_FOUROVERSIX_MAE: &'static str =
        "nvfp4_e2m1_b16_ue4m3_per_token_fouroversix_mae";
    /// Typed v1 `<arch>.operand_recipe.recipes` identifier for [`Self::Mxfp8`].
    pub const V1_MXFP8_UE8M0: &'static str = "mxfp8_e4m3_b32_ue8m0_nearest";

    /// Parses a version-1 `<arch>.operand_recipe.recipes` entry.
    pub fn from_v1_recipe(id: &str) -> Option<Self> {
        match id {
            Self::V1_NVFP4_AMAX6 => Some(Self::Nvfp4),
            Self::V1_NVFP4_FOUROVERSIX_MAE => Some(Self::Nvfp4FourOverSixMae),
            Self::V1_MXFP8_UE8M0 => Some(Self::Mxfp8),
            _ => None,
        }
    }

    /// The version-1 `<arch>.operand_recipe.recipes` identifier, or `None` for
    /// [`Self::Rounded`].
    pub const fn v1_recipe(self) -> Option<&'static str> {
        match self {
            Self::Rounded => None,
            Self::Nvfp4 => Some(Self::V1_NVFP4_AMAX6),
            Self::Nvfp4FourOverSixMae => Some(Self::V1_NVFP4_FOUROVERSIX_MAE),
            Self::Mxfp8 => Some(Self::V1_MXFP8_UE8M0),
        }
    }
}

/// The progressive placement of a matrix `[rows, columns]`: its
/// offset-binary codes `u = c + 2^(depth-1)` in significance-ordered bit planes, so a
/// reader of the top bits reads only them (`readout.seismic`, the progressive
/// head readout). The planes hold the matrix's values bit for bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ProgressivePlane {
    /// The coarse half of each code, packed into u32 words.
    Top,
    /// The next refinement bit, a u32 per 32-value group.
    Next,
    /// The remaining significance-ordered bit planes of each group.
    Rest,
    /// The f16 scale of every group (`[rows, columns / 32]`).
    Scales,
    /// Per row, bounds on how far a dot product moves from the coarse and refined
    /// views to the exact row, per unit Euclidean length of the activation
    /// row, F32 rounding included (`[2, rows]` F32).
    Radius,
}

impl ProgressivePlane {
    pub const ALL: [Self; 5] = [
        Self::Top,
        Self::Next,
        Self::Rest,
        Self::Scales,
        Self::Radius,
    ];

    /// Values per group: the planes hold one scale, and one word of each bit
    /// plane, per group.
    pub const GROUP: u64 = 32;

    /// The plane's shape for a `[rows, columns]` matrix.
    pub fn shape(self, rows: u64, columns: u64, depth: ProgressiveCodeDepth) -> Vec<u64> {
        let groups = columns / Self::GROUP;
        match self {
            Self::Top => vec![rows, groups, u64::from(depth.coarse_bits())],
            Self::Next | Self::Scales => vec![rows, groups],
            Self::Rest => vec![rows, groups, u64::from(depth.rest_planes())],
            Self::Radius => vec![rows, 2],
        }
    }
}

// A transform's factor is finite and nonzero (`transformed_shape` rejects
// anything else), so equality is reflexive, agrees with bit equality, and
// descriptors compare and hash as values.
impl Eq for ImportTransform {}

impl std::hash::Hash for ImportTransform {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Rows(range) => (range.start, range.rows).hash(state),
            Self::PermuteRows { order } => order.hash(state),
            Self::Scale { factor } => factor.to_bits().hash(state),
            Self::Flatten | Self::MergeLeadingAxes | Self::MergeTrailingAxes => {}
            Self::ScaleByTensor {
                tensor,
                activations,
            } => {
                tensor.hash(state);
                activations.hash(state);
            }
            Self::ScaleByRow { tensor } => {
                tensor.hash(state);
            }
            Self::ScaleBlocks {
                tensor,
                tile,
                codes,
                activations,
            } => {
                tensor.hash(state);
                tile.hash(state);
                codes.hash(state);
                activations.hash(state);
            }
            Self::AppendRows { parts } => parts.hash(state),
            Self::Progressive { plane, depth } => {
                plane.hash(state);
                depth.hash(state);
            }
            Self::Shortlist | Self::DraftQ4_0 | Self::DraftQ8_0 | Self::SphericalResidualSkip => {}
            Self::MultiplyBySigmoid { tensor } => tensor.hash(state),
            Self::SigmoidScale { scale } => scale.to_bits().hash(state),
            Self::DiagonalRetention { max_forget } => {
                let normalized = if *max_forget == 0.0 { 0.0 } else { *max_forget };
                normalized.to_bits().hash(state);
            }
        }
    }
}

/// Structural location of a numerical weight. This identity is independent of
/// the model family's container name and therefore remains stable after family
/// metadata has been interpreted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightScope {
    /// Entry and exit weights of the decoder.
    Target,
    TargetSublayer(SublayerIndex),
    TargetBranch {
        sublayer: SublayerIndex,
        branch: u32,
    },
    /// Weights of a draft head block outside its decoder blocks' sublayers.
    HeadBlock(u32),
    /// A sublayer of a draft head's decoder block (`block` counts the
    /// decoder blocks of every head block in order).
    HeadSublayer(SublayerIndex),
    HeadBranch {
        sublayer: SublayerIndex,
        branch: u32,
    },
    /// Projector weights outside its patch frames, blocks and merger stages.
    Vision,
    /// One frame of a projector's patch convolution.
    VisionPatch(u32),
    VisionBlock(u32),
    VisionMerger(u32),
    /// Weights of a separate draft component outside its layers.
    Draft,
    /// A sublayer of a draft component's layers.
    DraftSublayer(SublayerIndex),
    /// One transformer layer of a draft's candidate corrector.
    CorrectorLayer(u32),
}

/// Which input stream a block-attention residual query or cross-pass message
/// controller serves within a sublayer (or `Shared` for a single-stream site
/// or exit query).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlockAttentionStream {
    Shared,
    Query,
    Key,
    Value,
}

/// Which projection of a [`MessageController`] a weight binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MessageControllerPart {
    Down,
    Gain,
    Forget,
}

/// Closed semantic role within a structural weight scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightKind {
    Embedding,
    /// Weighted entry normalization (`EntryNorm::Rms`, scope `Target`).
    EntryNorm,
    PerLayerTable,
    PerLayerModelProjection,
    PerLayerProjectionNorm,
    /// A sublayer's or branch's input normalization.
    InputNorm,
    /// Per-stream input normalization on split Q/K/V block-attention layers
    /// (`BlockAttentionNorm::SplitQkv`, scope `TargetSublayer`).
    BlockAttentionInputNorm(BlockAttentionStream),
    /// A sublayer's or branch's output normalization.
    PostNorm,
    LayerScale,
    /// Per-channel spherical residual gate scale (`OutputForm::GatedPostNorm`).
    ResidualScale,
    /// A hyper-connection site's weights: a sublayer's mix (sublayer
    /// scope) or the exit's (target scope).
    HyperConnectionNorm,
    HyperConnectionDown,
    HyperConnectionUp,
    HyperConnectionInject,
    /// A Sinkhorn site's projection, bias and scales.
    HyperConnectionFunction,
    HyperConnectionBase,
    HyperConnectionScale,
    /// A static hyper-connection site's read, write and mix weights (sublayer
    /// scope, or target scope for `ExitSite::Static`).
    HyperConnectionRead,
    HyperConnectionWrite,
    HyperConnectionMix,
    /// Shortcut MoE pre-mixer stream read and input RMSNorm (sublayer scope).
    ShortcutStreamRead,
    ShortcutInputNorm,
    /// A block-attention residual query (sublayer scope, or `Shared` in
    /// target scope for the exit query).
    BlockAttentionQuery(BlockAttentionStream),
    /// A cross-pass bank query (sublayer scope).
    CrossPassQuery(BlockAttentionStream),
    /// A low-rank cross-pass message controller weight (sublayer scope).
    MessageController {
        stream: BlockAttentionStream,
        part: MessageControllerPart,
    },
    /// The query heads' projection: a full query's, or a low-rank query's
    /// `up` (`QueryProjection`).
    Query,
    QueryGate,
    /// A low-rank query's `down` projection and the norm of its `qr` row.
    QueryDown,
    QueryDownNorm,
    /// An absorbed query's per-head key projections (`QueryKeys::Absorbed`).
    QueryKeys,
    AttentionGate,
    Key,
    Value,
    QueryNorm,
    KeyNorm,
    /// Relative-position attention query projection, its norm/L2-clip scale,
    /// and its bias table projection (`RelativeBias`).
    RelativeQuery,
    RelativeQueryNorm,
    RelativeBiasProjection,
    /// Causal short convolution static taps and optional dynamic tap
    /// projection on keys, values, and sublayer outputs.
    KeyShortConv,
    KeyShortConvDynamic,
    ValueShortConv,
    ValueShortConvDynamic,
    PostShortConv,
    PostShortConvDynamic,
    /// The projection to the hidden width: a full output's, or a grouped
    /// output's `b` (`OutputProjection`).
    AttentionOutput,
    /// A grouped output's block-diagonal `a`.
    AttentionOutputGrouped,
    /// An attention's per-head sink logits (`Attention::sinks`).
    AttentionSinks,
    /// A pooled history source's per-token projection, gate and norm
    /// (`PooledRows`), its gate's per-place term and a per-token norm's
    /// bias.
    PooledProjection,
    PooledGate,
    PooledGatePosition,
    PooledNorm,
    PooledNormBias,
    IndexerQuery,
    /// Centered LayerNorm weight and bias applied to the indexer query input
    /// before `IndexerQuery` (`IndexerQuery::pre_norm`).
    IndexerQueryPreNorm,
    IndexerQueryPreNormBias,
    /// An indexer's key projection: its pooled keys' projection, or its
    /// latent keys' (`IndexerKeys`).
    IndexerKey,
    /// The gate of an indexer's softmax-gated pooled keys, and its
    /// per-place term.
    IndexerKeyGate,
    IndexerKeyGatePosition,
    IndexerQueryNorm,
    IndexerKeyNorm,
    /// The bias of an indexer's per-token key norm (`PoolNorm::Token`).
    IndexerKeyNormBias,
    /// An indexer's projected per-head score weights (`HeadWeights`).
    IndexerHeadWeights,
    RecurrentQueryKeyValue,
    /// The output gate's projection, or the `down` of its low-rank one.
    RecurrentGate,
    /// The `up` of a low-rank output gate projection.
    RecurrentGateUp,
    /// The per-head decay's projection, or the `down` of a per-channel one.
    RecurrentAlpha,
    /// The `up` of a per-channel decay's projection.
    RecurrentAlphaUp,
    RecurrentBeta,
    RecurrentConvolution,
    RecurrentConvolutionBias,
    RecurrentDecay,
    RecurrentTimeBias,
    RecurrentNorm,
    RecurrentOutput,
    ShortConvInputGate,
    ShortConvValue,
    ShortConvOutputGate,
    StateSpaceProjection,
    StateSpaceSkip,
    /// The grouped norm of a state-space output (F32 in the kernels, unlike
    /// the gated delta norm).
    StateSpaceNorm,
    DenseGate,
    DenseUp,
    DenseDown,
    Router,
    RouterInputNorm,
    RouterSelectionBias,
    RouterMediaSelectionBias,
    SharedRouter,
    ExpertGate,
    ExpertUp,
    ExpertDown,
    ExpertScale,
    /// Per-expert output RMSNorm scale (`[experts, expert_hidden]`).
    ExpertOutputNorm,
    LatentDown,
    /// Optional RMSNorm applied to the routed expert sum in latent space
    /// before `LatentUp` (`LatentExperts::norm`).
    LatentNorm,
    LatentUp,
    SharedGate,
    SharedUp,
    SharedDown,
    /// Shared-expert output RMSNorm scale (`[hidden]`).
    SharedOutputNorm,
    PerLayerGate,
    PerLayerProjection,
    NGramTable,
    NGramKey,
    NGramValue,
    NGramKeyNorm,
    NGramQueryNorm,
    /// The n-gram gate's product weight (`NGramGate::Product`).
    NGramGate,
    NGramConvolutionNorm,
    NGramConvolution,
    RotaryDivisors,
    OutputNorm,
    Output,
    /// The model-defined centroid projection for clustered proposals.
    OutputCentroids,
    /// A plane of the output projection's progressive placement
    /// (`ImportTransform::Progressive`), which then replaces `Output`.
    OutputPlane(ProgressivePlane),
    /// A narrow coarse vocabulary projection derived from the target's
    /// `Output` (`ImportTransform::Shortlist`) for draft-head shortlist
    /// candidate generation.
    DraftOutput,
    HeadEmbeddingNorm,
    HeadHiddenNorm,
    HeadCombine,
    /// A draft head's projection of `[embedding ‖ hidden]` into its width
    /// (`HeadInput::Projected`).
    HeadInputProjection,
    /// A draft head's projection of its normalized output into the hidden
    /// row its next chained step conditions on (`HeadChain::Projected`).
    HeadChainProjection,
    /// A draft's projection of the concatenated target taps (or softmax mix
    /// weights for `DraftFusion::SoftmaxMix`).
    DraftFusion,
    DraftFusionNorm,
    /// Learned per-slot mask embeddings (`DraftMask::Learned`).
    DraftMaskEmbedding,
    /// Separate per-layer context K/V projections and K-norm
    /// (`DraftContextProjection`, scope `DraftSublayer`).
    DraftContextKey,
    DraftContextValue,
    DraftContextKeyNorm,
    MarkovEmbedding,
    MarkovProjection,
    /// Recurrent Markov head (`RnnMarkovHead`) projections and biases.
    MarkovRnnWeight,
    MarkovRnnBias,
    MarkovHiddenOutWeight,
    MarkovHiddenOutBias,
    ConfidenceWeight,
    ConfidenceBias,
    /// A convolved draft sublayer's convolution base `[2, kernel, hidden]`
    /// and coefficient projection (scope `DraftSublayer`).
    ConvolutionBase,
    ConvolutionProjection,
    /// DFlash2's candidate selector: hidden projection and codebooks.
    SelectorHidden,
    SelectorPredecessor,
    SelectorSuccessor,
    /// A LiLiCorr candidate corrector weight (scopes `Draft` and
    /// `CorrectorLayer`).
    Corrector(CorrectorWeight),
    /// A projector weight (scopes `Vision`, `VisionPatch`, `VisionBlock`,
    /// `VisionMerger`).
    Vision(VisionWeight),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WeightRole {
    pub scope: WeightScope,
    pub kind: WeightKind,
}

/// Numerically relevant input rules supplied by a family adapter. Token
/// coordinates themselves are part of each prepared input.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputSemantics {
    pub coordinate_axes: u8,
}

impl InputSemantics {
    pub fn validate(&self) -> Result<(), DefinitionError> {
        if self.coordinate_axes == 0 {
            return Err(DefinitionError::new(
                "model coordinates require at least one axis",
            ));
        }
        Ok(())
    }
}

pub fn checked_product(dimensions: &[u64]) -> Result<u64, DefinitionError> {
    dimensions
        .iter()
        .try_fold(1u64, |product, dimension| product.checked_mul(*dimension))
        .ok_or_else(|| DefinitionError::new("model dimensions overflow"))
}

/// How a draft head forms its input row from the target's embedding `e` of
/// the next token and a conditioning hidden row `h` (the target's normalized
/// output row, or the head's own chain feature).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HeadInput {
    /// `combine · [RMS(e)·w_e ‖ RMS(h)·w_h]`, at the target's width.
    Combine {
        embedding_norm: RmsNorm,
        hidden_norm: RmsNorm,
        /// `[hidden, 2·hidden]`.
        combine: WeightDescriptor,
    },
    /// `pre · [e·scale ‖ h]`, into the head's own width.
    Projected {
        /// `[width, 2·hidden]`.
        pre: WeightDescriptor,
        embedding_scale: EmbeddingScale,
    },
}

/// The vocabulary projection, independent of proposal candidate policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VocabularyProjection {
    /// The target's output projection.
    Target,
    /// The head's own table, `[vocabulary, width]`.
    Own { table: WeightDescriptor },
}

/// Model-defined candidate policy for a proposal distribution.
/// This never changes the target's exact readout or acceptance semantics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ProposalReadoutPolicy {
    Full,
    Clustered {
        /// `[clusters, width]` centroid projection.
        centroids: WeightDescriptor,
        /// Cluster-major permutation of every canonical vocabulary token.
        token_order: Vec<TokenId>,
        selected_clusters: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeadReadout {
    pub projection: VocabularyProjection,
    pub policy: ProposalReadoutPolicy,
}

impl HeadReadout {
    pub fn full(projection: VocabularyProjection) -> Self {
        Self {
            projection,
            policy: ProposalReadoutPolicy::Full,
        }
    }

    pub fn own_table(&self) -> Option<&WeightDescriptor> {
        match &self.projection {
            VocabularyProjection::Target => None,
            VocabularyProjection::Own { table } => Some(table),
        }
    }
}

/// The hidden row a chained step conditions on after the step before it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HeadChain {
    /// The head's normalized output.
    Output,
    /// The head's residual streams before its output normalization/mix.
    Residual,
    /// `post ·` the head's normalized output: `[hidden, width]`.
    Projected { post: WeightDescriptor },
}

/// The attention history a draft head's blocks read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HeadHistory {
    /// The head stores its own rows: every committed row enters it, and its
    /// blocks' attention owns or shares history among themselves.
    Own,
    /// The head stores nothing. Every attention source is
    /// `HistoryRows::Shared` with a source naming a sublayer of the *target*
    /// decoder, whose accepted history it reads; a draft is one row per step
    /// at the anchor's position.
    Target,
}

/// The package component a draft head's weights are stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HeadComponent {
    /// Embedded in the target artifact.
    Target,
    /// The package's separate draft component.
    Draft,
}

/// One draft head following the target decoder: it forms its input from the
/// embedding of the next token and a hidden row, runs its decoder blocks at
/// its own width and normalizes their output for its vocabulary projection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeadBlock {
    pub residual: ResidualForm,
    pub input: HeadInput,
    pub blocks: Vec<Block>,
    pub output_norm: ExitNorm,
    pub readout: HeadReadout,
    pub chain: HeadChain,
}

impl HeadBlock {
    /// The residual width of the head's blocks.
    pub fn width(&self, decoder: &Decoder) -> u64 {
        match &self.input {
            HeadInput::Combine { .. } => decoder.hidden,
            HeadInput::Projected { pre, .. } => pre.shape.first().copied().unwrap_or(0),
        }
    }
}

/// A draft head (MTP): chained blocks that read the target's embedding and a
/// hidden row and propose the tokens after the anchor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Head {
    pub blocks: Vec<HeadBlock>,
    pub history: HeadHistory,
    pub component: HeadComponent,
}

impl Head {
    /// A residual-chaining head consumes the target's residual streams; an
    /// output-chaining head consumes its normalized output feature.
    pub fn residual_conditioning(&self) -> bool {
        self.blocks
            .first()
            .is_some_and(|block| matches!(block.chain, HeadChain::Residual))
    }

    fn checked_conditioning_width(&self, decoder: &Decoder) -> Result<u64, DefinitionError> {
        if self.residual_conditioning() {
            match &decoder.residual {
                ResidualForm::Single | ResidualForm::BlockAttention { .. } => Ok(decoder.hidden),
                ResidualForm::HyperConnections(form) => decoder
                    .hidden
                    .checked_mul(form.streams)
                    .ok_or_else(|| DefinitionError::new("draft head conditioning width overflows")),
            }
        } else {
            Ok(decoder.hidden)
        }
    }

    pub fn conditioning_width(&self, decoder: &Decoder) -> u64 {
        self.checked_conditioning_width(decoder)
            .expect("validated decoder hyper-connection width fits u64")
    }
    pub fn depth(&self) -> usize {
        self.blocks.len()
    }

    pub fn validate(&self, decoder: &Decoder, coordinate_axes: u8) -> Result<(), DefinitionError> {
        if self.blocks.is_empty() {
            return Err(DefinitionError::new("draft head has no blocks"));
        }
        let combined_hidden = checked_product(&[2, decoder.hidden])?;
        let conditioning_width = self.checked_conditioning_width(decoder)?;
        let projected_input = decoder
            .hidden
            .checked_add(conditioning_width)
            .ok_or_else(|| DefinitionError::new("draft head input width overflows"))?;
        for block in &self.blocks {
            if matches!(block.chain, HeadChain::Residual) != self.residual_conditioning() {
                return Err(DefinitionError::new(
                    "head blocks must preserve their conditioning representation",
                ));
            }
            let width = block.width(decoder);
            match &block.input {
                HeadInput::Combine {
                    embedding_norm,
                    hidden_norm,
                    combine,
                } => {
                    decoder::validate_rms(embedding_norm, decoder.hidden, "draft head norm")?;
                    decoder::validate_rms(hidden_norm, conditioning_width, "draft head norm")?;
                    // `Combine` projects `[norm(e) ‖ norm(h_s)]` per stream, so
                    // `combine` is always `[hidden, 2·hidden]` even when
                    // `hidden_norm` spans multiple hyper-connection streams.
                    expect_shape(
                        combine,
                        &[decoder.hidden, combined_hidden],
                        "draft head input projection",
                    )?;
                }
                HeadInput::Projected { pre, .. } => {
                    if width == 0 {
                        return Err(DefinitionError::new("draft head has no width"));
                    }
                    expect_shape(
                        pre,
                        &[width, projected_input],
                        "draft head input projection",
                    )?;
                }
            }
            if block.blocks.is_empty() {
                return Err(DefinitionError::new("draft head has no decoder blocks"));
            }
            let context = decoder::Context {
                hidden: width,
                vocabulary: decoder.vocabulary,
                coordinate_axes,
                residual: &block.residual,
                per_layer: None,
                shared_sources: match self.history {
                    HeadHistory::Own => None,
                    HeadHistory::Target => Some(&decoder.blocks),
                },
            };
            decoder::validate_blocks(&block.blocks, &context)?;
            decoder::validate_exit_norm(&block.output_norm, &context, "draft head norm")?;
            if let Some(table) = block.readout.own_table() {
                expect_shape(
                    table,
                    &[decoder.vocabulary, width],
                    "draft head readout table",
                )?;
            }
            if let ProposalReadoutPolicy::Clustered {
                centroids,
                token_order,
                selected_clusters,
                ..
            } = &block.readout.policy
            {
                let clusters = centroids.shape.first().copied().unwrap_or(0);
                if clusters == 0
                    || *selected_clusters == 0
                    || *selected_clusters > clusters
                    || decoder.vocabulary % clusters != 0
                {
                    return Err(DefinitionError::new(
                        "invalid proposal readout cluster geometry",
                    ));
                }
                expect_shape(centroids, &[clusters, width], "proposal readout centroids")?;
                if token_order.len() as u64 != decoder.vocabulary {
                    return Err(DefinitionError::new(
                        "proposal readout ordering must cover the vocabulary",
                    ));
                }
                let mut seen = vec![false; token_order.len()];
                for token in token_order {
                    let Some(entry) = seen.get_mut(token.0 as usize) else {
                        return Err(DefinitionError::new(
                            "proposal readout ordering has a noncanonical token",
                        ));
                    };
                    if std::mem::replace(entry, true) {
                        return Err(DefinitionError::new(
                            "proposal readout ordering repeats a token",
                        ));
                    }
                }
            }
            match &block.chain {
                HeadChain::Residual
                    if block.residual != decoder.residual || width != decoder.hidden =>
                {
                    return Err(DefinitionError::new(
                        "a residual-chaining head must preserve the target's residual form",
                    ));
                }
                HeadChain::Residual => {}
                HeadChain::Output if width != decoder.hidden => {
                    return Err(DefinitionError::new(
                        "a draft head of its own width chains through a projection",
                    ));
                }
                HeadChain::Output => {}
                HeadChain::Projected { post } => {
                    expect_shape(
                        post,
                        &[decoder.hidden, width],
                        "draft head chain projection",
                    )?;
                }
            }
            if matches!(block.readout.projection, VocabularyProjection::Target)
                && width != decoder.hidden
            {
                return Err(DefinitionError::new(
                    "a draft head of its own width reads out through its own table",
                ));
            }
        }
        Ok(())
    }
}

/// A stored tensor whose `rows` (elements of a vector) a weight appends
/// (`ImportTransform::AppendRows`), under its stored grid of block scales
/// where the weight's rows are under one.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RowPart {
    pub tensor: String,
    pub rows: u64,
    pub grid: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowRange {
    pub start: u64,
    pub rows: u64,
}

/// Shared numerical description assembled by a model-family adapter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelDefinition {
    pub family: FamilyId,
    pub artifact_identity: PackageIdentity,
    pub inputs: InputSemantics,
    pub decoder: Decoder,
    pub head: Option<Head>,
    /// Boxed: three fifths of a definition's bytes, which every plan,
    /// program and assessment holding a definition by value would carry
    /// for a model without it too.
    pub vision: Option<Box<VisionDescription>>,
    /// The package's separate draft component.
    pub draft: Option<DraftDefinition>,
}

impl ModelDefinition {
    pub fn validate(&self) -> Result<(), DefinitionError> {
        if self.family.0.is_empty() {
            return Err(DefinitionError::new("model family identity is empty"));
        }
        self.inputs.validate()?;
        self.decoder.validate(self.inputs.coordinate_axes)?;
        if let Some(head) = &self.head {
            head.validate(&self.decoder, self.inputs.coordinate_axes)?;
        }
        if let Some(vision) = &self.vision {
            vision.validate()?;
            if vision.output_hidden != self.decoder.hidden {
                return Err(DefinitionError::new(
                    "image features must have the decoder's width",
                ));
            }
        }
        if let Some(draft) = &self.draft {
            draft.validate(&self.decoder, self.inputs.coordinate_axes)?;
        }
        Ok(())
    }

    /// The deferred forms (plan §9) this definition uses, in model order.
    /// An executor rejects a definition that uses any.
    pub fn deferred_forms(&self) -> Vec<DeferredForm> {
        let mut forms = Vec::new();
        self.decoder.deferred_forms(&mut forms);
        if let Some(draft) = &self.draft {
            decoder::blocks_deferred_forms(&draft.blocks, &mut forms);
        }
        if let Some(head) = &self.head {
            for block in &head.blocks {
                decoder::blocks_deferred_forms(&block.blocks, &mut forms);
            }
        }
        forms
    }
}

pub(crate) fn expect_shape(
    descriptor: &WeightDescriptor,
    expected: &[u64],
    role: &str,
) -> Result<(), DefinitionError> {
    if descriptor.shape != expected {
        return Err(DefinitionError::new(format!(
            "invalid {role} shape for {:?}",
            descriptor.name
        )));
    }
    checked_product(expected)?;
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DefinitionError(String);

impl DefinitionError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for DefinitionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl error::Error for DefinitionError {}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_artifacts::ArtifactIdentity;

    /// A `GluCap` is positive and finite at F32, and a definition's limit
    /// deserializes only as one; `GluLimit` carries either a hard clamp or a
    /// SITU tanh softcap.
    #[test]
    fn a_glu_limit_is_positive_and_finite_at_f32() {
        for invalid in [0.0, -0.0, -10.0, 1e-50, 1e39, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert!(GluLimit::new(invalid).is_err(), "{invalid} admitted");
            assert!(GluLimit::softcap(invalid, 25.0).is_err(), "{invalid} admitted");
            assert!(GluLimit::softcap(4.0, invalid).is_err(), "{invalid} admitted");
        }
        for invalid in ["0.0", "-10.0", "1e-50", "1e39"] {
            assert!(serde_json::from_str::<GluCap>(invalid).is_err(), "{invalid} deserialized");
        }
        let cap = GluCap::new(10.0).unwrap();
        assert_eq!(serde_json::to_string(&Some(cap)).unwrap(), "10.0");
        assert_eq!(serde_json::to_string(&None::<GluCap>).unwrap(), "null");
        assert_eq!(serde_json::from_str::<Option<GluCap>>("10.0").unwrap(), Some(cap));
        let limit = GluLimit::new(10.0).unwrap();
        assert_eq!((f64::from(cap), GluLimit::word(Some(limit))), (10.0, u64::from(10.0f32.to_bits())));
        assert_eq!(GluLimit::softcap_words(Some(limit)), None);
        // No limit's word is 0, the one word no clamp takes.
        assert_eq!(GluLimit::word(None), 0);

        let situ = GluLimit::softcap(4.0, 25.0).unwrap();
        assert_eq!(GluLimit::word(Some(situ)), 0);
        assert_eq!(
            GluLimit::softcap_words(Some(situ)),
            Some((u64::from(4.0f32.to_bits()), u64::from(25.0f32.to_bits())))
        );
    }

    #[test]
    fn direct_dependencies_preserve_the_family_contract_boundary() {
        let manifest = include_str!("../Cargo.toml");
        let forbidden = [
            "seismic",
            "magnitude-executor",
            "magnitude-generation",
            "magnitude-scheduler",
            "magnitude-chat",
            "magnitude-templates",
        ];
        for dependency in forbidden {
            assert!(
                !manifest.lines().any(|line| {
                    let line = line.trim_start();
                    line.starts_with(dependency) && line[dependency.len()..].starts_with([' ', '='])
                }),
                "family contracts must not depend on {dependency}"
            );
        }
    }

    fn weight(name: &str, shape: &[u64]) -> WeightDescriptor {
        WeightDescriptor::stored(name, shape)
    }

    fn rms(name: &str, width: u64) -> RmsNorm {
        RmsNorm {
            weight: weight(name, &[width]),
            epsilon: 1e-5,
        }
    }

    fn attention(name: &str, history: Vec<HistorySource>) -> Sublayer {
        Sublayer {
            input: InputNorm::Rms(rms(&format!("{name}.norm"), 4)),
            op: Operator::Attention(Box::new(Attention {
                heads: 2,
                kv_heads: 1,
                width: 2,
                query: QueryProjection::Full(weight(&format!("{name}.q"), &[4, 4])),
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::None,
                query_norm: HeadNorm::None,
                history,
                rotary: Rotary::Table {
                    pairs: vec![RotaryPair {
                        frequency: 1.0,
                        amplitude: 1.0,
                    }],
                    layout: RotaryLayout::HALF_SPLIT_LEADING,
                    divisors: None,
                    output: OutputRotary::None,
                },
                relative_bias: None,
                log_scale: None,
                scale: 0.5,
                media_rows: MediaRowAttention::Causal,
                sinks: AttentionSinks::None,
                output: OutputProjection::Full(weight(&format!("{name}.o"), &[4, 4])),
            })),
            post_conv: None,
            output: OutputForm::Residual,
        }
    }

    fn projected(name: &str, domain: TokenDomain) -> ProjectedRows {
        ProjectedRows {
            key: weight(&format!("{name}.k"), &[2, 4]),
            value: ValueSource::Projected(weight(&format!("{name}.v"), &[2, 4])),
            key_conv: None,
            value_conv: None,
            key_norm: HeadNorm::None,
            value_norm: ValueNorm::None,
            domain,
            rounding: RowRounding::None,
        }
    }

    /// One owned projected source read whole.
    fn owned(name: &str, domain: TokenDomain) -> Vec<HistorySource> {
        vec![HistorySource::visible(HistoryRows::Own(
            RowProducer::Projected(projected(name, domain)),
        ))]
    }

    /// The first source of sublayer `source`, read whole.
    fn shared(source: SublayerIndex) -> Vec<HistorySource> {
        vec![HistorySource::visible(HistoryRows::Shared { source, part: 0 })]
    }

    fn attention_of(model: &mut ModelDefinition, block: usize) -> &mut Attention {
        let Operator::Attention(attention) = &mut model.decoder.blocks[block].sublayers[0].op
        else {
            unreachable!()
        };
        attention
    }

    fn definition(sublayers: Vec<Sublayer>) -> ModelDefinition {
        ModelDefinition {
            family: FamilyId("fixture".into()),
            artifact_identity: PackageIdentity {
                target: ArtifactIdentity([0; 32]),
                projector: None,
            },
            inputs: InputSemantics { coordinate_axes: 1 },
            decoder: Decoder {
                activation_dtype: ActivationDType::BF16,
                hidden: 4,
                vocabulary: 8,
                context_limit: 16,
                residual: ResidualForm::Single,
                entry: EntryForm {
                    embedding: weight("embedding", &[8, 4]),
                    scale: EmbeddingScale::Unit,
                    norm: None,
                    per_layer: None,
                },
                blocks: sublayers
                    .into_iter()
                    .map(|sublayer| Block {
                        sublayers: vec![sublayer],
                        transition: None,
                    })
                    .collect(),
                exit: ExitForm {
                    norm: ExitNorm::Rms(rms("output_norm", 4)),
                    output: weight("embedding", &[8, 4]),
                    softcap: None,
                    unpadded_vocabulary: None,
                },
                input_basis: None,
            },
            head: None,
            vision: None,
            draft: None,
        }
    }

    #[test]
    fn operators_bind_weights_of_their_own_geometry() {
        let mut model = definition(vec![attention("a", owned("a", TokenDomain::Token))]);
        assert!(model.validate().is_ok());
        let Operator::Attention(attention) = &mut model.decoder.blocks[0].sublayers[0].op else {
            unreachable!()
        };
        attention.gate = AttentionGate::Interleaved {
            function: GateFunction::Sigmoid,
        };
        assert_eq!(
            model.validate().unwrap_err().to_string(),
            "invalid attention query shape for \"a.q\""
        );
    }

    /// DeepSeek V4.1's window attention: a low-rank query with its own norm,
    /// values that are the stored key, adjacent pairs over the trailing
    /// dimensions, the rotation undone on the output, a grouped low-rank
    /// output, sinks.
    #[test]
    fn low_rank_stored_key_trailing_adjacent_grouped_attention_validates() {
        let mut model = definition(vec![attention(
            "a",
            vec![HistorySource::visible(HistoryRows::Own(RowProducer::Projected(
                stored_key_window("a"),
            )))],
        )]);
        let Operator::Attention(attention) = &mut model.decoder.blocks[0].sublayers[0].op else {
            unreachable!()
        };
        attention.query = QueryProjection::LowRank {
            down: weight("a.q_a", &[3, 4]),
            norm: rms("a.q_a_norm", 3),
            up: weight("a.q_b", &[4, 3]),
        };
        let Rotary::Table { layout, output, .. } = &mut attention.rotary else {
            unreachable!()
        };
        *layout = RotaryLayout {
            pairs: RotaryPairing::Adjacent,
            placement: RotaryPlacement::Trailing,
        };
        *output = OutputRotary::Inverse;
        attention.sinks = AttentionSinks::Static(weight("a.sinks", &[2]));
        attention.output = OutputProjection::GroupedLowRank {
            groups: 2,
            rank: 3,
            a: weight("a.o_a", &[6, 2]),
            b: weight("a.o_b", &[4, 6]),
        };
        model.validate().unwrap();

        let invalid = |change: &dyn Fn(&mut Attention), error: &str| {
            let mut model = model.clone();
            let Operator::Attention(attention) = &mut model.decoder.blocks[0].sublayers[0].op
            else {
                unreachable!()
            };
            change(attention);
            assert_eq!(model.validate().unwrap_err().to_string(), error);
        };
        invalid(
            &|attention| {
                let HistoryRows::Own(RowProducer::Projected(rows)) =
                    &mut attention.history[0].rows
                else {
                    unreachable!()
                };
                rows.value_norm = ValueNorm::RmsUnweighted(UnweightedRms { epsilon: 1e-6 });
            },
            "stored-key values with a value norm",
        );
        invalid(
            &|attention| {
                let OutputProjection::GroupedLowRank { groups, .. } = &mut attention.output else {
                    unreachable!()
                };
                *groups = 3;
            },
            "invalid grouped attention output",
        );
        invalid(
            &|attention| {
                let QueryProjection::LowRank { up, .. } = &mut attention.query else {
                    unreachable!()
                };
                *up = weight("a.q_b", &[4, 2]);
            },
            "invalid attention query up shape for \"a.q_b\"",
        );
        // Raw-key values are unrotated: an inverse output rotary would turn
        // them away from the rows.
        invalid(
            &|attention| {
                let HistoryRows::Own(RowProducer::Projected(rows)) =
                    &mut attention.history[0].rows
                else {
                    unreachable!()
                };
                rows.value = ValueSource::RawKey;
                rows.rounding = RowRounding::None;
            },
            "an inverse output rotary over values other than the stored keys",
        );
    }

    /// GLM-5.3-Flash's NoPE multi-head latent attention, absorbed: a
    /// low-rank query of 64 heads 256 wide, each absorbed into the 512-wide
    /// latent row its layer stores once as key and value, and the grouped
    /// output whose blocks are the heads' value projections. Every other
    /// combination its absorption admits none of is refused by name.
    #[test]
    fn absorbed_latent_attention_validates_at_glm_shapes() {
        const HIDDEN: u64 = 4096;
        const HEADS: u64 = 64;
        const HEAD: u64 = 256;
        const LATENT: u64 = 512;
        let mut model = definition(vec![attention("a", Vec::new())]);
        let decoder = &mut model.decoder;
        decoder.hidden = HIDDEN;
        decoder.entry.embedding = weight("embedding", &[8, HIDDEN]);
        decoder.exit.norm = ExitNorm::Rms(rms("output_norm", HIDDEN));
        decoder.exit.output = weight("embedding", &[8, HIDDEN]);
        decoder.blocks[0].sublayers[0].input = InputNorm::Rms(rms("a.norm", HIDDEN));
        let attention = attention_of(&mut model, 0);
        *attention = Attention {
            heads: HEADS,
            kv_heads: 1,
            width: LATENT,
            query: QueryProjection::LowRank {
                down: weight("a.q_a", &[1536, HIDDEN]),
                norm: rms("a.q_a_norm", 1536),
                up: weight("a.q_b", &[HEADS * HEAD, 1536]),
            },
            query_keys: QueryKeys::Absorbed {
                weight: weight("a.k_b", &[HEADS * LATENT, HEAD]),
                width: HEAD,
            },
            gate: AttentionGate::None,
            query_norm: HeadNorm::None,
            history: vec![HistorySource::visible(HistoryRows::Own(RowProducer::Projected(
                ProjectedRows {
                    key: weight("a.kv_a", &[LATENT, HIDDEN]),
                    value: ValueSource::StoredKey,
                    key_conv: None,
                    value_conv: None,
                    key_norm: HeadNorm::Rms(rms("a.kv_a_norm", LATENT)),
                    value_norm: ValueNorm::None,
                    domain: TokenDomain::Token,
                    rounding: RowRounding::None,
                },
            )))],
            rotary: Rotary::None,
            relative_bias: None,
            log_scale: None,
            scale: (HEAD as f64).powf(-0.5),
            media_rows: MediaRowAttention::Causal,
            sinks: AttentionSinks::None,
            output: OutputProjection::GroupedLowRank {
                groups: HEADS,
                rank: HEAD,
                a: weight("a.v_b", &[HEADS * HEAD, LATENT]),
                b: weight("a.o", &[HIDDEN, HEADS * HEAD]),
            },
        };
        model.validate().unwrap();

        let invalid = |change: &dyn Fn(&mut Attention), error: &str| {
            let mut model = model.clone();
            change(attention_of(&mut model, 0));
            assert_eq!(model.validate().unwrap_err().to_string(), error);
        };
        fn rows(attention: &mut Attention) -> &mut ProjectedRows {
            let HistoryRows::Own(RowProducer::Projected(rows)) = &mut attention.history[0].rows else {
                unreachable!()
            };
            rows
        }
        // The query projection yields the heads at their own width, and
        // each absorbs through a block as wide as the latent.
        invalid(
            &|attention| {
                let QueryProjection::LowRank { up, .. } = &mut attention.query else {
                    unreachable!()
                };
                *up = weight("a.q_b", &[HEADS * LATENT, 1536]);
            },
            "invalid attention query up shape for \"a.q_b\"",
        );
        invalid(
            &|attention| {
                let QueryKeys::Absorbed { weight: keys, .. } = &mut attention.query_keys else {
                    unreachable!()
                };
                *keys = weight("a.k_b", &[HEADS * HEAD, HEAD]);
            },
            "invalid absorbed query keys shape for \"a.k_b\"",
        );
        invalid(
            &|attention| {
                attention.query_keys = QueryKeys::Absorbed {
                    weight: weight("a.k_b", &[HEADS * LATENT, 0]),
                    width: 0,
                };
            },
            "invalid absorbed query width",
        );
        invalid(
            &|attention| {
                attention.rotary = Rotary::Table {
                    pairs: vec![RotaryPair { frequency: 1.0, amplitude: 1.0 }],
                    layout: RotaryLayout::HALF_SPLIT_LEADING,
                    divisors: None,
                    output: OutputRotary::None,
                };
            },
            "absorbed query keys with a rotary",
        );
        invalid(
            &|attention| rows(attention).value = ValueSource::RawKey,
            "absorbed query keys over rows other than the layer's own stored keys",
        );
        invalid(
            &|attention| {
                rows(attention).value = ValueSource::Projected(weight("a.v", &[LATENT, HIDDEN]));
            },
            "absorbed query keys over rows other than the layer's own stored keys",
        );
        invalid(
            &|attention| {
                attention.query_norm = HeadNorm::Rms(rms("a.q_norm", LATENT));
            },
            "absorbed query keys with a query norm",
        );
        invalid(
            &|attention| {
                attention.kv_heads = 2;
                rows(attention).key = weight("a.kv_a", &[2 * LATENT, HIDDEN]);
            },
            "absorbed query keys over more than one key head",
        );
        invalid(
            &|attention| {
                attention.gate = AttentionGate::Interleaved { function: GateFunction::Sigmoid };
            },
            "absorbed query keys with an interleaved gate",
        );
    }

    #[test]
    fn shared_history_must_name_an_earlier_owning_attention_layer() {
        let source = SublayerIndex {
            block: 0,
            sublayer: 0,
        };
        let model = definition(vec![
            attention("a", owned("a", TokenDomain::Window { tokens: 4 })),
            attention("b", shared(source)),
        ]);
        assert!(model.validate().is_ok());
        let backwards = definition(vec![
            attention(
                "a",
                shared(SublayerIndex {
                    block: 1,
                    sublayer: 0,
                }),
            ),
            attention("b", owned("b", TokenDomain::Token)),
        ]);
        assert_eq!(
            backwards.validate().unwrap_err().to_string(),
            "shared attention history names no earlier attention sublayer"
        );
    }

    #[test]
    fn a_head_reading_target_history_names_target_layers_and_owns_none() {
        let target_layer = SublayerIndex {
            block: 0,
            sublayer: 0,
        };
        let head = |sources, history| Head {
            blocks: vec![HeadBlock {
                residual: ResidualForm::Single,
                input: HeadInput::Projected {
                    pre: weight("pre", &[4, 8]),
                    embedding_scale: EmbeddingScale::Unit,
                },
                blocks: vec![Block {
                    sublayers: vec![attention("h", sources)],
                    transition: None,
                }],
                output_norm: ExitNorm::Rms(rms("head_norm", 4)),
                readout: HeadReadout::full(VocabularyProjection::Own {
                    table: weight("head_table", &[8, 4]),
                }),
                chain: HeadChain::Projected {
                    post: weight("post", &[4, 4]),
                },
            }],
            history,
            component: HeadComponent::Draft,
        };
        let mut model = definition(vec![attention("a", owned("a", TokenDomain::Token))]);
        model.head = Some(head(shared(target_layer), HeadHistory::Target));
        assert!(model.validate().is_ok());
        model.head = Some(head(owned("h", TokenDomain::Token), HeadHistory::Target));
        assert_eq!(
            model.validate().unwrap_err().to_string(),
            "attention reading target history owns its own"
        );
        model.head = Some(head(
            shared(SublayerIndex {
                block: 1,
                sublayer: 0,
            }),
            HeadHistory::Target,
        ));
        assert_eq!(
            model.validate().unwrap_err().to_string(),
            "shared attention history names no target attention sublayer"
        );
        // The same source names the head's own layers when it keeps its own.
        model.head = Some(head(shared(target_layer), HeadHistory::Own));
        assert_eq!(
            model.validate().unwrap_err().to_string(),
            "shared attention history names no earlier attention sublayer"
        );
    }

    /// V4.1's window rows: the stored key, normed, rounded to E4M3 per 2.
    fn stored_key_window(name: &str) -> ProjectedRows {
        ProjectedRows {
            key: weight(&format!("{name}.kv"), &[2, 4]),
            value: ValueSource::StoredKey,
            key_conv: None,
            value_conv: None,
            key_norm: HeadNorm::Rms(rms(&format!("{name}.kv_norm"), 2)),
            value_norm: ValueNorm::None,
            domain: TokenDomain::Window { tokens: 4 },
            rounding: RowRounding::Block(BlockRounding {
                element: BlockElement::E4M3,
                block: 2,
                scale: BlockScale::Ue8m0,
                amax_floor: 1e-4,
            }),
        }
    }

    fn window_source(name: &str) -> HistorySource {
        HistorySource::visible(HistoryRows::Own(RowProducer::Projected(stored_key_window(
            name,
        ))))
    }

    /// A V4.1 Full layer: its window, then rows pooled per 2 tokens by a
    /// softmax gate and selected by its own indexer over their latents.
    fn compressing(name: &str) -> Sublayer {
        let indexer = Indexer {
            heads: 2,
            width: 2,
            query: IndexerQuery {
                input: IndexerInput::QueryRank,
                pre_norm: None,
                projection: weight(&format!("{name}.indexer.q_b"), &[4, 3]),
                norm: HeadNorm::None,
                rounding: RowRounding::None,
            },
            keys: IndexerKeys::Latent {
                projection: weight(&format!("{name}.indexer.k"), &[2, 2]),
                norm: rms(&format!("{name}.indexer.k_norm"), 2),
                rounding: RowRounding::None,
            },
            head_weights: HeadWeights::Projected(weight(&format!("{name}.indexer.w"), &[2, 4])),
            scale: 0.5,
            top: 512,
            candidates: crate::Candidates::All,
        };
        let pooled = HistorySource {
            rows: HistoryRows::Own(RowProducer::Pooled(PooledRows {
                rate: 2,
                projection: weight(&format!("{name}.compressor.kv"), &[2, 4]),
                pool: Pool::SoftmaxGated {
                    gate: weight(&format!("{name}.compressor.gate"), &[2, 4]),
                    position: None,
                },
                norm: PoolNorm::Pooled(rms(&format!("{name}.compressor.norm"), 2)),
                rounding: RowRounding::Block(BlockRounding {
                    element: BlockElement::E2M1,
                    block: 2,
                    scale: BlockScale::E4M3,
                    amax_floor: 6.0 * 2f64.powi(-9),
                }),
            })),
            reads: HistoryReads::Selected(Selection::Own(Box::new(indexer))),
        };
        low_rank_query(attention(name, vec![window_source(name), pooled]), name)
    }

    /// A V4.1 Reuse layer of block 0's pooled rows and picks.
    fn reusing(name: &str) -> Sublayer {
        let source = SublayerIndex {
            block: 0,
            sublayer: 0,
        };
        let pooled = HistorySource {
            rows: HistoryRows::Shared { source, part: 1 },
            reads: HistoryReads::Selected(Selection::Reuse { source, part: 1 }),
        };
        low_rank_query(attention(name, vec![window_source(name), pooled]), name)
    }

    fn low_rank_query(mut sublayer: Sublayer, name: &str) -> Sublayer {
        let Operator::Attention(attention) = &mut sublayer.op else {
            unreachable!()
        };
        attention.query = QueryProjection::LowRank {
            down: weight(&format!("{name}.q_a"), &[3, 4]),
            norm: rms(&format!("{name}.q_a_norm"), 3),
            up: weight(&format!("{name}.q_b"), &[4, 3]),
        };
        sublayer
    }

    #[test]
    fn compressed_full_and_reuse_layers_validate() {
        let model = definition(vec![compressing("a"), reusing("b")]);
        model.validate().unwrap();
        assert_eq!(model.deferred_forms(), []);
        let invalid = |change: &dyn Fn(&mut ModelDefinition), error: &str| {
            let mut model = model.clone();
            change(&mut model);
            assert_eq!(model.validate().unwrap_err().to_string(), error);
        };
        invalid(
            &|model| attention_of(model, 0).history.swap(0, 1),
            "a pooled first history source",
        );
        invalid(
            &|model| {
                let window = attention_of(model, 0).history[0].clone();
                attention_of(model, 0).history[1] = window;
            },
            "a projected history source after the first",
        );
        invalid(
            &|model| {
                let HistoryRows::Own(RowProducer::Pooled(rows)) =
                    &mut attention_of(model, 0).history[1].rows
                else {
                    unreachable!()
                };
                rows.rate = 1;
            },
            "attention pooled rows: pool and rate disagree",
        );
        invalid(
            &|model| {
                let HistoryRows::Own(RowProducer::Projected(rows)) =
                    &mut attention_of(model, 0).history[0].rows
                else {
                    unreachable!()
                };
                rows.value = ValueSource::RawKey;
            },
            "a rounded history row whose value is not its key",
        );
        invalid(
            &|model| {
                attention_of(model, 1).history[1].reads =
                    HistoryReads::Selected(Selection::Reuse {
                        source: SublayerIndex {
                            block: 0,
                            sublayer: 0,
                        },
                        part: 0,
                    });
            },
            "reused selection names no earlier indexer over the same rows",
        );
        invalid(
            &|model| attention_of(model, 0).query = QueryProjection::Full(weight("a.q", &[4, 4])),
            "indexer reading the query rank of a full-rank query",
        );
    }

    /// A V4.1 Reindex layer: block 0's pooled rows and index keys, its own
    /// query and head weights, restricted to block 0's candidate pool.
    fn reindexing(name: &str) -> Sublayer {
        let source = SublayerIndex {
            block: 0,
            sublayer: 0,
        };
        let mut sublayer = compressing(name);
        let Operator::Attention(attention) = &mut sublayer.op else {
            unreachable!()
        };
        let HistoryReads::Selected(Selection::Own(indexer)) = &mut attention.history[1].reads else {
            unreachable!()
        };
        indexer.keys = IndexerKeys::Shared { source, part: 1 };
        indexer.candidates = crate::Candidates::Restrict { source, part: 1 };
        attention.history[1].rows = HistoryRows::Shared { source, part: 1 };
        sublayer
    }

    fn indexer_of(model: &mut ModelDefinition, block: usize) -> &mut Indexer {
        match &mut attention_of(model, block).history[1].reads {
            HistoryReads::Selected(Selection::Own(indexer)) => indexer,
            _ => unreachable!(),
        }
    }

    #[test]
    fn identity_rows_reindex_layers_and_candidate_pools_validate() {
        let mut model = definition(vec![compressing("a"), reusing("b"), reindexing("c")]);
        // Ratio 1: the rows are the tokens' own.
        let HistoryRows::Own(RowProducer::Pooled(rows)) = &mut attention_of(&mut model, 0).history[1].rows else {
            unreachable!()
        };
        (rows.rate, rows.pool) = (1, Pool::Identity);
        // A pool of exactly the restricted top's 512 units.
        indexer_of(&mut model, 0).candidates = crate::Candidates::Produce { blocks: 8, block_units: 64 };
        model.validate().unwrap();
        let invalid = |change: &dyn Fn(&mut ModelDefinition), error: &str| {
            let mut model = model.clone();
            change(&mut model);
            assert_eq!(model.validate().unwrap_err().to_string(), error);
        };
        let earlier = SublayerIndex {
            block: 1,
            sublayer: 0,
        };
        invalid(
            &|model| indexer_of(model, 0).candidates = crate::Candidates::Produce { blocks: 4, block_units: 64 },
            "a candidate pool of 256 units is smaller than its restricted indexer's top 512",
        );
        invalid(
            &|model| indexer_of(model, 0).candidates = crate::Candidates::All,
            "a restricted indexer names no earlier candidate pool over the same rows",
        );
        invalid(
            &|model| indexer_of(model, 2).candidates = crate::Candidates::Restrict { source: earlier, part: 1 },
            "a restricted indexer names no earlier candidate pool over the same rows",
        );
        invalid(
            &|model| indexer_of(model, 2).keys = IndexerKeys::Shared { source: earlier, part: 1 },
            "shared indexer keys name no earlier indexer keeping its own over the same rows",
        );
        invalid(
            &|model| indexer_of(model, 2).candidates = crate::Candidates::Produce { blocks: 8, block_units: 64 },
            "a candidate pool is produced over its own pooled rows and keys, in blocks of units",
        );
    }

    /// A two-stream, rank-3 site over hidden 4.
    fn low_rank(name: &str, inject: bool) -> LowRankGatedSite {
        LowRankGatedSite {
            norm: rms(&format!("{name}.hc_norm"), 8),
            down: weight(&format!("{name}.hc_down"), &[3, 8]),
            up: weight(&format!("{name}.hc_up"), &[8, 3]),
            inject: inject.then(|| weight(&format!("{name}.hc_inject"), &[2, 8])),
        }
    }

    fn site(name: &str, inject: bool) -> HyperConnectionWeights {
        HyperConnectionWeights::LowRankGated(low_rank(name, inject))
    }

    fn exit(site: LowRankGatedSite) -> ExitNorm {
        ExitNorm::HyperConnectionHead(HyperConnectionExit {
            site: ExitSite::Own(site),
            norm: None,
        })
    }

    fn ngram() -> Sublayer {
        Sublayer {
            input: InputNorm::None,
            post_conv: None,
            op: Operator::NGramInput(Box::new(NGramInput {
                hash: NGramHash {
                    context: 2,
                    heads_per_order: 1,
                    multipliers: vec![3, 5, 7],
                    sizes: vec![5, 7],
                    offsets: vec![0, 5],
                    token_map: None,
                    fill: 7,
                    boundary: Some(7),
                    media: NGramMedia::Hashed,
                },
                width: 2,
                table: weight("ple.table", &[12, 2]),
                key: weight("ple.key", &[8, 4]),
                value: weight("ple.value", &[4, 4]),
                gate: NGramGate::Norms {
                    key: weight("ple.norm_key", &[8]),
                    query: weight("ple.norm_query", &[8]),
                },
                epsilon: 1e-6,
                mixing: Some(NGramConvolution {
                    norm: weight("ple.norm_conv", &[8]),
                    taps: weight("ple.conv", &[8, 4]),
                    kernel: 4,
                    dilation: 3,
                }),
            })),
            output: OutputForm::Residual,
        }
    }

    fn hyper_connected(sublayers: Vec<Sublayer>) -> ModelDefinition {
        let mut model = definition(sublayers);
        model.decoder.residual = ResidualForm::HyperConnections(HyperConnections {
            streams: 2,
            mixing: HyperConnectionMixing::LowRankGated { rank: 3 },
        });
        model.decoder.exit.norm = exit(low_rank("output", false));
        model
    }

    fn mixed(mut sublayer: Sublayer, name: &str) -> Sublayer {
        sublayer.input = InputNorm::HyperConnectionMix(HyperConnectionInput {
            site: site(name, true),
            norm: None,
        });
        sublayer.output = OutputForm::Scatter;
        sublayer
    }

    #[test]
    fn hyper_connections_with_selected_history_and_ngram_input_validate() {
        let mut selected = attention("a", owned("a", TokenDomain::Token));
        let Operator::Attention(operator) = &mut selected.op else {
            unreachable!()
        };
        // Qwen4exp's form: mean-pooled keys over blocks of 4 tokens, the two
        // best blocks.
        operator.history[0].reads = HistoryReads::Selected(Selection::Own(Box::new(Indexer {
            heads: 2,
            width: 2,
            query: IndexerQuery {
                input: IndexerInput::Hidden,
                pre_norm: None,
                projection: weight("a.indexer.q", &[4, 4]),
                norm: HeadNorm::Rms(rms("a.indexer.q_norm", 2)),
                rounding: RowRounding::None,
            },
            keys: IndexerKeys::Pooled(PooledRows {
                rate: 4,
                projection: weight("a.indexer.k", &[2, 4]),
                pool: Pool::Mean,
                norm: PoolNorm::Pooled(rms("a.indexer.k_norm", 2)),
                rounding: RowRounding::None,
            }),
            head_weights: HeadWeights::Uniform,
            scale: 2f64.powf(-0.5),
            top: 2,
            candidates: crate::Candidates::All,
        })));
        let model = hyper_connected(vec![ngram(), mixed(selected, "a")]);
        model.validate().unwrap();
        assert_eq!(model.deferred_forms(), []);
    }

    /// GLM-5.3-Flash's indexer keys: each token's key LayerNorm-ed with a
    /// bias before pooling, pooled per 4 tokens by a softmax gate with a
    /// per-place term. A bias, or a per-place term, of another shape is
    /// refused.
    #[test]
    fn pooled_keys_normed_per_token_and_gated_by_place_validate() {
        let model = |bias: &[u64], position: &[u64]| {
            let mut selected = attention("a", owned("a", TokenDomain::Token));
            let Operator::Attention(operator) = &mut selected.op else {
                unreachable!()
            };
            operator.history[0].reads = HistoryReads::Selected(Selection::Own(Box::new(Indexer {
                heads: 2,
                width: 2,
                query: IndexerQuery {
                    input: IndexerInput::Hidden,
                    pre_norm: None,
                    projection: weight("a.indexer.q", &[4, 4]),
                    norm: HeadNorm::None,
                    rounding: RowRounding::None,
                },
                keys: IndexerKeys::Pooled(PooledRows {
                    rate: 4,
                    projection: weight("a.indexer.k", &[2, 4]),
                    pool: Pool::SoftmaxGated {
                        gate: weight("a.indexer.gate", &[2, 4]),
                        position: Some(weight("a.indexer.ape", position)),
                    },
                    norm: PoolNorm::Token {
                        norm: LayerNorm {
                            weight: weight("a.indexer.k_norm", &[2]),
                            epsilon: 1e-6,
                        },
                        bias: weight("a.indexer.k_norm_bias", bias),
                    },
                    rounding: RowRounding::None,
                }),
                head_weights: HeadWeights::Projected(weight("a.indexer.w", &[2, 4])),
                scale: 0.5,
                top: 2,
                candidates: crate::Candidates::All,
            })));
            hyper_connected(vec![mixed(selected, "a")])
        };
        model(&[2], &[4, 2]).validate().unwrap();
        assert!(model(&[4], &[4, 2]).validate().is_err());
        assert!(model(&[2], &[2, 2]).validate().is_err());
    }

    #[test]
    fn sublayers_must_match_the_residual_form() {
        let plain = attention("a", owned("a", TokenDomain::Token));
        let rejects = |model: ModelDefinition| model.validate().unwrap_err().to_string();
        assert_eq!(
            rejects(hyper_connected(vec![plain.clone()])),
            "attention sublayer disagrees with the residual form"
        );
        assert_eq!(
            rejects(definition(vec![mixed(plain.clone(), "a")])),
            "attention sublayer disagrees with the residual form"
        );
        assert_eq!(
            rejects(definition(vec![ngram()])),
            "n-gram input sublayer disagrees with the residual form"
        );
        let mut exit_injects = hyper_connected(vec![mixed(plain, "a")]);
        exit_injects.decoder.exit.norm = exit(low_rank("output", true));
        assert_eq!(rejects(exit_injects), "decoder output norm injects into no stream");
    }

    /// Two streams over hidden 4 under single-pass Sinkhorn mixing from the
    /// previous site's pre, exiting by the last site's: each sublayer's site
    /// forms (2 + 2)·2 = 8 mixes of the 8 stream values.
    fn sinkhorn(sublayers: Vec<Sublayer>) -> ModelDefinition {
        sinkhorn_of(sublayers, SinkhornInput::PreviousSite, ExitSite::PreviousSite)
    }

    /// [`sinkhorn`] with each site mixing by `input`'s pre, exiting at `site`.
    fn sinkhorn_of(sublayers: Vec<Sublayer>, input: SinkhornInput, site: ExitSite) -> ModelDefinition {
        let mut model = definition(sublayers);
        model.decoder.residual = ResidualForm::HyperConnections(HyperConnections {
            streams: 2,
            mixing: HyperConnectionMixing::Sinkhorn {
                iterations: 20,
                epsilon: 1e-6,
                norm_epsilon: 1e-20,
                input,
            },
        });
        model.decoder.exit.norm = ExitNorm::HyperConnectionHead(HyperConnectionExit {
            site,
            norm: Some(rms("output_norm", 4)),
        });
        model
    }

    fn sinkhorn_site(name: &str, mixes: u64, scales: u64) -> HyperConnectionWeights {
        HyperConnectionWeights::Sinkhorn(SinkhornSite {
            function: weight(&format!("{name}.hc_fn"), &[mixes, 8]),
            base: weight(&format!("{name}.hc_base"), &[mixes]),
            scale: weight(&format!("{name}.hc_scale"), &[scales]),
        })
    }

    fn sinkhorn_mixed(mut sublayer: Sublayer, name: &str) -> Sublayer {
        sublayer.input = InputNorm::HyperConnectionMix(HyperConnectionInput {
            site: sinkhorn_site(name, 8, 3),
            norm: Some(rms(&format!("{name}.norm"), 4)),
        });
        sublayer.output = OutputForm::Scatter;
        sublayer
    }

    #[test]
    fn single_pass_sinkhorn_sites_validate_against_their_mixing() {
        let plain = attention("a", owned("a", TokenDomain::Token));
        let rejects = |model: ModelDefinition| model.validate().unwrap_err().to_string();
        let model = sinkhorn(vec![sinkhorn_mixed(plain.clone(), "a")]);
        model.validate().unwrap();
        assert_eq!(model.deferred_forms(), []);
        // Only Sinkhorn mixing has a previous site's pre at the exit.
        let mut previous = hyper_connected(vec![mixed(plain.clone(), "a")]);
        previous.decoder.exit.norm = model.decoder.exit.norm.clone();
        assert_eq!(
            rejects(previous),
            "decoder output norm reads the previous site's coefficients without Sinkhorn mixing that carries them"
        );
        // Sites mixing by their own pre carry none to the exit, which
        // takes the streams' mean; a mean exit is valid under any mixing.
        let own = |site| sinkhorn_of(vec![sinkhorn_mixed(plain.clone(), "a")], SinkhornInput::OwnSite, site);
        own(ExitSite::Mean).validate().unwrap();
        assert_eq!(
            rejects(own(ExitSite::PreviousSite)),
            "decoder output norm reads the previous site's coefficients without Sinkhorn mixing that carries them"
        );
        sinkhorn_of(vec![sinkhorn_mixed(plain.clone(), "a")], SinkhornInput::PreviousSite, ExitSite::Mean)
            .validate()
            .unwrap();
        let mut low_rank_mean = hyper_connected(vec![mixed(plain.clone(), "a")]);
        low_rank_mean.decoder.exit.norm = own(ExitSite::Mean).decoder.exit.norm;
        low_rank_mean.validate().unwrap();
        // A low-rank site under Sinkhorn mixing, and the reverse.
        assert_eq!(
            rejects(sinkhorn(vec![mixed(plain.clone(), "a")])),
            "sublayer input norm's site disagrees with the decoder's hyper-connection mixing"
        );
        assert_eq!(
            rejects(hyper_connected(vec![sinkhorn_mixed(plain.clone(), "a")])),
            "sublayer input norm's site disagrees with the decoder's hyper-connection mixing"
        );
        // A sublayer's site forms (2 + S)·S mixes.
        let mut short = sinkhorn_mixed(plain, "a");
        let InputNorm::HyperConnectionMix(input) = &mut short.input else {
            unreachable!()
        };
        input.site = sinkhorn_site("a", 2, 1);
        assert!(sinkhorn(vec![short]).validate().is_err());
    }

    #[test]
    fn ngram_products_must_be_exact() {
        let mut sublayer = ngram();
        let Operator::NGramInput(input) = &mut sublayer.op else {
            unreachable!()
        };
        input.hash.multipliers[2] = u64::MAX / 4;
        assert_eq!(
            hyper_connected(vec![sublayer])
                .validate()
                .unwrap_err()
                .to_string(),
            "invalid n-gram input geometry"
        );
    }

    /// The reference's vectorized rule (`references/families/qwen4exp.py`
    /// `ngram_rows`, mlx's `ngram_ids`): the sequence after its `context`
    /// previous tokens (reset tokens before the sequence), each shift valid
    /// while the position's segment since the latest reset strictly before
    /// it reaches back that far.
    fn reference_rows(hash: &NGramHash, tokens: &[u64]) -> Vec<u64> {
        let previous = vec![hash.fill; hash.context as usize];
        reference_rows_after(hash, &previous, tokens)
    }

    fn reference_rows_after(hash: &NGramHash, previous: &[u64], tokens: &[u64]) -> Vec<u64> {
        let context = hash.context as usize;
        assert_eq!(previous.len(), context);
        let history = previous.iter().chain(tokens).copied().collect::<Vec<_>>();
        let mut rows = Vec::new();
        for at in context..history.len() {
            let previous = history[..at]
                .iter()
                .rposition(|token| Some(*token) == hash.boundary)
                .map_or(-1, |index| index as i64);
            let in_segment = at as i64 - (previous + 1);
            let shifted = (0..=context)
                .map(|shift| match in_segment >= shift as i64 {
                    true => history[at - shift],
                    false => hash.fill,
                })
                .collect::<Vec<_>>();
            for order in 2..=context + 1 {
                let mixed = (1..order).fold(shifted[0] * hash.multipliers[0], |mixed, distance| {
                    mixed ^ (shifted[distance] * hash.multipliers[distance])
                });
                let first = (order - 2) * hash.heads_per_order as usize;
                for head in first..first + hash.heads_per_order as usize {
                    rows.push(mixed % hash.sizes[head] + hash.offsets[head]);
                }
            }
        }
        rows
    }

    #[test]
    fn ngram_rows_follow_the_reference_across_chunks() {
        let hash = NGramHash {
            context: 2,
            heads_per_order: 2,
            multipliers: vec![1_000_003, 999_983, 1_000_033],
            sizes: vec![101, 103, 107, 109],
            offsets: vec![0, 101, 204, 311],
            token_map: None,
            fill: 7,
            boundary: Some(7),
            media: NGramMedia::Hashed,
        };
        // Resets at the start, adjacent and mid-sequence.
        let mut state = 11u64;
        let tokens = (0..64)
            .map(|index| match index {
                0 | 9 | 10 | 33 => 7,
                _ => {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (state >> 33) % 50
                }
            })
            .collect::<Vec<_>>();
        let whole = hash.rows(&[], &tokens);
        assert_eq!(whole, reference_rows(&hash, &tokens));
        // Chunked: each chunk reads the tokens before it.
        for split in [1, 2, 9, 10, 11, 34, 63] {
            let mut chunked = hash.rows(&[], &tokens[..split]);
            chunked.extend(hash.rows(&tokens[..split], &tokens[split..]));
            assert_eq!(chunked, whole, "split at {split}");
        }
    }

    /// mlx's `ngram_ids` cases (`test_integer_planner_matches_library_eos_and_batch`):
    /// every third token the reset, after a previous context that holds a
    /// reset and a token, at lengths 1, 2, 19 and 512; multipliers of the
    /// released size (just under `i64::MAX / vocabulary`).
    #[test]
    fn ngram_rows_follow_the_reference_after_a_previous_context() {
        let hash = NGramHash {
            context: 2,
            heads_per_order: 8,
            multipliers: vec![
                (i64::MAX as u64 / 248_320) | 1,
                (i64::MAX as u64 / 248_320 / 3) | 1,
                (i64::MAX as u64 / 248_320 / 7) | 1,
            ],
            sizes: (0..16).map(|head| 20_000_003 + 2 * head).collect(),
            offsets: (0..16).map(|head| head * 20_000_040).collect(),
            token_map: None,
            fill: 2,
            boundary: Some(2),
            media: NGramMedia::Hashed,
        };
        for length in [1usize, 2, 19, 512] {
            let mut state = length as u64;
            let tokens = (0..length)
                .map(|index| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    match index % 3 {
                        0 => 2,
                        _ => (state >> 33) % 100,
                    }
                })
                .collect::<Vec<_>>();
            for previous in [[2, 7], [8, 2]] {
                assert_eq!(
                    hash.rows(&previous, &tokens),
                    reference_rows_after(&hash, &previous, &tokens),
                    "length {length}, previous {previous:?}"
                );
            }
        }
    }

    /// DeepSeek V4.1's rule, over compressed token ids: every token hashes as its mapped id, a
    /// predecessor before the sequence reads the fill, and no token cuts.
    #[test]
    fn mapped_rows_read_the_fill_before_the_sequence_and_never_cut() {
        let map = (0..40u32).map(|token| (token * 7) % 13).collect::<Vec<_>>();
        let hash = NGramHash {
            context: 3,
            heads_per_order: 2,
            multipliers: vec![1_000_003, 999_983, 1_000_033, 1_000_037],
            sizes: (0..6).map(|head| 101 + 2 * head).collect(),
            offsets: (0..6).map(|head| head * 120).collect(),
            token_map: Some(map.iter().copied().collect()),
            fill: 2,
            boundary: None,
            media: NGramMedia::Hashed,
        };
        let mut state = 5u64;
        let tokens = (0..40)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                (state >> 33) % 40
            })
            .collect::<Vec<_>>();
        let compressed = tokens.iter().map(|token| u64::from(map[*token as usize]));
        let shifted = std::iter::repeat_n(hash.fill, 3).chain(compressed).collect::<Vec<_>>();
        let mut expected = Vec::new();
        for at in 3..shifted.len() {
            for order in 2..=4 {
                let mixed = (0..order).fold(0, |mixed, distance| {
                    mixed ^ shifted[at - distance] * hash.multipliers[distance]
                });
                for head in (order - 2) * 2..(order - 1) * 2 {
                    expected.push(hash.offsets[head] + mixed % hash.sizes[head]);
                }
            }
        }
        let whole = hash.rows(&[], &tokens);
        assert_eq!(whole, expected);
        for split in [1, 2, 3, 4, 17] {
            let mut chunked = hash.rows(&[], &tokens[..split]);
            chunked.extend(hash.rows(&tokens[..split], &tokens[split..]));
            assert_eq!(chunked, whole, "split at {split}");
        }
    }

    /// A map covers the decoder's vocabulary, and the fill and every
    /// product are of its hashed ids.
    #[test]
    fn a_token_map_bounds_the_hashed_ids() {
        let model = |edit: &dyn Fn(&mut NGramInput)| {
            let mut sublayer = ngram();
            let Operator::NGramInput(input) = &mut sublayer.op else {
                unreachable!()
            };
            edit(input);
            hyper_connected(vec![sublayer]).validate()
        };
        let vocabulary = definition(vec![]).decoder.vocabulary as usize;
        let mapped = |input: &mut NGramInput| {
            input.hash.token_map = Some(vec![3; vocabulary].into());
            input.hash.boundary = None;
            input.hash.fill = 3;
        };
        model(&mapped).unwrap();
        for (label, edit) in [
            ("short map", &(|input: &mut NGramInput| {
                mapped(input);
                input.hash.token_map = Some(vec![3; vocabulary - 1].into());
            }) as &dyn Fn(&mut NGramInput)),
            ("fill past the hashed ids", &|input| {
                mapped(input);
                input.hash.fill = 4;
            }),
            ("inexact products", &|input| {
                mapped(input);
                input.hash.multipliers[1] = u64::MAX / 3;
            }),
        ] {
            assert!(model(edit).is_err(), "{label}");
        }
        // Without a convolution, under one product weight.
        model(&|input| {
            input.mixing = None;
            input.gate = NGramGate::Product(weight("ple.gate", &[8]));
        })
        .unwrap();
    }

    #[test]
    fn import_transforms_derive_the_logical_shape() {
        let split = WeightDescriptor {
            name: "in_proj".into(),
            shape: vec![4, 8],
            transforms: vec![
                ImportTransform::Rows(RowRange { start: 4, rows: 4 }),
                ImportTransform::PermuteRows {
                    order: vec![0, 2, 1, 3],
                },
            ],
        };
        assert_eq!(split.transformed_shape(&[12, 8]).unwrap(), [4, 8]);
        assert!(split.transformed_shape(&[6, 8]).is_err());
        let not_bijective = WeightDescriptor {
            transforms: vec![ImportTransform::PermuteRows { order: vec![0, 0] }],
            ..split
        };
        assert!(not_bijective.transformed_shape(&[4, 8]).is_err());
        let flattened = WeightDescriptor {
            name: "ssm_norm".into(),
            shape: vec![8],
            transforms: vec![ImportTransform::Flatten],
        };
        assert_eq!(flattened.transformed_shape(&[2, 4]).unwrap(), [8]);
        let scaled = WeightDescriptor {
            name: "experts".into(),
            shape: vec![2, 4, 8],
            transforms: vec![ImportTransform::ScaleByTensor {
                tensor: "experts.scale".into(),
                activations: ScaledActivations::Rounded,
            }],
        };
        assert_eq!(scaled.transformed_shape(&[2, 4, 8]).unwrap(), [2, 4, 8]);
    }

    /// Appended parts add their rows to the stored tensor's, read as it is:
    /// first, or after its grid with a grid of their own of whole tile
    /// rows; never twice the same tensor, nor after another transform.
    #[test]
    fn appended_rows_add_whole_parts_read_as_the_tensor_is() {
        let part = |tensor: &str, rows, grid: Option<&str>| RowPart {
            tensor: tensor.into(),
            rows,
            grid: grid.map(Into::into),
        };
        let append = |parts| ImportTransform::AppendRows { parts };
        let descriptor = |transforms| WeightDescriptor {
            name: "attn_q.weight".into(),
            shape: vec![],
            transforms,
        };
        let grid = || ImportTransform::ScaleBlocks {
            tensor: "attn_q.scale".into(),
            tile: [128, 128],
            codes: ScaleCodes::F32,
            activations: ScaledActivations::Rounded,
        };
        let qkv = descriptor(vec![
            grid(),
            append(vec![
                part("attn_k.weight", 256, Some("attn_k.scale")),
                part("attn_v.weight", 128, Some("attn_v.scale")),
            ]),
        ]);
        assert_eq!(qkv.transformed_shape(&[256, 512]).unwrap(), [640, 512]);
        // GLM's convolution planes, stored [1, channels, 1, taps].
        let conv = descriptor(vec![
            ImportTransform::MergeLeadingAxes,
            append(vec![part("conv_k", 8192, None), part("conv_v", 8192, None)]),
        ]);
        assert_eq!(conv.transformed_shape(&[1, 8192, 1, 4]).unwrap(), [24_576, 4]);
        let vector = descriptor(vec![append(vec![part("b", 3, None)])]);
        assert_eq!(vector.transformed_shape(&[5]).unwrap(), [8]);
        for refused in [
            // A part without the grid the tensor is read under, or one with
            // a grid the tensor has not.
            descriptor(vec![grid(), append(vec![part("attn_k.weight", 256, None)])]),
            descriptor(vec![append(vec![part("attn_k.weight", 256, Some("attn_k.scale"))])]),
            // Rows not whole tiles; no rows; no parts.
            descriptor(vec![grid(), append(vec![part("attn_k.weight", 64, Some("attn_k.scale"))])]),
            descriptor(vec![append(vec![part("attn_k.weight", 0, None)])]),
            descriptor(vec![append(vec![])]),
            // The tensor itself, a part twice, a grid that is a part.
            descriptor(vec![append(vec![part("attn_q.weight", 256, None)])]),
            descriptor(vec![append(vec![part("k", 256, None), part("k", 256, None)])]),
            descriptor(vec![grid(), append(vec![part("attn_k.weight", 256, Some("attn_q.scale"))])]),
            // After another transform.
            descriptor(vec![ImportTransform::Rows(RowRange { start: 0, rows: 128 }), append(vec![part("k", 128, None)])]),
        ] {
            assert!(refused.transformed_shape(&[256, 512]).is_err(), "{:?}", refused.transforms);
        }
        // A stack takes none.
        assert!(descriptor(vec![append(vec![part("k", 2, None)])]).transformed_shape(&[2, 4, 8]).is_err());
    }

    /// A grid gives a tile only when it divides the matrix into power-of-two
    /// tiles: a partial last tile (300 rows in tiles of 32, 10 grid rows)
    /// or a non-power-of-two inferred tile (192 rows in tiles of 128, 2 grid
    /// rows, inferred 96) is refused rather than misread.
    #[test]
    fn a_scale_grid_tiles_only_by_exact_powers_of_two() {
        assert_eq!(ImportTransform::grid_tile(&[64, 256], &[2, 8]), Some([32, 32]));
        assert_eq!(ImportTransform::grid_tile(&[64, 256], &[64, 8]), Some([1, 32]));
        assert_eq!(ImportTransform::grid_tile(&[64, 256], &[1, 2]), Some([64, 128]));
        assert_eq!(ImportTransform::grid_tile(&[64, 256], &[2]), Some([64, 128]));
        for (shape, grid) in [
            ([300, 4096], [10, 128]),
            ([192, 256], [2, 8]),
            ([8, 64], [3, 2]),
            ([64, 256], [0, 8]),
        ] {
            assert_eq!(ImportTransform::grid_tile(&shape, &grid), None, "{shape:?} {grid:?}");
        }
        assert_eq!(ImportTransform::grid_tile(&[64, 256, 1], &[2, 8]), None);
        // A stack's grid tiles every matrix alike, over the same matrices.
        assert_eq!(ImportTransform::grid_tile(&[3, 64, 256], &[3, 2, 8]), Some([32, 32]));
        assert_eq!(ImportTransform::grid_tile(&[3, 64, 256], &[2, 2, 8]), None);
        assert_eq!(ImportTransform::grid_tile(&[3, 64, 256], &[2, 8]), None);
        assert_eq!(ImportTransform::grid_tile(&[2, 3, 64, 256], &[2, 3, 2, 8]), None);
        let tiled = |tile| WeightDescriptor {
            name: "w".into(),
            shape: vec![64, 256],
            transforms: vec![ImportTransform::ScaleBlocks {
                tensor: "w.scale".into(),
                tile,
                codes: ScaleCodes::Ue8m0,
                activations: ScaledActivations::Rounded,
            }],
        };
        assert_eq!(tiled([32, 32]).transformed_shape(&[64, 256]).unwrap(), [64, 256]);
        assert!(tiled([16, 48]).transformed_shape(&[64, 256]).is_err());
        assert!(tiled([0, 32]).transformed_shape(&[64, 256]).is_err());
        assert_eq!(tiled([32, 32]).transformed_shape(&[3, 64, 256]).unwrap(), [3, 64, 256]);
        assert!(tiled([32, 32]).transformed_shape(&[2, 3, 64, 256]).is_err());
    }

    /// A stack of matrices reads as one matrix of all their rows, a matrix
    /// as itself; a vector has no rows to merge.
    #[test]
    fn merged_leading_axes_read_a_stack_as_one_matrix() {
        let merged = WeightDescriptor {
            name: "attn_k_b.weight".into(),
            shape: vec![],
            transforms: vec![ImportTransform::MergeLeadingAxes],
        };
        assert_eq!(merged.transformed_shape(&[64, 512, 256]).unwrap(), [64 * 512, 256]);
        assert_eq!(merged.transformed_shape(&[2, 3, 4, 5]).unwrap(), [24, 5]);
        assert_eq!(merged.transformed_shape(&[4, 5]).unwrap(), [4, 5]);
        assert!(merged.transformed_shape(&[8]).is_err());
    }

    /// An I8 grid holds UE8M0 bytes and an F32 grid F32 scales; a grid of
    /// any other type holds no codes.
    #[test]
    fn scale_codes_are_named_by_their_stored_type() {
        use magnitude_artifacts::gguf::Encoding;
        for encoding in Encoding::ALL {
            let codes = match encoding {
                Encoding::I8 => Some(ScaleCodes::Ue8m0),
                Encoding::F32 => Some(ScaleCodes::F32),
                _ => None,
            };
            assert_eq!(ScaleCodes::of_stored(encoding), codes, "{encoding:?}");
        }
    }

    #[test]
    fn head_validate_checks_conditioning_width_overflow_and_projected_input_width() {
        let model = hyper_connected(vec![mixed(
            attention("a", owned("a", TokenDomain::Token)),
            "a",
        )]);
        let residual_head = |pre_columns| Head {
            blocks: vec![HeadBlock {
                residual: model.decoder.residual.clone(),
                input: HeadInput::Projected {
                    pre: weight("pre", &[4, pre_columns]),
                    embedding_scale: EmbeddingScale::Unit,
                },
                blocks: vec![Block {
                    sublayers: vec![mixed(
                        attention("h", owned("h", TokenDomain::Token)),
                        "h",
                    )],
                    transition: None,
                }],
                output_norm: exit(low_rank("head_out", false)),
                readout: HeadReadout::full(VocabularyProjection::Target),
                chain: HeadChain::Residual,
            }],
            history: HeadHistory::Own,
            component: HeadComponent::Target,
        };
        // Under 2-stream hyper-connections (hidden = 4, conditioning_width = 8),
        // `Projected::pre` must accept `hidden + conditioning_width = 12`, not `2 * hidden = 8`.
        assert!(residual_head(8).validate(&model.decoder, 1).is_err());
        assert!(residual_head(12).validate(&model.decoder, 1).is_ok());

        // Overflow in `decoder.hidden * form.streams` is rejected cleanly instead of panicking.
        let mut overflowing = model.decoder.clone();
        overflowing.hidden = u64::MAX / 2;
        overflowing.residual = ResidualForm::HyperConnections(HyperConnections {
            streams: 4,
            mixing: HyperConnectionMixing::LowRankGated { rank: 3 },
        });
        assert_eq!(
            residual_head(12)
                .validate(&overflowing, 1)
                .unwrap_err()
                .to_string(),
            "draft head conditioning width overflows"
        );
    }

    #[test]
    fn parallel_attention_branches_validate_shared_sources_and_output_rotary() {
        let parallel_branch = |sublayer: Sublayer| Branch {
            input: sublayer.input,
            op: sublayer.op,
            output: BranchOutput::Plain,
        };
        let parallel = |branches: Vec<Branch>| Sublayer {
            input: InputNorm::None,
            op: Operator::Parallel(branches),
            post_conv: None,
            output: OutputForm::Residual,
        };

        // Valid: a parallel branch sharing an earlier top-level attention layer.
        let earlier = SublayerIndex {
            block: 0,
            sublayer: 0,
        };
        let valid = definition(vec![
            attention("a", owned("a", TokenDomain::Token)),
            parallel(vec![
                parallel_branch(attention("b0", shared(earlier))),
                parallel_branch(attention("b1", owned("b1", TokenDomain::Token))),
            ]),
        ]);
        assert!(valid.validate().is_ok());

        // Invalid: a parallel branch with a backwards/non-existent shared source.
        let bad_shared = definition(vec![parallel(vec![
            parallel_branch(attention(
                "b0",
                shared(SublayerIndex {
                    block: 1,
                    sublayer: 0,
                }),
            )),
            parallel_branch(attention("b1", owned("b1", TokenDomain::Token))),
        ])]);
        assert_eq!(
            bad_shared.validate().unwrap_err().to_string(),
            "shared attention history names no earlier attention sublayer"
        );

        // Invalid: a parallel branch using `OutputRotary::Inverse` over non-StoredKey values.
        let mut inverse_branch = attention("b0", owned("b0", TokenDomain::Token));
        if let Operator::Attention(layer) = &mut inverse_branch.op {
            layer.rotary = Rotary::Table {
                pairs: vec![RotaryPair {
                    frequency: 1.0,
                    amplitude: 1.0,
                }],
                layout: RotaryLayout::HALF_SPLIT_LEADING,
                divisors: None,
                output: OutputRotary::Inverse,
            };
        }
        let bad_rotary = definition(vec![parallel(vec![
            parallel_branch(inverse_branch),
            parallel_branch(attention("b1", owned("b1", TokenDomain::Token))),
        ])]);
        assert_eq!(
            bad_rotary.validate().unwrap_err().to_string(),
            "an inverse output rotary over values other than the stored keys"
        );
    }

    #[test]
    fn block_attention_looped_inkling2_and_dspark_rnn_hidden_validate() {
        const HIDDEN: u64 = 8;
        const VOCAB: u64 = 16;
        const UNPADDED: u64 = 14;
        const HEADS: u64 = 2;
        const KV_HEADS: u64 = 1;
        const WIDTH: u64 = 4;
        const D_REL: u64 = 2;
        const EXTENT: u64 = 8;
        const RANK: u64 = 4;

        let cross_msg = |name: &str| {
            Box::new(CrossPassMessage {
                query: weight(&format!("{name}.q"), &[HIDDEN]),
                controller: MessageController {
                    rank: RANK,
                    down: weight(&format!("{name}.down"), &[RANK, 2 * HIDDEN]),
                    gain: weight(&format!("{name}.gain"), &[HIDDEN, RANK]),
                    forget: weight(&format!("{name}.forget"), &[HIDDEN, RANK]),
                },
            })
        };

        let short_conv = |name: &str, channels: u64, dynamic: Option<u64>| CausalShortConv {
            kernel_size: 4,
            weight: weight(&format!("{name}.conv"), &[channels, 4]),
            dynamic: dynamic.map(|heads| DynamicConvTap {
                proj: weight(&format!("{name}.dyn"), &[heads * 4, HIDDEN]),
                heads,
            }),
            residual_scale: if dynamic.is_some() {
                1.0 / 3.0
            } else {
                1.0 / 5.0_f64.sqrt()
            },
        };

        let make_attn = |name: &str,
                         queries: BlockAttentionQueries,
                         cross_pass: CrossPassInput,
                         global: bool,
                         commit: bool| Sublayer {
            input: InputNorm::BlockAttention(BlockAttentionInput {
                queries,
                cross_pass,
                norm: if global {
                    BlockAttentionNorm::SplitQkv {
                        query: rms(&format!("{name}.q_norm"), HIDDEN),
                        key: rms(&format!("{name}.k_norm"), HIDDEN),
                        value: rms(&format!("{name}.v_norm"), HIDDEN),
                    }
                } else {
                    BlockAttentionNorm::Shared(rms(&format!("{name}.attn_norm"), HIDDEN))
                },
            }),
            op: Operator::Attention(Box::new(Attention {
                heads: HEADS,
                kv_heads: KV_HEADS,
                width: WIDTH,
                query: QueryProjection::Full(weight(&format!("{name}.q"), &[HEADS * WIDTH, HIDDEN])),
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::Separate {
                    weight: weight(&format!("{name}.gate"), &[HEADS * WIDTH, HIDDEN]),
                    function: GateFunction::Sigmoid,
                    granularity: GateGranularity::Element,
                },
                query_norm: HeadNorm::L2Clip {
                    threshold: 22.627417,
                    epsilon: 1e-6,
                    scale: Some(weight(&format!("{name}.q_clip"), &[HEADS, WIDTH])),
                },
                history: vec![HistorySource::visible(HistoryRows::Own(
                    RowProducer::Projected(ProjectedRows {
                        key: weight(&format!("{name}.k"), &[KV_HEADS * WIDTH, HIDDEN]),
                        value: ValueSource::Projected(weight(
                            &format!("{name}.v"),
                            &[KV_HEADS * WIDTH, HIDDEN],
                        )),
                        key_conv: Some(short_conv(
                            &format!("{name}.k_sconv"),
                            KV_HEADS * WIDTH,
                            global.then_some(KV_HEADS),
                        )),
                        value_conv: Some(short_conv(
                            &format!("{name}.v_sconv"),
                            KV_HEADS * WIDTH,
                            global.then_some(KV_HEADS),
                        )),
                        key_norm: HeadNorm::L2Clip {
                            threshold: 22.627417,
                            epsilon: 1e-6,
                            scale: None,
                        },
                        value_norm: ValueNorm::RmsUnweighted(UnweightedRms { epsilon: 1e-6 }),
                        domain: if global {
                            TokenDomain::Token
                        } else {
                            TokenDomain::Window { tokens: 8 }
                        },
                        rounding: RowRounding::None,
                    }),
                ))],
                rotary: Rotary::None,
                relative_bias: Some(RelativeBias {
                    d_rel: D_REL,
                    extent: EXTENT,
                    query_proj: weight(&format!("{name}.r"), &[HEADS * D_REL, HIDDEN]),
                    rel_clip: HeadNorm::L2Clip {
                        threshold: 8.0,
                        epsilon: 1e-6,
                        scale: Some(weight(&format!("{name}.r_clip"), &[HEADS, D_REL])),
                    },
                    bias_proj: weight(&format!("{name}.rel_proj"), &[EXTENT, D_REL]),
                }),
                log_scale: global.then_some(LogScale {
                    floor: 8192,
                    alpha: 0.1,
                }),
                scale: 1.0 / (WIDTH as f64).sqrt(),
                media_rows: MediaRowAttention::Causal,
                sinks: AttentionSinks::Dynamic(weight(&format!("{name}.sink"), &[HEADS, HIDDEN])),
                output: OutputProjection::Full(weight(
                    &format!("{name}.o"),
                    &[HIDDEN, HEADS * WIDTH],
                )),
            })),
            post_conv: Some(short_conv(&format!("{name}.attn_sconv"), HIDDEN, None)),
            output: if commit {
                OutputForm::BlockCommit
            } else {
                OutputForm::Residual
            },
        };

        let make_moe = |name: &str, cross_pass: CrossPassInput| Sublayer {
            input: InputNorm::BlockAttention(BlockAttentionInput {
                queries: BlockAttentionQueries::Single(weight(
                    &format!("{name}.mlp_q"),
                    &[HIDDEN],
                )),
                cross_pass,
                norm: BlockAttentionNorm::Shared(rms(&format!("{name}.mlp_norm"), HIDDEN)),
            }),
            op: Operator::RoutedFfn(Box::new(RoutedFfn {
                experts: 4,
                selected: 2,
                intermediate: 4,
                router: Router {
                    weight: weight(&format!("{name}.router"), &[4, HIDDEN]),
                    input: RouterInput::Operator,
                    score: ScoreFunction::Sigmoid,
                    selection: ExpertSelection::TopK {
                        bias: Some(weight(&format!("{name}.bias"), &[4])),
                        bias_space: RouterBiasSpace::Score,
                    },
                    media_bias: None,
                    normalization: RouteNormalization::SumPlusEpsilon(1e-20),
                    scale: 8.0,
                },
                expert_up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: Some(GluLimit::softcap(4.0, 25.0).unwrap()),
                    gate: weight(&format!("{name}.gate"), &[4, 4, HIDDEN]),
                    up: weight(&format!("{name}.up"), &[4, 4, HIDDEN]),
                },
                expert_down: weight(&format!("{name}.down"), &[4, HIDDEN, 4]),
                expert_scale: None,
                expert_output_norm: None,
                input_basis: None,
                latent: None,
                shared: None,
                routed_input: None,
            })),
            post_conv: Some(short_conv(&format!("{name}.mlp_sconv"), HIDDEN, None)),
            output: OutputForm::Residual,
        };

        let mut model = ModelDefinition {
            family: FamilyId("inkling2".into()),
            artifact_identity: PackageIdentity {
                target: ArtifactIdentity([0; 32]),
                projector: None,
            },
            inputs: InputSemantics { coordinate_axes: 1 },
            decoder: Decoder {
                activation_dtype: ActivationDType::BF16,
                hidden: HIDDEN,
                vocabulary: VOCAB,
                context_limit: 64,
                residual: ResidualForm::BlockAttention {
                    block_size: 2,
                    normalize_values: true,
                    norm_epsilon: 1e-6,
                },
                entry: EntryForm {
                    embedding: weight("embed", &[VOCAB, HIDDEN]),
                    scale: EmbeddingScale::Unit,
                    norm: Some(EntryNorm::Rms {
                        norm: rms("token_embd_norm", HIDDEN),
                        text_only: true,
                    }),
                    per_layer: None,
                },
                blocks: vec![
                    // Block 0: prelude local layer (Partial query, BlockCommit).
                    Block {
                        transition: None,
                        sublayers: vec![
                            make_attn("b0", BlockAttentionQueries::Partial, CrossPassInput::None, false, true),
                            make_moe("b0", CrossPassInput::None),
                        ],
                    },
                    // Block 1: core pass 0 (SnapshotPrelude, global SplitQkv).
                    Block {
                        transition: Some(BlockTransition::SnapshotPrelude),
                        sublayers: vec![
                            make_attn(
                                "b1",
                                BlockAttentionQueries::SplitQkv {
                                    query: weight("b1.q_res", &[HIDDEN]),
                                    key: weight("b1.k_res", &[HIDDEN]),
                                    value: weight("b1.v_res", &[HIDDEN]),
                                },
                                CrossPassInput::None,
                                true,
                                false,
                            ),
                            make_moe("b1", CrossPassInput::None),
                        ],
                    },
                    // Block 2: core pass 1 (ResetToPreludeAndBank, local Single + SplitQkv cross-pass).
                    Block {
                        transition: Some(BlockTransition::ResetToPreludeAndBank),
                        sublayers: vec![
                            make_attn(
                                "b2",
                                BlockAttentionQueries::Single(weight("b2.res", &[HIDDEN])),
                                CrossPassInput::SplitQkv {
                                    query: cross_msg("b2.xq"),
                                    key: cross_msg("b2.xk"),
                                    value: cross_msg("b2.xv"),
                                },
                                false,
                                true,
                            ),
                            make_moe("b2", CrossPassInput::Single(cross_msg("b2.xmlp"))),
                        ],
                    },
                ],
                exit: ExitForm {
                    norm: ExitNorm::BlockAttention {
                        query: weight("out_q", &[HIDDEN]),
                        norm: rms("out_norm", HIDDEN),
                    },
                    output: weight("lm_head", &[VOCAB, HIDDEN]),
                    softcap: Some(30.0),
                    unpadded_vocabulary: Some(UNPADDED),
                },
                input_basis: None,
            },
            head: None,
            vision: None,
            draft: None,
        };
        assert_eq!(model.decoder.active_vocabulary(), UNPADDED);
        model.validate().unwrap();

        // Attach an Inkling 2 DSpark (`rnn_hidden`) draft model.
        let draft_attn = Sublayer {
            input: InputNorm::Rms(rms("d0.attn_norm", HIDDEN)),
            op: Operator::Attention(Box::new(Attention {
                heads: HEADS,
                kv_heads: KV_HEADS,
                width: WIDTH,
                query: QueryProjection::Full(weight("d0.q", &[HEADS * WIDTH, HIDDEN])),
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::None,
                query_norm: HeadNorm::Rms(rms("d0.qn", WIDTH)),
                history: vec![HistorySource::visible(HistoryRows::Own(
                    RowProducer::Projected(ProjectedRows {
                        key: weight("d0.k", &[KV_HEADS * WIDTH, HIDDEN]),
                        value: ValueSource::Projected(weight("d0.v", &[KV_HEADS * WIDTH, HIDDEN])),
                        key_conv: None,
                        value_conv: None,
                        key_norm: HeadNorm::Rms(rms("d0.kn", WIDTH)),
                        value_norm: ValueNorm::None,
                        domain: TokenDomain::Token,
                        rounding: RowRounding::None,
                    }),
                ))],
                rotary: Rotary::None,
                relative_bias: None,
                log_scale: None,
                scale: 1.0 / (WIDTH as f64).sqrt(),
                media_rows: MediaRowAttention::Causal,
                sinks: AttentionSinks::None,
                output: OutputProjection::Full(weight("d0.o", &[HIDDEN, HEADS * WIDTH])),
            })),
            post_conv: None,
            output: OutputForm::Residual,
        };
        model.draft = Some(DraftDefinition {
            residual: ResidualForm::Single,
            method: DraftMethod::DSpark {
                markov: MarkovHead::RnnHidden(RnnMarkovHead {
                    rank: RANK,
                    embedding: weight("markov_w1", &[VOCAB, RANK]),
                    rnn_proj: Affine {
                        weight: weight("rnn_proj.w", &[3 * RANK, 2 * RANK + 2 * HIDDEN]),
                        bias: weight("rnn_proj.b", &[3 * RANK]),
                    },
                    hidden_out: Affine {
                        weight: weight("hidden_out.w", &[HIDDEN, RANK]),
                        bias: weight("hidden_out.b", &[HIDDEN]),
                    },
                }),
                confidence: None,
            },
            taps: vec![
                TapPoint::Sublayer(SublayerIndex {
                    block: 1,
                    sublayer: 0,
                }),
                TapPoint::Exit,
            ],
            fusion: DraftFusion::SoftmaxMix {
                weights: weight("fuse_weight", &[2, 2]), // 1 draft layer + 1 f_rnn, 2 taps
                norms: vec![
                    rms("d0.dflare_norm", HIDDEN),
                    rms("rnn.dflare_norm", HIDDEN),
                ],
            },
            embedding: DraftEmbedding::Target,
            output: None,
            embedding_scale: 1.0,
            blocks: vec![Block {
                sublayers: vec![draft_attn],
                transition: None,
            }],
            block_attention: vec![BlockAttention::Bidirectional],
            context_projections: Some(vec![DraftContextProjection {
                key: weight("d0.k_ctx", &[KV_HEADS * WIDTH, HIDDEN]),
                value: weight("d0.v_ctx", &[KV_HEADS * WIDTH, HIDDEN]),
                key_norm: HeadNorm::Rms(rms("d0.k_norm_ctx", WIDTH)),
            }]),
            convolutions: None,
            output_norm: rms("d.out_norm", HIDDEN),
            logit_softcap: Some(30.0),
            block_size: 4,
            mask: DraftMask::Learned(weight("mask_embd", &[HIDDEN])),
            layout: BlockLayout::AnchorFirst,
            input_basis: None,
        });
        model.validate().unwrap();

        // Reject ResetToPreludeAndBank before SnapshotPrelude.
        let mut bad_transition = model.clone();
        bad_transition.decoder.blocks[0].transition = Some(BlockTransition::ResetToPreludeAndBank);
        assert_eq!(
            bad_transition.validate().unwrap_err().to_string(),
            "reset-to-prelude transition without an earlier prelude snapshot"
        );

        // Reject cross-pass input before bank is populated.
        let mut bad_cross = model.clone();
        bad_cross.decoder.blocks[2].transition = None;
        assert_eq!(
            bad_cross.validate().unwrap_err().to_string(),
            "cross-pass message input without an earlier reset-to-prelude bank transition"
        );

        // Reject unpadded_vocabulary > vocabulary.
        let mut bad_vocab = model.clone();
        bad_vocab.decoder.exit.unpadded_vocabulary = Some(VOCAB + 1);
        assert_eq!(
            bad_vocab.validate().unwrap_err().to_string(),
            "invalid unpadded vocabulary size"
        );

        // Reject SITU softcap with non-SiLU activation.
        let mut bad_situ = model.clone();
        if let Operator::RoutedFfn(routed) = &mut bad_situ.decoder.blocks[0].sublayers[1].op {
            if let FeedForwardUp::Gated { activation, .. } = &mut routed.expert_up {
                *activation = ActivationFunction::GeluTanh;
            }
        }
        assert_eq!(
            bad_situ.validate().unwrap_err().to_string(),
            "softcapped gated expansion requires SiLU activation"
        );
    }
}
