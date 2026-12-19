//! The vision tower as a program of vision operators (model-family plan
//! §3.11).
//!
//! A projector description becomes one ordered list of operator invocations,
//! each naming its kernel specialization (entry, element bindings, static
//! dimensions), its weights by role and its operands by the invocations that
//! produce them. Planning admits the projector and derives this program once;
//! preparation specializes each distinct kernel of it; the graph builder
//! enqueues it. Forms the vision entries do not run are refused here with a
//! typed plan error.

use crate::error::PlanError;
use magnitude_family_contracts::{
    CellGridPadding, CellReduction, LinearPart, NormPart, VisionActivation, VisionAttentionScale,
    VisionAttentionSpan, VisionBlock, VisionDescription, VisionFeedForward,
    VisionGatedConvolution, VisionGridLayout, VisionLinear, VisionLinearSite, VisionNorm,
    VisionNormSite, VisionOperator, VisionStem, VisionUp, VisionWeight, WeightKind, WeightRole,
    WeightScope,
};
use crate::programs::graph::facts::Numbers;
use seismic::Element;

/// The entries a vision program invokes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VisionEntry {
    PatchStem,
    Norm,
    Linear,
    Clamp,
    Attention,
    GatedConvolution,
    Pool,
    Position,
    /// The decoder's sandwich-norm tail (`post_norm_residual`).
    PostNormResidual,
    /// F32 residual add (`stream_join` with `SN = 1, IN = 0`), used after
    /// LayerScale (`ls1` / `ls2`).
    ResidualAdd,
    /// Assemble framed F32 feature rows from projected cells and learned
    /// boundary vectors (`vision_frame`).
    Frame,
}

/// One specialization of a vision entry: its element bindings and the static
/// dimensions a backend may specialize on.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VisionKernel {
    pub entry: VisionEntry,
    pub elements: Vec<(&'static str, Element)>,
    pub statics: Vec<(&'static str, u64)>,
}

impl VisionKernel {
    /// The static dimension `name`, where the kernel fixes it.
    pub fn dimension(&self, name: &str) -> Option<u64> {
        self.statics
            .iter()
            .find(|(bound, _)| *bound == name)
            .map(|(_, value)| *value)
    }
}

/// How many rows an operand has: one per tower row (the image's patches,
/// after the stem's register rows), or one per merged cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VisionRows {
    Patches,
    Cells,
}

/// The tower's rows of one image: its register rows and patches, and its
/// merged cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionGeometry {
    /// Patch rows per merged cell.
    pub cell_rows: u64,
    /// Register rows the tower holds ahead of each image's patch rows.
    pub registers: u64,
}

impl VisionGeometry {
    /// The rows of `rows` an image of `cells` merged cells has.
    pub fn rows(&self, rows: VisionRows, cells: u64) -> u64 {
        match rows {
            VisionRows::Patches => cells * self.cell_rows + self.registers,
            VisionRows::Cells => cells,
        }
    }
}

/// One invocation of a projecting vision entry: the rows it projects and
/// the matrices it projects them through, in operand order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionProjection {
    pub rows: VisionRows,
    pub weights: Vec<WeightRole>,
}

/// A value of the tower: a graph input, or the result of an earlier
/// invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VisionValue {
    /// The prepared patch rows, `[M, frames · C · P · P]` F32, after the
    /// register rows' zero pixels.
    Pixels,
    Result(usize),
    /// The patch rows of an earlier tower result: its rows after the
    /// stem's register rows.
    PatchRows(usize),
}

/// The bounds a linear's output is clamped to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LinearBounds {
    /// Stored `[1]` F32 weights (a clippable linear's).
    Stored { minimum: WeightRole, maximum: WeightRole },
    /// Constants of the description, F32 bits (a gated feed-forward's limit).
    Fixed { minimum: u32, maximum: u32 },
}

/// What a linear does with its projection before optional output clamping:
/// stores it directly, adds a residual row, multiplies by a gate row, or
/// applies an activation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LinearTail<V = VisionValue> {
    #[default]
    Plain,
    Residual(V),
    Gate(V),
    Activated(VisionActivation),
}

impl<V> LinearTail<V> {
    pub fn map<U>(self, f: impl FnOnce(V) -> U) -> LinearTail<U> {
        match self {
            Self::Plain => LinearTail::Plain,
            Self::Residual(v) => LinearTail::Residual(f(v)),
            Self::Gate(v) => LinearTail::Gate(f(v)),
            Self::Activated(act) => LinearTail::Activated(act),
        }
    }

    pub fn try_map<U>(self, f: impl FnOnce(V) -> Option<U>) -> Option<LinearTail<U>> {
        Some(match self {
            Self::Plain => LinearTail::Plain,
            Self::Residual(v) => LinearTail::Residual(f(v)?),
            Self::Gate(v) => LinearTail::Gate(f(v)?),
            Self::Activated(act) => LinearTail::Activated(act),
        })
    }
}

/// The kind of normalization a vision norm performs and the weights it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VisionNormKind {
    /// Centered layer norm: always weighted and biased.
    Layer {
        weight: WeightRole,
        bias: WeightRole,
    },
    /// Root-mean-square norm: optionally weighted, never biased.
    Rms {
        weight: Option<WeightRole>,
    },
    /// Identity pass-through: gathers/concatenates and casts F32 rows to `Y`
    /// without normalization (used when a vision merger concatenates cells with
    /// neither a tower post-norm nor a projection norm, e.g. Inkling 2).
    Identity,
}

impl VisionNormKind {
    pub fn weight(self) -> Option<WeightRole> {
        match self {
            Self::Layer { weight, .. } => Some(weight),
            Self::Rms { weight } => weight,
            Self::Identity => None,
        }
    }

    pub fn bias(self) -> Option<WeightRole> {
        match self {
            Self::Layer { bias, .. } => Some(bias),
            Self::Rms { .. } | Self::Identity => None,
        }
    }

    pub fn centered(self) -> bool {
        matches!(self, Self::Layer { .. })
    }

    /// `vision_norm`'s `centered` scalar argument: `1` for LayerNorm, `0` for
    /// RMSNorm, `-1` for identity cast/concatenation pass-through.
    pub fn centered_code(self) -> i32 {
        match self {
            Self::Layer { .. } => 1,
            Self::Rms { .. } => 0,
            Self::Identity => -1,
        }
    }
}

/// The operands of one invocation. Absent optional weights bind an empty
/// F32 constant of the argument's shape. Its real scalar arguments are `R`s
/// ([`Numbers`] over them): the model's floats in a program, their indexes
/// in a graph's trace key, recorded arguments in its builder.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum VisionOperands<R = f32> {
    PatchStem {
        frame: WeightRole,
        next_frame: Option<WeightRole>,
        bias: Option<WeightRole>,
        table: Option<WeightRole>,
    },
    Norm {
        source: VisionValue,
        /// The rows of the source (and of the result's cells).
        rows: VisionRows,
        kind: VisionNormKind,
        /// The result gathers the source rows through the merge order input.
        gathered: bool,
        epsilon: R,
        interleave: bool,
        /// The activation applied to the normalized row.
        activation: Option<VisionActivation>,
    },
    Linear {
        x: VisionValue,
        rows: VisionRows,
        weight: WeightRole,
        bias: Option<WeightRole>,
        tail: LinearTail,
        /// Output clamp bounds.
        bounds: Option<LinearBounds>,
    },
    Clamp {
        x: VisionValue,
        rows: VisionRows,
        minimum: WeightRole,
        maximum: WeightRole,
    },
    Attention {
        query: VisionValue,
        key: VisionValue,
        value: VisionValue,
        query_norm: Option<WeightRole>,
        key_norm: Option<WeightRole>,
        value_norm: bool,
        span: VisionAttentionSpan,
        log_base: R,
        epsilon: R,
        unit_scale: bool,
    },
    /// `A(A(conv(value)) * gate)` over the image's patch grid.
    GatedConvolution {
        value: VisionValue,
        gate: VisionValue,
        kernel: WeightRole,
    },
    Pool {
        source: VisionValue,
        rows: VisionRows,
        standard: Option<(Option<WeightRole>, WeightRole)>,
        weight: R,
        scale: R,
    },
    Position {
        source: VisionValue,
        table: WeightRole,
    },
    /// The stem's register rows: the `vision_position` blend of the register
    /// table into the leading rows (whose zero pixels the stem turned into
    /// zero rows), one table row each with coefficient one.
    Registers {
        source: VisionValue,
        table: WeightRole,
    },
    PostNormResidual {
        residual: VisionValue,
        projected: VisionValue,
        norm: WeightRole,
        epsilon: R,
    },
    ResidualAdd {
        residual: VisionValue,
        branch: VisionValue,
    },
    /// Assemble framed F32 feature rows from projected cells and optional
    /// learned start / row-end / end vectors (`vision_frame`).
    Frame {
        cells: VisionValue,
        start: Option<WeightRole>,
        row_end: Option<WeightRole>,
        end: Option<WeightRole>,
    },
}

impl<R> Numbers<R> for VisionOperands<R> {
    type Of<E> = VisionOperands<E>;
    fn map<E>(self, f: &mut impl FnMut(R) -> E) -> VisionOperands<E> {
        match self {
            Self::PatchStem { frame, next_frame, bias, table } => {
                VisionOperands::PatchStem { frame, next_frame, bias, table }
            }
            Self::Norm { source, rows, kind, gathered, epsilon, interleave, activation } => {
                VisionOperands::Norm {
                    source,
                    rows,
                    kind,
                    gathered,
                    epsilon: f(epsilon),
                    interleave,
                    activation,
                }
            }
            Self::Linear { x, rows, weight, bias, tail, bounds } => {
                VisionOperands::Linear { x, rows, weight, bias, tail, bounds }
            }
            Self::Clamp { x, rows, minimum, maximum } => VisionOperands::Clamp { x, rows, minimum, maximum },
            Self::Attention {
                query,
                key,
                value,
                query_norm,
                key_norm,
                value_norm,
                span,
                log_base,
                epsilon,
                unit_scale,
            } => {
                let log_base = f(log_base);
                VisionOperands::Attention {
                    query,
                    key,
                    value,
                    query_norm,
                    key_norm,
                    value_norm,
                    span,
                    log_base,
                    epsilon: f(epsilon),
                    unit_scale,
                }
            }
            Self::GatedConvolution { value, gate, kernel } => VisionOperands::GatedConvolution { value, gate, kernel },
            Self::Pool { source, rows, standard, weight, scale } => {
                let weight = f(weight);
                VisionOperands::Pool { source, rows, standard, weight, scale: f(scale) }
            }
            Self::Position { source, table } => VisionOperands::Position { source, table },
            Self::Registers { source, table } => VisionOperands::Registers { source, table },
            Self::PostNormResidual { residual, projected, norm, epsilon } => {
                VisionOperands::PostNormResidual { residual, projected, norm, epsilon: f(epsilon) }
            }
            Self::ResidualAdd { residual, branch } => {
                VisionOperands::ResidualAdd { residual, branch }
            }
            Self::Frame { cells, start, row_end, end } => {
                VisionOperands::Frame { cells, start, row_end, end }
            }
        }
    }
}

impl<R> VisionOperands<R> {
    /// The weights the invocation reads, in operand order.
    pub fn weights(&self) -> Vec<WeightRole> {
        match self {
            Self::PatchStem { frame, next_frame, bias, table } => {
                std::iter::once(*frame).chain(*next_frame).chain(*bias).chain(*table).collect()
            }
            Self::Norm { kind, .. } => kind.weight().into_iter().chain(kind.bias()).collect(),
            Self::Linear { weight, bias, bounds, .. } => std::iter::once(*weight)
                .chain(*bias)
                .chain(bounds.iter().flat_map(|bounds| match *bounds {
                    LinearBounds::Stored { minimum, maximum } => vec![minimum, maximum],
                    LinearBounds::Fixed { .. } => Vec::new(),
                }))
                .collect(),
            Self::Clamp { minimum, maximum, .. } => vec![*minimum, *maximum],
            Self::Attention { query_norm, key_norm, .. } => {
                query_norm.iter().chain(key_norm).copied().collect()
            }
            Self::GatedConvolution { kernel, .. } => vec![*kernel],
            Self::Pool { standard, .. } => standard
                .iter()
                .flat_map(|&(bias, scale)| bias.into_iter().chain(std::iter::once(scale)))
                .collect(),
            Self::Position { table, .. } | Self::Registers { table, .. } => vec![*table],
            Self::PostNormResidual { norm, .. } => vec![*norm],
            Self::ResidualAdd { .. } => Vec::new(),
            Self::Frame { start, row_end, end, .. } => {
                start.iter().chain(row_end).chain(end).copied().collect()
            }
        }
    }

    /// What the invocation projects: the patch stem's patch rows through
    /// its frames, a linear's rows through its weight; none for another
    /// entry.
    pub fn projection(&self) -> Option<VisionProjection> {
        match self {
            Self::PatchStem { frame, next_frame, .. } => Some(VisionProjection {
                rows: VisionRows::Patches,
                weights: std::iter::once(*frame).chain(*next_frame).collect(),
            }),
            Self::Linear { rows, weight, .. } => Some(VisionProjection {
                rows: *rows,
                weights: vec![*weight],
            }),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct VisionOp {
    pub kernel: VisionKernel,
    /// Width of the result's rows (per patch or per cell).
    pub width: u64,
    pub operands: VisionOperands,
}

/// A projector's tower in operator order. The last invocation's result is
/// the image features.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionProgram {
    pub ops: Vec<VisionOp>,
    /// Patch rows per merged cell.
    pub cell_rows: u64,
    /// Register rows the tower holds ahead of each image's patch rows.
    pub registers: u64,
    /// The width of one prepared patch row.
    pub pixel_width: u64,
    /// Whether the graph reads rotary coordinates, window spans, the merge
    /// order, and the feature framing layout.
    pub coordinates: bool,
    pub windows: bool,
    pub gathered_merger: bool,
    pub grid_layout: VisionGridLayout,
    /// The kernel side of the tower's gated convolutions, whose neighbour
    /// table the graph reads.
    pub convolution: Option<u64>,
}

impl VisionProgram {
    /// The distinct kernels of the program, in first-use order.
    pub fn kernels(&self) -> Vec<&VisionKernel> {
        let mut kernels: Vec<&VisionKernel> = Vec::new();
        for op in &self.ops {
            if !kernels.contains(&&op.kernel) {
                kernels.push(&op.kernel);
            }
        }
        kernels
    }
}

fn unsupported(what: &'static str) -> PlanError {
    PlanError::Unsupported(what)
}

fn role(scope: WeightScope, weight: VisionWeight) -> WeightRole {
    WeightRole {
        scope,
        kind: WeightKind::Vision(weight),
    }
}

fn block_scope(index: usize) -> Result<WeightScope, PlanError> {
    Ok(WeightScope::VisionBlock(u32::try_from(index).map_err(
        |_| PlanError::Arithmetic("vision block index exceeds u32"),
    )?))
}

/// What a linear does with its projection: its tail operation and the bounds
/// of a feed-forward's limit.
#[derive(Clone, Copy, Default)]
struct Epilogue {
    tail: LinearTail,
    limit: Option<LinearBounds>,
}

struct Builder<'a> {
    element: &'a dyn Fn(WeightRole) -> Result<Element, PlanError>,
    activation: Element,
    ops: Vec<VisionOp>,
}

impl Builder<'_> {
    fn push(
        &mut self,
        entry: VisionEntry,
        elements: Vec<(&'static str, Element)>,
        statics: Vec<(&'static str, u64)>,
        width: u64,
        operands: VisionOperands,
    ) -> VisionValue {
        self.ops.push(VisionOp {
            kernel: VisionKernel {
                entry,
                elements,
                statics,
            },
            width,
            operands,
        });
        VisionValue::Result(self.ops.len() - 1)
    }

    fn element(&self, role: Option<WeightRole>) -> Result<Element, PlanError> {
        role.map_or(Ok(Element::f32()), |role| (self.element)(role))
    }

    /// A norm of `source` (`cells` rows of `members` rows of `width`),
    /// published to `output`.
    #[allow(clippy::too_many_arguments)]
    fn norm(
        &mut self,
        source: VisionValue,
        rows: VisionRows,
        members: u64,
        width: u64,
        norm: &VisionNorm,
        scope: WeightScope,
        site: VisionNormSite,
        output: Element,
        gathered: bool,
        interleave: bool,
        activation: Option<VisionActivation>,
    ) -> Result<VisionValue, PlanError> {
        let part = |part| role(scope, VisionWeight::Norm { site, part });
        let kind = match norm {
            VisionNorm::Layer { .. } => VisionNormKind::Layer {
                weight: part(NormPart::Weight),
                bias: part(NormPart::Bias),
            },
            VisionNorm::Rms { weight, .. } => VisionNormKind::Rms {
                weight: weight.as_ref().map(|_| part(NormPart::Weight)),
            },
        };
        let elements = vec![
            ("NWE", self.element(kind.weight())?),
            ("NBE", self.element(kind.bias())?),
            ("Y", output),
        ];
        let statics = vec![
            ("G", members),
            ("H", width),
            ("NW", u64::from(kind.weight().is_some())),
            ("NB", u64::from(kind.bias().is_some())),
            ("NO", u64::from(gathered)),
        ];
        Ok(self.push(
            VisionEntry::Norm,
            elements,
            statics,
            members * width,
            VisionOperands::Norm {
                source,
                rows,
                kind,
                gathered,
                epsilon: norm.epsilon() as f32,
                interleave,
                activation,
            },
        ))
    }

    /// Gather/concatenate `members` F32 rows of width `width` and cast directly
    /// to `output` without normalization.
    #[allow(clippy::too_many_arguments)]
    fn identity_cast(
        &mut self,
        source: VisionValue,
        rows: VisionRows,
        members: u64,
        width: u64,
        output: Element,
        gathered: bool,
        interleave: bool,
    ) -> Result<VisionValue, PlanError> {
        let elements = vec![
            ("NWE", self.element(None)?),
            ("NBE", self.element(None)?),
            ("Y", output),
        ];
        let statics = vec![
            ("G", members),
            ("H", width),
            ("NW", 0),
            ("NB", 0),
            ("NO", u64::from(gathered)),
        ];
        Ok(self.push(
            VisionEntry::Norm,
            elements,
            statics,
            members * width,
            VisionOperands::Norm {
                source,
                rows,
                kind: VisionNormKind::Identity,
                gathered,
                epsilon: 0.0,
                interleave,
                activation: None,
            },
        ))
    }

    /// `linear` over `x` (`inputs` wide), its input clamped first when it
    /// is clippable, then its `epilogue`.
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &mut self,
        x: VisionValue,
        rows: VisionRows,
        inputs: u64,
        linear: &VisionLinear,
        scope: WeightScope,
        site: VisionLinearSite,
        output: Element,
        epilogue: Epilogue,
    ) -> Result<VisionValue, PlanError> {
        let Epilogue { tail, limit } = epilogue;
        let part = |part| role(scope, VisionWeight::Linear { site, part });
        let x = match &linear.clamp {
            None => x,
            Some(_) => {
                let (minimum, maximum) = (
                    part(LinearPart::InputMinimum),
                    part(LinearPart::InputMaximum),
                );
                let elements = vec![("A", self.activation)];
                self.push(
                    VisionEntry::Clamp,
                    elements,
                    Vec::new(),
                    inputs,
                    VisionOperands::Clamp {
                        x,
                        rows,
                        minimum,
                        maximum,
                    },
                )
            }
        };
        let weight = part(LinearPart::Weight);
        let bias = linear.bias.as_ref().map(|_| part(LinearPart::Bias));
        let bounds = match (&linear.clamp, limit) {
            (None, limit) => limit,
            (Some(_), None) => Some(LinearBounds::Stored {
                minimum: part(LinearPart::OutputMinimum),
                maximum: part(LinearPart::OutputMaximum),
            }),
            (Some(_), Some(_)) => {
                return Err(unsupported("a clippable vision linear under a feed-forward limit"));
            }
        };
        let outputs = linear.outputs();
        let elements = vec![
            ("A", self.activation),
            ("W", self.element(Some(weight))?),
            ("B", self.element(bias)?),
            ("Y", output),
        ];
        let statics = vec![
            ("N", outputs),
            ("K", inputs),
            ("NB", u64::from(bias.is_some())),
            ("NR", u64::from(matches!(tail, LinearTail::Residual(_)))),
            ("NG", u64::from(matches!(tail, LinearTail::Gate(_)))),
            ("NC", u64::from(bounds.is_some())),
        ];
        Ok(self.push(
            VisionEntry::Linear,
            elements,
            statics,
            outputs,
            VisionOperands::Linear {
                x,
                rows,
                weight,
                bias,
                tail,
                bounds,
            },
        ))
    }

    /// `x + post_norm(projected)`: a sandwich post-norm (a weighted RMS).
    fn post_norm(
        &mut self,
        residual: VisionValue,
        projected: VisionValue,
        width: u64,
        norm: &VisionNorm,
        scope: WeightScope,
        site: VisionNormSite,
    ) -> Result<VisionValue, PlanError> {
        let VisionNorm::Rms {
            weight: Some(_),
            epsilon,
        } = norm
        else {
            return Err(unsupported("vision post-norm other than a weighted RMS"));
        };
        let norm_role = role(
            scope,
            VisionWeight::Norm {
                site,
                part: NormPart::Weight,
            },
        );
        let elements = vec![("NW", self.element(Some(norm_role))?)];
        Ok(self.push(
            VisionEntry::PostNormResidual,
            elements,
            Vec::new(),
            width,
            VisionOperands::PostNormResidual {
                residual,
                projected,
                norm: norm_role,
                epsilon: *epsilon as f32,
            },
        ))
    }

    /// `residual + gamma ⊙ projected` (LayerScale residual add in F32).
    fn layer_scale_residual(
        &mut self,
        residual: VisionValue,
        projected: VisionValue,
        width: u64,
        gamma: WeightRole,
    ) -> Result<VisionValue, PlanError> {
        let elements = vec![("SB", Element::f32()), ("SS", self.element(Some(gamma))?)];
        let statics = vec![("G", 1), ("H", width), ("NS", 1)];
        let scaled = self.push(
            VisionEntry::Pool,
            elements,
            statics,
            width,
            VisionOperands::Pool {
                source: projected,
                rows: VisionRows::Patches,
                standard: Some((None, gamma)),
                weight: 1.0,
                scale: 1.0,
            },
        );
        Ok(self.push(
            VisionEntry::ResidualAdd,
            Vec::new(),
            vec![("H", width), ("SN", 1), ("IN", 0)],
            width,
            VisionOperands::ResidualAdd {
                residual,
                branch: scaled,
            },
        ))
    }

    /// `C ⊙ conv(B ⊙ X)` of `normalized`: the gated input published by the
    /// value projection's gate epilogue, the output gate, then the
    /// convolution.
    fn gated_convolution(
        &mut self,
        normalized: VisionValue,
        hidden: u64,
        convolution: &VisionGatedConvolution,
        scope: WeightScope,
    ) -> Result<VisionValue, PlanError> {
        let (a, patches) = (self.activation, VisionRows::Patches);
        let input_gate = self.linear(
            normalized,
            patches,
            hidden,
            &convolution.input_gate,
            scope,
            VisionLinearSite::ConvolutionInputGate,
            a,
            Epilogue::default(),
        )?;
        let value = self.linear(
            normalized,
            patches,
            hidden,
            &convolution.value,
            scope,
            VisionLinearSite::ConvolutionValue,
            a,
            Epilogue { tail: LinearTail::Gate(input_gate), limit: None },
        )?;
        let gate = self.linear(
            normalized,
            patches,
            hidden,
            &convolution.output_gate,
            scope,
            VisionLinearSite::ConvolutionOutputGate,
            a,
            Epilogue::default(),
        )?;
        let kernel = role(scope, VisionWeight::ConvolutionKernel);
        let side = convolution.side();
        let elements = vec![("A", a), ("KE", self.element(Some(kernel))?)];
        let statics = vec![("H", hidden), ("T", side * side)];
        Ok(self.push(
            VisionEntry::GatedConvolution,
            elements,
            statics,
            hidden,
            VisionOperands::GatedConvolution {
                value,
                gate,
                kernel,
            },
        ))
    }

    /// The activated up half of `feedforward` over `x` (`width` wide): the
    /// up projection's rows, or a gated one's, whose gate projection
    /// publishes its activation for the up projection to multiply by.
    fn feed_forward_up(
        &mut self,
        x: VisionValue,
        rows: VisionRows,
        width: u64,
        feedforward: &VisionFeedForward,
        scope: WeightScope,
    ) -> Result<VisionValue, PlanError> {
        let a = self.activation;
        match &feedforward.up {
            VisionUp::Plain(up) => self.linear(
                x,
                rows,
                width,
                up,
                scope,
                VisionLinearSite::Up,
                a,
                Epilogue {
                    tail: LinearTail::Activated(feedforward.activation),
                    limit: None,
                },
            ),
            VisionUp::Gated { gate, up, limit } => {
                let bounds = |minimum: f64, maximum: f64| {
                    limit.map(|_| LinearBounds::Fixed {
                        minimum: (minimum as f32).to_bits(),
                        maximum: (maximum as f32).to_bits(),
                    })
                };
                let limit = limit.unwrap_or(0.0);
                let gate = self.linear(
                    x,
                    rows,
                    width,
                    gate,
                    scope,
                    VisionLinearSite::Gate,
                    a,
                    Epilogue {
                        tail: LinearTail::Activated(feedforward.activation),
                        limit: bounds(f64::NEG_INFINITY, limit),
                    },
                )?;
                self.linear(
                    x,
                    rows,
                    width,
                    up,
                    scope,
                    VisionLinearSite::Up,
                    a,
                    Epilogue {
                        tail: LinearTail::Gate(gate),
                        limit: bounds(-limit, limit),
                    },
                )
            }
        }
    }

    fn block(
        &mut self,
        h: VisionValue,
        hidden: u64,
        index: usize,
        block: &VisionBlock,
    ) -> Result<VisionValue, PlanError> {
        let scope = block_scope(index)?;
        let (a, f32e) = (self.activation, Element::f32());
        let patches = VisionRows::Patches;
        let normalized = self.norm(
            h,
            patches,
            1,
            hidden,
            &block.operator_norm,
            scope,
            VisionNormSite::OperatorInput,
            a,
            false,
            false,
            None,
        )?;
        let (mixed, inner, output, site) = match &block.operator {
            VisionOperator::Attention(attention) => {
                let inner = attention.heads * attention.width;
                let query = self.linear(
                    normalized,
                    patches,
                    hidden,
                    &attention.query,
                    scope,
                    VisionLinearSite::Query,
                    a,
                    Epilogue::default(),
                )?;
                let key = self.linear(
                    normalized,
                    patches,
                    hidden,
                    &attention.key,
                    scope,
                    VisionLinearSite::Key,
                    a,
                    Epilogue::default(),
                )?;
                let value = self.linear(
                    normalized,
                    patches,
                    hidden,
                    &attention.value,
                    scope,
                    VisionLinearSite::Value,
                    a,
                    Epilogue::default(),
                )?;
                let epsilons = [
                    attention.query_norm.as_ref().map(|norm| norm.epsilon),
                    attention.key_norm.as_ref().map(|norm| norm.epsilon),
                    attention.value_norm.as_ref().map(|norm| norm.epsilon),
                ];
                let mut present = epsilons.iter().flatten();
                let epsilon = present.next().copied();
                if present.any(|other| Some(*other) != epsilon) {
                    return Err(unsupported("vision head norms with different epsilons"));
                }
                let query_norm = attention
                    .query_norm
                    .as_ref()
                    .map(|_| role(scope, VisionWeight::QueryNorm));
                let key_norm = attention
                    .key_norm
                    .as_ref()
                    .map(|_| role(scope, VisionWeight::KeyNorm));
                let elements = vec![("A", a)];
                let statics = vec![
                    ("KV", attention.kv_heads),
                    ("G", attention.heads / attention.kv_heads),
                    ("P", attention.width / 4),
                    ("NQ", u64::from(query_norm.is_some())),
                    ("NV", u64::from(attention.value_norm.is_some())),
                    ("WS", 1),
                ];
                let attended = self.push(
                    VisionEntry::Attention,
                    elements,
                    statics,
                    inner,
                    VisionOperands::Attention {
                        query,
                        key,
                        value,
                        query_norm,
                        key_norm,
                        value_norm: attention.value_norm.is_some(),
                        span: attention.span,
                        log_base: attention.rotary.map_or(0.0, |rotary| {
                            let lb = rotary.base.ln() as f32;
                            if rotary.interleaved_axes { -lb } else { lb }
                        }),
                        // Unread without head norms.
                        epsilon: epsilon.unwrap_or(0.0) as f32,
                        unit_scale: attention.scale == VisionAttentionScale::Unit,
                    },
                );
                (
                    attended,
                    inner,
                    &attention.output,
                    VisionLinearSite::AttentionOutput,
                )
            }
            VisionOperator::GatedConvolution(convolution) => (
                self.gated_convolution(normalized, hidden, convolution, scope)?,
                hidden,
                &convolution.output,
                VisionLinearSite::ConvolutionOutput,
            ),
        };
        let h = match (&block.operator_post_norm, &block.ls1) {
            (None, None) => self.linear(
                mixed,
                patches,
                inner,
                output,
                scope,
                site,
                f32e,
                Epilogue { tail: LinearTail::Residual(h), limit: None },
            )?,
            (None, Some(_)) => {
                let projected = self.linear(
                    mixed,
                    patches,
                    inner,
                    output,
                    scope,
                    site,
                    f32e,
                    Epilogue::default(),
                )?;
                self.layer_scale_residual(
                    h,
                    projected,
                    hidden,
                    role(scope, VisionWeight::OperatorLayerScale),
                )?
            }
            (Some(norm), None) => {
                let projected = self.linear(
                    mixed,
                    patches,
                    inner,
                    output,
                    scope,
                    site,
                    f32e,
                    Epilogue::default(),
                )?;
                self.post_norm(
                    h,
                    projected,
                    hidden,
                    norm,
                    scope,
                    VisionNormSite::OperatorOutput,
                )?
            }
            (Some(_), Some(_)) => {
                return Err(unsupported(
                    "vision block with both post-norm and LayerScale",
                ));
            }
        };
        let feedforward = &block.feedforward;
        let intermediate = feedforward.intermediate();
        let normalized = self.norm(
            h,
            patches,
            1,
            hidden,
            &block.feedforward_norm,
            scope,
            VisionNormSite::FeedForwardInput,
            a,
            false,
            false,
            None,
        )?;
        let up = self.feed_forward_up(normalized, patches, hidden, feedforward, scope)?;
        Ok(match (&block.feedforward_post_norm, &block.ls2) {
            (None, None) => self.linear(
                up,
                patches,
                intermediate,
                &feedforward.down,
                scope,
                VisionLinearSite::Down,
                f32e,
                Epilogue { tail: LinearTail::Residual(h), limit: None },
            )?,
            (None, Some(_)) => {
                let projected = self.linear(
                    up,
                    patches,
                    intermediate,
                    &feedforward.down,
                    scope,
                    VisionLinearSite::Down,
                    f32e,
                    Epilogue::default(),
                )?;
                self.layer_scale_residual(
                    h,
                    projected,
                    hidden,
                    role(scope, VisionWeight::FeedForwardLayerScale),
                )?
            }
            (Some(norm), None) => {
                let projected = self.linear(
                    up,
                    patches,
                    intermediate,
                    &feedforward.down,
                    scope,
                    VisionLinearSite::Down,
                    f32e,
                    Epilogue::default(),
                )?;
                self.post_norm(
                    h,
                    projected,
                    hidden,
                    norm,
                    scope,
                    VisionNormSite::FeedForwardOutput,
                )?
            }
            (Some(_), Some(_)) => {
                return Err(unsupported(
                    "vision block with both post-norm and LayerScale",
                ));
            }
        })
    }
}

/// The program of `description`, with the resident element of every
/// weight role from `element`.
pub(crate) fn vision_program(
    description: &VisionDescription,
    element: &dyn Fn(WeightRole) -> Result<Element, PlanError>,
) -> Result<VisionProgram, PlanError> {
    let activation = Element::dense(crate::planning::activation_dtype(
        description.activation_dtype,
    ));
    let mut b = Builder {
        element,
        activation,
        ops: Vec::new(),
    };
    let f32e = Element::f32();
    let (hidden, vision) = (description.hidden, WeightScope::Vision);
    let preprocessing = &description.preprocessing;
    let pixel_width = description
        .patch_row_width()
        .map_err(|_| PlanError::Arithmetic("vision patch row width overflows"))?;
    let table = role(vision, VisionWeight::Position);
    let registers = description.stem.registers();
    let mut h = match &description.stem {
        VisionStem::Patch {
            frames,
            bias,
            positions,
            norm,
            registers: register_table,
            register_positions,
        } => {
            // Register rows enter the stem as zero pixels with no position
            // blend and receive their table rows (and optional register
            // position embeddings) before any stem norm: exact only for a stem
            // without a patch bias (which would reach the zero register rows).
            if register_table.is_some() && bias.is_some() {
                return Err(unsupported("vision register rows with a patch bias"));
            }
            let frame = role(WeightScope::VisionPatch(0), VisionWeight::PatchFrame);
            let next_frame = match frames.len() {
                1 => None,
                2 => Some(role(WeightScope::VisionPatch(1), VisionWeight::PatchFrame)),
                _ => return Err(unsupported("vision patch stem frame count")),
            };
            let bias = bias.as_ref().map(|_| role(vision, VisionWeight::PatchBias));
            let table = positions.as_ref().map(|_| table);
            let elements = vec![
                ("W0", b.element(Some(frame))?),
                ("W1", b.element(next_frame)?),
                ("B", b.element(bias)?),
                ("PE", b.element(table)?),
            ];
            let statics = vec![
                ("C", preprocessing.channels),
                ("S", u64::from(next_frame.is_some())),
                ("P", preprocessing.patch),
                ("H", hidden),
                ("NB", u64::from(bias.is_some())),
                ("NT", u64::from(table.is_some())),
            ];
            let mut h = b.push(
                VisionEntry::PatchStem,
                elements,
                statics,
                hidden,
                VisionOperands::PatchStem {
                    frame,
                    next_frame,
                    bias,
                    table,
                },
            );
            if register_table.is_some() {
                let table = role(vision, VisionWeight::Registers);
                let elements = vec![("PE", b.element(Some(table))?)];
                h = b.push(
                    VisionEntry::Position,
                    elements,
                    vec![("H", hidden)],
                    hidden,
                    VisionOperands::Registers { source: h, table },
                );
            }
            if register_positions.is_some() {
                let table = role(vision, VisionWeight::RegisterPosition);
                let elements = vec![("PE", b.element(Some(table))?)];
                h = b.push(
                    VisionEntry::Position,
                    elements,
                    vec![("H", hidden)],
                    hidden,
                    VisionOperands::Registers { source: h, table },
                );
            }
            match norm {
                None => h,
                Some(norm) => b.norm(
                    h,
                    VisionRows::Patches,
                    1,
                    hidden,
                    norm,
                    vision,
                    VisionNormSite::Stem,
                    f32e,
                    false,
                    false,
                    None,
                )?,
            }
        }
        VisionStem::NormalizedPatch {
            input_norm,
            projection,
            projection_norm,
            positions: _,
            position_norm,
        } => {
            let normalized = b.norm(
                VisionValue::Pixels,
                VisionRows::Patches,
                1,
                pixel_width,
                input_norm,
                vision,
                VisionNormSite::Stem,
                activation,
                false,
                false,
                None,
            )?;
            let projected = b.linear(
                normalized,
                VisionRows::Patches,
                pixel_width,
                projection,
                vision,
                VisionLinearSite::Patch,
                f32e,
                Epilogue::default(),
            )?;
            let projected = b.norm(
                projected,
                VisionRows::Patches,
                1,
                hidden,
                projection_norm,
                vision,
                VisionNormSite::StemProjection,
                f32e,
                false,
                false,
                None,
            )?;
            let elements = vec![("PE", b.element(Some(table))?)];
            let positioned = b.push(
                VisionEntry::Position,
                elements,
                vec![("H", hidden)],
                hidden,
                VisionOperands::Position {
                    source: projected,
                    table,
                },
            );
            b.norm(
                positioned,
                VisionRows::Patches,
                1,
                hidden,
                position_norm,
                vision,
                VisionNormSite::StemPosition,
                f32e,
                false,
                false,
                None,
            )?
        }
    };
    for (index, block) in description.blocks.iter().enumerate() {
        h = b.block(h, hidden, index, block)?;
    }
    let merger = &description.merger;
    let cell_rows = description.cell_rows();
    let windows = description.window.is_some();
    let pad_cells = merger.padding == CellGridPadding::ZeroPad;
    let gathered_merger = windows || pad_cells;
    if merger.standardize.is_some() && !matches!(merger.reduction, CellReduction::Average { .. }) {
        return Err(unsupported("vision standardization without a cell average"));
    }
    if registers > 0 && gathered_merger {
        return Err(unsupported("vision register rows with gathered merger"));
    }
    if pad_cells && matches!(merger.reduction, CellReduction::Average { .. }) {
        return Err(unsupported("zero-padded cell grids with average cell reduction"));
    }
    // Every gated convolution reads one neighbour table over the image's
    // patch rows.
    let mut sides = description
        .blocks
        .iter()
        .filter_map(|block| match &block.operator {
            VisionOperator::GatedConvolution(convolution) => Some(convolution.side()),
            VisionOperator::Attention(_) => None,
        });
    let convolution = sides.next();
    if sides.any(|side| Some(side) != convolution) {
        return Err(unsupported("vision convolutions of different kernel sides"));
    }
    if convolution.is_some() && (registers > 0 || windows) {
        return Err(unsupported(
            "vision convolutions with register rows or windowed attention",
        ));
    }
    // The merger reads the tower's patch rows, past its register rows.
    let patch_rows = |value: VisionValue| match value {
        VisionValue::Result(index) if registers > 0 => VisionValue::PatchRows(index),
        value => value,
    };
    let mut x = match merger.reduction {
        CellReduction::Concatenate | CellReduction::Interleave => {
            let interleave = merger.reduction == CellReduction::Interleave;
            let contiguous = !gathered_merger && !interleave;
            match (&merger.norm, &merger.projection_norm) {
                // A tower post-norm precedes concatenation; the projector's
                // norm then sees the complete cell. Keep the first result in
                // F32 so the second norm reads the declared residual
                // representation.
                (Some(norm), Some(projection_norm)) => {
                    if !contiguous {
                        return Err(unsupported(
                            "two merger norms require contiguous cell concatenation",
                        ));
                    }
                    let normalized = b.norm(
                        h,
                        VisionRows::Patches,
                        1,
                        hidden,
                        norm,
                        vision,
                        VisionNormSite::Merger,
                        f32e,
                        false,
                        false,
                        None,
                    )?;
                    b.norm(
                        patch_rows(normalized),
                        VisionRows::Cells,
                        1,
                        cell_rows * hidden,
                        projection_norm,
                        vision,
                        VisionNormSite::MergerProjection,
                        activation,
                        false,
                        false,
                        None,
                    )?
                }
                // The projection norm alone over each contiguous cell.
                (None, Some(norm)) if cell_rows > 1 && contiguous => b.norm(
                    patch_rows(h),
                    VisionRows::Cells,
                    1,
                    cell_rows * hidden,
                    norm,
                    vision,
                    VisionNormSite::MergerProjection,
                    activation,
                    false,
                    false,
                    None,
                )?,
                (Some(norm), None) => b.norm(
                    patch_rows(h),
                    VisionRows::Cells,
                    cell_rows,
                    hidden,
                    norm,
                    vision,
                    VisionNormSite::Merger,
                    activation,
                    gathered_merger,
                    interleave,
                    None,
                )?,
                (None, Some(norm)) if cell_rows == 1 => b.norm(
                    patch_rows(h),
                    VisionRows::Cells,
                    cell_rows,
                    hidden,
                    norm,
                    vision,
                    VisionNormSite::MergerProjection,
                    activation,
                    gathered_merger,
                    interleave,
                    None,
                )?,
                (None, None) => b.identity_cast(
                    patch_rows(h),
                    VisionRows::Cells,
                    cell_rows,
                    hidden,
                    activation,
                    gathered_merger,
                    interleave,
                )?,
                _ => {
                    return Err(unsupported(
                        "vision merger norms around a cell concatenation",
                    ));
                }
            }
        }
        CellReduction::Average { scale } => {
            if merger.norm.is_some() || windows {
                return Err(unsupported(
                    "vision merger norm or windows before a cell average",
                ));
            }
            let Some(norm) = &merger.projection_norm else {
                return Err(unsupported("vision cell average without a projection norm"));
            };
            let standard = merger.standardize.as_ref().map(|_| {
                (
                    role(vision, VisionWeight::StandardizeBias),
                    role(vision, VisionWeight::StandardizeScale),
                )
            });
            let elements = vec![
                ("SB", b.element(standard.map(|(bias, _)| bias))?),
                ("SS", b.element(standard.map(|(_, scale)| scale))?),
            ];
            let statics = vec![
                ("G", cell_rows),
                ("H", hidden),
                ("NS", u64::from(standard.is_some())),
            ];
            let pooled = b.push(
                VisionEntry::Pool,
                elements,
                statics,
                hidden,
                VisionOperands::Pool {
                    source: patch_rows(h),
                    rows: VisionRows::Cells,
                    standard: standard.map(|(bias, scale)| (Some(bias), scale)),
                    weight: (1.0 / cell_rows as f64) as f32,
                    scale: scale as f32,
                },
            );
            b.norm(
                pooled,
                VisionRows::Cells,
                1,
                hidden,
                norm,
                vision,
                VisionNormSite::MergerProjection,
                activation,
                false,
                false,
                None,
            )?
        }
    };
    let mut width = b.ops[b.ops.len() - 1].width;
    let last = merger.stages.len() - 1;
    for (stage_index, stage) in merger.stages.iter().enumerate() {
        let scope = WeightScope::VisionMerger(
            u32::try_from(stage_index)
                .map_err(|_| PlanError::Arithmetic("vision merger stage index"))?,
        );
        // The last operator's rows are F32 (the features, or the output
        // norm's source); the others are the next operator's activations. A
        // stage's linear publishes F32 rows for its own norm to read.
        let terminal = stage_index == last && merger.feed_forward.is_none();
        let tail = if stage.norm.is_some() {
            LinearTail::Plain
        } else {
            stage
                .activation
                .map_or(LinearTail::Plain, LinearTail::Activated)
        };
        let output = if terminal || stage.norm.is_some() {
            f32e
        } else {
            activation
        };
        x = b.linear(
            x,
            VisionRows::Cells,
            width,
            &stage.linear,
            scope,
            VisionLinearSite::Merger,
            output,
            Epilogue { tail, limit: None },
        )?;
        width = stage.linear.outputs();
        if let Some(norm) = &stage.norm {
            x = b.norm(
                x,
                VisionRows::Cells,
                1,
                width,
                norm,
                scope,
                VisionNormSite::MergerStage,
                if terminal { f32e } else { activation },
                false,
                false,
                stage.activation,
            )?;
        }
    }
    if let Some(feed_forward) = &merger.feed_forward {
        let scope = WeightScope::VisionMerger(
            u32::try_from(merger.stages.len())
                .map_err(|_| PlanError::Arithmetic("vision merger stage index"))?,
        );
        let up = b.feed_forward_up(x, VisionRows::Cells, width, feed_forward, scope)?;
        x = b.linear(
            up,
            VisionRows::Cells,
            feed_forward.intermediate(),
            &feed_forward.down,
            scope,
            VisionLinearSite::Down,
            f32e,
            Epilogue::default(),
        )?;
        width = feed_forward.down.outputs();
    }
    if let Some(norm) = &merger.output_norm {
        x = b.norm(
            x,
            VisionRows::Cells,
            1,
            width,
            norm,
            vision,
            VisionNormSite::Output,
            f32e,
            false,
            false,
            None,
        )?;
    }
    if let Some(framing) = &merger.framing {
        let start = framing
            .start
            .as_ref()
            .map(|_| role(vision, VisionWeight::FeatureStart));
        let row_end = framing
            .row_end
            .as_ref()
            .map(|_| role(vision, VisionWeight::FeatureRowEnd));
        let end = framing
            .end
            .as_ref()
            .map(|_| role(vision, VisionWeight::FeatureEnd));
        b.push(
            VisionEntry::Frame,
            Vec::new(),
            vec![
                ("H", width),
                ("NS", u64::from(start.is_some())),
                ("NR", u64::from(row_end.is_some())),
                ("NE", u64::from(end.is_some())),
            ],
            width,
            VisionOperands::Frame {
                cells: x,
                start,
                row_end,
                end,
            },
        );
    }
    Ok(VisionProgram {
        ops: b.ops,
        cell_rows,
        registers,
        pixel_width,
        coordinates: description
            .blocks
            .iter()
            .any(|block| matches!(block.operator, VisionOperator::Attention(_))),
        windows,
        gathered_merger,
        grid_layout: description.grid_layout(),
        convolution,
    })
}
