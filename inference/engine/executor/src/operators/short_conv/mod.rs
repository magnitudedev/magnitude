//! The gated short convolution mixer (`Operator::ShortConv`, LFM2,
//! model-family plan §4.2).
//!
//! One layer runs three entries over the block's residual rows:
//!
//! 1. the input RMS and the `B`, `C` and `X` projections in one segmented
//!    launch, `short_conv_project`, publishing F32 rows `u = B⊙X | C`;
//! 2. the depthwise causal convolution over `u`, the `C` gate and the window
//!    publication, `short_conv_rows` (one computation for every row class:
//!    each row is independent);
//! 3. the output projection plus the residual, `attention_output` over one
//!    head of `channels` channels, or for a post-norm sublayer the
//!    projection normalized into the residual (`operators::output`).
//!
//! The bank holds one component, the F32 window of `u` rows, which is also
//! the layer's tape; slots and versions follow the recurrent contract, so
//! the block binds the recurrent control ports.

pub(crate) mod graph;

use crate::SublayerTail;
use crate::error::PlanError;
use magnitude_family_contracts::{OutputForm, ShortConv};
use crate::programs::graph::facts::{Numbers, constant};
use seismic::{Dim, Element};

/// Every static axis of a short convolution over a `hidden`-wide residual:
/// the model's numbers (`u64`), or a graph's dimensions of them ([`Dim`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShortConvShape<D = u64> {
    /// `H`: the hidden width.
    pub hidden: D,
    /// `CH`: convolved channels.
    pub channels: D,
    /// `C`: convolution taps, the current row included.
    pub convolution_width: D,
}

impl ShortConvShape {
    /// The shape of an admitted operator.
    pub(crate) fn of(hidden: u64, conv: &ShortConv) -> Result<Self, PlanError> {
        admit(conv)?;
        Ok(Self {
            hidden,
            channels: conv.channels,
            convolution_width: conv.width,
        })
    }

    /// Its numbers as constant dimensions.
    pub fn dims(&self) -> ShortConvShape<Dim> {
        constant(*self)
    }

    pub fn project_dimensions(&self, rows: u64) -> [(&'static str, u64); 3] {
        self.dims()
            .project_dimensions(&Dim::from(rows))
            .map(|(name, dim)| (name, dim.fixed()))
    }

    pub fn output_dimensions(&self, rows: u64) -> [(&'static str, u64); 6] {
        self.dims()
            .output_dimensions(&Dim::from(rows))
            .map(|(name, dim)| (name, dim.fixed()))
    }
}

impl<D> Numbers<D> for ShortConvShape<D> {
    type Of<E> = ShortConvShape<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> ShortConvShape<E> {
        ShortConvShape {
            hidden: f(self.hidden),
            channels: f(self.channels),
            convolution_width: f(self.convolution_width),
        }
    }
}

impl ShortConvShape<Dim> {
    /// `short_conv_project`'s dimensions.
    pub fn project_dimensions(&self, rows: &Dim) -> [(&'static str, Dim); 3] {
        [
            ("M", rows.clone()),
            ("H", self.hidden.clone()),
            ("CH", self.channels.clone()),
        ]
    }

    /// `short_conv_rows`' dimensions for `slots` slots over `banks` banks
    /// with `tape_rows` tape rows each.
    pub fn rows_dimensions(
        &self,
        rows: &Dim,
        slots: &Dim,
        banks: &Dim,
        tape_rows: &Dim,
    ) -> [(&'static str, Dim); 6] {
        [
            ("M", rows.clone()),
            ("B", slots.clone()),
            ("S", banks.clone()),
            ("CH", self.channels.clone()),
            ("C", self.convolution_width.clone()),
            ("T", tape_rows.clone()),
        ]
    }

    /// `attention_output`'s dimensions: one head of `channels`.
    pub fn output_dimensions(&self, rows: &Dim) -> [(&'static str, Dim); 6] {
        // One residual stream (`scatter` without inject).
        [
            ("M", rows.clone()),
            ("D", self.hidden.clone()),
            ("SN", Dim::from(1u64)),
            ("IN", Dim::from(0u64)),
            ("Q", Dim::from(1u64)),
            ("W", self.channels.clone()),
        ]
    }

    /// The tape rows of a window of `window_rows` rows: none where the
    /// window is narrower than the taps before the current row.
    pub fn tape_rows(&self, window_rows: &Dim) -> Option<Dim> {
        window_rows.checked_sub(&self.convolution_width - 1u64)
    }
}

/// The resident elements of a short convolution's weights that are not
/// fixed F32 (the taps are).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShortConvBinding {
    pub shape: ShortConvShape,
    /// The input RMS weight.
    pub norm: Element,
    /// `B`.
    pub input_gate: Element,
    /// `C`.
    pub output_gate: Element,
    /// `X`.
    pub value: Element,
    pub output: Element,
    pub activation: Element,
    /// How the output projection joins the residual.
    pub tail: SublayerTail,
}

/// The short convolutions the entries implement: at least one tap before
/// the current row (the window keeps `C - 1` rows).
pub(crate) fn admit(conv: &ShortConv) -> Result<(), PlanError> {
    if conv.width < 2 || conv.channels == 0 {
        return Err(PlanError::Unsupported("short convolution geometry"));
    }
    Ok(())
}

/// The weights the operator binds, in the order its entries consume them.
pub(super) fn weights<'a>(conv: &'a ShortConv, push: &mut super::WeightPush<'_, 'a>) {
    use magnitude_family_contracts::WeightKind;
    push(WeightKind::ShortConvInputGate, &conv.input_gate);
    push(WeightKind::ShortConvValue, &conv.value);
    push(WeightKind::ShortConvOutputGate, &conv.output_gate);
    push(WeightKind::RecurrentConvolution, &conv.convolution);
    push(WeightKind::RecurrentOutput, &conv.output);
}

/// Every numerical parameter of the operator a sealed graph holds apart from
/// its weights.
pub(super) fn shape_key(conv: &ShortConv) -> String {
    format!("short conv {:?}", ShortConvShape::of(0, conv))
}

/// The program binding of a short-convolution sublayer; `lookup` resolves
/// the planned element of a role in its scope, `scalable` that of a
/// projection bound with an accumulator-scale port (every projection's).
pub(super) fn binding(
    conv: &ShortConv,
    output: &OutputForm,
    hidden: u64,
    input_basis: Option<magnitude_family_contracts::InputBasis>,
    lookup: impl Fn(magnitude_family_contracts::WeightKind) -> Result<Element, PlanError>,
    scalable: impl Fn(
        magnitude_family_contracts::WeightKind,
    ) -> Result<crate::ScalableWeight, PlanError>,
    activation: Element,
) -> Result<ShortConvBinding, PlanError> {
    use magnitude_family_contracts::WeightKind;
    let projection = |kind| scalable(kind).map(|weight| weight.element);
    let input_gate = projection(WeightKind::ShortConvInputGate)?;
    let output_gate = projection(WeightKind::ShortConvOutputGate)?;
    let value = projection(WeightKind::ShortConvValue)?;
    let output_el = projection(WeightKind::RecurrentOutput)?;
    if input_basis.is_some()
        && (input_gate.is_trellis()
            || output_gate.is_trellis()
            || value.is_trellis()
            || output_el.is_trellis())
    {
        return Err(PlanError::Unsupported(
            "short-convolution trellis projection with input basis",
        ));
    }
    Ok(ShortConvBinding {
        shape: ShortConvShape::of(hidden, conv)?,
        norm: lookup(WeightKind::InputNorm)?,
        input_gate,
        output_gate,
        value,
        output: output_el,
        activation,
        tail: super::tail(output, &lookup)?,
    })
}
