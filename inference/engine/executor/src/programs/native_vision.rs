//! A projector is one typed step per image class. Both assessment and execution
//! derive allocation offsets from the finalized step's read/write dependencies.

mod qualification;
pub(crate) use qualification::{qualification_bytes, qualify_vision};

use super::{ReadySubmission, VisionProgram};
use crate::inventory::KernelSpecialization;
use crate::native::{
    KernelNodeSpec, NodeActions, StepGraphComposer, StepProgram, TargetCatalog, dense_geometry_key,
};
use crate::operators::vision::{
    LinearBounds, LinearTail, VisionNormKind, VisionOp, VisionOperands, VisionProgram as VisionOps,
    VisionRows, VisionValue, vision_program,
};
use crate::{
    GraphOutputTensor, InvariantError, ModelLoadPlan, OutputLease, ProgramStorage, ResidentVision,
    SubmitError, ValidatedVisionLaunch, VisionLaunchCore, WorkspaceLease,
};
use magnitude_family_contracts::{
    FEATURE_LAYOUT_PAD, VisionActivation, VisionAttentionSpan, VisionDescription, VisionGridLayout,
    WeightKind, WeightRole,
};
use magnitude_kernels::entries::{
    post_norm_residual, stream_join, vision_attention, vision_clamp, vision_frame,
    vision_gated_convolution, vision_linear, vision_norm, vision_patch_stem, vision_pool,
    vision_position,
};
use seismic::kernel::{
    ARENA_ALIGN_BYTES, CompiledKernel, ComposedStepGraph, DeviceId, DispatchEncoder,
    DispatchError, FormedCompiledKernel, KernelEntry, NodeWorkloadMetrics, RowRegime, ScratchSlotId,
    ScratchWriteSpec, StepNodeId,
    WriteCoverageProof, align_up_256, record_host_tensor_shadow,
};
use seismic::{BackendName, Device, Element, GraphCensus, LaunchGraphs, PrecisionContract, Tensor};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

fn invalid(detail: impl Into<String>) -> SubmitError {
    SubmitError::Invariant(InvariantError {
        context: "vision program",
        detail: detail.into(),
    })
}

fn diagnostic(error: impl std::fmt::Debug) -> String {
    format!("{error:?}")
}

/// The patch rows of every class a load prepares vision graphs for: the
/// cell classes of images of at most `max_image_cells` cells, in patch rows.
pub(crate) fn image_patch_classes(
    max_image_cells: usize,
    description: &VisionDescription,
) -> Result<Vec<u64>, String> {
    let cell = description.cell_rows();
    let classes = magnitude_batching::image_cell_classes(max_image_cells)
        .into_iter()
        .map(|cells| {
            (cells as u64)
                .checked_mul(cell)
                .ok_or_else(|| "vision patch class overflows".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    if classes.is_empty() {
        return Err("the load admits no image cells".into());
    }
    Ok(classes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Constant {
    Identity(u64),
    Filled(u64, u32),
}

impl Constant {
    fn len(self) -> u64 {
        match self {
            Self::Identity(n) | Self::Filled(n, _) => n,
        }
    }

    fn tensor(self, charges: &seismic::Charges) -> Result<Tensor, String> {
        let n = u32::try_from(self.len()).map_err(diagnostic)?;
        let (element, bytes) = match self {
            Self::Identity(_) => (
                Element::u32(),
                (0..n).flat_map(u32::to_le_bytes).collect::<Vec<_>>(),
            ),
            Self::Filled(_, bits) => (Element::f32(), bits.to_le_bytes().repeat(n as usize)),
        };
        let tensor =
            Tensor::from_host(charges, element, &[self.len()], &bytes).map_err(diagnostic)?;
        if matches!(self, Self::Identity(_)) {
            record_host_tensor_shadow(&tensor, &bytes);
        }
        Ok(tensor)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Input {
    Pixels,
    Indices,
    Coefficients,
    RegisterIndices,
    RegisterCoefficients,
    Coordinates,
    Windows,
    Image,
    Order,
    FrameLayout,
    Neighbors,
}

impl Input {
    fn data<'a>(self, uploads: &VisionGraphUploads<'a>) -> &'a [u8] {
        match self {
            Self::Pixels => uploads.pixels,
            Self::Indices => uploads.indices,
            Self::Coefficients => uploads.coefficients,
            Self::RegisterIndices => uploads.register_indices,
            Self::RegisterCoefficients => uploads.register_coefficients,
            Self::Coordinates => uploads.coordinates,
            Self::Windows => uploads.window_spans,
            Self::Image => uploads.image_spans,
            Self::Order => uploads.order,
            Self::FrameLayout => uploads.layout,
            Self::Neighbors => uploads.neighbors,
        }
    }

    fn element(self) -> Element {
        match self {
            Self::Pixels | Self::Coefficients | Self::RegisterCoefficients => Element::f32(),
            Self::Coordinates | Self::FrameLayout => Element::i32(),
            Self::Windows | Self::Image => Element::u64(),
            Self::Indices | Self::RegisterIndices | Self::Order | Self::Neighbors => Element::u32(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Source {
    Input(Input),
    Weight(WeightRole),
    Constant(Constant),
    Result(usize),
    PatchRows(usize),
}

impl From<VisionValue> for Source {
    fn from(source: VisionValue) -> Self {
        match source {
            VisionValue::Pixels => Self::Input(Input::Pixels),
            VisionValue::Result(i) => Self::Result(i),
            VisionValue::PatchRows(i) => Self::PatchRows(i),
        }
    }
}

enum Arg {
    Tensor(Source, Vec<u64>),
    Absent,
    Scalar(f32),
    Dim(u64),
}

#[derive(Default)]
struct Arguments(Vec<(&'static str, Arg)>);

impl Arguments {
    /// A projection of merged cells and its source tower may belong to
    /// different row regimes. Only an explicit M is a scheduling range.
    fn regime(&self) -> RowRegime {
        let Some(("M", Arg::Dim(m))) = self.0.first() else {
            return RowRegime::General;
        };
        [RowRegime::Decode, RowRegime::Verify, RowRegime::Prefill]
            .into_iter()
            .find(|r| r.served_row_range().is_some_and(|range| range.contains(m)))
            .unwrap_or(RowRegime::General)
    }

    fn tensor(&mut self, name: &'static str, src: impl Into<Source>, shape: &[u64]) {
        self.0.push((name, Arg::Tensor(src.into(), shape.to_vec())));
    }

    fn optional(&mut self, name: &'static str, src: Option<Source>, shape: &[u64]) {
        match src {
            Some(source) => self.tensor(name, source, shape),
            None => self.0.push((name, Arg::Absent)),
        }
    }

    fn scalar(&mut self, name: &'static str, value: f32) {
        self.0.push((name, Arg::Scalar(value)));
    }

    fn dims(&mut self, dims: &[(&'static str, u64)]) {
        self.0
            .extend(dims.iter().map(|&(name, dim)| (name, Arg::Dim(dim))));
    }
}

struct Invocation<K> {
    kernel: K,
    node: StepNodeId,
    args: Arguments,
    output: &'static str,
    shape: Vec<u64>,
    element: Element,
    slot: Option<ScratchSlotId>,
}

struct Class<K> {
    patches: u64,
    graph: ComposedStepGraph,
    ops: Vec<Invocation<K>>,
    uploads: Vec<(Input, Vec<u64>, u64)>,
    storage: ProgramStorage,
}

trait Prepare {
    type Kernel;
    fn precision(&self) -> PrecisionContract;
    fn prepare<E>(&mut self, spec: E::Spec, regime: RowRegime) -> Result<Self::Kernel, String>
    where
        E: KernelEntry + Send + Sync + 'static,
        E::Spec: Send + Sync + 'static;
}

/// Erase only the entry type. The catalog holds a checked request until
/// the concrete tensors, optional ports and output view are all known.
trait VisionKernel: Send + Sync {
    fn select(&self, args: &DispatchEncoder<'_>) -> Result<Arc<FormedCompiledKernel>, DispatchError>;
    fn observation(
        &self,
        device: &Device,
        selected: &FormedCompiledKernel,
        args: &DispatchEncoder<'_>,
        regime: RowRegime,
    ) -> Result<(KernelSpecialization, [u8; 32]), DispatchError>;
}

impl<E> VisionKernel for CompiledKernel<E>
where
    E: KernelEntry + Send + Sync + 'static,
    E::Spec: Send + Sync + 'static,
{
    fn select(&self, args: &DispatchEncoder<'_>) -> Result<Arc<FormedCompiledKernel>, DispatchError> {
        self.bind_encoded(args)
    }

    fn observation(
        &self,
        device: &Device,
        selected: &FormedCompiledKernel,
        args: &DispatchEncoder<'_>,
        regime: RowRegime,
    ) -> Result<(KernelSpecialization, [u8; 32]), DispatchError> {
        KernelSpecialization::observation::<E>(device, selected, args, regime)
    }
}

impl Prepare for TargetCatalog {
    type Kernel = Arc<dyn VisionKernel>;
    fn precision(&self) -> PrecisionContract {
        TargetCatalog::precision(self).clone()
    }

    fn prepare<E>(&mut self, spec: E::Spec, regime: RowRegime) -> Result<Self::Kernel, String>
    where
        E: KernelEntry + Send + Sync + 'static,
        E::Spec: Send + Sync + 'static,
    {
        let kernel = self
            .prepare_with_regime::<E>(&spec, regime)
            .map_err(diagnostic)?;
        Ok(kernel)
    }
}

impl Prepare for HashSet<KernelSpecialization> {
    type Kernel = ();

    // Device-independent sizing has no attestation yet.
    fn precision(&self) -> PrecisionContract {
        PrecisionContract::default()
    }

    fn prepare<E>(&mut self, spec: E::Spec, regime: RowRegime) -> Result<(), String>
    where
        E: KernelEntry + Send + Sync + 'static,
        E::Spec: Send + Sync + 'static,
    {
        self.insert(KernelSpecialization::of::<E>(&spec, regime));
        Ok(())
    }
}

struct Projection<'a> {
    ops: VisionOps,
    weights: HashMap<WeightRole, &'a crate::WeightPlan>,
}

impl<'a> Projection<'a> {
    fn weights(load: &'a ModelLoadPlan) -> HashMap<WeightRole, &'a crate::WeightPlan> {
        load.weights()
            .filter(|w| matches!(w.role.kind, WeightKind::Vision(_)))
            .map(|w| (w.role, w))
            .collect()
    }

    fn new(description: &VisionDescription, load: &'a ModelLoadPlan) -> Result<Self, String> {
        let weights = Self::weights(load);
        let ops = vision_program(description, &|role| {
            weights
                .get(&role)
                .map(|w| w.resident)
                .ok_or(crate::error::PlanError::Topology(
                    "a vision weight is not planned",
                ))
        })
        .map_err(diagnostic)?;
        Ok(Self { ops, weights })
    }

    fn table_rows(&self, role: WeightRole, width: u64) -> Result<u64, String> {
        let cells = self
            .weights
            .get(&role)
            .ok_or("missing vision table")?
            .shape
            .iter()
            .try_fold(1u64, |a, &b| a.checked_mul(b))
            .ok_or("vision table shape overflow")?;
        if width == 0 || cells == 0 || cells % width != 0 {
            return Err("invalid vision table shape".into());
        }
        Ok(cells / width)
    }

    fn class<P: Prepare>(&self, patches: u64, prepare: &mut P) -> Result<Class<P::Kernel>, String> {
        if patches == 0 || self.ops.cell_rows == 0 || patches % self.ops.cell_rows != 0 {
            return Err("vision class must contain whole cells".into());
        }
        let rows = patches
            .checked_add(self.ops.registers)
            .ok_or("vision row count overflow")?;
        let cells = patches / self.ops.cell_rows;
        let output_rows = self
            .ops
            .grid_layout
            .class_output_rows(cells)
            .map_err(|error| error.to_string())?;
        let mut composer = StepGraphComposer::new(DeviceId(0), false);
        let mut ops: Vec<Invocation<P::Kernel>> = Vec::with_capacity(self.ops.ops.len());
        let mut uploads: Vec<(Input, Vec<u64>, u64)> = Vec::new();
        let mut storage = ProgramStorage::default();

        for (idx, op) in self.ops.ops.iter().enumerate() {
            let (name, kernel, args, output, shape, element) =
                self.invocation(op, rows, cells, output_rows, prepare)?;
            let mut node = KernelNodeSpec::new(
                name,
                composer.device_id(),
                vec![],
                NodeWorkloadMetrics::default(),
            );
            for (_, arg) in &args.0 {
                match arg {
                    Arg::Tensor(Source::Result(i) | Source::PatchRows(i), _) => {
                        let producer = ops.get(*i).ok_or("vision input must precede consumer")?;
                        if !node.predecessors.contains(&producer.node) {
                            node.predecessors.push(producer.node);
                            node.scratch_reads
                                .push(producer.slot.expect("intermediate output"));
                        }
                    }
                    Arg::Tensor(Source::Input(input), shape) => {
                        if let Some((_, prev, _)) = uploads.iter().find(|(key, _, _)| key == input)
                        {
                            if prev != shape {
                                return Err(format!(
                                    "vision input {input:?} has inconsistent shapes"
                                ));
                            }
                            continue;
                        }
                        let size = input
                            .element()
                            .canonical_byte_len(shape)
                            .map_err(diagnostic)?;
                        let offset = align_up_256(storage.upload);
                        storage.upload = offset.checked_add(size).ok_or("vision input overflow")?;
                        uploads.push((*input, shape.clone(), offset));
                    }
                    _ => {}
                }
            }
            let byte_len = element.canonical_byte_len(&shape).map_err(diagnostic)?;
            let extents = shape
                .iter()
                .map(|&d| usize::try_from(d))
                .collect::<Result<Vec<_>, _>>()
                .map_err(diagnostic)?;
            let geometry = dense_geometry_key((idx + 1) as u64, element, &extents);
            let slot = if idx + 1 == self.ops.ops.len() {
                if shape != [output_rows, op.width] || element != Element::f32() {
                    return Err("projector output must be one F32 feature row per output slot".into());
                }
                storage.output = byte_len;
                node.external_writes.push(geometry);
                None
            } else {
                let slot = composer
                    .add_scratch_slot(byte_len, ARENA_ALIGN_BYTES, geometry)
                    .map_err(diagnostic)?;
                node.scratch_writes.push(ScratchWriteSpec {
                    slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                });
                Some(slot)
            };
            let node = composer.add_kernel_node(node).map_err(diagnostic)?;
            ops.push(Invocation {
                kernel,
                node,
                args,
                output,
                shape,
                element,
                slot,
            });
        }
        if ops.is_empty() {
            return Err("empty vision program".into());
        }
        let graph = composer.finalize().map_err(diagnostic)?;
        storage.workspace = graph.scratch_arena_bytes();
        Ok(Class {
            patches,
            graph,
            ops,
            uploads,
            storage,
        })
    }

    fn invocation<P: Prepare>(
        &self,
        op: &VisionOp,
        rows: u64,
        cells: u64,
        output_rows: u64,
        prepare: &mut P,
    ) -> Result<
        (
            &'static str,
            P::Kernel,
            Arguments,
            &'static str,
            Vec<u64>,
            Element,
        ),
        String,
    > {
        use VisionOperands::*;
        let d = |name: &str| {
            op.kernel
                .dimension(name)
                .ok_or_else(|| format!("missing vision dimension {name}"))
        };
        let e = |name: &str| {
            op.kernel
                .elements
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, e)| *e)
                .ok_or_else(|| format!("missing vision element {name}"))
        };
        let count = |kind| match kind {
            VisionRows::Cells => cells,
            VisionRows::Patches => rows,
        };
        let f32 = Element::f32();
        let precision = prepare.precision();
        let mut args = Arguments::default();
        macro_rules! activation {
            ($entry:ident, $act:expr) => {{
                use $entry::VisionActivation as A;
                match $act {
                    None => A::None,
                    Some(VisionActivation::GeluTanh) => A::GeluTanh,
                    Some(VisionActivation::GeluErf) => A::GeluErf,
                    Some(VisionActivation::GeluQuick) => A::QuickGelu,
                    Some(VisionActivation::ReluSquared) => A::ReluSq,
                    Some(VisionActivation::Silu) => A::Silu,
                }
            }};
        }
        macro_rules! call {
            ($entry:ident, $spec:expr, $port:literal, $shape:expr, $out:expr) => {{
                Ok((
                    $entry::Entry::NAME,
                    prepare.prepare::<$entry::Entry>($spec, args.regime())?,
                    args,
                    $port,
                    $shape.to_vec(),
                    $out,
                ))
            }};
        }
        match &op.operands {
            PatchStem {
                frame,
                next_frame,
                bias,
                table,
            } => {
                let (c, s, p, h) = (d("C")?, d("S")?, d("P")?, d("H")?);
                let l = table
                    .map(|t| self.table_rows(t, h))
                    .transpose()?
                    .unwrap_or(0);
                args.dims(&[
                    ("M", rows),
                    ("C", c),
                    ("S", s),
                    ("P", p),
                    ("H", h),
                    ("L", l),
                ]);
                args.tensor(
                    "pixels",
                    Source::Input(Input::Pixels),
                    &[rows, c, 1 + s, p, p],
                );
                args.tensor("frame_weight", Source::Weight(*frame), &[h, c, p, p]);
                args.optional(
                    "next_frame_weight",
                    next_frame.map(Source::Weight),
                    &[s, h, c, p, p],
                );
                args.optional("bias", bias.map(Source::Weight), &[h]);
                args.optional("table", table.map(Source::Weight), &[l, h]);
                args.optional(
                    "indices",
                    table.map(|_| Source::Input(Input::Indices)),
                    &[rows, 4],
                );
                args.optional(
                    "coefficients",
                    table.map(|_| Source::Input(Input::Coefficients)),
                    &[rows, 4],
                );
                call!(
                    vision_patch_stem,
                    vision_patch_stem::Spec {
                        w0: e("W0")?,
                        w1: e("W1")?,
                        b: e("B")?,
                        pe: e("PE")?,
                        has_next_frame_weight: next_frame.is_some(),
                        has_bias: bias.is_some(),
                        has_table: table.is_some(),
                        has_indices: table.is_some(),
                        has_coefficients: table.is_some(),
                        precision,
                    },
                    "out",
                    [rows, h],
                    f32
                )
            }
            Norm {
                source,
                rows: kind_rows,
                kind,
                gathered,
                epsilon,
                interleave,
                activation: act,
            } => {
                let (g, h) = (d("G")?, d("H")?);
                let c = if g > 1 { cells } else { count(*kind_rows) };
                args.dims(&[("C", c), ("G", g), ("H", h)]);
                args.tensor("source", *source, &[c, g, h]);
                args.optional("weight", kind.weight().map(Source::Weight), &[h]);
                args.optional("bias", kind.bias().map(Source::Weight), &[h]);
                args.optional(
                    "order",
                    gathered.then_some(Source::Input(Input::Order)),
                    &[c * g],
                );
                args.scalar("eps", epsilon.to_f32());
                call!(
                    vision_norm,
                    vision_norm::Spec {
                        kind: match kind {
                            VisionNormKind::Layer { .. } => vision_norm::VisionNormKind::Layer,
                            VisionNormKind::Rms { .. } => vision_norm::VisionNormKind::Rms,
                            VisionNormKind::Identity => vision_norm::VisionNormKind::PassThrough,
                        },
                        interleave: *interleave,
                        act: activation!(vision_norm, *act),
                        nwe: e("NWE")?,
                        nbe: e("NBE")?,
                        y: e("Y")?,
                        has_weight: kind.weight().is_some(),
                        has_bias: kind.bias().is_some(),
                        has_order: *gathered,
                        precision,
                    },
                    "out",
                    [c, g * h],
                    e("Y")?
                )
            }
            Linear {
                x,
                rows: kind,
                weight,
                bias,
                tail,
                bounds,
            } => {
                let (m, n, k) = (count(*kind), d("N")?, d("K")?);
                let (residual, gate, act) = match *tail {
                    LinearTail::Plain => (None, None, None),
                    LinearTail::Residual(v) => (Some(v.into()), None, None),
                    LinearTail::Gate(v) => (None, Some(v.into()), None),
                    LinearTail::Activated(a) => (None, None, Some(a)),
                };
                let (min, max) = match *bounds {
                    None => (None, None),
                    Some(LinearBounds::Stored { minimum, maximum }) => {
                        (Some(Source::Weight(minimum)), Some(Source::Weight(maximum)))
                    }
                    Some(LinearBounds::Fixed { minimum, maximum }) => (
                        Some(Source::Constant(Constant::Filled(1, minimum))),
                        Some(Source::Constant(Constant::Filled(1, maximum))),
                    ),
                };
                args.dims(&[("M", m), ("N", n), ("K", k)]);
                args.tensor("x", *x, &[m, k]);
                args.tensor("weight", Source::Weight(*weight), &[n, k]);
                args.optional("bias", bias.map(Source::Weight), &[n]);
                args.optional("residual", residual, &[m, n]);
                args.optional("gate", gate, &[m, n]);
                args.optional("clamp_min", min, &[1]);
                args.optional("clamp_max", max, &[1]);
                call!(
                    vision_linear,
                    vision_linear::Spec {
                        act: activation!(vision_linear, act),
                        a: e("A")?,
                        w: e("W")?,
                        b: e("B")?,
                        y: e("Y")?,
                        has_bias: bias.is_some(),
                        has_residual: residual.is_some(),
                        has_gate: gate.is_some(),
                        has_clamp_min: min.is_some(),
                        has_clamp_max: max.is_some(),
                        precision,
                    },
                    "out",
                    [m, n],
                    e("Y")?
                )
            }
            Clamp {
                x,
                rows: kind,
                minimum,
                maximum,
            } => {
                let (m, n) = (count(*kind), op.width);
                args.dims(&[("M", m), ("N", n)]);
                args.tensor("x", *x, &[m, n]);
                args.tensor("minimum", Source::Weight(*minimum), &[1]);
                args.tensor("maximum", Source::Weight(*maximum), &[1]);
                call!(
                    vision_clamp,
                    vision_clamp::Spec {
                        a: e("A")?,
                        precision
                    },
                    "out",
                    [m, n],
                    e("A")?
                )
            }
            Attention {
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
                let (kv, g, p) = (d("KV")?, d("G")?, d("P")?);
                let w = 4 * p;
                args.dims(&[("M", rows), ("KV", kv), ("G", g), ("P", p)]);
                args.tensor("query", *query, &[rows, kv * g, w]);
                args.tensor("key", *key, &[rows, kv, w]);
                args.tensor("value", *value, &[rows, kv, w]);
                args.optional("query_norm", query_norm.map(Source::Weight), &[w]);
                args.optional("key_norm", key_norm.map(Source::Weight), &[w]);
                args.optional(
                    "value_norm",
                    value_norm.then_some(Source::Constant(Constant::Filled(w, 1f32.to_bits()))),
                    &[w],
                );
                args.tensor("coordinates", Source::Input(Input::Coordinates), &[rows, 2]);
                args.tensor(
                    "spans",
                    Source::Input(match span {
                        VisionAttentionSpan::Window => Input::Windows,
                        VisionAttentionSpan::Full => Input::Image,
                    }),
                    &[rows],
                );
                args.scalar("log_base", log_base.to_f32());
                args.scalar("eps", epsilon.to_f32());
                call!(
                    vision_attention,
                    vision_attention::Spec {
                        unit_scale: *unit_scale,
                        a: e("A")?,
                        has_query_norm: query_norm.is_some(),
                        has_key_norm: key_norm.is_some(),
                        has_value_norm: *value_norm,
                        has_spans: true,
                        precision,
                    },
                    "out",
                    [rows, kv * g, w],
                    e("A")?
                )
            }
            GatedConvolution {
                value,
                gate,
                kernel,
            } => {
                let (h, t) = (d("H")?, d("T")?);
                args.dims(&[("M", rows), ("H", h), ("T", t)]);
                args.tensor("value", *value, &[rows, h]);
                args.tensor("gate", *gate, &[rows, h]);
                args.tensor("weight", Source::Weight(*kernel), &[h, t]);
                args.tensor("neighbors", Source::Input(Input::Neighbors), &[rows, t]);
                call!(
                    vision_gated_convolution,
                    vision_gated_convolution::Spec {
                        a: e("A")?,
                        ke: e("KE")?,
                        precision,
                    },
                    "out",
                    [rows, h],
                    e("A")?
                )
            }
            Pool {
                source,
                rows: kind,
                standard,
                weight,
                scale,
            } => {
                let (m, g, h) = (count(*kind), d("G")?, d("H")?);
                args.dims(&[("M", m), ("G", g), ("H", h)]);
                args.tensor("source", *source, &[m, g, h]);
                // LayerScale is an unbiased standardization and still needs
                // the scale even though its model has no stored bias.
                let sb = standard.map(|(bias, _)| {
                    bias.map(Source::Weight)
                        .unwrap_or(Source::Constant(Constant::Filled(h, 0)))
                });
                args.optional("standard_bias", sb, &[h]);
                args.optional(
                    "standard_scale",
                    standard.map(|(_, s)| Source::Weight(s)),
                    &[h],
                );
                args.scalar("weight", weight.to_f32());
                args.scalar("scale", scale.to_f32());
                call!(
                    vision_pool,
                    vision_pool::Spec {
                        sb: e("SB")?,
                        ss: e("SS")?,
                        has_standard_bias: standard.is_some(),
                        has_standard_scale: standard.is_some(),
                        precision,
                    },
                    "out",
                    [m, h],
                    f32
                )
            }
            Position { source, table } | Registers { source, table } => {
                let h = op.width;
                let l = self.table_rows(*table, h)?;
                let (indices, coefficients) = match &op.operands {
                    Registers { .. } => (Input::RegisterIndices, Input::RegisterCoefficients),
                    _ => (Input::Indices, Input::Coefficients),
                };
                args.dims(&[("M", rows), ("H", h), ("L", l)]);
                args.tensor("source", *source, &[rows, h]);
                args.tensor("table", Source::Weight(*table), &[l, h]);
                args.tensor("indices", Source::Input(indices), &[rows, 4]);
                args.tensor("coefficients", Source::Input(coefficients), &[rows, 4]);
                call!(
                    vision_position,
                    vision_position::Spec {
                        pe: e("PE")?,
                        precision
                    },
                    "out",
                    [rows, h],
                    f32
                )
            }
            PostNormResidual {
                residual,
                projected,
                norm,
                epsilon,
            } => {
                let h = op.width;
                args.dims(&[("M", rows), ("O", rows), ("D", h)]);
                args.tensor("residual", *residual, &[rows, h]);
                args.tensor("projected", *projected, &[rows, h]);
                args.tensor("norm", Source::Weight(*norm), &[h]);
                args.tensor(
                    "out_rows",
                    Source::Constant(Constant::Identity(rows)),
                    &[rows],
                );
                args.scalar("eps", epsilon.to_f32());
                args.scalar("scale", 1.);
                call!(
                    post_norm_residual,
                    post_norm_residual::Spec {
                        nw: e("NW")?,
                        precision
                    },
                    "out",
                    [rows, h],
                    f32
                )
            }
            ResidualAdd { residual, branch } => {
                let h = op.width;
                args.dims(&[("M", rows), ("H", h), ("SN", 1)]);
                args.tensor("residual", *residual, &[rows, 1, h]);
                args.tensor("y", *branch, &[rows, h]);
                args.optional("post", None, &[]);
                args.optional("comb", None, &[]);
                call!(
                    stream_join,
                    stream_join::Spec {
                        mode: stream_join::StreamJoinMode::Single,
                        has_post: false,
                        has_comb: false,
                        precision,
                    },
                    "result",
                    [rows, 1, h],
                    f32
                )
            }
            Frame {
                cells: cell_vals,
                start,
                row_end,
                end,
            } => {
                let h = op.width;
                args.dims(&[("O", output_rows), ("C", cells), ("H", h)]);
                args.tensor("cells", *cell_vals, &[cells, h]);
                args.optional("start", start.map(Source::Weight), &[h]);
                args.optional("row_end", row_end.map(Source::Weight), &[h]);
                args.optional("end", end.map(Source::Weight), &[h]);
                args.tensor("layout", Source::Input(Input::FrameLayout), &[output_rows]);
                call!(
                    vision_frame,
                    vision_frame::Spec {
                        has_start: start.is_some(),
                        has_row_end: row_end.is_some(),
                        has_end: end.is_some(),
                        precision,
                    },
                    "out",
                    [output_rows, h],
                    f32
                )
            }
        }
    }
}

fn maximum(classes: impl IntoIterator<Item = ProgramStorage>) -> ProgramStorage {
    classes
        .into_iter()
        .fold(ProgramStorage::default(), ProgramStorage::most)
}

fn constants<K>(classes: &[Class<K>]) -> Vec<Constant> {
    let mut constants = Vec::new();
    for op in classes.iter().flat_map(|class| &class.ops) {
        for (_, arg) in &op.args.0 {
            if let Arg::Tensor(Source::Constant(c), _) = arg {
                if !constants.contains(c) {
                    constants.push(*c);
                }
            }
        }
    }
    constants
}

fn allocations(values: &[Constant]) -> Result<Vec<u64>, String> {
    values
        .iter()
        .map(|value| {
            value
                .len()
                .checked_mul(4)
                .ok_or_else(|| "vision constant size overflow".into())
        })
        .collect()
}

fn total(bytes: &[u64]) -> Result<u64, String> {
    bytes.iter().try_fold(0u64, |sum, &n| {
        sum.checked_add(n)
            .ok_or_else(|| "vision allocation total overflow".into())
    })
}

pub(crate) struct VisionResources {
    pub(crate) storage: ProgramStorage,
    pub(crate) graphs: LaunchGraphs,
    pub(crate) single_class_recorded: GraphCensus,
    pub(crate) binding_constant_bytes: u64,
    pub(crate) binding_constant_allocations: Vec<u64>,
}

pub(crate) fn checked_vision_family_with_kernels(
    _backend: BackendName,
    load: &ModelLoadPlan,
    description: &VisionDescription,
    plan: &VisionOps,
    patch_rows: impl IntoIterator<Item = u64>,
) -> Result<(VisionResources, HashSet<KernelSpecialization>), String> {
    let projection = Projection::new(description, load)?;
    if &projection.ops != plan {
        return Err("vision plan differs from resident projector".into());
    }
    let mut kernels = HashSet::new();
    let classes = projection.classes(patch_rows, &mut kernels)?;
    let binding_constant_allocations = allocations(&constants(&classes))?;
    Ok((
        VisionResources {
            storage: maximum(classes.iter().map(|c| c.storage)),
            // StepGraphComposer is explicitly uncaptured. No recorded graphs are held.
            graphs: LaunchGraphs::default(),
            single_class_recorded: GraphCensus::default(),
            binding_constant_bytes: total(&binding_constant_allocations)?,
            binding_constant_allocations,
        },
        kernels,
    ))
}

impl Projection<'_> {
    fn classes<P: Prepare>(
        &self,
        rows: impl IntoIterator<Item = u64>,
        prepare: &mut P,
    ) -> Result<Vec<Class<P::Kernel>>, String> {
        let mut seen = HashSet::new();
        let mut classes = Vec::new();
        for patches in rows {
            if !seen.insert(patches) {
                return Err("duplicate vision patch class".into());
            }
            classes.push(self.class(patches, prepare)?);
        }
        if classes.is_empty() {
            return Err("vision program has no patch classes".into());
        }
        Ok(classes)
    }
}

pub struct PreparedVisionGraphs {
    classes: Vec<Class<Arc<dyn VisionKernel>>>,
    registers: u64,
    grid_layout: VisionGridLayout,
    convolution: Option<u64>,
    constants: Vec<Constant>,
}

impl PreparedVisionGraphs {
    pub(crate) fn prepare_classes(
        target_device: &Device,
        load: &ModelLoadPlan,
        description: &VisionDescription,
        patch_rows: impl IntoIterator<Item = u64>,
        precision: &PrecisionContract,
    ) -> Result<Self, SubmitError> {
        let mut catalog =
            TargetCatalog::new(target_device.clone()).map_err(|e| invalid(diagnostic(e)))?;
        catalog.set_precision(precision.clone());
        let projection = Projection::new(description, load).map_err(invalid)?;
        let classes = projection
            .classes(patch_rows, &mut catalog)
            .map_err(invalid)?;
        Ok(Self {
            constants: constants(&classes),
            classes,
            registers: projection.ops.registers,
            grid_layout: projection.ops.grid_layout,
            convolution: projection.ops.convolution,
        })
    }

    pub fn storage(&self) -> ProgramStorage {
        maximum(self.classes.iter().map(|c| c.storage))
    }

    pub fn class_storage(&self) -> impl Iterator<Item = (u64, ProgramStorage)> + '_ {
        self.classes.iter().map(|c| (c.patches, c.storage))
    }

    pub fn binding_constant_allocations(&self) -> Result<Vec<u64>, String> {
        allocations(&self.constants)
    }

    pub fn binding_constant_bytes(&self) -> Result<u64, String> {
        total(&self.binding_constant_allocations()?)
    }

    pub fn max_runtime_slot_demand(
        &self,
        _device: &Device,
    ) -> Result<crate::memory::ClaimDemand, String> {
        let mut maximum = crate::memory::ClaimDemand::default();
        for (_, s) in self.class_storage() {
            let demand = s.activation_demand();
            maximum.device = maximum.device.max(
                demand
                    .device
                    .checked_add(s.output)
                    .ok_or("vision slot storage overflow")?,
            );
            maximum.upload = maximum.upload.max(demand.upload);
        }
        Ok(maximum)
    }

    pub fn output_bytes_max(&self) -> u64 {
        self.storage().output
    }
    pub fn workspace_bytes_max(&self) -> u64 {
        self.storage().workspace
    }

    pub(crate) fn bind_weights(
        self: &Arc<Self>,
        charges: &seismic::Charges,
        resident: &ResidentVision,
    ) -> Result<BoundVisionGraphs, SubmitError> {
        let constants = self
            .constants
            .iter()
            .map(|&c| Ok((c, c.tensor(charges).map_err(invalid)?)))
            .collect::<Result<HashMap<_, _>, SubmitError>>()?;
        let mut weights = HashMap::new();
        let mut steps = Vec::with_capacity(self.classes.len());
        for class in &self.classes {
            for op in &class.ops {
                for (_, arg) in &op.args.0 {
                    if let Arg::Tensor(Source::Weight(role), _) = arg {
                        if let std::collections::hash_map::Entry::Vacant(v) = weights.entry(*role) {
                            v.insert(
                                resident
                                    .weights
                                    .get(*role)
                                    .map_err(invalid)?
                                    .tensor()
                                    .clone(),
                            );
                        }
                    }
                }
            }
            steps.push(
                StepProgram::compile(class.graph.clone(), charges)
                    .map_err(|err| invalid(diagnostic(err)))?,
            );
        }
        Ok(BoundVisionGraphs {
            prepared: self.clone(),
            weights,
            constants,
            steps,
            generation: 0,
        })
    }
}

pub(crate) struct BoundVisionGraphs {
    prepared: Arc<PreparedVisionGraphs>,
    weights: HashMap<WeightRole, Tensor>,
    constants: HashMap<Constant, Tensor>,
    steps: Vec<StepProgram>,
    generation: u64,
}

impl<K> Invocation<K> {
    fn encode<'a>(&self, tensors: &'a [Tensor], output: &'a Tensor) -> DispatchEncoder<'a> {
        let mut encoder = DispatchEncoder::with_capacity(self.args.0.len() + 1, 0);
        let mut tensors = tensors.iter();
        for &(name, ref arg) in &self.args.0 {
            match arg {
                Arg::Dim(dim) => encoder.push_dim(name, *dim),
                Arg::Scalar(scalar) => encoder.push_scalar_f32(name, *scalar),
                Arg::Absent => encoder.push_opt_tensor(name, None, false),
                Arg::Tensor(..) => encoder.push_tensor(
                    name,
                    tensors.next().expect("every tensor argument is bound"),
                    false,
                ),
            }
        }
        encoder.push_tensor(self.output, output, true);
        encoder
    }
}

impl BoundVisionGraphs {
    fn run(
        &mut self,
        patches: u64,
        workspace: &WorkspaceLease,
        output: &OutputLease,
        uploads: VisionGraphUploads<'_>,
    ) -> Result<GraphOutputTensor, SubmitError> {
        let index = self
            .prepared
            .classes
            .iter()
            .position(|c| c.patches == patches)
            .ok_or_else(|| invalid("vision patch class was not prepared"))?;
        let class = &self.prepared.classes[index];
        let mut inputs = HashMap::new();
        for (input, shape, offset) in &class.uploads {
            let mut tensor = workspace
                .upload(input.element(), shape, *offset)
                .map_err(SubmitError::from)?;
            let data = input.data(&uploads);
            tensor.write_from_host(data).map_err(SubmitError::from)?;
            inputs.insert(*input, tensor);
        }
        // The views share an upload allocation. A later write increments
        // its generation, so publish every host shadow after all writes.
        for (input, tensor) in &inputs {
            if input.element() == Element::u32() || input.element() == Element::u64() {
                record_host_tensor_shadow(tensor, input.data(&uploads));
            }
        }
        let mut results: Vec<Tensor> = Vec::with_capacity(class.ops.len());
        let mut arguments = Vec::with_capacity(class.ops.len());
        for op in &class.ops {
            let mut bound = Vec::with_capacity(op.args.0.len());
            for (_, arg) in &op.args.0 {
                let Arg::Tensor(source, shape) = arg else {
                    continue;
                };
                let tensor = match source {
                    Source::Weight(role) => &self.weights[role],
                    Source::Constant(c) => &self.constants[c],
                    Source::Input(i) => &inputs[i],
                    Source::Result(i) => &results[*i],
                    Source::PatchRows(i) => {
                        let registers = self.prepared.registers;
                        let patches = results[*i]
                            .slice_leading(registers, registers + patches)
                            .map_err(SubmitError::from)?;
                        bound.push(patches.reshape(shape).map_err(SubmitError::from)?);
                        continue;
                    }
                };
                bound.push(if tensor.extents() == shape.as_slice() {
                    tensor.clone()
                } else {
                    tensor.reshape(shape).map_err(SubmitError::from)?
                });
            }
            let destination = match op.slot {
                Some(slot) => workspace.region(
                    op.element,
                    &op.shape,
                    class.graph.workspace_placement().slot_offsets[&slot],
                ),
                None => output.region(op.element, &op.shape, 0),
            }
            .map_err(SubmitError::from)?;
            results.push(destination);
            arguments.push(bound);
        }
        let mut actions = NodeActions::new();
        for ((op, tensors), result) in class.ops.iter().zip(&arguments).zip(&results) {
            let encoded = op.encode(tensors, result);
            let selected = op.kernel.select(&encoded).map_err(|error| invalid(diagnostic(error)))?;
            actions.bind_selected(op.node, selected, encoded, None);
        }
        let step = &mut self.steps[index];
        self.generation = self
            .generation
            .checked_add(1)
            .expect("vision submission generation overflow");
        let generations = step.snapshot_generations(self.generation);
        step.execute(None, generations, &HashMap::new(), actions, None)
            .map_err(|err| invalid(diagnostic(err)))?;
        Ok(output.publish(results.pop().expect("projector has a final operation")))
    }
}

pub struct NativeVisionProgram {
    graphs: BoundVisionGraphs,
}

impl NativeVisionProgram {
    pub(crate) fn new(graphs: BoundVisionGraphs) -> Self {
        Self { graphs }
    }

    pub(crate) fn constant_bytes(&self) -> Result<u64, &'static str> {
        self.graphs.constants.values().try_fold(0u64, |sum, t| {
            sum.checked_add(t.storage_bytes())
                .ok_or("vision constants overflow")
        })
    }
    fn execute_graph(
        &mut self,
        core: &VisionLaunchCore,
        workspace: &mut WorkspaceLease,
        output: &mut OutputLease,
    ) -> Result<GraphOutputTensor, SubmitError> {
        let input = core.batch().input();
        let class = core.batch().class_patch_rows();
        let rows = u64::try_from(class).map_err(|_| invalid("vision patch rows exceed u64"))?;
        let spatial = input.spatial();
        let real = spatial.rows();
        let image_rows = i32::try_from(real).map_err(|_| invalid("vision rows exceed i32"))?;
        let prepared = &self.graphs.prepared;
        // The tower's register rows lead: zero pixels, no position blend,
        // and one register table row each.
        let registers = usize::try_from(prepared.registers)
            .map_err(|_| invalid("vision register rows exceed usize"))?;
        let attended =
            i32::try_from(registers + real).map_err(|_| invalid("vision rows exceed i32"))?;
        // The class's rows past the image's are padding: zero inputs, read
        // by no image row (every span lies within the image), and dropped
        // from the published features.
        let padding = class
            .checked_sub(real)
            .ok_or_else(|| invalid("vision image exceeds its class"))?;
        // A tower without a position table blends nothing: its blend inputs
        // have no rows.
        let (indices, coefficients) = match spatial.position_blend() {
            Some(blend) => (
                std::iter::repeat_n(0, registers * blend.indices.len())
                    .chain(
                        (0..real).flat_map(|row| blend.indices.iter().map(move |plane| plane[row])),
                    )
                    .chain(std::iter::repeat_n(0, padding * blend.indices.len()))
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
                std::iter::repeat_n(0.0, registers * blend.coefficients.len())
                    .chain(
                        (0..real)
                            .flat_map(|row| blend.coefficients.iter().map(move |plane| plane[row])),
                    )
                    .chain(std::iter::repeat_n(0.0, padding * blend.coefficients.len()))
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>(),
            ),
            None => (Vec::new(), Vec::new()),
        };
        // `attended` bounds the register rows.
        let register_indices = (0..registers as i32)
            .flat_map(|row| [row, 0, 0, 0])
            .chain(std::iter::repeat_n(0, class * 4))
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>();
        let register_coefficients = std::iter::repeat_n([1.0f32, 0.0, 0.0, 0.0], registers)
            .flatten()
            .chain(std::iter::repeat_n(0.0, class * 4))
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let pairs = |pairs: &[[i32; 2]], pad: [i32; 2]| {
            std::iter::repeat_n(&[0, 0], registers)
                .chain(pairs)
                .chain(std::iter::repeat_n(&pad, padding))
                .flatten()
                .copied()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let coordinates = pairs(spatial.attention_coordinates(), [0, 0]);
        // A padding row reads the last image row's window, so a tile's key
        // walk stays within the image. (Windows take no register rows.)
        let windows = spatial.window_ranges();
        let window_spans = pairs(windows, windows.last().copied().unwrap_or([0, image_rows]));
        let image_spans = std::iter::repeat_n([0, attended], registers + class)
            .flatten()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>();
        // Result row q of the merger reads the tower row named by the
        // single-owner `VisionGridLayout::merge_order`, encoding omitted
        // ZeroPad / class-padding slots as `Option::None` (`u32::MAX`).
        let cell_rows = usize::try_from(prepared.grid_layout.cell_rows())
            .map_err(|_| invalid("vision merge area exceeds usize"))?;
        let class_cells = class / cell_rows;
        let order = prepared
            .grid_layout
            .merge_order(input.grid(), spatial.patch_order(), class_cells)
            .map_err(|error| invalid(error.to_string()))?
            .into_iter()
            .map(|slot| if slot < 0 { u32::MAX } else { slot as u32 })
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let layout = match prepared
            .grid_layout
            .feature_layout(input.grid())
            .map_err(|error| invalid(error.to_string()))?
        {
            Some(mut rows_layout) => {
                let capacity = usize::try_from(
                    prepared
                        .grid_layout
                        .class_output_rows(class_cells as u64)
                        .map_err(|error| invalid(error.to_string()))?,
                )
                .map_err(|_| invalid("vision class output rows exceed usize"))?;
                if rows_layout.len() > capacity {
                    return Err(invalid("vision framed output exceeds class capacity"));
                }
                rows_layout.resize(capacity, FEATURE_LAYOUT_PAD);
                rows_layout
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>()
            }
            None => Vec::new(),
        };
        let neighbors = match prepared.convolution {
            Some(side) => {
                let [_, height, width] = input.grid();
                convolution_neighbors(
                    spatial.attention_coordinates(),
                    [height, width],
                    side,
                    class,
                )?
            }
            None => Vec::new(),
        };
        let pixels = input.pixels().data();
        let pixel_row = pixels.len() / real.max(1);
        let pixels = std::iter::repeat_n(0, registers * pixel_row)
            .chain(pixels.iter().copied())
            .chain(std::iter::repeat_n(0, padding * pixel_row))
            .collect::<Vec<_>>();
        self.graphs.run(
            rows,
            workspace,
            output,
            VisionGraphUploads {
                pixels: &pixels,
                indices: &indices,
                coefficients: &coefficients,
                register_indices: &register_indices,
                register_coefficients: &register_coefficients,
                coordinates: &coordinates,
                window_spans: &window_spans,
                image_spans: &image_spans,
                order: &order,
                layout: &layout,
                neighbors: &neighbors,
            },
        )
    }
}

/// The tower row holding each of the `side`² taps (raster order of the
/// window centred on the row) of every row of a class of `class` rows, or
/// -1 past the image's edges and for padding rows. Image rows are placed on
/// the `[height, width]` patch grid by their rotary coordinates.
fn convolution_neighbors(
    coordinates: &[[i32; 2]],
    [height, width]: [usize; 2],
    side: u64,
    class: usize,
) -> Result<Vec<u8>, SubmitError> {
    let side =
        usize::try_from(side).map_err(|_| invalid("vision convolution side exceeds usize"))?;
    let reach = side / 2;
    let place = |[y, x]: [i32; 2]| {
        let (y, x) = (usize::try_from(y).ok()?, usize::try_from(x).ok()?);
        (y < height && x < width).then_some((y, x))
    };
    let mut grid = vec![-1i32; height * width];
    for (row, &coordinate) in coordinates.iter().enumerate() {
        let (y, x) = place(coordinate).ok_or_else(|| invalid("vision row lies off its grid"))?;
        grid[y * width + x] = i32::try_from(row).map_err(|_| invalid("vision rows exceed i32"))?;
    }
    let mut neighbors = Vec::with_capacity(class * side * side);
    for &coordinate in coordinates {
        let (y, x) = place(coordinate).ok_or_else(|| invalid("vision row lies off its grid"))?;
        for dy in 0..side {
            for dx in 0..side {
                let (ny, nx) = ((y + dy).checked_sub(reach), (x + dx).checked_sub(reach));
                neighbors.push(match (ny, nx) {
                    (Some(ny), Some(nx)) if ny < height && nx < width => grid[ny * width + nx],
                    _ => -1,
                });
            }
        }
    }
    neighbors.resize(class * side * side, -1);
    Ok(neighbors.into_iter().flat_map(i32::to_le_bytes).collect())
}

struct VisionGraphUploads<'a> {
    pub pixels: &'a [u8],
    pub indices: &'a [u8],
    pub coefficients: &'a [u8],
    pub register_indices: &'a [u8],
    pub register_coefficients: &'a [u8],
    pub coordinates: &'a [u8],
    pub window_spans: &'a [u8],
    pub image_spans: &'a [u8],
    pub order: &'a [u8],
    pub layout: &'a [u8],
    pub neighbors: &'a [u8],
}

impl VisionProgram for NativeVisionProgram {
    type Submission = ReadySubmission<VisionLaunchCore, WorkspaceLease, GraphOutputTensor>;
    fn submit(
        &mut self,
        mut launch: ValidatedVisionLaunch,
    ) -> Result<Self::Submission, (SubmitError, ValidatedVisionLaunch)> {
        let result = {
            let (core, workspace, output) = launch.execution_parts_mut();
            self.execute_graph(core, workspace, output)
        };
        let features = match result {
            Ok(features) => features,
            Err(error) => return Err((error, launch)),
        };
        let (core, workspace, _) = launch.into_submission_parts();
        Ok(ReadySubmission::new(core, workspace, features))
    }
}

#[cfg(test)]
mod tests {
    use super::convolution_neighbors;

    fn decode(bytes: &[u8]) -> Vec<i32> {
        bytes
            .chunks_exact(4)
            .map(|word| i32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    }

    /// A 4 × 4 patch grid held in 2 × 2 cell order: each row's 3 × 3 window
    /// (raster order) names the tower rows of its grid neighbours, -1 past
    /// the edges, and padding rows read nothing.
    #[test]
    fn neighbours_follow_the_grid_through_cell_order() {
        let mut coordinates = Vec::new();
        for cell_y in 0..2 {
            for cell_x in 0..2 {
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    coordinates.push([2 * cell_y + dy, 2 * cell_x + dx]);
                }
            }
        }
        let class = coordinates.len() + 2;
        let neighbors = decode(&convolution_neighbors(&coordinates, [4, 4], 3, class).unwrap());
        assert_eq!(neighbors.len(), class * 9);
        let window = |row: usize| &neighbors[row * 9..][..9];
        // (0, 0): only the lower-right 2 × 2 of its window is on the grid.
        assert_eq!(window(0), [-1, -1, -1, -1, 0, 1, -1, 2, 3]);
        // (1, 1): its lower-right neighbour (2, 2) opens the fourth cell.
        assert_eq!(window(3), [0, 1, 4, 2, 3, 6, 8, 9, 12]);
        assert!(neighbors[16 * 9..].iter().all(|tap| *tap == -1));
        assert!(convolution_neighbors(&[[4, 0]], [4, 4], 3, 1).is_err());
    }
}

/// Reconstruct live ranges from the actual consumer operands, independently
/// of the composer's scratch placement. An overwrite of any live producer
/// would corrupt a residual, attention branch or merge.
#[cfg(test)]
pub(crate) fn verify_vision_classes(
    load: &ModelLoadPlan,
    description: &VisionDescription,
    classes: &[u64],
) -> Result<(), String> {
    let projection = Projection::new(description, load)?;
    let mut kernels = HashSet::new();
    let mut observed = ProgramStorage::default();
    for &patches in classes {
        let class = projection.class(patches, &mut kernels)?;
        let mut last: Vec<_> = (0..class.ops.len()).collect();
        for (dst, op) in class.ops.iter().enumerate() {
            for (_, arg) in &op.args.0 {
                if let Arg::Tensor(Source::Result(i) | Source::PatchRows(i), _) = arg {
                    last[*i] = dst;
                }
            }
        }
        let mut live = Vec::new();
        for (i, op) in class.ops.iter().enumerate() {
            let len = op
                .element
                .canonical_byte_len(&op.shape)
                .map_err(diagnostic)?;
            if let Some(slot) = op.slot {
                let start = class.graph.workspace_placement().slot_offsets[&slot];
                let end = start.checked_add(len).ok_or("vision scratch overflow")?;
                live.retain(|&(until, _, _)| until >= i);
                if live.iter().any(|&(_, a, b)| a < end && start < b) {
                    return Err(format!("class {patches} overwrites a live tensor at {i}"));
                }
                live.push((last[i], start, end));
                if end > class.storage.workspace {
                    return Err(format!(
                        "class {patches} scratch exceeds reservation at {i}"
                    ));
                }
            } else if i + 1 != class.ops.len() || len != class.storage.output {
                return Err("invalid retained vision result".into());
            }
        }
        let mut used = 0;
        for (input, shape, offset) in &class.uploads {
            if *offset < used || offset % ARENA_ALIGN_BYTES != 0 {
                return Err(format!("invalid upload region for {input:?}"));
            }
            used = offset
                .checked_add(
                    input
                        .element()
                        .canonical_byte_len(shape)
                        .map_err(diagnostic)?,
                )
                .ok_or("upload size overflow")?;
        }
        if used != class.storage.upload {
            return Err("vision uploads differ from reservation".into());
        }
        observed = observed.most(class.storage);
    }
    let plan = projection.ops;
    let (resources, planned) = checked_vision_family_with_kernels(
        BackendName::Cpu,
        load,
        description,
        &plan,
        classes.iter().copied(),
    )?;
    if kernels != planned || observed != resources.storage {
        return Err("projector class layouts disagree with family reservation".into());
    }
    Ok(())
}
