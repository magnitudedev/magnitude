#[cfg(test)]
use super::classes::BlockClass;
use super::{
    classes::{ServedForm, StagedClass, block_routed},
    heap::owned_vectors_heap,
    weights::{BankPort, BlockWeights, GraphTimeline, PlannedWeights, WeightPart, WeightPort, activation, weight_port},
};
use crate::{
    MixerProgramSlot, ModelLoadPlan, StateResourcePlan, TargetBlockProgramSlot,
    native::{AttestedTargetBlock, OutputScales},
    operators::{
        ExitMix, block,
        block::{
            BlockState, FeedForwardGraph, MixerEntries, SublayerGraph, SublayersNumbers,
            SublayersTopology,
        },
        ngram::graph::{CheckedNGramEntries, NGramEntries, NGramStepPorts},
        paired_block,
        per_layer::graph::{CheckedPerLayerEntries, PerLayerEntries},
        routed::{
            fused_graph::OperandOut,
            split::{self, OnceStage, PassPorts, RunStage, SplitBuild, SplitForm, SplitLayer, SplitPorts, Stage},
            streamed::{BankGraph, BankGraphEntries, CheckedBankEntries, LayerBank},
        },
        streams::{
            ResidualCarry, SinkhornExit, StreamsGeometry, StreamsMixing,
            graph::{
                CheckedStreamsEntries, MixingEntries, StreamsEntries, collapse, mix_site,
                static_read, widen,
            },
        },
    },
    programs::{
        graph::{
            GraphError,
            draft::{Certified, ElementBoundDraft, GraphDraft},
            facts::{FactIndex, FactSink, Numbers, RealIndex, TableIndex, constant, constant_reals},
            tap::{TapEntry, TapPorts, TapPositions, Taps},
        },
        native_constants::{FamilyConstants, GraphConstant},
    },
};
use magnitude_family_contracts::{Decoder, ExitNorm, SublayerIndex, WeightKind, WeightRole, WeightScope};
#[cfg(test)]
use seismic::{NativeGraphMetadata, NativeGraphStorageBytes};
use seismic::{
    Argument, BackendName, Device, Dim, Element, HostHeap, NativeGraphLayout,
    NativeGraphPlan, NativePort, NativeTimelinePort, OperandCarry, OperandForms, Table,
    WorkflowTensor,
};
use std::sync::Arc;

/// Whether the prefill graphs of `slot`'s block come in classes that list
/// their launch's history row tiles: an attention block's that may
/// (`attention::graph::lists_history_tiles`), where the plan's device of
/// `backend` reads its heads' history decoded.
fn slot_lists(
    state: &StateResourcePlan,
    backend: BackendName,
    slot: TargetBlockProgramSlot,
) -> bool {
    match slot.mixer() {
        crate::MixerProgramSlot::Attention(binding) => {
            crate::operators::attention::graph::lists_history_tiles(binding)
                && state.lists_history_tiles(
                    backend,
                    binding.shape.widths.width,
                    binding.selection.is_some(),
                )
        }
        _ => false,
    }
}

/// The rows of the one class an operand carry exists in: a decode step's,
/// whose block graphs run whole (`BlockGraphInputs::split`). The carry's
/// forms are its reader's at these rows, one choice there.
pub(super) const CARRIED_ROWS: u64 = 1;

/// One block boundary's operand carry at the decode class
/// (`seismic::OperandCarry`), as the graphs on both of its sides declare it
/// (`block_carries`): its reader's input norm's resident element, and the
/// epsilon the reader normalizes under, as its projection reads it (an
/// `f32`, held by its bits). Block L's fused routed output forms block
/// L+1's operand into the carry's ports, and block L+1's projection reads
/// it there in place of its formation launch.
///
/// The forms the operand is carried in (`seismic::OperandForms`) are the
/// reader's kernel's at the carried rows, a tuning outcome. `R` is what a
/// side holds of them, one of three by what is known where it stands:
/// - the reader's mixer binding (`MixerProgramSlot`), in a family's
///   outline: a load prepares one set of kernels per binding
///   (`AttestedTarget`), so sides naming one reader are carried in one
///   form, whichever it is, and blocks share a sealed graph only over
///   equal readers (`BlockGraphShape`);
/// - nothing (`()`), in a graph built to be sized: a carry's ports and
///   everything a graph reserves for it are the same in every form;
/// - the forms themselves, in a graph of kernels, whose seal writes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CarrySide<R = ()> {
    reader: R,
    norm: Element,
    epsilon: u32,
}

impl<R> CarrySide<R> {
    pub(super) fn new(reader: R, norm: Element, epsilon: f32) -> Self {
        Self { reader, norm, epsilon: epsilon.to_bits() }
    }

    fn epsilon(&self) -> f32 {
        f32::from_bits(self.epsilon)
    }

    /// The side holding `reader` of its reader's forms.
    fn reading<S>(self, reader: S) -> CarrySide<S> {
        CarrySide { reader, norm: self.norm, epsilon: self.epsilon }
    }
}

/// The operand carries of a block's decode graphs (`block_carries`): the
/// one it reads, formed by the block before (none into block 0), and the
/// one it writes, which the block after reads (none out of the last block).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BlockCarries<R = ()> {
    pub(super) carry_in: Option<CarrySide<R>>,
    pub(super) carry_out: Option<CarrySide<R>>,
}

impl<R> Default for BlockCarries<R> {
    fn default() -> Self {
        Self { carry_in: None, carry_out: None }
    }
}

impl<R> BlockCarries<R> {
    /// The carries as a graph built to be sized declares them: in no form.
    fn sized(self) -> BlockCarries {
        BlockCarries {
            carry_in: self.carry_in.map(|side| side.reading(())),
            carry_out: self.carry_out.map(|side| side.reading(())),
        }
    }
}

impl BlockCarries {
    /// The carries in the forms `forms` gives of each one's reader, the
    /// block that many after this one: 0 its own, which reads the carry in;
    /// 1 the next, which reads the carry out (as `carried_norm` names
    /// their norms).
    fn formed<F, E>(self, mut forms: impl FnMut(u32) -> Result<F, E>) -> Result<BlockCarries<F>, E> {
        let mut formed = |side: Option<CarrySide>, reader: u32| {
            side.map(|side| Ok::<_, E>(side.reading(forms(reader)?))).transpose()
        };
        Ok(BlockCarries { carry_in: formed(self.carry_in, 0)?, carry_out: formed(self.carry_out, 1)? })
    }
}

/// The input norm a carry's operand is formed under, as a block graph
/// names it relative to its block (`relative_scope`): the reading block's
/// own (block 0), or the next block's (block 1) in the graph that forms it.
/// Through `block_scope`, the two sides of one boundary name one weight.
pub(super) fn carried_norm(block: u32) -> WeightPort {
    WeightPort {
        role: WeightRole {
            scope: WeightScope::TargetSublayer(SublayerIndex { block, sublayer: 0 }),
            kind: WeightKind::InputNorm,
        },
        part: WeightPart::Values,
    }
}

/// An operand carry a block graph declares: its ports, which each run
/// binds, the forms `F` its graph names it in (`GraphDraft::Forms`), and
/// the norm weight port its operand is formed under.
#[derive(Clone)]
pub(crate) struct CarryPorts<F = OperandForms> {
    pub carry: OperandCarry,
    pub forms: F,
    pub norm: WeightPort,
}

/// Certify the boundary between block `index`'s decode graph `from` and
/// block `index + 1`'s decode graph `to`, which a step runs one after the
/// other in either form each block has there (tapped or untapped, whole or
/// resident): `from` carries out exactly where `to` carries in, at one
/// activation, and the norms the two name relative to their blocks are,
/// through `block_scope`, one weight: block `index + 1`'s input norm.
///
/// # Panics
///
/// Where `from` writes the operand in other forms than `to` reads it in.
/// Each sealed its side in the forms of the kernels of its carry's reader
/// (`BlockCarries::formed`), and blocks hold one sealed graph only over
/// equal readers (`BlockGraphShape`), whose kernels are one preparation's:
/// two forms at one boundary mean kernels of one binding that differ.
pub(super) fn certify_carry<P, Q>(
    index: usize,
    from: &PreparedTargetBlockGraph<P>,
    to: &PreparedTargetBlockGraph<Q>,
) -> Result<(), String> {
    let next = index + 1;
    let (out, into) = match (&from.operand, &to.operand_in) {
        (None, None) => return Ok(()),
        (Some(out), Some(into)) => (out, into),
        (out, into) => {
            return Err(format!(
                "block {index}'s decode graph carries out {} operand, block {next}'s carries in {}",
                if out.is_some() { "an" } else { "no" },
                if into.is_some() { "one" } else { "none" },
            ));
        }
    };
    let named = |ports: &CarryPorts, block: usize| {
        let role = ports.norm.role;
        super::prepared::block_scope(role.scope, block).map(|scope| WeightPort { role: WeightRole { scope, ..role }, part: ports.norm.part })
    };
    let (formed, read) = (named(out, index)?, named(into, next)?);
    let own = WeightPort {
        role: WeightRole { scope: super::prepared::block_scopes(next)?[0], kind: WeightKind::InputNorm },
        part: WeightPart::Values,
    };
    if formed != read || read != own {
        return Err(format!(
            "block {index} forms its carried operand under {formed:?}, block {next} reads it under {read:?}, not its input norm"
        ));
    }
    if out.carry.activation != into.carry.activation {
        return Err(format!(
            "block {index} carries an operand at {:?}, block {next} reads one at {:?}",
            out.carry.activation, into.carry.activation
        ));
    }
    assert_eq!(
        out.forms, into.forms,
        "block {index} carries its operand out in other forms than block {next}'s kernels read it in"
    );
    Ok(())
}

/// A prepared block graph and the ports of its stage (`StagePorts`): a
/// run's stage's (`P`, a split layer's front's or back's, none of a whole
/// block's or a fill's), or its group's pass's (`PassGraph`). Its weights,
/// banks and parks name their scopes relative to its block
/// (`relative_scope`), so equal-shape blocks share it, each binding its own
/// (`block_scope`).
#[derive(Clone)]
pub(crate) struct PreparedTargetBlockGraph<P = Option<SplitPorts>> {
    pub residual: Option<WorkflowTensor>,
    pub plan: NativeGraphPlan,
    /// The carry it reads: none of a pass, which reads only crossed rows.
    pub hidden: Option<ResidualCarry<NativePort>>,
    pub weights: Vec<(WeightPort, NativePort)>,
    /// The bank ports of a block whose routed layer streams its experts.
    pub banks: Vec<(BankPort, NativePort)>,
    /// The park nodes before its calls that wait for the host, and the
    /// publications after its site requests, each with the scope of its
    /// streamed layer relative to the block (`relative_scope`), which each
    /// run binds (`crate::experts::Parks`).
    pub parks: Vec<(GraphTimeline, NativeTimelinePort<seismic::timeline::Parks>)>,
    /// Host constants bound statically with the weights.
    pub constants: Vec<GraphConstant>,
    /// The span marks at its ends where it is a whole block whose routed
    /// layer streams (`BlockGraphParts::span`).
    pub span: Option<(usize, usize)>,
    /// The block's state and control ports: its mixer's history or bank,
    /// and its n-gram input's bank (a block's back keeps only the latter).
    pub state: BlockState,
    /// The draft taps of a tapped block that this graph writes.
    pub taps: Option<TapPorts>,
    /// The per-layer rows port of a block with a per-layer input sublayer.
    pub per_layer: Option<NativePort>,
    /// What each step binds of a block with an n-gram input.
    pub ngram: Option<NGramStepPorts>,
    /// Per-row media mask (`LaunchControl::MediaMask`, `[rows] i32`), present
    /// when a vision-capable block runs `Router::media_bias` or
    /// `NGramMedia::Blocking`.
    pub media_mask: Option<NativePort>,
    /// What a run binds of a graph that sets its step word: its sequence and,
    /// of a decode graph, its token rows (`StreamedLayer::step`).
    pub step_inputs: Option<crate::operators::routed::streamed::StepInputs>,
    /// The ports of a split block's stage of the values it crosses, which
    /// each run binds to its chain region's rows of the crossing buffers
    /// and a pass to its rows of them, and of the merged values a back
    /// combines from and a pass writes (`StagePorts`).
    pub ports: P,
    /// The graph's output: the block's new carry (the last block's exit
    /// row, which carries no pre), or a front's carry after its mixer,
    /// which its back reads as its `hidden`; a pass's merged rows.
    pub output: ResidualCarry<WorkflowTensor>,
    /// The next block's operand its output forms (`BlockCarries::carry_out`).
    pub operand: Option<CarryPorts>,
    /// The operand its mixer's projection reads, formed by the block before
    /// (`BlockCarries::carry_in`).
    pub operand_in: Option<CarryPorts>,
    /// Unified CUDA 3-tier streamed decode ports and top-level `WAIT_VALUE_32`
    /// / `WRITE_VALUE_32(completed_gen)` timeline nodes (present on `RunStage::Whole`
    /// decode graphs of partial CUDA `Placer::Tier` banks).
    pub unified_decode: Option<crate::operators::routed::streamed::UnifiedDecodePorts>,
}

/// A sealed block graph, by the ports its stage formed: a run's stage's or
/// its group's pass's.
pub(super) enum SealedBlockGraph {
    Run(Arc<PreparedTargetBlockGraph>),
    Pass(Arc<PreparedTargetBlockGraph<PassGraph>>),
}

/// The ports of a block graph of a stage ([`Stage`]): a run's, which a
/// split layer's front or back crosses or merges values through (none of a
/// whole block's or a fill's), or its merge set's pass's, with the expert
/// tiles its merged experts hold. A prepared graph is held by which of the
/// two it has, so a run's graph and a pass's are apart by type.
enum StagePorts {
    Run(Option<SplitPorts>),
    Pass(PassPorts, Dim),
}

/// A prepared pass's ports, and the expert tiles of the merged experts it
/// writes, as its graph was built: what each pass binds of the group's
/// merged buffers.
#[derive(Clone)]
pub(crate) struct PassGraph {
    pub ports: PassPorts,
    pub blocks: u64,
}

/// A block's prepared graphs: a run's stages' graph of each class, and its
/// group's pass's of each length (`Passes::lengths`), each ascending; and a
/// tapped block's untapped run stages' graph of each class a launch none of
/// whose rows demands features takes (`FamilyOutline::untapped`), ascending,
/// which such a launch runs in place of its own. A vector of exactly each:
/// what the plan counted (`block_graph_storage`). Graphs that share a sealed
/// plan share the prepared graph.
#[derive(Clone)]
pub(super) struct BlockGraphs {
    pub(super) runs: Vec<(StagedClass, Arc<PreparedTargetBlockGraph>)>,
    pub(super) passes: Vec<(u64, Arc<PreparedTargetBlockGraph<PassGraph>>)>,
    pub(super) untapped: Vec<(StagedClass, Arc<PreparedTargetBlockGraph>)>,
}

impl SealedBlockGraph {
    /// The block graph `inputs` names, built from its split at the model's
    /// own numbers over the load's weights into `layout`, its operand
    /// carries in the forms `forms` gives of each one's reader's kernels
    /// (`BlockCarries::formed`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare<'a>(
        device: &Device,
        handle: &'a AttestedTargetBlock,
        tap: Option<(u64, TapEntry<'a, seismic::NativeGraph>)>,
        slot: TargetBlockProgramSlot,
        inputs: BlockGraphInputs<'_>,
        forms: impl FnMut(u32) -> Result<OperandForms, String>,
        submission: crate::programs::graph::SubmissionMode,
        layout: &NativeGraphLayout,
        family: &FamilyConstants,
    ) -> Result<Self, String> {
        let stage = inputs.stage;
        let text = |error: GraphError| error.to_string();
        let planned = inputs.weights().map_err(text)?;
        let mut graph = device.native_graph_with_layout(layout);
        let mut weights = Vec::new();
        let mut constants = Vec::new();
        let mut banks = Vec::new();
        let mut parks = Vec::new();
        let mut unified_decode = None;
        let use_unified = inputs.bank_unified_decode(device.backend());
        let bank = layer_bank(
            stage,
            handle.bank.as_ref().map(|bank| BankGraphEntries::for_backend(bank, device.backend())),
            &mut banks,
            &mut parks,
            use_unified.then_some(&mut unified_decode),
        );
        let (shape, numbers) = inputs
            .constant_split(slot, &bank, tap.as_ref().map(|(width, tap)| (*width, tap.positions)), forms)
            .map_err(text)?;
        let hidden = numbers
            .input
            .clone()
            .map(|carry| carry.try_map(|width| GraphDraft::port(&mut graph, Element::f32(), &[&numbers.sublayers.rows, &width])))
            .transpose()
            .map_err(|error| error.to_string())?;
        let entries = BlockEntries {
            tap: tap.map(|(_, tap)| tap),
            mixer: (&handle.mixer).into(),
            feed_forward: FeedForwardGraph { entries: handle.feed_forward.as_ref().map(Into::into), bank },
            per_layer: handle.per_layer.as_ref().map(Into::into),
            ngram: handle.ngram.as_ref().map(Into::into),
            streams: handle.streams.as_ref().map(Into::into),
        };
        let parts = block_graph(
            &mut graph,
            entries,
            hidden.as_ref().map(ResidualCarry::as_ref),
            &shape,
            &numbers,
            &planned,
            &mut weights,
            &mut constants,
        )
        .map_err(text)?;
        if let Some(unified) = &mut unified_decode {
            unified.completed_gen = Some(graph.timeline(seismic::timeline::Signal));
        }
        // A graph sealed once stores what it computes; other runs export their carry.
        if matches!(stage, Stage::Run(_)) {
            graph.export(&parts.output.rows).map_err(|error| error.to_string())?;
            if let Some(pre) = &parts.output.pre {
                graph.export(pre).map_err(|error| error.to_string())?;
            }
        }
        if let Some(residual) = &parts.residual {
            graph.export(residual).map_err(|error| error.to_string())?;
        }
        let mode = match stage {
            Stage::Run(_) => submission,
            Stage::Once(_) if inputs.load.direct_prefill_once() => {
                crate::programs::graph::SubmissionMode::Direct
            }
            Stage::Once(_) => crate::programs::graph::SubmissionMode::Graphed,
        };
        let plan = crate::programs::graph::seal_plan_with_mode(graph, mode)
            .map_err(|error| error.to_string())?;
        // The graph's constants are the family's values, and its vectors
        // hold exactly their elements: what it owns then follows from its
        // topology (`owned_vectors_heap`).
        for constant in &mut constants {
            family.share(constant);
        }
        let mut state = parts.state;
        weights.shrink_to_fit();
        banks.shrink_to_fit();
        parks.shrink_to_fit();
        constants.shrink_to_fit();
        state.shrink_to_fit();
        // The graph, of the ports its stage formed.
        macro_rules! graph {
            ($ports:expr) => {
                Arc::new(PreparedTargetBlockGraph {
                    plan,
                    hidden,
                    weights,
                    banks,
                    parks,
                    constants,
                    span: parts.span,
                    state,
                    taps: parts.taps,
                    per_layer: parts.per_layer,
                    ngram: parts.ngram,
                    media_mask: parts.media_mask,
                    step_inputs: parts.step_inputs,
                    ports: $ports,
                    residual: parts.residual,
                    output: parts.output,
                    operand: parts.operand,
                    operand_in: parts.operand_in,
                    unified_decode,
                })
            };
        }
        Ok(match parts.ports {
            StagePorts::Run(ports) => Self::Run(graph!(ports)),
            StagePorts::Pass(ports, blocks) => Self::Pass(graph!(PassGraph { ports, blocks: blocks.fixed() })),
        })
    }
}

impl<P> PreparedTargetBlockGraph<P> {
    /// The host heap of the vectors this graph owns, at their capacities.
    /// Its plan is counted apart (`NativeGraphPlan::host_heap`), and its
    /// constants' values are the family's (`FamilyConstants`).
    pub(super) fn owned_heap(&self) -> HostHeap {
        owned_vectors_heap(
            self.weights.capacity(),
            self.banks.capacity(),
            self.parks.capacity(),
            self.constants.capacity(),
            self.state.capacities(),
        )
    }
}

/// Everything a block graph is built from apart from its kernel entries.
#[derive(Clone, Copy)]
pub(super) struct BlockGraphInputs<'a> {
    pub(super) load: &'a ModelLoadPlan,
    pub(super) geometry: &'a Decoder,
    pub(super) state: &'a StateResourcePlan,
    pub(super) block_index: usize,
    pub(super) rows: u64,
    pub(super) segments: u64,
    pub(super) slots: u64,
    pub(super) listed: u64,
    pub(super) scored: bool,
    pub(super) output_scales: OutputScales,
    pub(super) stage: Stage,
    /// The rows a pass groups (`group_pass_rows`).
    pub(super) capacity: u64,
    /// Whether the graph exports the block's output residual beside its
    /// output: the exit block's, for a head conditioned on it
    /// (`FamilyOutline::exports_residual`).
    pub(super) residual: bool,
    /// The block's operand carries (`FamilyOutline::carries`), which its
    /// graphs of a one-row class declare.
    pub(super) carries: BlockCarries<MixerProgramSlot>,
    /// How the block is served (`FamilyOutline::served`): its streamed
    /// layer's decode splits hits from misses (`RunStage::DecodeHits`) only
    /// where its form does, so its graphs bind the masked-write down
    /// projection exactly there.
    pub(super) served: ServedForm,
}

impl<'a> BlockGraphInputs<'a> {
    /// The inputs of block `block_index`'s graph of `staged`, at unit output
    /// scales: scalar arguments leave its checked shapes and storage alone.
    /// The block carries `carries` (`FamilyOutline::carries`) and is served
    /// as `served` (`FamilyOutline::served`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn of_class(
        load: &'a ModelLoadPlan,
        geometry: &'a Decoder,
        state: &'a StateResourcePlan,
        block_index: usize,
        ((rows, segments, slots, listed, scored), stage): StagedClass,
        capacity: u64,
        carries: BlockCarries<MixerProgramSlot>,
        served: ServedForm,
    ) -> Self {
        Self {
            load,
            geometry,
            state,
            block_index,
            rows,
            segments,
            slots,
            listed,
            scored: scored > 0,
            output_scales: OutputScales { mixer: 1.0, feed_forward: 1.0, per_layer: 1.0 },
            stage,
            capacity,
            residual: false,
            carries,
            served,
        }
    }
}

/// What a block graph's builder branches on apart from its kernel entries
/// (`BlockGraphInputs::split`): its stage, whether it exports its residual,
/// its draft taps' positions and element, its routed layer's crossing, the
/// decoder exit it ends with (the last block of residual streams), its
/// sublayers' and its operand carries, in the forms `F` its graph names
/// them in (`GraphDraft::Forms`). No model number.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct BlockShape<R = Argument<f64>, T = Table, F = ()> {
    stage: Stage,
    /// Block 0, which widens the embedded rows into residual streams.
    first: bool,
    residual: bool,
    tap: Option<TapPositions>,
    activation: Element,
    split: Option<SplitForm>,
    exit: Option<ExitTopology<R>>,
    sublayers: SublayersTopology<R, T>,
    /// The operand carries it declares: the block's
    /// (`BlockGraphInputs::carries`) in a whole run of one row, the decode
    /// step's, where the consumer's projection pairs (`M == 1`); none in
    /// every other graph.
    carries: BlockCarries<F>,
}

impl<R, T, F> BlockShape<R, T, F> {
    /// It with its tables `f` of its own (`SublayersTopology::tables`).
    fn tables<U>(self, f: impl FnMut(T) -> U) -> BlockShape<R, U, F> {
        BlockShape {
            stage: self.stage,
            first: self.first,
            residual: self.residual,
            tap: self.tap,
            activation: self.activation,
            split: self.split,
            exit: self.exit,
            sublayers: self.sublayers.tables(f),
            carries: self.carries,
        }
    }
}

impl<R, T> BlockShape<R, T> {
    /// It as a graph of kernels declares it: its carries in the forms
    /// `forms` gives (`BlockCarries::formed`).
    fn formed<F, E>(self, forms: impl FnMut(u32) -> Result<F, E>) -> Result<BlockShape<R, T, F>, E> {
        Ok(BlockShape {
            stage: self.stage,
            first: self.first,
            residual: self.residual,
            tap: self.tap,
            activation: self.activation,
            split: self.split,
            exit: self.exit,
            sublayers: self.sublayers,
            carries: self.carries.formed(forms)?,
        })
    }
}

impl<R, T, F> Numbers<R> for BlockShape<R, T, F> {
    type Of<E> = BlockShape<E, T, F>;
    fn map<E>(self, f: &mut impl FnMut(R) -> E) -> BlockShape<E, T, F> {
        BlockShape {
            stage: self.stage,
            first: self.first,
            residual: self.residual,
            tap: self.tap,
            activation: self.activation,
            split: self.split,
            exit: self.exit.map(|exit| match exit {
                ExitTopology::LowRank { epsilon } => ExitTopology::LowRank { epsilon: f(epsilon) },
                ExitTopology::Collapse(exit) => ExitTopology::Collapse(exit),
                ExitTopology::Static => ExitTopology::Static,
            }),
            sublayers: self.sublayers.map(f),
            carries: self.carries,
        }
    }
}

/// The decoder's exit at the end of the last block of residual streams: a
/// low-rank exit site at its norm's epsilon, whose partials the readout
/// sums, or the collapse of Sinkhorn streams by the last site's pre or into
/// their mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ExitTopology<R> {
    LowRank { epsilon: R },
    Collapse(SinkhornExit),
    Static,
}

/// Every number a block graph is sized by: the rows a pass groups, its
/// draft input rows' width, the carry it reads, its routed layer's
/// crossing and its sublayers'.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct BlockNumbers<D = Dim> {
    capacity: D,
    tap: Option<D>,
    input: Option<ResidualCarry<D>>,
    split: Option<SplitLayer<D>>,
    sublayers: SublayersNumbers<D>,
}

impl<D> Numbers<D> for BlockNumbers<D> {
    type Of<E> = BlockNumbers<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> BlockNumbers<E> {
        BlockNumbers {
            capacity: f(self.capacity),
            tap: self.tap.map(&mut *f),
            input: self.input.map(|carry| ResidualCarry { rows: f(carry.rows), pre: carry.pre.map(&mut *f) }),
            split: self.split.map(|layer| layer.map(&mut *f)),
            sublayers: self.sublayers.map(f),
        }
    }
}

impl<'a> BlockGraphInputs<'a> {
    /// The block's index as its scopes name it.
    fn block(&self) -> Result<u32, GraphError> {
        Ok(u32::try_from(self.block_index).map_err(|_| "target block index exceeds u32")?)
    }

    /// The load's weights as the block's graph reads them (`BlockWeights`).
    fn weights(&self) -> Result<BlockWeights<'a>, GraphError> {
        Ok(BlockWeights { load: self.load, block: self.block()? })
    }

    /// The block graph as its builder branches on it and the numbers it is
    /// sized by, its routed layer reading its experts as `bank` says and
    /// its draft taps (`tap`: the draft input rows' width and the
    /// positions) as given: the one place its model numbers are read.
    fn split<G: GraphDraft>(
        &self,
        slot: TargetBlockProgramSlot,
        bank: &LayerBank<'_, '_, G>,
        tap: Option<(u64, TapPositions)>,
    ) -> Result<(BlockShape<f64, Arc<[u8]>>, BlockNumbers<u64>), GraphError> {
        let Self {
            load,
            geometry,
            state,
            block_index,
            rows,
            segments,
            slots,
            listed,
            scored,
            output_scales,
            stage,
            capacity,
            residual,
            carries,
            served: _,
        } = *self;
        let block = geometry.blocks.get(block_index).ok_or("target block geometry is absent")?;
        let paired = paired_block(block).map_err(|error| error.to_string())?;
        let (sublayers, numbers) = block::BlockSublayers {
            lane: block::BlockLane::Target,
            paired: &paired,
            load,
            geometry,
            state,
            block_index,
            rows,
            segments,
            slots,
            listed,
            scored,
            output_scales,
        }
        .split(bank, slot.per_layer(), slot.ngram())?;
        let last = block_index + 1 == geometry.blocks.len();
        let exit = match (&numbers.streams, &geometry.exit.norm) {
            (None, _) => None,
            (Some(streams), ExitNorm::HyperConnectionHead(head)) if last => {
                Some(match (ExitMix::of(head).map_err(|error| error.to_string())?, streams.mixing) {
                    (ExitMix::Own(site), StreamsMixing::LowRank { .. }) => {
                        ExitTopology::LowRank { epsilon: site.norm.epsilon }
                    }
                    (mix, StreamsMixing::Sinkhorn { .. }) => ExitTopology::Collapse(
                        SinkhornExit::of(mix).ok_or("the decoder's exit disagrees with its streams' mixing")?,
                    ),
                    (ExitMix::Static(_), StreamsMixing::Static) => ExitTopology::Static,
                    _ => return Err("the decoder's exit disagrees with its streams' mixing".into()),
                })
            }
            (Some(_), ExitNorm::HyperConnectionHead(_)) => None,
            (Some(_), _) => return Err("residual streams without their exit".into()),
        };
        let split = block_routed(geometry, block_index)?.map(|routed| split::split(routed, geometry));
        // Both sides of a boundary run each decode step at one row, whole,
        // in either form of a streamed block (`RunStage::Resident`).
        let carries = match stage {
            Stage::Run(RunStage::Whole | RunStage::Resident) if rows == CARRIED_ROWS => carries.sized(),
            _ => BlockCarries::default(),
        };
        let input = stage_input(geometry, block_index, stage)?;
        Ok((
            BlockShape {
                stage,
                first: block_index == 0,
                residual,
                tap: tap.map(|(_, positions)| positions),
                activation: activation(geometry),
                split: split.as_ref().map(|(form, _)| *form),
                exit,
                sublayers,
                carries,
            },
            BlockNumbers {
                capacity,
                tap: tap.map(|(width, _)| width),
                input,
                split: split.map(|(_, layer)| layer),
                sublayers: numbers,
            },
        ))
    }

    /// Whether this block's streamed bank layer seals the unified CUDA 3-tier
    /// decode graph (`RunStage::Whole` on decode rows of a partial `Placer::Tier`
    /// bank with `routed_stage_host` + top-level `WAIT_VALUE_32` / `WRITE_VALUE_32`).
    fn bank_unified_decode(&self, backend: BackendName) -> bool {
        if self.stage != Stage::Run(RunStage::Whole)
            || !crate::operators::routed::fused_graph::decodes(self.rows)
        {
            return false;
        }
        self.load
            .expert_bank()
            .is_some_and(|bank| bank.decode_dma(backend))
    }
    /// The block graph's split (`split`) as a graph is built from it at the
    /// model's own numbers: its reals and tables constant, its carries in
    /// the forms `forms` gives (`BlockCarries::formed`), its numbers
    /// constant. Each whole conversion of the split stays in this frame.
    fn constant_split<G: GraphDraft>(
        &self,
        slot: TargetBlockProgramSlot,
        bank: &LayerBank<'_, '_, G>,
        tap: Option<(u64, TapPositions)>,
        forms: impl FnMut(u32) -> Result<G::Forms, String>,
    ) -> Result<(BlockShape<Argument<f64>, Table, G::Forms>, BlockNumbers), GraphError> {
        let (shape, numbers) = self.split(slot, bank, tap)?;
        Ok((constant_reals(shape).tables(Table::from).formed(forms)?, constant(numbers)))
    }

    /// The block graph's split (`split`) as its topology key holds it: its
    /// numbers as facts of `facts`, each class dimension one fact, the
    /// block's, which its classes vary, wherever an operator reads it
    /// (`SublayersNumbers::share_classes`); its reals and tables indexed.
    /// Each whole conversion of the split stays in this frame.
    fn indexed_split<G: GraphDraft>(
        &self,
        slot: TargetBlockProgramSlot,
        bank: &LayerBank<'_, '_, G>,
        tap: Option<(u64, TapPositions)>,
        facts: &mut FactSink,
    ) -> Result<(BlockShape<RealIndex, TableIndex>, BlockNumbers<FactIndex>), GraphError> {
        let (shape, numbers) = self.split(slot, bank, tap)?;
        let mut numbers = facts.index(numbers);
        numbers.sublayers = numbers.sublayers.share_classes();
        Ok((facts.index_reals(shape).tables(|bytes| facts.table(bytes)), numbers))
    }
}

/// How the routed layer of a block graph of `stage` reads its experts, of a
/// block whose streamed layer's bank has `entries`: through the bank, its
/// ports and parks into `ports` and `parks`; at its home records in the
/// resident form (`RunStage::Resident`); from its stacks where the load
/// holds them whole. Only a streamed layer has a resident form
/// (`RunStage::sealed`), so a block of a held layer never has one.
fn layer_bank<'p, 'a, G: GraphDraft + 'a>(
    stage: Stage,
    entries: Option<BankGraphEntries<'a, G>>,
    ports: &'p mut Vec<(BankPort, NativePort)>,
    parks: &'p mut Vec<(GraphTimeline, NativeTimelinePort<seismic::timeline::Parks>)>,
    unified: Option<&'p mut Option<crate::operators::routed::streamed::UnifiedDecodePorts>>,
) -> LayerBank<'p, 'a, G> {
    match (stage, entries) {
        (Stage::Run(RunStage::Resident), Some(_)) => LayerBank::Home,
        (Stage::Run(RunStage::Resident), None) => panic!("a resident form of a block whose experts are held whole"),
        (_, Some(entries)) => LayerBank::Streamed(BankGraph { entries, ports, parks, unified }),
        (_, None) => LayerBank::Held,
    }
}

/// The widths of the carry a graph of block `block_index` of `stage` reads
/// (`ResidualCarry`): the embedded rows into block 0, and the streams
/// (`S * H`) into every later block of a decoder with residual streams and
/// into every back, which reads the carry its front's mixer left; with the
/// `[rows, S]` pre of Sinkhorn streams mixing by the previous site's (none
/// into block 0, whose first site reads the one-hot pre). The pass reads
/// only crossed rows.
pub(super) fn stage_input(geometry: &Decoder, block_index: usize, stage: Stage) -> Result<Option<ResidualCarry<u64>>, String> {
    let streams = StreamsGeometry::of(geometry).map_err(|error| error.to_string())?;
    let carry = |reads_streams: bool| match streams {
        Some(streams) if reads_streams => ResidualCarry {
            rows: streams.width(),
            pre: streams.carried_pre(),
        },
        _ => ResidualCarry::rows(geometry.hidden),
    };
    Ok(match stage {
        Stage::Run(RunStage::Whole | RunStage::Resident | RunStage::Front) => Some(carry(block_index > 0)),
        Stage::Run(RunStage::Combine) => Some(carry(true)),
        Stage::Once(_) => None,
    })
}

struct BlockGraphParts<F> {
    residual: Option<WorkflowTensor>,
    output: ResidualCarry<WorkflowTensor>,
    state: BlockState,
    taps: Option<TapPorts>,
    /// The per-layer rows a block with a per-layer input sublayer reads.
    per_layer: Option<NativePort>,
    /// What each step binds of a block with an n-gram input.
    ngram: Option<NGramStepPorts>,
    /// Per-row media mask shared by routed selection and blocking n-gram input.
    media_mask: Option<NativePort>,
    /// What a run of a graph that sets its step word binds (`StepInputs`).
    step_inputs: Option<crate::operators::routed::streamed::StepInputs>,
    ports: StagePorts,
    /// The span marks at the ends of a whole block whose routed layer
    /// streams, which a sampled decode step's run times its block between
    /// (`BankRun::block_sampled`).
    span: Option<(usize, usize)>,
    /// The operand carries it declares (`BlockShape::carries`).
    operand: Option<CarryPorts<F>>,
    operand_in: Option<CarryPorts<F>>,
}

impl<F> BlockGraphParts<F> {
    /// The state ports the graph holds.
    fn state_ports(&self) -> [usize; 2] {
        [
            self.state.history.as_ref().map_or(0, |history| history.planes.len()),
            self.state.bank.as_ref().map_or(0, |bank| bank.components.len()),
        ]
    }
}

/// A block graph's kernel entries: prepared kernels or checked bindings.
struct BlockEntries<'p, 'a, G: GraphDraft + 'a> {
    tap: Option<TapEntry<'a, G>>,
    mixer: MixerEntries<'a, G>,
    feed_forward: FeedForwardGraph<'p, 'a, G>,
    per_layer: Option<PerLayerEntries<'a, G>>,
    ngram: Option<NGramEntries<'a, G>>,
    streams: Option<StreamsEntries<'a, G>>,
}

/// One decoder block's graph fragment, built from its split alone (`shape`
/// at `numbers`, over `planned`): its draft tap when tapped, then its mixer
/// then its feed-forward over the carry bound to the ports `hidden`. The
/// production graph and the recorded metadata route both build blocks
/// through this one function.
#[allow(clippy::too_many_arguments)]
fn block_graph<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entries: BlockEntries<'_, 'a, G>,
    hidden: Option<ResidualCarry<&NativePort>>,
    shape: &BlockShape<Argument<f64>, Table, G::Forms>,
    numbers: &BlockNumbers,
    planned: &(impl PlannedWeights + ?Sized),
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
) -> Result<BlockGraphParts<G::Forms>, GraphError> {
    let BlockEntries { tap: tap_entry, mixer: mixer_entries, feed_forward, per_layer, ngram, streams: streams_entries } =
        entries;
    // A target block's graph names its own block as block 0, the others
    // relative to it (`relative_scope`).
    let sublayers = SublayerGraph { block: 0, topology: &shape.sublayers, numbers: &numbers.sublayers, weights: planned };
    let rows = &numbers.sublayers.rows;
    let streams = numbers.sublayers.streams.as_ref();
    if streams.is_some() != streams_entries.is_some() {
        return Err("the block's streams entries disagree with its residual form".into());
    }
    // A graph sealed once is the routed layer's alone, reading no rows: a
    // streamed step's fill, or a merge set's pass over its crossed rows.
    let stage = match shape.stage {
        Stage::Once(once) => {
            let (output, ports) = match once {
                OnceStage::Fill => (sublayers.fill(graph, feed_forward, weights, constants)?, StagePorts::Run(None)),
                OnceStage::Pass => {
                    let (Some(form), Some(layer)) = (&shape.split, &numbers.split) else {
                        return Err("a pass of a block without a routed layer".into());
                    };
                    let (mut ports, blocks) = PassPorts::of(graph, form, layer, rows, &numbers.capacity)?;
                    let output = sublayers.pass(graph, feed_forward, &mut ports, &blocks, weights, constants)?;
                    (output, StagePorts::Pass(ports, blocks))
                }
            };
            return Ok(BlockGraphParts {
                residual: None,
                output: ResidualCarry::rows(output),
                state: BlockState::default(),
                taps: None,
                per_layer: None,
                ngram: None,
                media_mask: None,
                step_inputs: None,
                ports,
                span: None,
                operand: None,
                operand_in: None,
            });
        }
        Stage::Run(stage) => stage,
    };
    // A whole block whose routed layer streams, in either form, is marked
    // at its ends: a mark at a graph's edge adds no node and divides
    // nothing, and is stamped only on a sampled run (`seismic::NativeSpans`).
    let begun = (matches!(stage, RunStage::Whole | RunStage::Resident) && feed_forward.bank.banked())
        .then(|| graph.span_mark());
    // A front writes the taps before the feed-forward, a back the output's.
    let [entry, middle, output] = stage.taps();
    let mut taps = tap_entry
        .map(|tapped| TapEntry {
            positions: TapPositions {
                entry: tapped.positions.entry && entry,
                middle: tapped.positions.middle && middle,
                output: tapped.positions.output && output,
            },
            ..tapped
        })
        .filter(|entry| entry.positions.any())
        .map(|entry| {
            let width = numbers.tap.as_ref().ok_or("a tapped block without its draft input width")?;
            Taps::new(graph, entry, width, rows, &numbers.sublayers.hidden, shape.activation)
        })
        .transpose()?;
    // A split block's crossing of its routed layer and the merged rows of
    // its merge set's pass, as this graph's ports.
    let split_layer = shape.split.as_ref().zip(numbers.split.as_ref());
    let mut split = SplitPorts::of(graph, stage, split_layer, rows, &numbers.capacity)?;
    let hidden_ports = hidden;
    let hidden = hidden_ports.as_ref().map(|ports| ResidualCarry {
        rows: ports.rows.tensor().clone(),
        pre: ports.pre.map(|pre| pre.tensor().clone()),
    });
    let carries = shape.carries;
    // A carry's operand is of the block's input or output rows alone: none
    // of residual streams, nor of an output a later sublayer or the exit
    // changes after the feed-forward.
    if carries.carry_out.is_some()
        && (streams.is_some()
            || shape.exit.is_some()
            || shape.sublayers.per_layer.is_some()
            || shape.sublayers.ngram.is_some())
    {
        return Err("a block carries its output's operand past a later sublayer".into());
    }
    if carries.carry_in.is_some() && streams.is_some() {
        return Err("a block reads a carried operand of residual streams".into());
    }
    let mut operand_in = None;
    // Under low-rank gated hyper-connections (e.g. Qwen4), a sublayer's draft
    // tap captures the `[M, H]` mixed input produced by that sublayer's mix site
    // (`hc_attn.mix` / `hc_ffn.mix`), not the unweighted mean of the raw streams.
    // Sinkhorn hyper-connections tap the unweighted stream mean (`tap_streams`).
    let low_rank_streams = streams.is_some_and(|s| s.low_rank().is_some());
    let mut feed_forward = feed_forward;
    let needs_ffn_mask = !matches!(stage, RunStage::Combine)
        && matches!(
            &shape.sublayers.feed_forward,
            Some((_, block::FeedForwardTopology::GeneralRouted(topology))) if topology.form.media_bias
        );
    let needs_ngram_mask = !matches!(stage, RunStage::Front)
        && shape
            .sublayers
            .ngram
            .as_ref()
            .is_some_and(|topology| topology.rule.media_blocking != 0);
    let media_mask = (needs_ffn_mask || needs_ngram_mask)
        .then(|| graph.port(Element::i32(), &[rows.clone()]))
        .transpose()?;
    // A back reads the carry its front's mixer left, if needed.
    let (mixed, shortcut_input, pre_front, mut state_ports) = match stage {
        RunStage::Combine => (hidden, None, None, BlockState::default()),
        RunStage::Whole | RunStage::Resident | RunStage::Front => {
            let hidden_ports = hidden_ports.ok_or("a block graph of no input rows")?;
            let hidden = hidden.expect("hidden ports imply hidden carry");
            if let Some(taps) = taps.as_mut().filter(|taps| taps.positions.entry && !low_rank_streams) {
                taps.ports.entry = Some(if streams.is_some() && !shape.first {
                    taps.tap_streams(graph, &hidden.rows, constants)?
                } else {
                    taps.tap(graph, &hidden.rows)?
                });
            }
            // Block 0 widens the embedded rows into the streams.
            let hidden = match (streams, streams_entries) {
                (Some(streams), Some(entries)) if shape.first => {
                    widen(graph, entries.repeat, streams.clone(), &hidden.rows, rows.clone(), constants)?
                }
                _ => hidden,
            };
            // Shortcut MoE reads its routed/router input from the pre-mixer
            // residual before sublayer 0 mutates it. Under static wide streams,
            // fuse the mixer's site read and the shortcut read into a single
            // `stream_read_static (W=1, D=1)` launch.
            let (pre_mixer_read, shortcut_input) = if shape.sublayers.has_shortcut_routed() {
                match (streams, streams_entries) {
                    (Some(_), Some(entries)) if entries.static_mix().is_some() => {
                        let (mixer_read, shortcut) =
                            sublayers.read_mixer_with_shortcut(graph, entries, &hidden, weights)?;
                        (Some(mixer_read), Some(shortcut))
                    }
                    (None, None) => (None, Some(hidden.rows.clone())),
                    _ => return Err("shortcut routed feed-forward requires single residual or static wide streams".into()),
                }
            } else {
                (None, None)
            };
            // For unified-streamed shortcut MoE decode, hoist `routed_select_streamed`,
            // `ffn_latent_down`, `site_request`, and `routed_stage_host` ahead of
            // the mixer so `DecodeReactor` PCIe CE DMA overlaps with the entire mixer.
            let pre_front = match (stage, shortcut_input.as_ref()) {
                (RunStage::Whole, Some(shortcut)) => sublayers.begin_shortcut_unified_decode(
                    graph,
                    &mut feed_forward,
                    shortcut,
                    weights,
                    constants,
                    media_mask.as_ref().map(NativePort::tensor),
                )?,
                _ => None,
            };
            let block::MixerOutput {
                carry: mixed,
                state: state_ports,
                mixed_input: mixer_input,
            } = sublayers.mixer(
                graph,
                mixer_entries,
                streams_entries,
                &hidden,
                pre_mixer_read,
                weights,
                constants,
            )?;
            if let Some(taps) = taps.as_mut().filter(|taps| taps.positions.entry && low_rank_streams) {
                let input = mixer_input
                    .as_ref()
                    .ok_or("low-rank streams mixer produced no mixed tap input")?;
                taps.ports.entry = Some(taps.tap(graph, input)?);
            }
            // The mixer's projection reads the operand the block before
            // formed under this block's input norm, the port it bound.
            if let Some(side) = carries.carry_in {
                let norm = carried_norm(0);
                let port = weights
                    .iter()
                    .find_map(|(weight, port)| (*weight == norm).then_some(port))
                    .ok_or("a carried operand's reader binds no input norm")?
                    .clone();
                let carry = graph.operand_carry(CARRIED_ROWS, &numbers.sublayers.hidden, shape.activation)?;
                graph.carry_in(hidden_ports.rows, &carry, side.reader, &port, side.epsilon())?;
                operand_in = Some(CarryPorts { carry, forms: side.reader, norm });
            }
            if let Some(taps) = taps.as_mut().filter(|taps| taps.positions.middle && !low_rank_streams) {
                if shape.sublayers.feed_forward.is_none() {
                    return Err("a draft taps the feed-forward of a lone mixer block".into());
                }
                taps.ports.middle = Some(if streams.is_some() {
                    taps.tap_streams(graph, &mixed.rows, constants)?
                } else {
                    taps.tap(graph, &mixed.rows)?
                });
            }
            (Some(mixed), shortcut_input, pre_front, state_ports)
        }
    };
    // The output forms the next block's operand under that block's input
    // norm, which this graph binds (`carried_norm`).
    let operand = carries
        .carry_out
        .map(|side| {
            let norm = carried_norm(1);
            let port = weight_port(graph, planned, norm.role, norm.part, weights)?;
            let carry = graph.operand_carry(CARRIED_ROWS, &numbers.sublayers.hidden, shape.activation)?;
            Ok::<_, GraphError>((side, CarryPorts { carry, forms: side.reader, norm }, port))
        })
        .transpose()?;
    let routed_input = match (pre_front, shortcut_input.as_ref()) {
        (Some(front), _) => crate::operators::routed::graph::RoutedInput::Prepared(Box::new(front)),
        (None, Some(shortcut)) => crate::operators::routed::graph::RoutedInput::Shortcut(shortcut),
        (None, None) => crate::operators::routed::graph::RoutedInput::Residual,
    };
    let block::FeedForwardOutput {
        carry: output,
        step_inputs,
        mixed_input: ffn_input,
    } = sublayers.feed_forward(
        graph,
        feed_forward,
        streams_entries,
        mixed,
        routed_input,
        weights,
        constants,
        split.as_mut().map(SplitBuild::split),
        operand.as_ref().map(|(side, ports, norm)| OperandOut {
            carry: &ports.carry,
            forms: side.reader,
            norm: norm.tensor(),
            epsilon: side.epsilon(),
        }),
        media_mask.as_ref().map(NativePort::tensor),
    )?;
    if let Some(taps) = taps.as_mut().filter(|taps| taps.positions.middle && low_rank_streams) {
        if shape.sublayers.feed_forward.is_none() {
            return Err("a draft taps the feed-forward of a lone mixer block".into());
        }
        let input = ffn_input
            .as_ref()
            .ok_or("low-rank streams feed-forward produced no mixed tap input")?;
        taps.ports.middle = Some(taps.tap(graph, input)?);
    }
    let operand = operand.map(|(_, ports, _)| ports);
    let ports = StagePorts::Run(split.map(SplitBuild::into_ports));
    // A front ends before post-FFN sublayers: its output is the residual carry it mixed.
    if matches!(stage, RunStage::Front) {
        return Ok(BlockGraphParts {
            residual: None,
            output,
            state: state_ports,
            taps: taps.map(|taps| taps.ports),
            per_layer: None,
            ngram: None,
            media_mask,
            step_inputs,
            ports,
            span: None,
            operand,
            operand_in,
        });
    }
    let ResidualCarry { rows: output, pre } = output;
    let (output, per_layer) = sublayers.per_layer(graph, per_layer, output, weights, constants)?;
    // The n-gram input's windows follow the mixer's bank components, or are
    // the block's bank, over the slot tables it takes as inputs.
    let (output, ngram) = sublayers.ngram(
        graph,
        ngram,
        &mut state_ports,
        output,
        weights,
        constants,
        media_mask.as_ref().map(NativePort::tensor),
    )?;
    let residual = shape.residual.then(|| output.clone());
    // The decoder's last block ends with its exit: a low-rank exit site,
    // whose partials the readout sums, or the collapse of Sinkhorn streams
    // by the last site's pre or into their mean, which the readout
    // normalizes.
    let carry = ResidualCarry { rows: output, pre };
    let output = match (shape.exit, streams, streams_entries.map(|entries| entries.mixing)) {
        (None, _, _) => carry,
        (Some(ExitTopology::LowRank { epsilon }), Some(streams), Some(MixingEntries::LowRank(sites))) => {
            let (Some(exit), Some(low_rank)) = (sites.exit, streams.low_rank()) else {
                return Err("low-rank streams without their exit site's entries".into());
            };
            let partials = mix_site(
                graph,
                exit,
                planned,
                WeightScope::Target,
                low_rank,
                &carry.rows,
                rows.clone(),
                epsilon.f32(),
                false,
                None,
                weights,
                constants,
            )?
            .partials;
            ResidualCarry::rows(partials)
        }
        (Some(ExitTopology::Collapse(exit)), Some(streams), Some(MixingEntries::Sinkhorn(entries))) => {
            ResidualCarry::rows(collapse(
                graph,
                entries.collapse,
                streams.clone(),
                &carry,
                exit,
                rows.clone(),
                constants,
            )?)
        }
        (Some(ExitTopology::Static), Some(streams), Some(MixingEntries::Static(entries))) => {
            ResidualCarry::rows(static_read(
                graph,
                entries.read_only,
                planned,
                WeightScope::Target,
                WeightKind::HyperConnectionRead,
                streams.clone(),
                &carry.rows,
                rows.clone(),
                weights,
                constants,
            )?)
        }
        _ => return Err("the decoder's exit disagrees with its streams' mixing".into()),
    };
    if let Some(taps) = taps.as_mut().filter(|taps| taps.positions.output) {
        taps.ports.output = Some(if streams.is_some() && shape.exit.is_none() {
            taps.tap_streams(graph, &output.rows, constants)?
        } else {
            taps.tap(graph, &output.rows)?
        });
    }
    let span = begun.map(|begun| (begun, graph.span_mark()));
    Ok(BlockGraphParts {
        residual,
        output,
        state: state_ports,
        taps: taps.map(|taps| taps.ports),
        per_layer,
        ngram,
        media_mask,
        step_inputs,
        ports,
        span,
        operand,
        operand_in,
    })
}

/// A block graph's checked entry bindings, from its program slot: what its
/// topology key holds of its kernels.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct CheckedBlockEntries {
    mixer: block::CheckedMixerEntries,
    feed_forward: Option<block::CheckedFeedForwardEntries>,
    bank: Option<CheckedBankEntries>,
    per_layer: Option<CheckedPerLayerEntries>,
    ngram: Option<CheckedNGramEntries>,
    streams: Option<CheckedStreamsEntries>,
}

impl CheckedBlockEntries {
    fn new(
        state: &StateResourcePlan,
        backend: BackendName,
        slot: TargetBlockProgramSlot,
    ) -> Result<Self, GraphError> {
        Ok(Self {
            mixer: block::CheckedMixerEntries::new(slot.mixer(), backend, slot_lists(state, backend, slot))?,
            feed_forward: slot
                .feed_forward()
                .map(|slot| block::CheckedFeedForwardEntries::new(slot, backend))
                .transpose()?,
            bank: slot
                .bank()
                .map(|(feed_forward, bank)| CheckedBankEntries::new(feed_forward, bank, backend))
                .transpose()?,
            per_layer: slot.per_layer().map(CheckedPerLayerEntries::new).transpose()?,
            ngram: slot.ngram().map(CheckedNGramEntries::new),
            streams: slot.block_streams().map(CheckedStreamsEntries::new),
        })
    }
}

/// The metadata or sizing graph of a block of `shape` at `numbers` from its
/// checked `entries`, over `planned`: the graph, its constants, and the host
/// heap of the vectors its prepared graph owns (`owned_vectors_heap`).
fn checked_block_graph<G: ElementBoundDraft + 'static>(
    mut graph: G,
    entries: &CheckedBlockEntries,
    shape: &BlockShape,
    numbers: &BlockNumbers,
    planned: &(impl PlannedWeights + ?Sized),
    use_unified: bool,
) -> Result<(G, Vec<GraphConstant>, HostHeap), GraphError> {
    let mut weights = Vec::new();
    let mut constants = Vec::new();
    let rows = &numbers.sublayers.rows;
    let hidden = numbers
        .input
        .clone()
        .map(|carry| {
            carry.try_map(|width| GraphDraft::port(&mut graph, Element::f32(), &[rows, &width]))
        })
        .transpose()?;
    let tap_elements = [("A", shape.activation)];
    let mut banks = Vec::new();
    let mut parks = Vec::new();
    let mut unified_decode = None;
    let bank = layer_bank(
        shape.stage,
        entries.bank.as_ref().map(CheckedBankEntries::entries::<G>),
        &mut banks,
        &mut parks,
        use_unified.then_some(&mut unified_decode),
    );
    let parts = block_graph(
        &mut graph,
        BlockEntries {
            tap: shape.tap.map(|positions| TapEntry {
                entry: G::bind(&tap_elements[..]),
                collapse: numbers
                    .sublayers
                    .streams
                    .as_ref()
                    .filter(|streams| streams.low_rank().is_none())
                    .map(|streams| (streams.streams, G::bind(&[][..]))),
                positions,
            }),
            mixer: entries.mixer.entries()?,
            feed_forward: FeedForwardGraph {
                entries: entries.feed_forward.as_ref().map(block::CheckedFeedForwardEntries::entries::<G>),
                bank,
            },
            per_layer: entries.per_layer.as_ref().map(CheckedPerLayerEntries::entries::<G>),
            ngram: entries.ngram.as_ref().map(CheckedNGramEntries::entries::<G>),
            streams: entries.streams.as_ref().map(CheckedStreamsEntries::entries::<G>),
        },
        hidden.as_ref().map(ResidualCarry::as_ref),
        shape,
        numbers,
        planned,
        &mut weights,
        &mut constants,
    )?;
    if let Some(unified) = &mut unified_decode {
        unified.completed_gen = Some(graph.timeline(seismic::timeline::Signal));
    }
    if matches!(shape.stage, Stage::Run(_)) {
        GraphDraft::export(&mut graph, &parts.output.rows)?;
        if let Some(pre) = &parts.output.pre {
            GraphDraft::export(&mut graph, pre)?;
        }
    }
    if let Some(residual) = &parts.residual {
        GraphDraft::export(&mut graph, residual)?;
    }
    let owned = owned_vectors_heap(weights.len(), banks.len(), parks.len(), constants.len(), parts.state_ports());
    Ok((graph, constants, owned))
}

/// Derives which class axes (`segments`, `slots`, `listed`) this block graph
/// actually reads by probing `AxisProbeDraft` across concrete flips of each
/// axis against `base_inputs`.
#[allow(clippy::too_many_arguments)]
pub(super) fn probe_block_axes(
    backend: BackendName,
    slot: TargetBlockProgramSlot,
    tap: Option<(u64, TapPositions)>,
    base_inputs: &BlockGraphInputs<'_>,
    keeps: crate::operators::BlockKeeps,
    max_slots: u64,
    max_segments: u64,
    listed: bool,
) -> Result<super::classes::ClassAxes, GraphError> {
    let entries = CheckedBlockEntries::new(base_inputs.state, backend, slot)?;
    let planned = base_inputs.weights()?;
    let probe = |inputs: &BlockGraphInputs<'_>| -> Result<u64, GraphError> {
        let (mut banks, mut parks) = (Vec::new(), Vec::new());
        let use_unified = inputs.bank_unified_decode(backend);
        let mut unified_decode = None;
        let bank = layer_bank(
            inputs.stage,
            entries
                .bank
                .as_ref()
                .map(CheckedBankEntries::entries::<crate::programs::graph::sizing::AxisProbeDraft>),
            &mut banks,
            &mut parks,
            use_unified.then_some(&mut unified_decode),
        );
        let (shape, numbers) = inputs.constant_split(slot, &bank, tap, |_| Ok(()))?;
        let (draft, _, _) = checked_block_graph(
            crate::programs::graph::sizing::AxisProbeDraft::new(backend),
            &entries,
            &shape,
            &numbers,
            &planned,
            use_unified,
        )?;
        Ok(draft.fingerprint())
    };
    let base_fp = probe(base_inputs)?;
    let segments = if keeps.history() {
        let mut flipped = *base_inputs;
        flipped.segments = max_segments.max(2);
        probe(&flipped)? != base_fp
    } else {
        false
    };
    let slots = if keeps.bank() {
        let mut flipped = *base_inputs;
        flipped.slots = max_slots.max(2);
        probe(&flipped)? != base_fp
    } else {
        false
    };
    let listed = if listed && base_inputs.listed > 0 {
        let mut flipped = *base_inputs;
        flipped.listed = base_inputs.listed + 1;
        probe(&flipped)? != base_fp
    } else {
        false
    };
    Ok(super::classes::ClassAxes { segments, slots, listed })
}

/// The block graph `base_inputs` names of `slot` on `backend`, with its draft
/// taps (`tap`), certified directly over every concrete class in `classes`,
/// returning its certified layout, per-row constants, and owned heap.
pub(super) fn certify_block_group<L: Certified>(
    backend: BackendName,
    slot: TargetBlockProgramSlot,
    tap: Option<(u64, TapPositions)>,
    base_inputs: &BlockGraphInputs<'_>,
    classes: &[StagedClass],
) -> Result<(L, Vec<(u64, Vec<GraphConstant>)>, HostHeap), GraphError> {
    let entries = CheckedBlockEntries::new(base_inputs.state, backend, slot)?;
    let planned = base_inputs.weights()?;
    let (layout, aux) = L::certify_group(backend, classes, |draft, staged| {
        let ((rows, segments, slots, listed, scored), stage) = staged;
        let inputs = BlockGraphInputs {
            rows,
            segments,
            slots,
            listed,
            scored: scored > 0,
            stage,
            ..*base_inputs
        };
        let (mut banks, mut parks) = (Vec::new(), Vec::new());
        let use_unified = inputs.bank_unified_decode(backend);
        let mut unified_decode = None;
        let bank = layer_bank(
            inputs.stage,
            entries.bank.as_ref().map(CheckedBankEntries::entries::<L::Draft>),
            &mut banks,
            &mut parks,
            use_unified.then_some(&mut unified_decode),
        );
        let (shape, numbers) = inputs.constant_split(slot, &bank, tap, |_| Ok(()))?;
        let (graph, constants, owned) = checked_block_graph(draft, &entries, &shape, &numbers, &planned, use_unified)?;
        Ok((graph, (rows, constants, owned)))
    })?;
    let owned = aux.first().map(|(_, _, owned)| *owned).unwrap_or_default();
    debug_assert!(aux.iter().all(|(_, _, other)| *other == owned));
    let per_row = aux.into_iter().map(|(rows, constants, _)| (rows, constants)).collect();
    Ok((layout, per_row, owned))
}

/// The metadata graph of block `inputs` names of `slot`, with its draft taps
/// (`tap`), at the model's own numbers over its load: its constants and
/// owned heap beside it.
#[cfg(test)]
pub(super) fn checked_block_graph_draft(
    graph: NativeGraphMetadata,
    slot: TargetBlockProgramSlot,
    tap: Option<(u64, TapPositions)>,
    inputs: BlockGraphInputs<'_>,
) -> Result<(NativeGraphMetadata, Vec<GraphConstant>, HostHeap), GraphError> {
    let backend = graph.backend();
    let entries = CheckedBlockEntries::new(inputs.state, backend, slot)?;
    let (mut banks, mut parks) = (Vec::new(), Vec::new());
    let use_unified = inputs.bank_unified_decode(backend);
    let mut unified_decode = None;
    let bank = layer_bank(
        inputs.stage,
        entries.bank.as_ref().map(CheckedBankEntries::entries::<NativeGraphMetadata>),
        &mut banks,
        &mut parks,
        use_unified.then_some(&mut unified_decode),
    );
    let (shape, numbers) = inputs.constant_split(slot, &bank, tap, |_| Ok(()))?;
    let planned = inputs.weights()?;
    checked_block_graph(graph, &entries, &shape, &numbers, &planned, use_unified)
}

#[cfg(test)]
struct PortAuditDraft {
    inner: NativeGraphMetadata,
    declared: std::collections::BTreeSet<u32>,
    launches: Vec<(&'static str, Vec<(String, Dim)>)>,
}

#[cfg(test)]
impl PortAuditDraft {
    fn new(backend: BackendName) -> Self {
        Self {
            inner: NativeGraphMetadata::new(backend),
            declared: std::collections::BTreeSet::new(),
            launches: Vec::new(),
        }
    }
}

#[cfg(test)]
impl GraphDraft for PortAuditDraft {
    type Plan = NativeGraphStorageBytes;
    type Binding<'a, E: seismic::EntryContract + 'a> = &'a [(&'a str, Element)];
    type Ranged<'a, E: seismic::EntryContract + 'a> = &'a [(&'a str, Element)];
    type Forms = ();

    fn pick<'a, E: seismic::EntryContract + 'a>(ranged: Self::Ranged<'a, E>, _rows: &Dim) -> Self::Binding<'a, E> {
        ranged
    }
    fn first<'a, E: seismic::EntryContract + 'a>(ranged: Self::Ranged<'a, E>) -> Self::Binding<'a, E> {
        ranged
    }
    fn port<D: Clone>(&mut self, element: Element, extents: &[D]) -> Result<NativePort, GraphError>
    where
        Dim: From<D>,
    {
        let port = GraphDraft::port(&mut self.inner, element, extents)?;
        self.declared.insert(port.ordinal());
        Ok(port)
    }
    fn local<D: Clone>(&mut self, element: Element, extents: &[D]) -> Result<NativePort, GraphError>
    where
        Dim: From<D>,
    {
        GraphDraft::local(&mut self.inner, element, extents)
    }
    fn local_for<'a, E: seismic::EntryContract + 'a>(
        &mut self,
        entry: Self::Binding<'a, E>,
        parameter: &str,
        dimensions: &[(&str, impl Clone + Into<Dim>)],
    ) -> Result<NativePort, GraphError> {
        GraphDraft::local_for::<E>(&mut self.inner, entry, parameter, dimensions)
    }
    fn input_for<'a, E: seismic::EntryContract + 'a>(
        &mut self,
        entry: Self::Binding<'a, E>,
        parameter: &str,
        dimensions: &[(&str, impl Clone + Into<Dim>)],
    ) -> Result<NativePort, GraphError> {
        let port = GraphDraft::input_for::<E>(&mut self.inner, entry, parameter, dimensions)?;
        self.declared.insert(port.ordinal());
        Ok(port)
    }
    fn port_for<'a, E: seismic::EntryContract + 'a>(
        &mut self,
        entry: Self::Binding<'a, E>,
        parameter: &str,
        dimensions: &[(&str, impl Clone + Into<Dim>)],
    ) -> Result<NativePort, GraphError> {
        let port = GraphDraft::port_for::<E>(&mut self.inner, entry, parameter, dimensions)?;
        self.declared.insert(port.ordinal());
        Ok(port)
    }
    fn enqueue<'a, E: seismic::EntryContract + 'a>(
        &mut self,
        entry: Self::Binding<'a, E>,
        dimensions: &[(&str, impl Clone + Into<Dim>)],
        args: E::WorkflowArgs<'_>,
    ) -> Result<E::WorkflowResults, GraphError> {
        let dims = dimensions
            .iter()
            .map(|(name, value)| ((*name).to_owned(), value.clone().into()))
            .collect();
        self.launches.push((E::NAME, dims));
        GraphDraft::enqueue::<E>(&mut self.inner, entry, dimensions, args)
    }
    fn enqueue_under<'a, E: seismic::EntryContract + 'a>(
        &mut self,
        entry: Self::Binding<'a, E>,
        dimensions: &[(&str, impl Clone + Into<Dim>)],
        args: E::WorkflowArgs<'_>,
        port: &NativePort,
        index: u64,
        encoded: seismic::LaunchEncoding,
    ) -> Result<E::WorkflowResults, GraphError> {
        GraphDraft::enqueue_under::<E>(&mut self.inner, entry, dimensions, args, port, index, encoded)
    }
    fn export(&mut self, result: &WorkflowTensor) -> Result<(), GraphError> {
        GraphDraft::export(&mut self.inner, result)
    }
    fn share(&mut self, other: &WorkflowTensor, primary: &WorkflowTensor) -> Result<(), GraphError> {
        GraphDraft::share(&mut self.inner, other, primary)
    }
    fn store(&mut self, result: &WorkflowTensor, port: &NativePort) -> Result<(), GraphError> {
        GraphDraft::store(&mut self.inner, result, port)
    }
    fn store_slice(
        &mut self,
        result: &WorkflowTensor,
        port: &NativePort,
        leading_offset: u64,
    ) -> Result<(), GraphError> {
        GraphDraft::store_slice(&mut self.inner, result, port, leading_offset)
    }
    fn operand_carry(&mut self, rows: u64, width: &Dim, activation: Element) -> Result<OperandCarry, GraphError> {
        let carry = GraphDraft::operand_carry(&mut self.inner, rows, width, activation)?;
        self.declared.insert(carry.rows.ordinal());
        self.declared.insert(carry.quantized.ordinal());
        Ok(carry)
    }
    fn carry_out(&mut self, result: &WorkflowTensor, carry: &OperandCarry, (): ()) -> Result<(), GraphError> {
        GraphDraft::carry_out(&mut self.inner, result, carry, ())
    }
    fn carry_in(
        &mut self,
        hidden: &NativePort,
        carry: &OperandCarry,
        (): (),
        norm: &NativePort,
        epsilon: f32,
    ) -> Result<(), GraphError> {
        GraphDraft::carry_in(&mut self.inner, hidden, carry, (), norm, epsilon)
    }
    fn timeline<N: seismic::timeline::TimelineNodeKind>(&mut self, node: N) -> NativeTimelinePort<N::Role> {
        GraphDraft::timeline(&mut self.inner, node)
    }
    fn publish_under(
        &mut self,
        conditions: &[(&NativePort, u64, seismic::LaunchEncoding)],
    ) -> Result<NativeTimelinePort<seismic::timeline::Parks>, GraphError> {
        GraphDraft::publish_under(&mut self.inner, conditions)
    }
    fn span_mark(&mut self) -> usize {
        GraphDraft::span_mark(&mut self.inner)
    }
    fn seal(self) -> Result<Self::Plan, GraphError> {
        GraphDraft::seal(self.inner)
    }
}

#[cfg(test)]
impl ElementBoundDraft for PortAuditDraft {
    fn bind<'a, E: seismic::EntryContract + 'a>(elements: &'a [(&'a str, Element)]) -> Self::Binding<'a, E> {
        elements
    }
    fn bind_ranged<'a, E: seismic::EntryContract + 'a>(elements: &'a [(&'a str, Element)]) -> Self::Ranged<'a, E> {
        elements
    }
}

/// Build the block graph for `inputs` and verify that EVERY external/input port
/// declared on the graph is retained in the runtime binding tables.
#[cfg(test)]
pub(super) fn checked_block_graph_audit_ports(
    backend: BackendName,
    slot: TargetBlockProgramSlot,
    tap: Option<(u64, TapPositions)>,
    inputs: BlockGraphInputs<'_>,
) -> Result<NativeGraphMetadata, String> {
    checked_block_graph_audit_ports_and_parks(backend, slot, tap, inputs).map(|(draft, _)| draft)
}

/// Build the block graph for `inputs` and return its drafted launch names and
/// dimension bindings (`(entry_name, [(dim_name, Dim)])`).
#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(super) fn checked_block_graph_launches(
    backend: BackendName,
    slot: TargetBlockProgramSlot,
    tap: Option<(u64, TapPositions)>,
    inputs: BlockGraphInputs<'_>,
) -> Result<Vec<(&'static str, Vec<(String, Dim)>)>, GraphError> {
    let entries = CheckedBlockEntries::new(inputs.state, backend, slot)?;
    let mut graph = PortAuditDraft::new(backend);
    let (mut weights, mut constants, mut banks, mut parks) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let use_unified = inputs.bank_unified_decode(backend);
    let mut unified_decode = None;
    let bank = layer_bank(
        inputs.stage,
        entries.bank.as_ref().map(CheckedBankEntries::entries::<PortAuditDraft>),
        &mut banks,
        &mut parks,
        use_unified.then_some(&mut unified_decode),
    );
    let (shape, numbers) = inputs.constant_split(slot, &bank, tap, |_| Ok(()))?;
    let planned = inputs.weights()?;
    let rows = &numbers.sublayers.rows;
    let hidden = numbers
        .input
        .clone()
        .map(|carry| carry.try_map(|width| GraphDraft::port(&mut graph, Element::f32(), &[rows, &width])))
        .transpose()?;
    let tap_elements = [("A", shape.activation)];
    let _ = block_graph(
        &mut graph,
        BlockEntries {
            tap: shape.tap.map(|positions| TapEntry {
                entry: &tap_elements[..],
                collapse: numbers
                    .sublayers
                    .streams
                    .as_ref()
                    .filter(|streams| streams.low_rank().is_none())
                    .map(|streams| (streams.streams, &[][..])),
                positions,
            }),
            mixer: entries.mixer.entries()?,
            feed_forward: FeedForwardGraph {
                entries: entries.feed_forward.as_ref().map(block::CheckedFeedForwardEntries::entries::<PortAuditDraft>),
                bank,
            },
            per_layer: entries.per_layer.as_ref().map(CheckedPerLayerEntries::entries::<PortAuditDraft>),
            ngram: entries.ngram.as_ref().map(CheckedNGramEntries::entries::<PortAuditDraft>),
            streams: entries.streams.as_ref().map(CheckedStreamsEntries::entries::<PortAuditDraft>),
        },
        hidden.as_ref().map(ResidualCarry::as_ref),
        &shape,
        &numbers,
        &planned,
        &mut weights,
        &mut constants,
    )?;
    Ok(graph.launches)
}

/// Build the block graph for `inputs`, verifying every external/input port is
/// bound at runtime, and return both the metadata draft and its ordered park
/// and publication timeline entries.
#[cfg(test)]
pub(super) fn checked_block_graph_audit_ports_and_parks(
    backend: BackendName,
    slot: TargetBlockProgramSlot,
    tap: Option<(u64, TapPositions)>,
    inputs: BlockGraphInputs<'_>,
) -> Result<(NativeGraphMetadata, Vec<GraphTimeline>), String> {
    let entries = CheckedBlockEntries::new(inputs.state, backend, slot).map_err(|e| e.to_string())?;
    let mut graph = PortAuditDraft::new(backend);
    let (mut weights, mut constants, mut banks, mut parks) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let use_unified = inputs.bank_unified_decode(backend);
    let mut unified_decode = None;
    let bank = layer_bank(
        inputs.stage,
        entries.bank.as_ref().map(CheckedBankEntries::entries::<PortAuditDraft>),
        &mut banks,
        &mut parks,
        use_unified.then_some(&mut unified_decode),
    );
    let (shape, numbers) = inputs.constant_split(slot, &bank, tap, |_| Ok(())).map_err(|e| e.to_string())?;
    let planned = inputs.weights().map_err(|e| e.to_string())?;
    let rows = &numbers.sublayers.rows;
    let hidden = numbers
        .input
        .clone()
        .map(|carry| carry.try_map(|width| GraphDraft::port(&mut graph, Element::f32(), &[rows, &width])))
        .transpose()
        .map_err(|e| e.to_string())?;
    let tap_elements = [("A", shape.activation)];
    let parts = block_graph(
        &mut graph,
        BlockEntries {
            tap: shape.tap.map(|positions| TapEntry {
                entry: &tap_elements[..],
                collapse: numbers
                    .sublayers
                    .streams
                    .as_ref()
                    .filter(|streams| streams.low_rank().is_none())
                    .map(|streams| (streams.streams, &[][..])),
                positions,
            }),
            mixer: entries.mixer.entries().map_err(|e| e.to_string())?,
            feed_forward: FeedForwardGraph {
                entries: entries.feed_forward.as_ref().map(block::CheckedFeedForwardEntries::entries::<PortAuditDraft>),
                bank,
            },
            per_layer: entries.per_layer.as_ref().map(CheckedPerLayerEntries::entries::<PortAuditDraft>),
            ngram: entries.ngram.as_ref().map(CheckedNGramEntries::entries::<PortAuditDraft>),
            streams: entries.streams.as_ref().map(CheckedStreamsEntries::entries::<PortAuditDraft>),
        },
        hidden.as_ref().map(ResidualCarry::as_ref),
        &shape,
        &numbers,
        &planned,
        &mut weights,
        &mut constants,
    )
    .map_err(|e| e.to_string())?;
    let mut bound = std::collections::BTreeSet::new();
    if let Some(h) = &hidden {
        bound.insert(h.rows.ordinal());
        if let Some(pre) = &h.pre {
            bound.insert(pre.ordinal());
        }
    }
    for (_, port) in &weights {
        bound.insert(port.ordinal());
    }
    for (_, port) in &banks {
        bound.insert(port.ordinal());
    }
    for constant in &constants {
        bound.insert(constant.port().ordinal());
    }
    match &parts.ports {
        StagePorts::Run(Some(SplitPorts::Front(c))) => {
            for p in c.iter() {
                bound.insert(p.ordinal());
            }
        }
        StagePorts::Run(Some(SplitPorts::Back(b))) => {
            for p in b.crossing.iter() {
                bound.insert(p.ordinal());
            }
            bound.insert(b.experts.ordinal());
            bound.insert(b.inverse.ordinal());
        }
        StagePorts::Run(None) => {}
        StagePorts::Pass(p, _) => {
            for port in p.crossing.iter() {
                bound.insert(port.ordinal());
            }
            bound.insert(p.experts.ordinal());
            bound.insert(p.inverse.ordinal());
            bound.insert(p.rows.ordinal());
            bound.insert(p.first.ordinal());
        }
    }
    if let Some(crate::operators::routed::streamed::UnifiedDecodePorts {
        front_sources,
        front_sources_host,
        back_sources,
        file_sources,
        ready_slot,
        front_done: _,
        land_gate: _,
        host_done: _,
        completed_gen: _,
        mask_hits_back: _,
        direct_tier: _,
        file_gate: _,
    }) = &unified_decode
    {
        bound.insert(front_sources.ordinal());
        bound.insert(front_sources_host.ordinal());
        bound.insert(back_sources.ordinal());
        bound.insert(file_sources.ordinal());
        bound.insert(ready_slot.ordinal());
    }
    if let Some(history) = &parts.state.history {
        for p in &history.planes {
            bound.insert(p.ordinal());
        }
        bound.insert(history.coordinates.ordinal());
        bound.insert(history.destinations.ordinal());
        bound.insert(history.read.visible.ordinal());
        bound.insert(history.read.fresh.ordinal());
        if let Some(idx) = &history.indexer {
            if let Some(win) = &idx.planes.window {
                bound.insert(win.keys.ordinal());
                bound.insert(win.coordinates.ordinal());
            }
            bound.insert(idx.planes.block_keys.ordinal());
            if let Some(win) = &idx.tables.window {
                bound.insert(win.visible.ordinal());
            }
        }
        if let Some(p) = &history.picked {
            bound.insert(p.picks.ordinal());
            bound.insert(p.plane.ordinal());
        }
    }
    if let Some(bank_state) = &parts.state.bank {
        for p in &bank_state.components {
            bound.insert(p.ordinal());
        }
        bound.insert(bank_state.controls.segments.ordinal());
        bound.insert(bank_state.controls.stop.ordinal());
        bound.insert(bank_state.controls.previous_bank.ordinal());
        bound.insert(bank_state.controls.previous_tape.ordinal());
        bound.insert(bank_state.controls.following_bank.ordinal());
    }
    if let Some(taps) = &parts.taps {
        for opt in [&taps.entry, &taps.middle, &taps.output] {
            if let Some(p) = opt {
                bound.insert(p.ordinal());
            }
        }
    }
    if let Some(p) = &parts.per_layer {
        bound.insert(p.ordinal());
    }
    if let Some(ngram) = &parts.ngram {
        bound.insert(ngram.tokens.ordinal());
    }
    if let Some(p) = &parts.media_mask {
        bound.insert(p.ordinal());
    }
    if let Some(step) = &parts.step_inputs {
        bound.insert(step.sequence.ordinal());
        if let Some(g) = &step.guesses {
            bound.insert(g.ordinal());
        }
    }
    for carry in [&parts.operand, &parts.operand_in].into_iter().flatten() {
        bound.insert(carry.carry.rows.ordinal());
        bound.insert(carry.carry.quantized.ordinal());
    }
    let unbound: Vec<u32> = graph.declared.difference(&bound).copied().collect();
    if !unbound.is_empty() {
        return Err(format!("declared ports never bound at runtime: {unbound:?}"));
    }
    Ok((graph.inner, parks.into_iter().map(|(node, _)| node).collect()))
}

/// The storage and constants of block `block_index`'s whole graph of
/// `class` in `plan`'s family under `limits`, served as the family serves it
/// (`FamilyOutline::served`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn checked_block_graph_resources(
    backend: BackendName,
    load: &ModelLoadPlan,
    geometry: &Decoder,
    state: &StateResourcePlan,
    plan: &crate::TargetProgramPlan,
    limits: crate::ResourceLimits,
    block_index: usize,
    class: BlockClass,
) -> Result<(NativeGraphStorageBytes, Vec<GraphConstant>), GraphError> {
    let staged = (class, Stage::Run(RunStage::Whole));
    let served = super::classes::FamilyOutline::of(backend, load, geometry, state, plan, limits)?.served(block_index);
    let (graph, constants, _) = checked_block_graph_draft(
        NativeGraphMetadata::new(backend),
        plan.blocks()[block_index],
        None,
        BlockGraphInputs::of_class(load, geometry, state, block_index, staged, class.0, BlockCarries::default(), served),
    )?;
    Ok((GraphDraft::seal(graph)?, constants))
}
