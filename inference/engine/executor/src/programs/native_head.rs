//! Embedded causal draft head. Priming updates only history. A transaction
//! selects on its entry rows and feeds each proposal directly to the next
//! pass. Front launches seed the next target step with a device-side chain.

use super::graph::{
    attention::{
        self, AttentionControls, History, Indexer, Rotary, Scored, StreamResidual, identity,
    },
    draft::{Arg::*, DraftBindings, DraftCensus, DraftGraph, DraftPlan, DraftRun, Port},
    readout::{self, SelectionPorts, shapes},
    routed,
    weights::{WeightPorts, progressive_planes},
};
use super::{DeviceSubmission, FrontOutput, HeadOutput, HeadProgram, HeadSelections};
use crate::{
    FeedForwardProgramSlot, HeadBinding, HeadLaunchCore, HeadProgramPlan, InvariantError,
    ModelLoadPlan, OutputLease, ProgramStorage, ResidentHead, ResourceLimits, SubmitError,
    ValidatedHeadLaunch, WorkspaceLease,
    completion::CompletionWaiter,
    native::TargetCatalog,
    operators::{self, CausalHeadBlock, Mixer, compiled, paired_block},
    planning::{DomainRows, HeadHistoryGeometry},
};
use magnitude_batching::{HistoryTables, TargetBatchUpload, row_class};
use magnitude_family_contracts::{
    Decoder, HeadChain, HeadNorm, PoolNorm, ProgressivePlane, SublayerIndex, WeightKind,
    WeightRole, WeightScope,
};
use magnitude_kernels::entries::{self, constants::VERIFY_ROWS};
use magnitude_state::LayerRef;
use seismic::{Element, Tensor};
use std::{collections::BTreeMap, sync::Arc};

fn invalid(detail: impl Into<String>) -> SubmitError {
    SubmitError::Invariant(InvariantError {
        context: "native head program",
        detail: detail.into(),
    })
}
fn i32_bytes(values: impl IntoIterator<Item = i32>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
/// One head graph: the entry pass's row class, the head's state and what
/// its launch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct HeadGraphClass {
    pub entry_rows: u64,
    pub history: HeadHistoryGeometry,
    pub launch: HeadLaunchClass,
}

/// What a head graph's launch runs over its entry rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum HeadLaunchClass {
    /// A transaction of the head's own: the slot class of its outputs and
    /// of every chained pass, and the number of selections per slot, 0 for
    /// a causal-only transaction (priming, catch-up), which selects nothing.
    Transaction {
        slots: u64,
        steps: u64,
        /// Whether selection is shaped first.
        shaped: bool,
        /// Whether the head's indexer scores: some row of some pass has
        /// more complete units than it picks (`SelectionSite::scored`).
        /// Only a drafting graph of a head that selects takes both.
        scored: bool,
        /// Whether a causal-only entry of one slot reads its conditioning
        /// from a target feature output on the device (a prompt chunk's
        /// entry run behind the chunk) rather than host-written rows.
        device: bool,
        prefix: bool,
    },
    /// A front launch behind a selecting target step of two-row decode:
    /// its entry tokens are the step's selections on the device, each
    /// entry row selects once (its slots are its entry rows), and its tail
    /// makes the next pass's chain (`guess_chain`). A decode pass's has at
    /// most the decode form's rows (VERIFY_ROWS) and is conditioned by the
    /// step's feature rows; the prompt's closing chunk's (`prefix`) is one
    /// entry row conditioned by the chunk's boundary feature.
    Front {
        shaped: bool,
        scored: bool,
        prefix: bool,
    },
}

impl HeadGraphClass {
    /// The slot class of its outputs and of every chained pass.
    pub(crate) fn slots(&self) -> u64 {
        match self.launch {
            HeadLaunchClass::Transaction { slots, .. } => slots,
            HeadLaunchClass::Front { .. } => self.entry_rows,
        }
    }

    /// Selections per slot.
    pub(crate) fn steps(&self) -> u64 {
        match self.launch {
            HeadLaunchClass::Transaction { steps, .. } => steps,
            HeadLaunchClass::Front { .. } => 1,
        }
    }

    pub(crate) fn scored(&self) -> bool {
        match self.launch {
            HeadLaunchClass::Transaction { scored, .. } | HeadLaunchClass::Front { scored, .. } => {
                scored
            }
        }
    }

    /// The span class every head graph is sealed with: the most spans any
    /// history of the head's store presents to a launch, to a power of two.
    pub(crate) fn segments(&self) -> Result<u64, String> {
        Self::segments_of(&self.history)
    }

    pub(crate) fn segments_of(history: &HeadHistoryGeometry) -> Result<u64, String> {
        u64::try_from(
            history
                .span_limit
                .checked_next_power_of_two()
                .ok_or("head segment class overflows")?,
        )
        .map_err(|_| "head segment class exceeds u64".into())
    }
}

/// Maximum rows a causal head's drafting pass may run: capped at
/// [`VERIFY_ROWS`] when the head's routed FFN streams through the expert bank
/// so every drafting pass uses the streamed decode path.
pub(crate) fn head_draft_row_bound(limits: ResourceLimits, banked: bool) -> Option<u64> {
    let max_rows = row_class(limits.max_launch_rows)? as u64;
    Some(if banked {
        max_rows.min(VERIFY_ROWS)
    } else {
        max_rows
    })
}

/// Entry-row class upper bound for a drafting causal head class of `slots_class`
/// slots, or `None` if `slots_class` is not admitted for drafting under
/// `limits`, `max_proposals`, and `banked`.
pub(crate) fn head_draft_entry_bound(
    limits: ResourceLimits,
    max_proposals: usize,
    banked: bool,
    slots_class: u64,
) -> Option<u64> {
    let draft_row_bound = head_draft_row_bound(limits, banked)?;
    if slots_class == 0 || slots_class > (limits.max_drafting_slots as u64).min(draft_row_bound) {
        return None;
    }
    let raw = (slots_class as usize)
        .saturating_mul(max_proposals + 1)
        .min(draft_row_bound as usize);
    row_class(raw).map(|rows| rows as u64)
}

/// Whether a `(slots_class, entry_rows_class, steps)` causal head transaction
/// class is prepared under `limits`, `max_proposals`, and `banked`.
pub(crate) fn head_class_admits(
    limits: ResourceLimits,
    max_proposals: usize,
    banked: bool,
    slots_class: u64,
    entry_rows_class: u64,
    steps: u64,
) -> bool {
    let Some(max_rows) = row_class(limits.max_launch_rows).map(|rows| rows as u64) else {
        return false;
    };
    let Some(max_slot_class) =
        row_class(limits.max_launch_slots.min(limits.max_launch_rows)).map(|slots| slots as u64)
    else {
        return false;
    };
    if slots_class == 0
        || slots_class > max_slot_class
        || entry_rows_class == 0
        || entry_rows_class > max_rows
        || entry_rows_class < slots_class
    {
        return false;
    }
    if steps == 0 {
        return true;
    }
    if steps > max_proposals as u64 {
        return false;
    }
    let Some(entry_bound) = head_draft_entry_bound(limits, max_proposals, banked, slots_class)
    else {
        return false;
    };
    entry_rows_class <= entry_bound
}

/// Single-owner launch-fit predicate for an embedded causal head (MTP):
/// whether a launch of `actual_slots` requests entering `entry_tokens` total
/// rows and chaining `steps` proposals per slot (`0` for causal-only) fits
/// both the launch bounds and a prepared [`HeadGraphClass`].
pub(crate) fn head_admits_launch(
    limits: ResourceLimits,
    max_proposals: usize,
    banked: bool,
    actual_slots: usize,
    entry_tokens: usize,
    steps: usize,
) -> bool {
    if actual_slots == 0
        || actual_slots > limits.max_launch_slots
        || entry_tokens == 0
        || entry_tokens > limits.max_launch_rows
    {
        return false;
    }
    if steps > 0 && actual_slots > limits.max_drafting_slots {
        return false;
    }
    let Some(slots_class) = row_class(actual_slots).map(|slots| slots as u64) else {
        return false;
    };
    let Some(entry_rows_class) = row_class(entry_tokens).map(|rows| rows as u64) else {
        return false;
    };
    head_class_admits(
        limits,
        max_proposals,
        banked,
        slots_class,
        entry_rows_class,
        steps as u64,
    )
}

/// The admitted head classes used by both prepared formation and metadata
/// assessment. A causal head has one pass, conditioned by host rows or, for
/// one slot, by the target's features on the device. A drafting head chains
/// up to the method's proposal bound. A load that `fronts`
/// (`ModelLoadPlan::fronts`) runs both of a pass's forms (§7.1): its head
/// selects in front launches behind front passes, and drafts in
/// transactions the proposals a verify pass runs on. Transaction admissibility
/// is governed by [`head_class_admits`], shared with [`head_admits_launch`].
pub(crate) fn head_graph_classes(
    limits: ResourceLimits,
    history: HeadHistoryGeometry,
    proposals: usize,
    fronts: bool,
    banked: bool,
) -> Result<Vec<HeadGraphClass>, String> {
    let row_classes = magnitude_batching::row_classes(limits.max_launch_rows)
        .into_iter()
        .map(|rows| rows as u64)
        .collect::<Vec<_>>();
    if row_classes.is_empty() {
        return Err(format!(
            "launch row bound {} has no row class",
            limits.max_launch_rows
        ));
    }
    let slot_bound = limits.max_launch_slots.min(limits.max_launch_rows);
    let slot_classes = magnitude_batching::row_classes(slot_bound)
        .into_iter()
        .map(|slots| slots as u64)
        .collect::<Vec<_>>();
    let mut classes = Vec::new();
    let transaction = |entry_rows, slots, steps, (shaped, scored), device, prefix| HeadGraphClass {
        entry_rows,
        history,
        launch: HeadLaunchClass::Transaction {
            slots,
            steps,
            shaped,
            scored,
            device,
            prefix,
        },
    };
    for &entry_rows in &row_classes {
        for &slots in slot_classes
            .iter()
            .filter(|&&slots| head_class_admits(limits, proposals, banked, slots, entry_rows, 0))
        {
            classes.push(transaction(
                entry_rows,
                slots,
                0,
                (false, false),
                false,
                false,
            ));
        }
        for prefix in [false, true] {
            classes.push(transaction(entry_rows, 1, 0, (false, false), true, prefix));
        }
    }
    // A head that selects does with and without its indexer scoring
    // (`HeadLaunchClass::Transaction::scored`), and shaped or not.
    let selecting = [false, true]
        .into_iter()
        .flat_map(|shaped| {
            [false, true]
                .into_iter()
                .take(1 + usize::from(history.indexer.is_some()))
                .map(move |scored| (shaped, scored))
        })
        .collect::<Vec<_>>();
    if fronts {
        // A decode pass's front launch, its entry rows the pass's rows (at
        // most the decode form's), and the prompt's closing chunk's, one row.
        for &(shaped, scored) in &selecting {
            let front = |entry_rows, prefix| HeadGraphClass {
                entry_rows,
                history,
                launch: HeadLaunchClass::Front {
                    shaped,
                    scored,
                    prefix,
                },
            };
            classes.extend(
                row_classes
                    .iter()
                    .filter(|rows| **rows <= VERIFY_ROWS)
                    .map(|&rows| front(rows, false)),
            );
            classes.push(front(1, true));
        }
    }
    // Drafting passes project the draft vocabulary per slot: their slots are
    // bounded by the selection bound, not the launch's request slots.
    for &slots in &slot_classes {
        for &entry_rows in row_classes.iter().filter(|&&entry_rows| {
            proposals > 0 && head_class_admits(limits, proposals, banked, slots, entry_rows, 1)
        }) {
            for steps in 1..=(proposals as u64) {
                for &selection in &selecting {
                    classes.push(transaction(
                        entry_rows, slots, steps, selection, false, false,
                    ));
                    if slots == 1 {
                        classes.push(transaction(entry_rows, 1, steps, selection, true, false));
                    }
                }
            }
        }
    }
    Ok(classes)
}

#[derive(Clone, Copy)]
struct HeadPasses {
    shaped: bool,
    device: bool,
    prefix: bool,
    front: bool,
}

impl HeadPasses {
    fn of(launch: HeadLaunchClass) -> Self {
        match launch {
            HeadLaunchClass::Transaction {
                shaped,
                device,
                prefix,
                ..
            } => Self {
                shaped,
                device,
                prefix,
                front: false,
            },
            // A front graph's entry is conditioned on the device.
            HeadLaunchClass::Front { shaped, prefix, .. } => Self {
                shaped,
                device: true,
                prefix,
                front: true,
            },
        }
    }
}

fn sublayer(sublayer: u32) -> WeightScope {
    WeightScope::HeadSublayer(SublayerIndex { block: 0, sublayer })
}
const HEAD: WeightScope = WeightScope::HeadBlock(0);

struct PassPorts {
    attention: AttentionControls,
    indexer: Option<Indexer>,
    selection: Option<SelectionPorts>,
}
struct FrontPorts {
    tokens: Port,
    chaining_row: Port,
    chaining_front: Port,
    continuing_slot: Port,
    continuing_depth: Port,
    guesses: Port,
    kinds: Port,
    next_selected: Port,
    next_guesses: Port,
    next_kinds: Port,
    packed: [Port; 3],
}
enum Publication {
    Causal,
    Proposals {
        tokens: Port,
        status: Port,
        confidence: Port,
        packed: Port,
    },
    Chain(FrontPorts),
}
struct Ports {
    weights: WeightPorts,
    tokens: Port,
    conditioning: Option<Port>,
    previous: Option<Port>,
    out_rows: Option<Port>,
    history: History,
    passes: Vec<PassPorts>,
    publication: Publication,
}
struct HeadClass {
    ports: Ports,
    plan: DraftPlan,
}
pub struct PreparedHeadGraphs {
    classes: BTreeMap<HeadGraphClass, HeadClass>,
    selection_top: Option<u64>,
    conditioning_bytes: usize,
    history: HeadHistoryGeometry,
}
struct BoundClass {
    run: DraftRun,
    fixed: Vec<(Port, Tensor)>,
}

pub(crate) struct BoundHeadGraphs {
    prepared: Arc<PreparedHeadGraphs>,
    runs: BTreeMap<HeadGraphClass, BoundClass>,
    embedding: crate::device_table::ResidentTable,
    charges: seismic::Charges,
}
struct Builder<'a> {
    binding: HeadBinding,
    plan: &'a HeadProgramPlan,
    load: &'a ModelLoadPlan,
    geometry: &'a Decoder,
    input_basis: Option<magnitude_family_contracts::RoutedInputBasis>,
    operator: &'a magnitude_family_contracts::Attention,
    residual_chain: bool,
    eps: f32,
    head_eps: f32,
    rank_eps: f32,
}

impl<'a> Builder<'a> {
    fn new(
        plan: &'a HeadProgramPlan,
        load: &'a ModelLoadPlan,
        geometry: &'a Decoder,
        head: CausalHeadBlock<'a>,
    ) -> Result<Self, SubmitError> {
        let binding = *plan
            .blocks()
            .first()
            .ok_or_else(|| invalid("missing head binding"))?;
        let block = paired_block(head.block).map_err(|e| invalid(e.to_string()))?;
        let Mixer::Attention(operator) = block.mixer else {
            return Err(invalid("head block must attend"));
        };
        let eps = block.epsilon();
        let head_eps = operators::attention::head_norm_epsilon(operator, eps)
            .map_err(|e| invalid(e.to_string()))?;
        let rank_eps = operators::attention::low_rank_query(operator).map_or(eps, |(_, e)| e);
        let input_basis = block.feed_forward.and_then(|ff| routed::input_basis(ff.op));
        Ok(Self {
            binding,
            plan,
            load,
            geometry,
            input_basis,
            operator,
            residual_chain: matches!(head.chain, HeadChain::Residual),
            eps: eps as f32,
            head_eps: head_eps as f32,
            rank_eps: rank_eps as f32,
        })
    }

    fn width(&self) -> u64 {
        self.geometry.hidden * self.binding.streams.map_or(1, |s| s.geometry.streams)
    }

    fn build(&self, g: &mut DraftGraph, class: HeadGraphClass) -> Result<Ports, String> {
        let opts = HeadPasses::of(class.launch);
        let steps = class.steps();
        let m = class.entry_rows;
        let slots = class.slots();
        let d = self.geometry.hidden;
        let width = self.width();
        let streams = width / d;
        let b = self.binding;
        let mut weights = WeightPorts::default();
        let role = WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::Embedding,
        };
        let table_plan = self
            .load
            .weight_by_role(role)
            .ok_or("missing embedding table")?;
        if (opts.front || steps > 1) && table_plan.streamed().is_some() {
            return Err("device-selected head requires a whole embedding table".into());
        }
        let table = weights.weight(g, role);
        let mut head_weight = |kind| weights.weight(g, WeightRole { scope: HEAD, kind });
        let embedding_norm = head_weight(WeightKind::HeadEmbeddingNorm);
        let hidden_norm = head_weight(WeightKind::HeadHiddenNorm);
        let combine = head_weight(WeightKind::HeadCombine);
        let hidden_norm = g.view(hidden_norm, b.hidden_norm, &[streams, d], 0);
        let tokens = if opts.front {
            g.external()
        } else {
            g.input(Element::i32(), &[m])
        };
        let conditioning = if opts.prefix && m == 1 {
            None
        } else if opts.device {
            Some(g.external())
        } else {
            Some(g.input(b.conditioning, &[m, width]))
        };
        let previous = opts.prefix.then(|| g.external());
        let mut conditions = if let Some(first) = previous {
            let joined = g.local(b.conditioning, &[m, width]);
            let mut copy = |source, start, end| {
                let input = g.view(source, b.conditioning, &[end - start, width], 0);
                let dst = g.slice_leading(joined, start, end);
                g.call::<entries::feature_copy::Entry>(
                    &entries::feature_copy::Spec {
                        a: b.conditioning,
                        precision: g.precision(),
                    },
                    &[
                        ("M", Dim(end - start)),
                        ("D", Dim(width)),
                        ("input", Read(input)),
                        ("out", Write(dst)),
                    ],
                )
            };
            copy(first, 0, 1)?;
            if let Some(current) = conditioning {
                copy(current, 1, m)?;
            }
            joined
        } else {
            conditioning.ok_or("entry requires conditioning")?
        };
        let out_rows = (steps > 0).then(|| g.input(Element::u32(), &[slots]));
        let history = History::external(
            g,
            &b.attention,
            class.history.tokens.rows,
            u64::from(class.history.tokens.slab_rows),
        )?;
        let rotary = Rotary::new(g, &self.operator.rotary)?;
        let mut passes = Vec::new();
        let mut previous_selection = tokens;
        let selected = (steps > 0).then(|| {
            if opts.front {
                g.local(Element::i32(), &[slots])
            } else {
                g.output(Element::i32(), &[steps * slots])
            }
        });
        let results = (steps > 0 && !opts.front).then(|| {
            (
                g.output(Element::u32(), &[steps * slots]),
                g.output(Element::f32(), &[steps * slots]),
            )
        });
        for pass in 0..steps.max(1) {
            let rows = if pass == 0 { m } else { slots };
            let input = g.local(Element::f32(), &[rows, streams, d]);
            let source = g.view(conditions, b.conditioning, &[rows, streams, d], 0);
            let spec = entries::draft_rows::Spec {
                a: b.activation,
                ew: b.embedding_table,
                c: b.conditioning,
                en: b.embedding_norm,
                hn: b.hidden_norm,
                cw: b.combine,
                has_directory: false,
                precision: g.precision(),
            };
            g.call::<entries::draft_rows::Entry>(
                &spec,
                &[
                    ("M", Dim(rows)),
                    ("X", Dim(table_plan.table_slots())),
                    ("V", Dim(table_plan.table_slots())),
                    ("D", Dim(d)),
                    ("S", Dim(streams)),
                    ("R", Dim(0)),
                    ("F", Dim(1)),
                    ("tokens", Read(previous_selection)),
                    ("directory", Absent),
                    ("table", Read(table)),
                    ("conditioning", Read(source)),
                    ("embedding_norm", Read(embedding_norm)),
                    ("hidden_norm", Read(hidden_norm)),
                    ("combine", Read(combine)),
                    ("eps", F32(self.eps)),
                    ("out", Write(input)),
                ],
            )?;
            let (hidden, residual) = self.mix(g, &mut weights, sublayer(0), input, rows)?;
            let segments = class.segments()?;
            let controls = AttentionControls {
                m: rows,
                segments,
                coordinates: g.input(Element::i32(), &[rows, 4]),
                visible: (steps > 0).then(|| g.input(Element::u64(), &[rows, segments])),
                fresh: (steps > 0).then(|| g.input(Element::u64(), &[rows])),
                destinations: g.input(Element::i32(), &[rows]),
                selection: None,
                softplus_gate: operators::attention::gate_function(self.operator) == 1,
            };
            let norm = residual.is_none().then(|| {
                weights.weight(
                    g,
                    WeightRole {
                        scope: sublayer(0),
                        kind: WeightKind::InputNorm,
                    },
                )
            });
            let indexer = self.indexer(g, class, rows, segments)?;
            let attended = attention::attention_layer(
                g,
                &mut weights,
                sublayer(0),
                &b.attention,
                hidden,
                controls,
                history.clone(),
                rotary,
                self.eps,
                self.head_eps,
                self.operator.scale as f32,
                self.eps,
                None,
                norm,
                residual,
                self.rank_eps,
                indexer.as_ref(),
                self.load,
            )?;
            let mut ports = PassPorts {
                attention: controls,
                indexer,
                selection: None,
            };
            let Some(attended) = attended else {
                passes.push(ports);
                break;
            };
            let (hidden, residual) = self.mix(g, &mut weights, sublayer(1), attended, rows)?;
            let advanced = match &b.feed_forward {
                FeedForwardProgramSlot::Dense(dense) => {
                    let bounds = [
                        WeightKind::DenseGate,
                        WeightKind::DenseUp,
                        WeightKind::DenseDown,
                    ]
                    .map(|kind| {
                        let role = WeightRole {
                            scope: sublayer(1),
                            kind,
                        };
                        self.load
                            .weight_by_role(role)
                            .filter(|w| w.bound > 0)
                            .map(|_| weights.bound(g, role))
                    });
                    attention::dense_layer(
                        g,
                        &mut weights,
                        sublayer(1),
                        dense,
                        hidden,
                        rows,
                        d,
                        self.eps,
                        self.eps,
                        None,
                        residual,
                        bounds,
                    )?
                }
                other => routed::routed(
                    g,
                    &mut weights,
                    sublayer(1),
                    other,
                    self.plan.bank(0),
                    hidden,
                    rows,
                    d,
                    self.eps,
                    self.eps,
                    None,
                    residual,
                    self.input_basis,
                )?,
            };
            let (mixed, _) = self.mix(g, &mut weights, HEAD, advanced, rows)?;
            let mixed = g.reshape(mixed, &[rows, 1, d]);
            let rows_read = if pass == 0 {
                out_rows.ok_or("missing readout rows")?
            } else {
                identity(g, slots)
            };
            let norm = b.streams.is_none().then(|| {
                (
                    weights.weight(
                        g,
                        WeightRole {
                            scope: HEAD,
                            kind: WeightKind::OutputNorm,
                        },
                    ),
                    b.output_norm,
                )
            });
            let needs_features = matches!(b.projection, crate::ReadoutHead::Packed { .. })
                || (pass + 1 < steps && !self.residual_chain);
            let features = needs_features
                .then(|| {
                    readout::features(
                        g,
                        mixed,
                        norm,
                        rows_read,
                        rows,
                        slots,
                        d,
                        1,
                        b.activation,
                        self.eps,
                    )
                })
                .transpose()?;
            if pass + 1 < steps {
                conditions = if self.residual_chain && pass == 0 {
                    let fused = g.reshape(advanced, &[rows, width]);
                    let dst = g.local(Element::f32(), &[slots, width]);
                    g.call::<entries::feature_rows::Entry>(
                        &entries::feature_rows::Spec {
                            a: Element::f32(),
                            precision: g.precision(),
                        },
                        &[
                            ("M", Dim(rows)),
                            ("O", Dim(slots)),
                            ("D", Dim(width)),
                            ("fused", Read(fused)),
                            ("out_rows", Read(rows_read)),
                            ("features", Write(dst)),
                        ],
                    )?;
                    dst
                } else if self.residual_chain {
                    advanced
                } else {
                    features.expect("feature-conditioned next pass")
                };
            }
            let start = pass * slots;
            let end = start + slots;
            let dst = g.slice_leading(selected.ok_or("missing selection storage")?, start, end);
            let (status, confidence) = match results {
                Some((status, confidence)) => (
                    g.slice_leading(status, start, end),
                    Some(g.slice_leading(confidence, start, end)),
                ),
                None => (g.local(Element::u32(), &[slots]), None),
            };
            ports.selection = Some(self.select(
                g,
                &mut weights,
                mixed,
                norm,
                rows_read,
                features,
                rows,
                slots,
                opts.shaped,
                dst,
                status,
                confidence,
            )?);
            previous_selection = dst;
            passes.push(ports);
        }
        let publication = match (selected, results) {
            (None, None) => Publication::Causal,
            (Some(tokens), Some((status, confidence))) => Publication::Proposals {
                tokens,
                status,
                confidence,
                packed: g.output(Element::i32(), &[steps * slots, 2]),
            },
            (Some(drafted), None) => Publication::Chain(FrontPorts::new(
                g,
                m,
                self.geometry.vocabulary,
                tokens,
                drafted,
            )?),
            (None, Some(_)) => unreachable!("proposal storage requires selection"),
        };
        Ok(Ports {
            weights,
            tokens,
            conditioning,
            previous,
            out_rows,
            history,
            passes,
            publication,
        })
    }

    fn mix(
        &self,
        g: &mut DraftGraph,
        weights: &mut WeightPorts,
        scope: WeightScope,
        input: Port,
        m: u64,
    ) -> Result<(Port, Option<StreamResidual>), String> {
        let d = self.geometry.hidden;
        let Some(streams) = self.binding.streams else {
            return Ok((g.reshape(input, &[m, d]), None));
        };
        let s = streams.geometry.streams;
        let rank = streams.geometry.rank;
        let sites = streams.entries();
        let site = if scope == HEAD {
            sites.exit.ok_or("missing exit mix")?
        } else if scope == sublayer(0) {
            sites.mixer
        } else {
            sites.feed_forward.ok_or("missing feed forward mix")?
        };
        let mut weight = |kind| weights.weight(g, WeightRole { scope, kind });
        let norm = weight(WeightKind::HyperConnectionNorm);
        let down = weight(WeightKind::HyperConnectionDown);
        let up = weight(WeightKind::HyperConnectionUp);
        let iw = site
            .down
            .injected()
            .then(|| weight(WeightKind::HyperConnectionInject));
        let norm = g.view(norm, site.down.norm, &[s, d], 0);
        let down = g.view(down, site.down.down, &[rank, s * d], 0);
        let up = g.view(up, site.up.up, &[s * d, rank], 0);
        let iw = iw.map(|w| g.view(w, site.down.inject_element(), &[s, s * d], 0));
        let low = g.local(self.binding.activation, &[m, rank]);
        let inverse = g.local(Element::f32(), &[m, s]);
        let inject = iw.map(|_| g.local(Element::f32(), &[m, s]));
        let mut args = vec![
            ("M", Dim(m)),
            ("H", Dim(d)),
            ("S", Dim(s)),
            ("LR", Dim(rank)),
            ("hidden", Read(input)),
            ("norm", Read(norm)),
        ];
        let common = args.len();
        args.extend([
            ("down_weight", Read(down)),
            ("inject_weight", iw.map_or(Absent, Read)),
            ("eps", F32(self.eps)),
            ("low", Write(low)),
            ("inject", inject.map_or(Absent, Write)),
            ("inverse", Write(inverse)),
        ]);
        g.call::<entries::stream_mix_down::Entry>(
            &compiled::stream_mix_down_spec(&site.down, inject.is_some(), g.precision()),
            &args,
        )?;
        let collapsed = g.local(Element::f32(), &[m, d]);
        args.truncate(common);
        args.extend([
            ("low", Read(low)),
            ("up_weight", Read(up)),
            ("inverse", Read(inverse)),
            ("collapsed", Write(collapsed)),
        ]);
        g.call::<entries::stream_mix_up::Entry>(
            &compiled::stream_mix_up_spec(&site.up, g.precision()),
            &args,
        )?;
        Ok((
            collapsed,
            inject.map(|inject| StreamResidual {
                streams: input,
                count: s,
                inject,
                comb: None,
            }),
        ))
    }

    fn indexer(
        &self,
        g: &mut DraftGraph,
        class: HeadGraphClass,
        m: u64,
        segments: u64,
    ) -> Result<Option<Indexer>, String> {
        let (sel, [win, blk]) = match (
            operators::attention::admitted_selection(self.operator),
            class.history.indexer,
        ) {
            (None, None) => return Ok(None),
            (Some(sel), Some(domains)) => (sel, domains),
            _ => return Err("head and history disagree on pooled keys".into()),
        };
        let key_eps = match &sel.keys.norm {
            PoolNorm::Pooled(norm) => norm.epsilon as f32,
            PoolNorm::Token { norm, .. } => norm.epsilon as f32,
        };
        let eps = match &sel.indexer.query.norm {
            HeadNorm::Rms(n) => n.epsilon as f32,
            HeadNorm::L2Clip { epsilon, .. } => *epsilon as f32,
            HeadNorm::None => self.eps,
        };
        Ok(Some(Indexer {
            window: g.external(),
            window_coordinates: g.external(),
            keys: g.external(),
            window_visible: g.input(Element::u64(), &[m, segments]),
            window_destinations: g.input(Element::i32(), &[m]),
            block_destinations: g.input(Element::i32(), &[m]),
            window_rows: win.rows,
            block_rows: blk.rows,
            win_slab: win.slab_rows.max(1),
            blk_slab: blk.slab_rows.max(1),
            key_eps,
            scored: class.scored().then(|| Scored {
                visible: g.input(Element::u64(), &[m, segments]),
                complete: g.input(Element::u32(), &[m]),
                units: g.input(Element::u64(), &[m, 1]),
                scale: sel.indexer.scale as f32,
                eps,
            }),
        }))
    }

    fn select(
        &self,
        g: &mut DraftGraph,
        weights: &mut WeightPorts,
        mixed: Port,
        norm: Option<(Port, Element)>,
        out_rows: Port,
        features: Option<Port>,
        m: u64,
        o: u64,
        shaped: bool,
        tokens: Port,
        status: Port,
        confidence: Option<Port>,
    ) -> Result<SelectionPorts, String> {
        let b = self.binding;
        let d = self.geometry.hidden;
        let v = self.geometry.active_vocabulary();
        let a = b.activation;
        let table = WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::Output,
        };
        let logits = match b.projection {
            crate::ReadoutHead::Packed {
                weight: ow,
                weight_scale,
            } => {
                let features = features.expect("packed readout uses normalized features");
                let target = weights.weight(g, table);
                let scale = (weight_scale > 0).then(|| weights.scale(g, table));
                if let Some(coarse) = b.shortlist {
                    let k = crate::shortlist::SHORTLIST_K;
                    let narrow = weights.weight(
                        g,
                        WeightRole {
                            scope: HEAD,
                            kind: WeightKind::DraftOutput,
                        },
                    );
                    let first = readout::project(
                        g, features, narrow, None, None, o, v, d, v, a, coarse, 0.,
                    )?;
                    let (candidates, _) = readout::top(g, first, o, v, k, None)?;
                    let compact = readout::project(
                        g,
                        features,
                        target,
                        scale,
                        Some(candidates),
                        o,
                        v,
                        d,
                        k,
                        a,
                        ow,
                        0.,
                    )?;
                    if !shaped {
                        let probability =
                            confidence.unwrap_or_else(|| g.local(Element::f32(), &[o]));
                        return readout::compact_select(
                            g,
                            compact,
                            candidates,
                            tokens,
                            status,
                            probability,
                            o,
                            v,
                            k,
                        );
                    }
                    readout::place(g, compact, candidates, o, v, k)?
                } else {
                    readout::project(g, features, target, scale, None, o, v, d, v, a, ow, 0.)?
                }
            }
            crate::ReadoutHead::Qualified { .. } => {
                let stored = progressive_planes(g, weights, self.load, table.scope, v, d)?;
                // Pruned scores suffice for selection but cannot normalize
                // proposal confidence against the whole vocabulary.
                if !shaped
                    && confidence.is_none()
                    && self.load.readout_choices().iter().any(|c| {
                        c.scope == WeightScope::Target
                            && c.norm_scope == HEAD
                            && c.prepared
                            && c.rows.contains(&o)
                    })
                {
                    let radius = weights.weight(
                        g,
                        WeightRole {
                            scope: table.scope,
                            kind: WeightKind::OutputPlane(ProgressivePlane::Radius),
                        },
                    );
                    let radius = g.view(radius, Element::f32(), &[v, 2], 0);
                    return readout::certified_select(
                        g, mixed, norm, out_rows, m, o, v, d, 1, a, self.eps, 0., stored, radius,
                        tokens, status,
                    );
                }
                readout::planes(
                    g, mixed, norm, out_rows, m, o, v, d, 1, a, self.eps, 0., stored,
                )?
            }
        };
        let rows = identity(g, o);
        readout::select(g, logits, rows, tokens, status, confidence, o, v, shaped)
    }
}

impl FrontPorts {
    fn new(
        g: &mut DraftGraph,
        m: u64,
        v: u64,
        selected: Port,
        drafted: Port,
    ) -> Result<Self, String> {
        let n = VERIFY_ROWS;
        let p = Self {
            tokens: g.external(),
            chaining_row: g.input(Element::i32(), &[m]),
            chaining_front: g.input(Element::u32(), &[m]),
            continuing_slot: g.input(Element::i32(), &[n]),
            continuing_depth: g.input(Element::u32(), &[n]),
            guesses: g.output(Element::i32(), &[m]),
            kinds: g.output(Element::u32(), &[m]),
            next_selected: g.output(Element::i32(), &[n]),
            next_guesses: g.output(Element::i32(), &[n]),
            next_kinds: g.output(Element::u32(), &[n]),
            packed: [m, n, n].map(|rows| g.output(Element::i32(), &[rows, 2])),
        };
        g.call::<entries::guess_chain::Entry>(
            &entries::guess_chain::Spec {
                precision: g.precision(),
            },
            &[
                ("S", Dim(m)),
                ("M", Dim(m)),
                ("N", Dim(n)),
                ("V", Dim(v)),
                ("tokens", Read(p.tokens)),
                ("chaining_row", Read(p.chaining_row)),
                ("chaining_front", Read(p.chaining_front)),
                ("selected", Read(selected)),
                ("drafted", Read(drafted)),
                ("continuing_slot", Read(p.continuing_slot)),
                ("continuing_depth", Read(p.continuing_depth)),
                ("guesses", Write(p.guesses)),
                ("guess_kinds", Write(p.kinds)),
                ("next_selected", Write(p.next_selected)),
                ("next_guesses", Write(p.next_guesses)),
                ("next_guess_kinds", Write(p.next_kinds)),
            ],
        )?;
        Ok(p)
    }

    fn write(
        &self,
        bindings: &mut DraftBindings,
        batch: &magnitude_batching::ValidatedHeadBatch,
        m: usize,
    ) -> Result<(), SubmitError> {
        let mut first = vec![-1; m];
        let mut front = vec![0; m];
        let mut slot = vec![-1; VERIFY_ROWS as usize];
        let mut depth = vec![0; VERIFY_ROWS as usize];
        let spans = batch.slots().map(|s| s.span()).collect::<Vec<_>>();
        for span in &spans {
            first[span.start] =
                i32::try_from(span.start).map_err(|_| invalid("front start exceeds i32"))?;
            front[span.start] =
                i32::try_from(span.len() - 1).map_err(|_| invalid("front count exceeds i32"))?;
        }
        let continuing = batch
            .continuing()
            .ok_or_else(|| invalid("front launch missing its continuation"))?;
        for (r, continuation) in continuing.iter().enumerate() {
            if let Some(c) = continuation {
                let span = spans
                    .get(c.slot)
                    .ok_or_else(|| invalid("front continuation slot missing"))?;
                slot[r] = first[span.start];
                depth[r] =
                    i32::try_from(c.depth).map_err(|_| invalid("front depth exceeds i32"))?;
            }
        }
        for (port, rows) in [
            (self.chaining_row, first),
            (self.chaining_front, front),
            (self.continuing_slot, slot),
            (self.continuing_depth, depth),
        ] {
            bindings.write(port, &i32_bytes(rows)).map_err(invalid)?;
        }
        Ok(())
    }
}

impl PreparedHeadGraphs {
    pub(crate) fn census(
        catalog: &mut DraftCensus,
        plan: &HeadProgramPlan,
        load: &ModelLoadPlan,
        geometry: &Decoder,
        head: CausalHeadBlock<'_>,
        classes: impl IntoIterator<Item = HeadGraphClass>,
    ) -> Result<(ProgramStorage, usize), SubmitError> {
        let builder = Builder::new(plan, load, geometry, head)?;
        let mut storage = ProgramStorage::default();
        let mut launches = 0;
        for class in classes {
            let start = catalog.calls.len();
            let mut g = DraftGraph::new(&mut *catalog);
            builder.build(&mut g, class).map_err(invalid)?;
            launches = launches.max(g.launches());
            storage = storage.most(g.storage().map_err(invalid)?);
            if let HeadLaunchClass::Transaction {
                slots,
                steps,
                shaped: false,
                scored: false,
                device: false,
                prefix: false,
            } = class.launch
            {
                if slots == class.entry_rows && steps > 0 {
                    let depth =
                        u8::try_from(steps).map_err(|_| invalid("draft depth exceeds u8"))?;
                    catalog
                        .proposals
                        .push((depth, 1, slots, start..catalog.calls.len()));
                }
            }
        }
        Ok((storage, launches))
    }

    pub(crate) fn prepare(
        catalog: &mut TargetCatalog,
        plan: &HeadProgramPlan,
        load: &ModelLoadPlan,
        geometry: &Decoder,
        head: CausalHeadBlock<'_>,
        classes: impl IntoIterator<Item = HeadGraphClass>,
    ) -> Result<Self, SubmitError> {
        let builder = Builder::new(plan, load, geometry, head)?;
        let mut prepared = BTreeMap::new();
        for class in classes {
            let mut g = DraftGraph::new(&mut *catalog);
            let ports = builder.build(&mut g, class).map_err(invalid)?;
            let plan = g.finish().map_err(invalid)?;
            if prepared.insert(class, HeadClass { ports, plan }).is_some() {
                return Err(invalid("duplicate head class"));
            }
        }
        let history = prepared
            .keys()
            .next()
            .ok_or_else(|| invalid("no head classes"))?
            .history;
        let conditioning_bytes = builder
            .binding
            .conditioning
            .canonical_byte_len(&[builder.width()])
            .map_err(|e| invalid(e.to_string()))? as usize;
        Ok(Self {
            classes: prepared,
            history,
            conditioning_bytes,
            selection_top: builder.binding.attention.selection.map(|s| s.indexer.top),
        })
    }

    pub(crate) fn recordings(&self) -> Result<seismic::GraphCensus, String> {
        DraftPlan::recordings(self.classes.values().map(|class| &class.plan))
    }

    pub fn storage(&self) -> ProgramStorage {
        self.classes
            .values()
            .map(|c| c.plan.storage())
            .fold(ProgramStorage::default(), ProgramStorage::most)
    }

    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    // Constants live in the per-flight upload region already priced in storage().
    pub fn binding_constant_allocations(&self) -> Result<Vec<u64>, String> {
        Ok(Vec::new())
    }
    pub fn binding_constant_bytes(&self) -> Result<u64, String> {
        Ok(0)
    }

    pub(crate) fn bind_weights(
        self: &Arc<Self>,
        charges: &seismic::Charges,
        resident: &ResidentHead,
        bank: Option<&crate::experts::ExpertBank>,
    ) -> Result<BoundHeadGraphs, SubmitError> {
        if self
            .classes
            .values()
            .any(|c| !c.ports.weights.landings.is_empty())
            && bank.is_none()
        {
            return Err(invalid("streamed draft head requires its bank"));
        }
        let runs = self
            .classes
            .iter()
            .map(|(&class, graph)| {
                let fixed = graph.ports.weights.resolve(resident, bank)?;
                Ok((
                    class,
                    BoundClass {
                        run: graph.plan.bind(charges),
                        fixed,
                    },
                ))
            })
            .collect::<Result<_, SubmitError>>()?;
        Ok(BoundHeadGraphs {
            prepared: self.clone(),
            embedding: resident.embedding.table().clone(),
            charges: charges.share(),
            runs,
        })
    }
}

/// One history read's controls of a pass, padded to `rows` rows of the
/// graph's span class spans: padding rows attend to nothing and append
/// nowhere.
struct ReadControls {
    visible: Vec<u8>,
    fresh: Vec<u8>,
    destinations: Vec<u8>,
    /// Each actual row's visible rows in total.
    seen: Vec<i32>,
}

impl ReadControls {
    fn new(
        history: &HistoryTables,
        actual: usize,
        rows: usize,
        segments: usize,
    ) -> Result<Self, SubmitError> {
        let mut visible = vec![0_i32; rows * segments * 2];
        let mut seen = vec![0_i32; rows];
        for (row, ranges) in history.visible[..actual].iter().enumerate() {
            let used = ranges
                .iter()
                .rposition(|range| range[1] > range[0])
                .map_or(0, |last| last + 1);
            if used > segments {
                return Err(invalid(format!(
                    "head row attends {used} history spans; the head admits {segments}"
                )));
            }
            for (span, [start, end]) in ranges[..used].iter().enumerate() {
                let at = (row * segments + span) * 2;
                visible[at] = *start;
                visible[at + 1] = *end;
                seen[row] += end - start;
            }
        }
        let padded = |values: &[[i32; 2]], fill: [i32; 2]| {
            i32_bytes((0..rows).flat_map(|row| {
                values
                    .get(row)
                    .filter(|_| row < actual)
                    .copied()
                    .unwrap_or(fill)
            }))
        };
        Ok(Self {
            visible: i32_bytes(visible),
            fresh: padded(&history.fresh, [0, 0]),
            destinations: i32_bytes((0..rows).map(|row| {
                if row < actual {
                    history.destinations[row]
                } else {
                    -1
                }
            })),
            seen,
        })
    }
}

/// One pass's controls: its rows' coordinates and the controls of the history
/// reads its graph binds.
struct PassControls {
    coordinates: Vec<u8>,
    tokens: ReadControls,
    /// A selected read's keys: the pending tokens' Window read and the
    /// units' Block read.
    indexer: Option<[ReadControls; 2]>,
}

impl PassControls {
    fn new(
        pass: &TargetBatchUpload<'_>,
        rows: usize,
        segments: usize,
        geometry: &HeadHistoryGeometry,
    ) -> Result<Self, SubmitError> {
        let actual = pass.actual_rows;
        if actual > rows {
            return Err(invalid("head pass has more rows than its graph class"));
        }
        let read = |read: usize| {
            pass.histories
                .get(read)
                .ok_or_else(|| invalid("head pass lacks a history read of its store"))
                .and_then(|history| ReadControls::new(history, actual, rows, segments))
        };
        Ok(Self {
            coordinates: i32_bytes((0..rows).flat_map(|row| {
                pass.coordinates
                    .get(row)
                    .filter(|_| row < actual)
                    .copied()
                    .unwrap_or([0; 4])
            })),
            tokens: read(geometry.tokens.read)?,
            indexer: geometry
                .indexer
                .map(|[window, blocks]| {
                    Ok::<_, SubmitError>([read(window.read)?, read(blocks.read)?])
                })
                .transpose()?,
        })
    }

    /// A pass scores if some row sees more complete units than it picks.
    /// Its own completion counts alongside the units in its visible spans.
    fn scores(&self, top: u64) -> bool {
        let Some([_, blocks]) = &self.indexer else {
            return false;
        };
        blocks
            .seen
            .iter()
            .zip(blocks.destinations.chunks_exact(4))
            .any(|(&seen, dst)| {
                let owns_current = i32::from_le_bytes(dst.try_into().expect("four bytes")) >= 0;
                i64::from(seen) + i64::from(owns_current) > top as i64
            })
    }
}

pub struct NativeHeadProgram {
    graphs: BoundHeadGraphs,
    bank: Option<Arc<crate::experts::ExpertBank>>,
    waiter: CompletionWaiter,
}

impl NativeHeadProgram {
    pub(crate) fn constant_bytes(&self) -> Result<u64, &'static str> {
        Ok(0)
    }

    pub(crate) fn new(
        graphs: BoundHeadGraphs,
        bank: Option<Arc<crate::experts::ExpertBank>>,
    ) -> Result<Self, SubmitError> {
        let waiter = CompletionWaiter::spawn().map_err(SubmitError::execution)?;
        Ok(Self {
            graphs,
            bank,
            waiter,
        })
    }

    fn queue(
        &mut self,
        core: &HeadLaunchCore,
        workspace: &WorkspaceLease,
        output: &OutputLease,
    ) -> Result<(crate::completion::DeviceCompletion, HeadOutput), SubmitError> {
        let batch = core.batch();
        let entry = batch.upload();
        let chain = batch.chain().collect::<Vec<_>>();
        let steps = batch.steps();
        let entry_rows = entry.class.rows();
        let shaped = std::iter::once(&entry)
            .chain(&chain)
            .any(|pass| pass.shaping[..pass.select_rows.len()].iter().any(shapes));
        let geometry = self.graphs.prepared.history;
        let crate::HeadState::Owned {
            advances,
            conditioning,
            ..
        } = core.state()
        else {
            return Err(invalid("head batch has no state advance"));
        };
        let bound_planes = advances
            .first()
            .ok_or_else(|| invalid("head batch has no state advance"))?
            .bindings()
            .history;
        // A domain's planes of one layer, in plane-descriptor order, of the
        // rows the graphs were sealed for.
        let planes_of = |domain: DomainRows, layer: LayerRef| -> Result<Vec<Tensor>, SubmitError> {
            let planes = bound_planes
                .iter()
                .filter(|plane| plane.domain.0 == domain.read && plane.layer == layer)
                .collect::<Vec<_>>();
            if planes.is_empty()
                || planes.iter().any(|plane| {
                    plane.slab_rows != domain.slab_rows
                        || plane.buffer.extents().first().copied() != Some(domain.rows)
                })
            {
                return Err(invalid(format!(
                    "the head's {layer:?} planes differ from its graphs' domain {domain:?}"
                )));
            }
            Ok(planes
                .into_iter()
                .map(|plane| plane.buffer.clone())
                .collect())
        };
        let planes = planes_of(geometry.tokens, LayerRef::Head(0))?;
        let keys = geometry
            .indexer
            .map(|[window, blocks]| {
                let layer = LayerRef::HeadIndexKeys { block: 0, part: 0 };
                Ok::<_, SubmitError>([planes_of(window, layer)?, planes_of(blocks, layer)?])
            })
            .transpose()?;
        let segments = HeadGraphClass::segments_of(&geometry).map_err(invalid)?;
        // A chained pass's rows are one per slot, of the slot class.
        let controls = std::iter::once(Ok((&entry, entry_rows)))
            .chain(chain.iter().map(|pass| {
                row_class(pass.actual_rows)
                    .map(|rows| (pass, rows))
                    .ok_or_else(|| invalid("head slots have no class"))
            }))
            .map(|pass| {
                pass.and_then(|(pass, rows)| {
                    PassControls::new(pass, rows, segments as usize, &geometry)
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let scored = match self.graphs.prepared.selection_top {
            Some(top) => controls.iter().any(|pass| pass.scores(top)),
            None => false,
        };
        let scored = scored && steps > 0;
        let launch = match conditioning {
            crate::HeadConditioning::Front(reads) => HeadLaunchClass::Front {
                shaped,
                scored,
                prefix: matches!(reads.features, crate::FrontFeatures::Boundary(_)),
            },
            conditioning => HeadLaunchClass::Transaction {
                slots: row_class(batch.actual_slots())
                    .ok_or_else(|| invalid("head slots have no class"))?
                    as u64,
                steps: steps as u64,
                shaped,
                scored,
                device: matches!(conditioning, crate::HeadConditioning::Features { .. }),
                prefix: matches!(
                    conditioning,
                    crate::HeadConditioning::Features {
                        previous: Some(_),
                        ..
                    }
                ),
            },
        };
        let class = HeadGraphClass {
            entry_rows: entry_rows as u64,
            history: geometry,
            launch,
        };
        let slots = class.slots() as usize;

        let graph = &self
            .graphs
            .prepared
            .classes
            .get(&class)
            .ok_or_else(|| invalid(format!("head class {class:?} was not prepared")))?
            .ports;
        if graph.passes.len() != chain.len() + 1 {
            return Err(invalid("head batch differs from its prepared pass count"));
        }
        let BoundClass { run, fixed } = self
            .graphs
            .runs
            .get_mut(&class)
            .expect("one run per prepared class");
        let mut bindings = run.bind(workspace, output).map_err(invalid)?;
        for (port, tensor) in fixed.iter() {
            bindings.set(*port, tensor);
        }
        let history = &graph.history;
        if history.k.len() + history.v.len() != planes.len() {
            return Err(invalid("head history plane count differs from its codec"));
        }
        for (&port, tensor) in history.k.iter().chain(&history.v).zip(&planes) {
            bindings.set(port, tensor);
        }

        match conditioning {
            crate::HeadConditioning::Rows(rows) => {
                let row_bytes = self.graphs.prepared.conditioning_bytes;
                let mut bytes = Vec::with_capacity(entry_rows * row_bytes);
                for row in rows {
                    bytes.extend_from_slice(row.bytes());
                }
                if bytes.len() != entry.actual_rows * row_bytes {
                    return Err(invalid("head conditioning row count disagrees with entry"));
                }
                bytes.resize(entry_rows * row_bytes, 0);
                bindings
                    .write(
                        graph
                            .conditioning
                            .ok_or_else(|| invalid("missing conditioning input"))?,
                        &bytes,
                    )
                    .map_err(invalid)?;
            }
            crate::HeadConditioning::Features { current, previous } => {
                if let (Some(port), Some(first)) = (graph.previous, previous) {
                    bindings.set(
                        port,
                        first
                            .allocation()
                            .tensor()
                            .map_err(|e| invalid(e.to_string()))?,
                    );
                }
                if let Some(port) = graph.conditioning {
                    bindings.set(port, current.tensor());
                }
            }
            crate::HeadConditioning::Front(reads) => {
                let Publication::Chain(front) = &graph.publication else {
                    return Err(invalid("front has no chain"));
                };
                match &reads.features {
                    crate::FrontFeatures::Rows(t) => bindings.set(
                        graph
                            .conditioning
                            .ok_or_else(|| invalid("missing front rows"))?,
                        t.tensor(),
                    ),
                    crate::FrontFeatures::Boundary(first) => bindings.set(
                        graph
                            .previous
                            .ok_or_else(|| invalid("missing front boundary"))?,
                        first
                            .allocation()
                            .tensor()
                            .map_err(|e| invalid(e.to_string()))?,
                    ),
                }
                let tokens = |t: &crate::GraphOutputTensor| -> Result<Tensor, SubmitError> {
                    let values = t.device_selection_tokens().unwrap_or_else(|| t.tensor());
                    if values.element() != Element::i32() || values.extents().len() != 1 {
                        return Err(invalid("front needs a device token column"));
                    }
                    values
                        .slice_leading(0, class.entry_rows)
                        .map_err(|e| invalid(e.to_string()))
                };
                bindings.set(graph.tokens, &tokens(&reads.selected)?);
                bindings.set(front.tokens, &tokens(&reads.tokens)?);
                front.write(&mut bindings, batch, entry_rows)?;
            }
        }
        if !matches!(conditioning, crate::HeadConditioning::Front(_)) {
            let rows = self
                .graphs
                .embedding
                .indices(entry.tokens)
                .map_err(invalid)?;
            bindings
                .write(graph.tokens, &i32_bytes(rows))
                .map_err(invalid)?;
        }
        if let Some(rows) = graph.out_rows {
            bindings
                .write(
                    rows,
                    &i32_bytes((0..slots).map(|i| entry.out_rows.get(i).copied().unwrap_or(0))),
                )
                .map_err(invalid)?;
        }
        for ((p, controls), batch) in graph
            .passes
            .iter()
            .zip(&controls)
            .zip(std::iter::once(&entry).chain(&chain))
        {
            let c = p.attention;
            bindings
                .write(c.coordinates, &controls.coordinates)
                .map_err(invalid)?;
            bindings
                .write(c.destinations, &controls.tokens.destinations)
                .map_err(invalid)?;
            if let Some(port) = c.visible {
                bindings
                    .write(port, &controls.tokens.visible)
                    .map_err(invalid)?;
            }
            if let Some(port) = c.fresh {
                bindings
                    .write(port, &controls.tokens.fresh)
                    .map_err(invalid)?;
            }
            if let Some(idx) = &p.indexer {
                let [win, blk] = controls
                    .indexer
                    .as_ref()
                    .ok_or_else(|| invalid("missing indexer controls"))?;
                let [window, blocks] = keys
                    .as_ref()
                    .ok_or_else(|| invalid("missing indexer keys"))?;
                let ([window, coords], [block]) = (&window[..], &blocks[..]) else {
                    return Err(invalid("wrong indexer plane count"));
                };
                bindings.set(idx.window, window);
                bindings.set(idx.window_coordinates, coords);
                bindings.set(idx.keys, block);
                bindings
                    .write(idx.window_visible, &win.visible)
                    .map_err(invalid)?;
                bindings
                    .write(idx.window_destinations, &win.destinations)
                    .map_err(invalid)?;
                bindings
                    .write(idx.block_destinations, &blk.destinations)
                    .map_err(invalid)?;
                if let Some(score) = &idx.scored {
                    bindings
                        .write(score.visible, &blk.visible)
                        .map_err(invalid)?;
                    bindings
                        .write(score.complete, &i32_bytes(blk.seen.iter().copied()))
                        .map_err(invalid)?;
                    bindings
                        .write(
                            score.units,
                            &i32_bytes(blk.seen.iter().flat_map(|&n| [0, n])),
                        )
                        .map_err(invalid)?;
                }
            }
            if let Some(select) = &p.selection {
                let sources = (0..slots)
                    .map(|slot| {
                        if slot < batch.select_rows.len() {
                            slot
                        } else {
                            0
                        }
                    })
                    .collect::<Vec<_>>();
                select
                    .write(&mut bindings, batch, &sources)
                    .map_err(invalid)?;
            }
        }
        let tensor = |port| bindings.tensor(port).clone();
        let selected = match &graph.publication {
            Publication::Causal => HeadOutput::Causal,
            Publication::Proposals {
                tokens,
                status,
                confidence,
                packed,
            } => HeadOutput::Proposals(HeadSelections {
                tokens: output.publish_selection(
                    tensor(*packed),
                    tensor(*tokens),
                    Some(tensor(*status)),
                ),
                confidence: Some(output.publish(tensor(*confidence))),
            }),
            Publication::Chain(front) => HeadOutput::Chain(FrontOutput {
                guesses: output.publish_guesses(
                    tensor(front.packed[0]),
                    tensor(front.guesses),
                    tensor(front.kinds),
                ),
                next_selected: output.publish_selection(
                    tensor(front.packed[1]),
                    tensor(front.next_selected),
                    None,
                ),
                next_guesses: output.publish_guesses(
                    tensor(front.packed[2]),
                    tensor(front.next_guesses),
                    tensor(front.next_kinds),
                ),
            }),
        };
        let completion = graph
            .weights
            .submit(
                run,
                bindings,
                &self.waiter,
                self.bank.as_ref(),
                &self.graphs.charges,
            )?;
        Ok((completion, selected))
    }
}

impl HeadProgram for NativeHeadProgram {
    type Submission = DeviceSubmission<HeadLaunchCore, (WorkspaceLease, OutputLease), HeadOutput>;

    fn submit(
        &mut self,
        mut launch: ValidatedHeadLaunch,
    ) -> Result<Self::Submission, (SubmitError, ValidatedHeadLaunch)> {
        let (core, workspace, output) = launch.execution_parts_mut();
        let (completion, head) = match self.queue(core, workspace, output) {
            Ok(pair) => pair,
            Err(e) => return Err((e, launch)),
        };
        let (core, workspace, output) = launch.into_submission_parts();
        Ok(DeviceSubmission::new(
            completion,
            core,
            (workspace, output),
            head,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn head_fixture() -> (
        magnitude_family_contracts::ModelDefinition,
        ModelLoadPlan,
        crate::ProgramPlan,
    ) {
        let (definition, manifest) = crate::planning::fixtures::glm_slice_b_mtp_fixture();
        let method = crate::PlannedMethod::Mtp {
            greedy_proposals: 2,
            sampled_proposals: 2,
            widths: crate::DraftWidths::Adaptive,
        };
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            crate::ComponentSelection {
                head: true,
                vision: false,
            },
            seismic::Layout::Rows16,
            method,
            crate::planning::fixtures::LIMITS,
        )
        .unwrap();
        let plan = load
            .program_plan(&definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        (definition, load, plan)
    }

    #[test]
    fn census_keeps_history_updates_and_counts_complete_proposal_chains() {
        let (definition, load, programs) = head_fixture();
        let plan = programs.head().unwrap();
        let head = definition.head.as_ref().unwrap();
        let block = CausalHeadBlock::of(head, &head.blocks[0]).unwrap();
        let domain = |read| DomainRows {
            read,
            rows: 128,
            slab_rows: 16,
        };
        let history = HeadHistoryGeometry {
            tokens: domain(0),
            indexer: Some([domain(1), domain(2)]),
            span_limit: 4,
        };
        let class = |steps, scored| HeadGraphClass {
            entry_rows: 1,
            history,
            launch: HeadLaunchClass::Transaction {
                slots: 1,
                steps,
                shaped: false,
                scored,
                device: false,
                prefix: false,
            },
        };
        let mut census = DraftCensus::new(seismic::PrecisionContract::default());
        let (_, launches) = PreparedHeadGraphs::census(
            &mut census,
            plan,
            &load,
            &definition.decoder,
            block,
            [class(0, false), class(2, false), class(2, true)],
        )
        .unwrap();
        let entries = census
            .calls
            .iter()
            .map(|(kernel, _)| kernel.entry())
            .collect::<Vec<_>>();
        let count = |sequence: &[&str], name: &str| sequence.iter().filter(|&&n| n == name).count();
        assert_eq!(count(&entries, "attention_append"), 1);
        assert_eq!(count(&entries, "attention_kv"), 4);
        assert_eq!(count(&entries, "pool_rows"), 5);
        assert_eq!(count(&entries, "indexer_score"), 2);
        let [(depth, first, slots, range)] = census.proposals.as_slice() else {
            panic!("only the plain proposal transaction contributes a demand quote");
        };
        assert_eq!((*depth, *first, *slots), (2, 1, 1));
        let plain = &entries[range.clone()];
        assert_eq!(count(plain, "draft_rows"), 2);
        assert_eq!(count(plain, "indexer_score"), 0);
        assert_eq!(count(plain, "sample_rows"), 2);
        assert!(launches > plain.len());
    }

    #[test]
    fn checked_head_priming_project_uses_key_value_only_elements_for_mixed_quant_selection() {
        let (_, _, plan) = head_fixture();
        let mut binding = plan.head().unwrap().blocks()[0];
        // Reproduce mixed-quant selected-read GGUF where Q/K/V are q8g32s while
        // the selection indexer's query projection stays bf16.
        let q8 = Element::stored("q8g32s", seismic::Layout::Rows16).unwrap();
        let bf16 = Element::bf16();
        binding.attention.low_rank_query = None;
        binding.attention.query = q8;
        let selection = binding
            .attention
            .selection
            .as_mut()
            .expect("selected-read MTP fixture has selection");
        selection.keys.gate = None;
        selection.keys.projection = bf16;
        selection.indexer.input = magnitude_family_contracts::IndexerInput::Hidden;
        selection.indexer.query = bf16;
        assert!(
            binding.attention.fuses_selection_projections(),
            "mixed-quant q8g32s/bf16 selected-read binding must fuse selection projections"
        );

        let priming = binding.attention.as_key_value_only(binding.attention.norm);
        assert_eq!(binding.attention.indexer_query_segment(), bf16);
        assert_eq!(priming.indexer_query_segment(), q8);
        assert_eq!(priming.indexer_query_rows(), 0);
        assert!(priming.indexer_key_rows() > 0);
    }

    #[test]
    fn head_admits_launch_matches_head_graph_classes_for_banked_and_unbanked_mtp() {
        let limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 32,
            max_selected_rows: 32,
            max_drafting_slots: 32,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let geometry = HeadHistoryGeometry {
            tokens: DomainRows {
                read: 0,
                rows: 64,
                slab_rows: 16,
            },
            indexer: None,
            span_limit: 4,
        };
        let proposals = 3usize;
        for banked in [false, true] {
            let classes = head_graph_classes(limits, geometry, proposals, false, banked).unwrap();
            let set: std::collections::BTreeSet<_> = classes.iter().copied().collect();
            for actual_slots in [1usize, 2, 3, 4, 8, 16, 17, 32, 33] {
                for entry_tokens in [1usize, 2, 4, 8, 16, 17, 32, 64, 512, 513] {
                    for steps in [0usize, 1, 2, 3, 4] {
                        let admitted = head_admits_launch(
                            limits,
                            proposals,
                            banked,
                            actual_slots,
                            entry_tokens,
                            steps,
                        );
                        let within_raw = actual_slots <= limits.max_launch_slots
                            && entry_tokens <= limits.max_launch_rows
                            && (steps == 0 || actual_slots <= limits.max_drafting_slots);
                        let has_class = within_raw
                            && row_class(actual_slots).is_some()
                            && row_class(entry_tokens).is_some()
                            && set.contains(&HeadGraphClass {
                                entry_rows: row_class(entry_tokens).unwrap() as u64,
                                history: geometry,
                                launch: HeadLaunchClass::Transaction {
                                    slots: row_class(actual_slots).unwrap() as u64,
                                    steps: steps as u64,
                                    shaped: false,
                                    scored: false,
                                    device: false,
                                    prefix: false,
                                },
                            });
                        assert_eq!(
                            admitted, has_class,
                            "head divergence banked={banked} slots={actual_slots} entry={entry_tokens} steps={steps}"
                        );
                    }
                }
            }
        }
        // Sibling 2: banked embedded causal MTP head caps drafting entry_rows & slots at VERIFY_ROWS (16),
        // while causal-only (steps = 0) still admits up to max_launch_rows (512).
        assert!(head_admits_launch(limits, proposals, true, 4, 16, 3));
        assert!(!head_admits_launch(limits, proposals, true, 4, 17, 3));
        assert!(!head_admits_launch(limits, proposals, true, 17, 17, 3));
        assert!(head_admits_launch(limits, proposals, true, 16, 512, 0));
        assert!(!head_admits_launch(limits, proposals, true, 16, 513, 0));
    }
}
