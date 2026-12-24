//! The streams' graph fragments: the widening of the embedded rows into the
//! streams (block 0), a mix site over the streams (each sublayer's, and a
//! low-rank decoder's exit), and under Sinkhorn mixing the exit's collapse
//! (by the last site's pre, or into the streams' mean) and the join of a
//! sublayer whose output joins nothing itself.

use super::{
    BlockStreams, LowRankGeometry, MixDownBinding, MixUpBinding, ResidualCarry, SinkhornExit,
    SinkhornTopology, Sites, StreamsGeometry, StreamsMixing, carried,
};
use crate::native::{MixDownKernel, MixUpKernel, MixingKernels, StreamsKernels};
use crate::programs::graph::{GraphError, draft::GraphDraft};
use crate::programs::native_constants::GraphConstant;
use crate::programs::native_target_graph::{
    PackedWeight, PlannedWeights, ScaledWeight, WeightOperands, WeightPort, packed_weight, scaled_weight, weight,
};
use magnitude_family_contracts::{InputBasis, SinkhornInput, WeightKind, WeightScope};
use magnitude_kernels::{
    block_fwht_256, project_rows, repeat_rows, stream_collapse, stream_group_rms, stream_join,
    stream_mix_activate, stream_mix_down, stream_mix_sinkhorn, stream_mix_up,
    stream_mix_up_collapse, stream_read_static,
};
use seismic::{Argument, Dim, Element, NativeGraph, NativePort, WorkflowTensor, WorkflowTensorView};

/// The down stage of one low-rank mix site: fused `stream_mix_down` or split
/// `stream_group_rms -> block_fwht_256 -> project_rows -> stream_mix_activate`.
pub(crate) enum MixDownEntry<'a, G: GraphDraft + 'a> {
    Fused {
        entry: G::Ranged<'a, stream_mix_down::Entry>,
        rht_mode: u64,
    },
    Rotated {
        basis: InputBasis,
        down_rht: bool,
        inject_rht: bool,
        rms: G::Binding<'a, stream_group_rms::Entry>,
        rht: G::Binding<'a, block_fwht_256::Entry>,
        down: G::Ranged<'a, project_rows::Entry>,
        inject: Option<G::Ranged<'a, project_rows::Entry>>,
        activate: G::Binding<'a, stream_mix_activate::Entry>,
    },
}

impl<'a, G: GraphDraft + 'a> Copy for MixDownEntry<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for MixDownEntry<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// The up stage of one low-rank mix site: fused `stream_mix_up` or split
/// `block_fwht_256 -> project_rows -> stream_mix_up_collapse`.
pub(crate) enum MixUpEntry<'a, G: GraphDraft + 'a> {
    Fused {
        entry: G::Ranged<'a, stream_mix_up::Entry>,
        rht_mode: u64,
    },
    Rotated {
        basis: InputBasis,
        rht: G::Binding<'a, block_fwht_256::Entry>,
        up: G::Ranged<'a, project_rows::Entry>,
        collapse: G::Binding<'a, stream_mix_up_collapse::Entry>,
    },
}

impl<'a, G: GraphDraft + 'a> Copy for MixUpEntry<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for MixUpEntry<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// The kernel entries of one mix site: `down` (with inject values at a
/// sublayer's site, without at the exit) and `up`, each by row range.
pub(crate) struct SiteEntries<'a, G: GraphDraft + 'a> {
    pub down: MixDownEntry<'a, G>,
    pub up: MixUpEntry<'a, G>,
}

impl<'a, G: GraphDraft + 'a> Copy for SiteEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for SiteEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// The kernel entries of a block's Sinkhorn streams: every site's
/// (`stream_mix_sinkhorn`), the exit's collapse and the join of an output
/// that joins nothing itself.
pub(crate) struct SinkhornEntries<'a, G: GraphDraft + 'a> {
    pub site: G::Binding<'a, stream_mix_sinkhorn::Entry>,
    pub collapse: G::Binding<'a, stream_collapse::Entry>,
    pub join: G::Binding<'a, stream_join::Entry>,
}

impl<'a, G: GraphDraft + 'a> Copy for SinkhornEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for SinkhornEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// The kernel entries of a block's static wide-residual streams: `W = 1, D = 0`
/// for sublayer sites (producing `(input, join)`), `W = 1, D = 1` for fused
/// pre-mixer + shortcut MoE sites (producing `(input, join, secondary)`), and
/// `W = 0, D = 0` for read-only sites (decoder exit).
pub(crate) struct StaticEntries<'a, G: GraphDraft + 'a> {
    pub read_site: G::Binding<'a, stream_read_static::Entry>,
    pub read_dual: G::Binding<'a, stream_read_static::Entry>,
    pub read_only: G::Binding<'a, stream_read_static::Entry>,
}

impl<'a, G: GraphDraft + 'a> Copy for StaticEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for StaticEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// The kernel entries of a block's mix sites, by its streams' mixing.
pub(crate) enum MixingEntries<'a, G: GraphDraft + 'a> {
    LowRank(Sites<SiteEntries<'a, G>>),
    Sinkhorn(SinkhornEntries<'a, G>),
    Static(StaticEntries<'a, G>),
}

impl<'a, G: GraphDraft + 'a> Copy for MixingEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for MixingEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// The entries of the mix site a sublayer reads through.
pub(crate) enum SiteEntry<'a, G: GraphDraft + 'a> {
    LowRank(SiteEntries<'a, G>),
    Sinkhorn(G::Binding<'a, stream_mix_sinkhorn::Entry>),
    Static(G::Binding<'a, stream_read_static::Entry>),
}

impl<'a, G: GraphDraft + 'a> Copy for SiteEntry<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for SiteEntry<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// The kernel entries of a block's streams: its mix sites', the widening
/// (`repeat`), the stream join (`join`, `H, SN=S, IN=join_width()`), and the
/// single-stream extractor (`extract`, `stream_collapse` at `H, S, P=1`).
pub(crate) struct StreamsEntries<'a, G: GraphDraft + 'a> {
    pub mixing: MixingEntries<'a, G>,
    pub repeat: G::Binding<'a, repeat_rows::Entry>,
    pub join: G::Binding<'a, stream_join::Entry>,
    pub extract: G::Binding<'a, stream_collapse::Entry>,
}

impl<'a, G: GraphDraft + 'a> Copy for StreamsEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for StreamsEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, G: GraphDraft + 'a> StreamsEntries<'a, G> {
    /// The entries of the site sublayer `sublayer` of the block reads
    /// through: the mixer's (0) or the feed-forward's (1). Every Sinkhorn
    /// site is the one entry.
    pub(crate) fn site(&self, sublayer: u32) -> Option<SiteEntry<'a, G>> {
        match self.mixing {
            MixingEntries::LowRank(sites) => match sublayer {
                0 => Some(SiteEntry::LowRank(sites.mixer)),
                1 => sites.feed_forward.map(SiteEntry::LowRank),
                _ => None,
            },
            MixingEntries::Sinkhorn(entries) => Some(SiteEntry::Sinkhorn(entries.site)),
            MixingEntries::Static(entries) => Some(SiteEntry::Static(entries.read_site)),
        }
    }

    /// The low-rank sites' entries, of low-rank mixing.
    pub(crate) fn low_rank(&self) -> Option<Sites<SiteEntries<'a, G>>> {
        match self.mixing {
            MixingEntries::LowRank(sites) => Some(sites),
            MixingEntries::Sinkhorn(_) | MixingEntries::Static(_) => None,
        }
    }

    /// The Sinkhorn streams' entries, of Sinkhorn mixing.
    pub(crate) fn sinkhorn(&self) -> Option<SinkhornEntries<'a, G>> {
        match self.mixing {
            MixingEntries::Sinkhorn(entries) => Some(entries),
            MixingEntries::LowRank(_) | MixingEntries::Static(_) => None,
        }
    }

    /// The static wide-residual streams' entries, of static mixing.
    pub(crate) fn static_mix(&self) -> Option<StaticEntries<'a, G>> {
        match self.mixing {
            MixingEntries::Static(entries) => Some(entries),
            MixingEntries::LowRank(_) | MixingEntries::Sinkhorn(_) => None,
        }
    }
}

impl<'a> From<&'a StreamsKernels> for StreamsEntries<'a, NativeGraph> {
    fn from(kernels: &'a StreamsKernels) -> Self {
        Self {
            mixing: match &kernels.mixing {
                MixingKernels::LowRank(sites) => MixingEntries::LowRank(sites.as_ref().map(|site| SiteEntries {
                    down: match &site.down {
                        MixDownKernel::Fused { kernel, rht_mode } => MixDownEntry::Fused {
                            entry: kernel,
                            rht_mode: *rht_mode,
                        },
                        MixDownKernel::Rotated {
                            basis,
                            down_rht,
                            inject_rht,
                            rms,
                            rht,
                            down,
                            inject,
                            activate,
                        } => MixDownEntry::Rotated {
                            basis: *basis,
                            down_rht: *down_rht,
                            inject_rht: *inject_rht,
                            rms,
                            rht,
                            down,
                            inject: inject.as_ref(),
                            activate,
                        },
                    },
                    up: match &site.up {
                        MixUpKernel::Fused { kernel, rht_mode } => MixUpEntry::Fused {
                            entry: kernel,
                            rht_mode: *rht_mode,
                        },
                        MixUpKernel::Rotated {
                            basis,
                            rht,
                            up,
                            collapse,
                        } => MixUpEntry::Rotated {
                            basis: *basis,
                            rht,
                            up,
                            collapse,
                        },
                    },
                })),
                MixingKernels::Sinkhorn(sinkhorn) => MixingEntries::Sinkhorn(SinkhornEntries {
                    site: &sinkhorn.site,
                    collapse: &sinkhorn.collapse,
                    join: &sinkhorn.join,
                }),
                MixingKernels::Static(static_k) => MixingEntries::Static(StaticEntries {
                    read_site: &static_k.read_site,
                    read_dual: &static_k.read_dual,
                    read_only: &static_k.read_only,
                }),
            },
            repeat: &kernels.repeat,
            join: &kernels.join,
            extract: &kernels.extract,
        }
    }
}

/// The element assignments of a mix site's down stage.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CheckedMixDown {
    Fused {
        elements: [(&'static str, Element); 4],
        rht_mode: u64,
    },
    Rotated {
        basis: InputBasis,
        down_rht: bool,
        inject_rht: bool,
        rms: [(&'static str, Element); 2],
        rht: [(&'static str, Element); 1],
        down: [(&'static str, Element); 3],
        inject: Option<[(&'static str, Element); 3]>,
        activate: [(&'static str, Element); 1],
    },
}

/// The element assignments of a mix site's up stage.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CheckedMixUp {
    Fused {
        elements: [(&'static str, Element); 3],
        rht_mode: u64,
    },
    Rotated {
        basis: InputBasis,
        rht: [(&'static str, Element); 1],
        up: [(&'static str, Element); 3],
        collapse: [(&'static str, Element); 1],
    },
}

/// The element assignments of a mix site's entries.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CheckedSiteEntries {
    down: CheckedMixDown,
    up: CheckedMixUp,
}

/// The element assignments of a block's mix sites' entries: the low-rank
/// sites', or the Sinkhorn entries', which bind none.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CheckedMixing {
    LowRank(Sites<CheckedSiteEntries>),
    Sinkhorn([(&'static str, Element); 0]),
    Static([(&'static str, Element); 0]),
}

/// The element assignments of a block's streams entries from its binding.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CheckedStreamsEntries {
    mixing: CheckedMixing,
    repeat: [(&'static str, Element); 0],
    join: [(&'static str, Element); 0],
    extract: [(&'static str, Element); 0],
}

impl CheckedStreamsEntries {
    pub(crate) fn new(binding: BlockStreams) -> Self {
        Self {
            mixing: match binding {
                BlockStreams::LowRank(binding) => CheckedMixing::LowRank(binding.entries().map(|site| {
                    let down = match site.down.fused_rht {
                        Some(rht_mode) => CheckedMixDown::Fused {
                            elements: down_elements(site.down),
                            rht_mode,
                        },
                        None => {
                            let basis = site
                                .down
                                .input_basis
                                .expect("unfused stream_mix_down requires an input basis");
                            CheckedMixDown::Rotated {
                                basis,
                                down_rht: site.down.down_rht(),
                                inject_rht: site.down.inject_rht(),
                                rms: [("NW", site.down.norm), ("A", site.down.activation)],
                                rht: [("A", site.down.activation)],
                                down: [
                                    ("A", site.down.activation),
                                    ("W", site.down.down),
                                    ("Y", Element::f32()),
                                ],
                                inject: site.down.inject.map(|el| {
                                    [("A", site.down.activation), ("W", el), ("Y", Element::f32())]
                                }),
                                activate: [("A", site.down.activation)],
                            }
                        }
                    };
                    let up = match site.up.fused_rht {
                        Some(rht_mode) => CheckedMixUp::Fused {
                            elements: up_elements(site.up),
                            rht_mode,
                        },
                        None => {
                            let basis = site
                                .up
                                .input_basis
                                .expect("unfused stream_mix_up requires an input basis");
                            CheckedMixUp::Rotated {
                                basis,
                                rht: [("A", site.up.activation)],
                                up: [
                                    ("A", site.up.activation),
                                    ("W", site.up.up),
                                    ("Y", Element::f32()),
                                ],
                                collapse: [("NW", site.up.norm)],
                            }
                        }
                    };
                    CheckedSiteEntries { down, up }
                })),
                BlockStreams::Sinkhorn(_) => CheckedMixing::Sinkhorn([]),
                BlockStreams::Static(_) => CheckedMixing::Static([]),
            },
            repeat: [],
            join: [],
            extract: [],
        }
    }

    pub(crate) fn entries<G: crate::programs::graph::draft::ElementBoundDraft>(
        &self,
    ) -> StreamsEntries<'_, G> {
        StreamsEntries {
            mixing: match &self.mixing {
                CheckedMixing::LowRank(sites) => MixingEntries::LowRank(sites.as_ref().map(|site| SiteEntries {
                    down: match &site.down {
                        CheckedMixDown::Fused { elements, rht_mode } => MixDownEntry::Fused {
                            entry: G::bind_ranged(&elements[..]),
                            rht_mode: *rht_mode,
                        },
                        CheckedMixDown::Rotated {
                            basis,
                            down_rht,
                            inject_rht,
                            rms,
                            rht,
                            down,
                            inject,
                            activate,
                        } => MixDownEntry::Rotated {
                            basis: *basis,
                            down_rht: *down_rht,
                            inject_rht: *inject_rht,
                            rms: G::bind(&rms[..]),
                            rht: G::bind(&rht[..]),
                            down: G::bind_ranged(&down[..]),
                            inject: inject.as_ref().map(|els| G::bind_ranged(&els[..])),
                            activate: G::bind(&activate[..]),
                        },
                    },
                    up: match &site.up {
                        CheckedMixUp::Fused { elements, rht_mode } => MixUpEntry::Fused {
                            entry: G::bind_ranged(&elements[..]),
                            rht_mode: *rht_mode,
                        },
                        CheckedMixUp::Rotated {
                            basis,
                            rht,
                            up,
                            collapse,
                        } => MixUpEntry::Rotated {
                            basis: *basis,
                            rht: G::bind(&rht[..]),
                            up: G::bind_ranged(&up[..]),
                            collapse: G::bind(&collapse[..]),
                        },
                    },
                })),
                CheckedMixing::Sinkhorn(none) => MixingEntries::Sinkhorn(SinkhornEntries {
                    site: G::bind(&none[..]),
                    collapse: G::bind(&none[..]),
                    join: G::bind(&none[..]),
                }),
                CheckedMixing::Static(none) => MixingEntries::Static(StaticEntries {
                    read_site: G::bind(&none[..]),
                    read_dual: G::bind(&none[..]),
                    read_only: G::bind(&none[..]),
                }),
            },
            repeat: G::bind(&self.repeat),
            join: G::bind(&self.join),
            extract: G::bind(&self.extract),
        }
    }
}

/// `stream_mix_down`'s element assignments.
pub(crate) fn down_elements(binding: MixDownBinding) -> [(&'static str, Element); 4] {
    [
        ("NW", binding.norm),
        ("DW", binding.down),
        ("IW", binding.inject_element()),
        ("A", binding.activation),
    ]
}

/// `stream_mix_up`'s element assignments.
pub(crate) fn up_elements(binding: MixUpBinding) -> [(&'static str, Element); 3] {
    [
        ("UW", binding.up),
        ("NW", binding.norm),
        ("A", binding.activation),
    ]
}

/// The streams of `rows` embedded rows `[rows, H]`: S copies of each.
pub(crate) fn widen<'a, G: GraphDraft + 'a, D: Clone>(
    graph: &mut G,
    entry: G::Binding<'a, repeat_rows::Entry>,
    geometry: StreamsGeometry<D, D>,
    embedded: &WorkflowTensor,
    rows: impl Into<Dim>,
    constants: &mut Vec<GraphConstant>,
) -> Result<ResidualCarry<WorkflowTensor>, GraphError>
where
    D: Into<Dim>,
{
    let (geometry, rows) = (geometry.dims(), rows.into());
    let copies = GraphConstant::f32(graph, &vec![1.0; geometry.streams as usize])?;
    let scales = copies.port().tensor().clone();
    constants.push(copies);
    let streams = graph
        .enqueue(
            entry,
            &[("M", rows.clone()), ("H", geometry.hidden.clone()), ("S", Dim::from(geometry.streams))],
            repeat_rows::WorkflowArgs {
                rows: embedded.into(),
                scales: (&scales).into(),
            },
        )?
        .value;
    // Under Sinkhorn mixing by the previous site's pre the first site reads
    // the one-hot pre `[1, 0, .., 0]` (`SinkhornInput::PreviousSite`).
    let pre = geometry
        .carried_pre()
        .map(|streams| {
            let one_hot = GraphConstant::row_one_hot(graph, rows.clone(), streams, Some("M"))?;
            let pre = one_hot.port().tensor().clone();
            constants.push(one_hot);
            Ok::<_, GraphError>(pre)
        })
        .transpose()?;
    Ok(ResidualCarry { rows: streams, pre })
}

/// A mix site's results: the per-stream partials its consumer sums, and the
/// inject values its sublayer's output scatters with (none at the exit).
pub(crate) struct MixSite {
    pub partials: WorkflowTensor,
    pub inject: Option<WorkflowTensor>,
}

/// The mix site of `scope` over the `[rows, S * H]` streams `residual`: its
/// norm, down and up weights (and, `injected`, its inject weights) are the
/// scope's hyper-connection roles.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mix_site<'a, G: GraphDraft + 'a, D: Clone>(
    graph: &mut G,
    entries: SiteEntries<'a, G>,
    load: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    geometry: LowRankGeometry<D>,
    residual: &WorkflowTensor,
    rows: impl Into<Dim>,
    epsilon: Argument<f32>,
    injected: bool,
    inject_into: Option<&NativePort>,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
) -> Result<MixSite, GraphError>
where
    D: Into<Dim>,
{
    let geometry = geometry.dims();
    let rows = rows.into();
    let site = SiteOperands::of(graph, entries, load, scope, geometry, epsilon, injected, weights, constants)?;
    let (h, s) = (geometry.hidden, Dim::from(geometry.streams));
    let streams = residual.reshape(&[rows, s, h]);
    let total = rows.fixed();
    let band = match injected {
        true => LowRankGeometry { hidden: h.fixed(), streams: geometry.streams, rank: geometry.rank.fixed() }
            .band_rows(total),
        false => total,
    };
    if band >= total {
        let mixed = mix_rows(graph, &site, &streams, rows, constants)?;
        if let (Some(port), Some(inject)) = (inject_into, &mixed.inject) {
            graph.store(inject, port)?;
        }
        return Ok(mixed);
    }
    let partials = graph.local(Element::f32(), &[rows, h])?;
    let inject = match inject_into {
        Some(port) => port.clone(),
        None => graph.local(Element::f32(), &[rows, s])?,
    };
    let step = usize::try_from(band).map_err(|_| "a stream band exceeds usize")?;
    for start in (0..total).step_by(step) {
        let end = (start + band).min(total);
        let mixed =
            mix_rows(graph, &site, &streams.slice_leading(start, end), Dim::from(end - start), constants)?;
        graph.store_slice(&mixed.partials, &partials, start)?;
        graph.store_slice(
            mixed.inject.as_ref().ok_or("a sublayer's mix site without inject values")?,
            &inject,
            start,
        )?;
    }
    Ok(MixSite {
        partials: partials.tensor().clone(),
        inject: Some(inject.tensor().clone()),
    })
}

enum DownOperands<'a, G: GraphDraft + 'a> {
    Fused {
        entry: G::Ranged<'a, stream_mix_down::Entry>,
        rht_mode: u64,
        rht: WorkflowTensor,
        down: ScaledWeight,
        inject: WorkflowTensorView,
        inject_scale: (Dim, WorkflowTensor),
    },
    Rotated {
        basis: InputBasis,
        down_rht: bool,
        inject_rht: bool,
        rms: G::Binding<'a, stream_group_rms::Entry>,
        rht: G::Binding<'a, block_fwht_256::Entry>,
        entry: G::Ranged<'a, project_rows::Entry>,
        down: PackedWeight,
        no_rht: WorkflowTensor,
        inject: Option<(G::Ranged<'a, project_rows::Entry>, WorkflowTensorView, WeightOperands)>,
        activate: G::Binding<'a, stream_mix_activate::Entry>,
    },
}

enum UpOperands<'a, G: GraphDraft + 'a> {
    Fused {
        entry: G::Ranged<'a, stream_mix_up::Entry>,
        rht_mode: u64,
        rht: WorkflowTensor,
        up: ScaledWeight,
    },
    Rotated {
        basis: InputBasis,
        rht: G::Binding<'a, block_fwht_256::Entry>,
        entry: G::Ranged<'a, project_rows::Entry>,
        up: PackedWeight,
        no_rht: WorkflowTensor,
        collapse: G::Binding<'a, stream_mix_up_collapse::Entry>,
    },
}

struct SiteOperands<'a, G: GraphDraft + 'a> {
    geometry: LowRankGeometry<Dim>,
    norm: WorkflowTensorView,
    epsilon: Argument<f32>,
    injected: bool,
    down: DownOperands<'a, G>,
    up: UpOperands<'a, G>,
}

impl<'a, G: GraphDraft + 'a> SiteOperands<'a, G> {
    #[allow(clippy::too_many_arguments)]
    fn of(
        graph: &mut G,
        entries: SiteEntries<'a, G>,
        load: &(impl PlannedWeights + ?Sized),
        scope: WeightScope,
        geometry: LowRankGeometry<Dim>,
        epsilon: Argument<f32>,
        injected: bool,
        weights: &mut Vec<(WeightPort, NativePort)>,
        constants: &mut Vec<GraphConstant>,
    ) -> Result<Self, GraphError> {
        let (h, s) = (geometry.hidden, Dim::from(geometry.streams));
        let norm = weight(graph, load, scope, WeightKind::HyperConnectionNorm, weights)?.reshape(&[s, h]);
        let down = match entries.down {
            MixDownEntry::Fused { entry, rht_mode } => {
                let down = scaled_weight(graph, load, scope, WeightKind::HyperConnectionDown, weights, constants)?;
                let (inject, inject_scale) = if injected {
                    let inject =
                        scaled_weight(graph, load, scope, WeightKind::HyperConnectionInject, weights, constants)?;
                    (inject.weight.reshape(&[s, s * h]), (inject.scale.extent, inject.scale.tensor))
                } else {
                    let absent = GraphConstant::absent(graph, constants)?.tensor().clone();
                    (down.weight.slice_leading(0, 0), (Dim::from(0), absent))
                };
                let rht = GraphConstant::empty_of(graph, Element::i32(), &[0, rht_mode], constants)?;
                DownOperands::Fused { entry, rht_mode, rht, down, inject, inject_scale }
            }
            MixDownEntry::Rotated { basis, down_rht, inject_rht, rms, rht, down: entry, inject, activate } => {
                let down = packed_weight(graph, load, scope, WeightKind::HyperConnectionDown, weights, constants)?;
                let inject = injected
                    .then(|| {
                        let entry = inject.ok_or("injected rotated mix site missing inject projection")?;
                        let inject =
                            packed_weight(graph, load, scope, WeightKind::HyperConnectionInject, weights, constants)?;
                        Ok::<_, GraphError>((entry, inject.weight.reshape(&[s, s * h]), inject.operands))
                    })
                    .transpose()?;
                let no_rht = GraphConstant::empty_of(graph, Element::i32(), &[0, 0u64], constants)?;
                DownOperands::Rotated { basis, down_rht, inject_rht, rms, rht, entry, down, no_rht, inject, activate }
            }
        };
        let up = match entries.up {
            MixUpEntry::Fused { entry, rht_mode } => {
                let up = scaled_weight(graph, load, scope, WeightKind::HyperConnectionUp, weights, constants)?;
                let rht = GraphConstant::empty_of(graph, Element::i32(), &[0, rht_mode], constants)?;
                UpOperands::Fused { entry, rht_mode, rht, up }
            }
            MixUpEntry::Rotated { basis, rht, up: entry, collapse } => {
                let up = packed_weight(graph, load, scope, WeightKind::HyperConnectionUp, weights, constants)?;
                let no_rht = GraphConstant::empty_of(graph, Element::i32(), &[0, 0u64], constants)?;
                UpOperands::Rotated { basis, rht, entry, up, no_rht, collapse }
            }
        };
        Ok(Self { geometry, norm, epsilon, injected, down, up })
    }
}

fn mix_rows<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    site: &SiteOperands<'a, G>,
    streams: &WorkflowTensorView,
    rows: Dim,
    constants: &mut Vec<GraphConstant>,
) -> Result<MixSite, GraphError> {
    let SiteOperands { geometry, norm, epsilon, injected, down, up } = site;
    let (epsilon, injected) = (*epsilon, *injected);
    let (h, s, r) = (&geometry.hidden, Dim::from(geometry.streams), &geometry.rank);
    let (low, inject_out, inverse) = match down {
        DownOperands::Fused {
            entry: down_entry,
            rht_mode,
            rht,
            down,
            inject: inject_weight,
            inject_scale: (inject_scale_extent, inject_scale_tensor),
        } => {
            let mixed = graph.enqueue(
                G::pick(*down_entry, &rows),
                &[
                    ("M", &rows),
                    ("H", h),
                    ("S", &s),
                    ("LR", r),
                    ("C", &Dim::from(u64::from(injected))),
                    ("DS", &down.scale.extent),
                    ("IS", inject_scale_extent),
                    ("RHT", &Dim::from(*rht_mode)),
                ],
                stream_mix_down::WorkflowArgs {
                    hidden: streams.into(),
                    norm: norm.into(),
                    down_weight: (&down.weight).into(),
                    inject_weight: inject_weight.into(),
                    down_scale: (&down.scale.tensor).into(),
                    inject_scale: inject_scale_tensor.into(),
                    rht: rht.into(),
                    epsilon,
                },
            )?;
            (mixed.r0, injected.then_some(mixed.r1), mixed.r2)
        }
        DownOperands::Rotated {
            basis,
            down_rht,
            inject_rht,
            rms: rms_entry,
            rht: rht_entry,
            entry: down_entry,
            down,
            no_rht,
            inject,
            activate: activate_entry,
        } => {
            let width = &s * h;
            let grouped = graph.enqueue(
                *rms_entry,
                &[("M", &rows), ("H", h), ("S", &s)],
                stream_group_rms::WorkflowArgs {
                    hidden: streams.into(),
                    norm: norm.into(),
                    epsilon,
                },
            )?;
            let normalized = grouped.r0;
            let inverse = grouped.r1;
            let (seed, layer, role) = basis.dense_fwht_args();
            let rotated = crate::operators::routed::graph::apply_rht_2d(
                graph,
                *rht_entry,
                &normalized,
                &rows,
                &width,
                seed.into(),
                layer.into(),
                role,
            )?;
            let down_src = if *down_rht { &rotated } else { &normalized };
            let low_sum = graph
                .enqueue(
                    G::pick(*down_entry, &rows),
                    &[
                        ("M", rows.clone()),
                        ("G", Dim::from(1)),
                        ("K", width.clone()),
                        ("N", r.clone()),
                        ("WS", down.operands.scale.extent.clone()),
                        ("WB", down.operands.bound.extent.clone()),
                        ("RHT", Dim::from(0u64)),
                    ],
                    project_rows::WorkflowArgs {
                        source: down_src.into(),
                        weight: (&down.weight).into(),
                        weight_scale: (&down.operands.scale.tensor).into(),
                        weight_bound: (&down.operands.bound.tensor).into(),
                        rht: no_rht.into(),
                    },
                )?
                .value;
            let (cs, inject_sum) = if let Some((inject_entry, inj_weight, inj_operands)) = inject {
                let inj_src = if *inject_rht { &rotated } else { &normalized };
                let sum = graph
                    .enqueue(
                        G::pick(*inject_entry, &rows),
                        &[
                            ("M", rows.clone()),
                            ("G", Dim::from(1)),
                            ("K", width.clone()),
                            ("N", s.clone()),
                            ("WS", inj_operands.scale.extent.clone()),
                            ("WB", inj_operands.bound.extent.clone()),
                            ("RHT", Dim::from(0u64)),
                        ],
                        project_rows::WorkflowArgs {
                            source: inj_src.into(),
                            weight: inj_weight.into(),
                            weight_scale: (&inj_operands.scale.tensor).into(),
                            weight_bound: (&inj_operands.bound.tensor).into(),
                            rht: no_rht.into(),
                        },
                    )?
                    .value;
                (s.clone(), sum)
            } else {
                let empty = GraphConstant::absent_rows(graph, rows.clone(), Some("M"), constants)?;
                (Dim::from(0), empty)
            };
            let activated = graph.enqueue(
                *activate_entry,
                &[("M", &rows), ("LR", r), ("CS", &cs)],
                stream_mix_activate::WorkflowArgs {
                    low_sum: (&low_sum).into(),
                    inject_sum: (&inject_sum).into(),
                    streams: (geometry.streams as f32).into(),
                },
            )?;
            (activated.r0, injected.then_some(activated.r1), inverse)
        }
    };
    let partials = match up {
        UpOperands::Fused {
            entry: up_entry,
            rht_mode,
            rht,
            up,
        } => {
            graph
                .enqueue(
                    G::pick(*up_entry, &rows),
                    &[
                        ("M", &rows),
                        ("H", h),
                        ("S", &s),
                        ("LR", r),
                        ("US", &up.scale.extent),
                        ("RHT", &Dim::from(*rht_mode)),
                    ],
                    stream_mix_up::WorkflowArgs {
                        low: (&low).into(),
                        up_weight: (&up.weight).into(),
                        hidden: streams.into(),
                        inverse: (&inverse).into(),
                        norm: norm.into(),
                        up_scale: (&up.scale.tensor).into(),
                        rht: rht.into(),
                    },
                )?
                .value
        }
        UpOperands::Rotated {
            basis,
            rht: rht_entry,
            entry: up_entry,
            up,
            no_rht,
            collapse: collapse_entry,
        } => {
            let width = &s * h;
            let (seed, layer, role) = basis.dense_fwht_args();
            let rotated_low = crate::operators::routed::graph::apply_rht_2d(
                graph,
                *rht_entry,
                &low,
                &rows,
                r,
                seed.into(),
                layer.into(),
                role,
            )?;
            let gate_sum = graph
                .enqueue(
                    G::pick(*up_entry, &rows),
                    &[
                        ("M", rows.clone()),
                        ("G", Dim::from(1)),
                        ("K", r.clone()),
                        ("N", width),
                        ("WS", up.operands.scale.extent.clone()),
                        ("WB", up.operands.bound.extent.clone()),
                        ("RHT", Dim::from(0u64)),
                    ],
                    project_rows::WorkflowArgs {
                        source: (&rotated_low).into(),
                        weight: (&up.weight).into(),
                        weight_scale: (&up.operands.scale.tensor).into(),
                        weight_bound: (&up.operands.bound.tensor).into(),
                        rht: no_rht.into(),
                    },
                )?
                .value;
            graph
                .enqueue(
                    *collapse_entry,
                    &[("M", &rows), ("H", h), ("S", &s)],
                    stream_mix_up_collapse::WorkflowArgs {
                        gate_sum: (&gate_sum).into(),
                        hidden: streams.into(),
                        inverse: (&inverse).into(),
                        norm: norm.into(),
                    },
                )?
                .value
        }
    };
    Ok(MixSite {
        partials,
        inject: inject_out,
    })
}

/// A Sinkhorn site's results: its sublayer's input `[rows, H]` (which the
/// sublayer's input norm normalizes), its `pre` `[rows, S]` (the next
/// site's previous, when sites mix by the previous site's) and its join row
/// post | comb `[rows, S + S * S]`.
pub(crate) struct SinkhornSite {
    pub input: WorkflowTensor,
    pub pre: Option<WorkflowTensor>,
    pub join: WorkflowTensor,
}

/// The Sinkhorn site of `scope` over `carry`'s `[rows, S * H]` streams,
/// mixing by the previous site's pre `carry` holds or by its own (the
/// streams' `SinkhornInput`): its function, base and scale weights are the
/// scope's hyper-connection roles.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sinkhorn_site<'a, G: GraphDraft + 'a, D: Clone>(
    graph: &mut G,
    entry: G::Binding<'a, stream_mix_sinkhorn::Entry>,
    load: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    geometry: StreamsGeometry<D, D>,
    mixing: SinkhornTopology,
    carry: &ResidualCarry<WorkflowTensor>,
    rows: impl Into<Dim>,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
) -> Result<SinkhornSite, GraphError>
where
    D: Into<Dim>,
{
    let geometry = geometry.dims();
    let rows = rows.into();
    let (h, s) = (&geometry.hidden, Dim::from(geometry.streams));
    let StreamsMixing::Sinkhorn { input, numerics: iterations } = &geometry.mixing else {
        return Err("a Sinkhorn site over low-rank streams".into());
    };
    let (input, iterations) = (*input, iterations.word::<u32>().ok_or("Sinkhorn iterations exceed u32")?);
    // A site mixing by its own pre reads none: `[rows, 0]`.
    let previous = match (input, &carry.pre) {
        (SinkhornInput::PreviousSite, Some(pre)) => pre.clone(),
        (SinkhornInput::OwnSite, None) => GraphConstant::absent_rows(graph, rows.clone(), Some("M"), constants)?,
        _ => return Err("a Sinkhorn site's carried pre disagrees with its mixing".into()),
    };
    let streams = carry.rows.reshape(&[&rows, &s, h]);
    let mut weight = |kind| weight(graph, load, scope, kind, weights);
    let (function, base, scale) = (
        weight(WeightKind::HyperConnectionFunction)?,
        weight(WeightKind::HyperConnectionBase)?,
        weight(WeightKind::HyperConnectionScale)?,
    );
    let site = graph.enqueue(
        entry,
        &[("M", &rows), ("H", h), ("S", &s), ("P", &Dim::from(carried(input)))],
        stream_mix_sinkhorn::WorkflowArgs {
            hidden: (&streams).into(),
            previous: (&previous).into(),
            function: (&function).into(),
            base: (&base).into(),
            scale: (&scale).into(),
            epsilon: mixing.epsilon.f32(),
            norm_epsilon: mixing.norm_epsilon.f32(),
            iterations,
        },
    )?;
    Ok(SinkhornSite {
        input: site.r0,
        pre: (input == SinkhornInput::PreviousSite).then_some(site.r1),
        join: site.r2,
    })
}

/// The decoder's exit over `carry`'s Sinkhorn streams: their collapse
/// `[rows, H]` as `exit` names it, which the readout normalizes.
pub(crate) fn collapse<'a, G: GraphDraft + 'a, D: Clone>(
    graph: &mut G,
    entry: G::Binding<'a, stream_collapse::Entry>,
    geometry: StreamsGeometry<D, D>,
    carry: &ResidualCarry<WorkflowTensor>,
    exit: SinkhornExit,
    rows: impl Into<Dim>,
    constants: &mut Vec<GraphConstant>,
) -> Result<WorkflowTensor, GraphError>
where
    D: Into<Dim>,
{
    let geometry = geometry.dims();
    let rows = rows.into();
    let (h, s) = (&geometry.hidden, Dim::from(geometry.streams));
    // The mean reads no pre: `[rows, 0]`.
    let pre = match exit {
        SinkhornExit::LastPre => carry.pre.clone().ok_or("the exit of Sinkhorn streams without the last site's pre")?,
        SinkhornExit::Mean => GraphConstant::absent_rows(graph, rows.clone(), Some("M"), constants)?,
    };
    Ok(graph
        .enqueue(
            entry,
            &[("M", &rows), ("H", h), ("S", &s), ("P", &Dim::from(exit.previous()))],
            stream_collapse::WorkflowArgs {
                hidden: (&carry.rows.reshape(&[&rows, &s, h])).into(),
                pre: (&pre).into(),
            },
        )?
        .value)
}

/// A static wide-residual site's results (`W = 1`): its sublayer input
/// `[rows, H]` and its join row `write | mix` `[rows, S + S * S]`.
pub(crate) struct StaticSite {
    pub input: WorkflowTensor,
    pub join: WorkflowTensor,
}

/// A static wide-residual sublayer site (`W = 1, D = 0`) of `scope` over the
/// `[rows, S * H]` streams `residual`: reads `HyperConnectionRead`,
/// `HyperConnectionWrite`, and `HyperConnectionMix`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn static_site<'a, G: GraphDraft + 'a, D: Clone>(
    graph: &mut G,
    entry: G::Binding<'a, stream_read_static::Entry>,
    load: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    geometry: StreamsGeometry<D, D>,
    residual: &WorkflowTensor,
    rows: impl Into<Dim>,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
) -> Result<StaticSite, GraphError>
where
    D: Into<Dim>,
{
    let geometry = geometry.dims();
    let rows = rows.into();
    let (h, s) = (&geometry.hidden, Dim::from(geometry.streams));
    let streams = residual.reshape(&[&rows, &s, h]);
    let read = weight(graph, load, scope, WeightKind::HyperConnectionRead, weights)?;
    let empty_read2 = GraphConstant::empty_of(graph, Element::f32(), &[0], constants)?;
    let write = weight(graph, load, scope, WeightKind::HyperConnectionWrite, weights)?;
    let mix = weight(graph, load, scope, WeightKind::HyperConnectionMix, weights)?;
    let out = graph.enqueue(
        entry,
        &[("M", &rows), ("H", h), ("S", &s), ("W", &Dim::from(1u64)), ("D", &Dim::from(0u64))],
        stream_read_static::WorkflowArgs {
            hidden: (&streams).into(),
            read: (&read).into(),
            read2: (&empty_read2).into(),
            write: (&write).into(),
            mix: (&mix).into(),
        },
    )?;
    Ok(StaticSite {
        input: out.r0,
        join: out.r1,
    })
}

/// A fused dual static wide-residual site (`W = 1, D = 1`) reading `scope`'s
/// `HyperConnectionRead`/`Write`/`Mix` together with a second static read
/// (`secondary_scope`, `secondary_kind`, e.g. `ShortcutStreamRead`) in a single
/// pass over `[rows, S * H]`.
pub(crate) struct StaticDualSite {
    pub input: WorkflowTensor,
    pub join: WorkflowTensor,
    pub secondary: WorkflowTensor,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn static_site_dual<'a, G: GraphDraft + 'a, D: Clone>(
    graph: &mut G,
    entry: G::Binding<'a, stream_read_static::Entry>,
    load: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    secondary_scope: WeightScope,
    secondary_kind: WeightKind,
    geometry: StreamsGeometry<D, D>,
    residual: &WorkflowTensor,
    rows: impl Into<Dim>,
    weights: &mut Vec<(WeightPort, NativePort)>,
) -> Result<StaticDualSite, GraphError>
where
    D: Into<Dim>,
{
    let geometry = geometry.dims();
    let rows = rows.into();
    let (h, s) = (&geometry.hidden, Dim::from(geometry.streams));
    let streams = residual.reshape(&[&rows, &s, h]);
    let read = weight(graph, load, scope, WeightKind::HyperConnectionRead, weights)?;
    let read2 = weight(graph, load, secondary_scope, secondary_kind, weights)?;
    let write = weight(graph, load, scope, WeightKind::HyperConnectionWrite, weights)?;
    let mix = weight(graph, load, scope, WeightKind::HyperConnectionMix, weights)?;
    let out = graph.enqueue(
        entry,
        &[("M", &rows), ("H", h), ("S", &s), ("W", &Dim::from(1u64)), ("D", &Dim::from(1u64))],
        stream_read_static::WorkflowArgs {
            hidden: (&streams).into(),
            read: (&read).into(),
            read2: (&read2).into(),
            write: (&write).into(),
            mix: (&mix).into(),
        },
    )?;
    Ok(StaticDualSite {
        input: out.r0,
        join: out.r1,
        secondary: out.r2,
    })
}

/// Read-only static wide-residual projection (`W = 0, D = 0`): collapses
/// `[rows, S * H]` streams by a `[S]` F32 weight (`HyperConnectionRead` at
/// `Target` exit or `ShortcutStreamRead` at a sharded shortcut-MoE sublayer)
/// into `[rows, H] f32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn static_read<'a, G: GraphDraft + 'a, D: Clone>(
    graph: &mut G,
    entry: G::Binding<'a, stream_read_static::Entry>,
    load: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    read_kind: WeightKind,
    geometry: StreamsGeometry<D, D>,
    residual: &WorkflowTensor,
    rows: impl Into<Dim>,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
) -> Result<WorkflowTensor, GraphError>
where
    D: Into<Dim>,
{
    let geometry = geometry.dims();
    let rows = rows.into();
    let (h, s) = (&geometry.hidden, Dim::from(geometry.streams));
    let streams = residual.reshape(&[&rows, &s, h]);
    let read = weight(graph, load, scope, read_kind, weights)?;
    let empty_read2 = GraphConstant::empty_of(graph, Element::f32(), &[0], constants)?;
    let empty_write = GraphConstant::empty_of(graph, Element::f32(), &[0], constants)?;
    let empty_mix = GraphConstant::empty_of(graph, Element::f32(), &[0, geometry.streams], constants)?;
    let out = graph.enqueue(
        entry,
        &[("M", &rows), ("H", h), ("S", &s), ("W", &Dim::from(0u64)), ("D", &Dim::from(0u64))],
        stream_read_static::WorkflowArgs {
            hidden: (&streams).into(),
            read: (&read).into(),
            read2: (&empty_read2).into(),
            write: (&empty_write).into(),
            mix: (&empty_mix).into(),
        },
    )?;
    Ok(out.r0)
}

/// The F32 output `y` `[rows, H]` of a sublayer whose output entry joins
/// nothing itself, joined into the `[rows, S * H]` streams `residual` with
/// its site's join values `values` (`stream_join`).
pub(crate) fn join<'a, G: GraphDraft + 'a, D: Clone>(
    graph: &mut G,
    entry: G::Binding<'a, stream_join::Entry>,
    geometry: StreamsGeometry<D, D>,
    residual: &WorkflowTensor,
    y: &WorkflowTensor,
    values: &WorkflowTensor,
    rows: impl Into<Dim>,
) -> Result<WorkflowTensor, GraphError>
where
    D: Into<Dim>,
{
    let geometry = geometry.dims();
    Ok(graph
        .enqueue(
            entry,
            &[
                ("M", rows.into()),
                ("H", geometry.hidden.clone()),
                ("SN", Dim::from(geometry.streams)),
                ("IN", Dim::from(geometry.join_width())),
            ],
            stream_join::WorkflowArgs {
                residual: residual.into(),
                y: y.into(),
                inject: values.into(),
            },
        )?
        .value)
}
