use crate::operators::streams::{
    BlockStreams, MixDownBinding, MixUpBinding, SinkhornBinding, Sites, StaticBinding,
};
use crate::planning::RecordTensors;
use crate::{
    AttentionBinding, DenseBinding, EmbeddingBinding, FeaturesBinding, GeneralRoutedBinding,
    ReadoutBinding, RecurrentBinding, RoutedBinding, ShortConvBinding, StateSpaceBinding,
};
use magnitude_kernels::{
    attention_append_dense, attention_append_k8v4, attention_decode, attention_decode_k8v4,
    attention_output, attention_prefill, attention_prefill_k8v4, attention_project, block_fwht_256,
    dense_expand,
    dense_output, delta_product_chunk, delta_product_project, delta_product_project_convolved,
    delta_product_step, delta_product_step_convolved, embedding_rows,
    gated_delta_chunk, gated_delta_project,
    gated_delta_project_convolved, gated_delta_step, gated_delta_step_convolved,
    gated_post_norm_residual, kimi_delta_chunk, kimi_delta_step,
    post_norm_residual, project_rows, readout_exact_rows, readout_features_rows, readout_head_rows,
    readout_planes_rows, readout_refine_rows, readout_selected_rows, readout_top_rows,
    routed_combine, routed_down_norm_combine, routed_down_project, routed_expand, routed_expert_norm,
    routed_experts, routed_group, routed_output, routed_route, routed_route_shared,
};
use magnitude_kernels::{
    dense_up, feature_rows, routed_down, routed_experts_up, routed_gate_up, routed_scatter,
    routed_select, routed_up, state_space_chunk, state_space_gate, state_space_step, tap_rows,
    widen_rows,
};
use magnitude_kernels::{short_conv_project, short_conv_rows};
use magnitude_kernels::{
    candidate_blocks, candidate_rows, indexer_keys, indexer_score, pool_rows, rows_topk,
    select_unit_segments, unit_reads, vision_norm,
};
use seismic::{Dim, Entry, NativeKernel};
use std::collections::HashMap;
use std::ops::Range;

/// Immutable decoder-stage specializations keyed by semantic bindings.
#[derive(Debug, Default)]
pub struct TargetKernels {
    pub(super) residual_features: Option<NativeKernel<feature_rows::Entry>>,
    pub(super) embedding: HashMap<EmbeddingBinding, NativeKernel<embedding_rows::Entry>>,
    pub(super) entry_norm: HashMap<seismic::Element, NativeKernel<post_norm_residual::Entry>>,
    pub(super) attention: HashMap<AttentionBinding, AttentionKernels>,
    pub(super) recurrent: HashMap<RecurrentBinding, RecurrentKernels>,
    pub(super) state_space: HashMap<StateSpaceBinding, StateSpaceKernels>,
    pub(super) short_conv: HashMap<ShortConvBinding, ShortConvKernels>,
    pub(super) general_routed: HashMap<GeneralRoutedBinding, GeneralRoutedKernels>,
    pub(super) dense: HashMap<DenseBinding, DenseKernels>,
    pub(super) routed: HashMap<RoutedBinding, RoutedKernels>,
    pub(super) readout: HashMap<ReadoutBinding, ReadoutKernels>,
    pub(super) features: HashMap<FeaturesBinding, NativeKernel<readout_features_rows::Entry>>,
    pub(super) taps: Option<TapKernels>,
    pub(super) per_layer_entry: HashMap<crate::PerLayerEntryBinding, PerLayerEntryKernels>,
    pub(super) per_layer: HashMap<crate::PerLayerBinding, PerLayerKernels>,
    pub(super) parallel: HashMap<crate::ParallelBinding, ParallelKernels>,
    pub(super) streams: StreamsEntryKernels,
    pub(super) ngram: HashMap<crate::NGramBinding, NGramKernels>,
    /// The bank entries of a routed layer whose experts are streamed, by
    /// its feed-forward's binding (either routed form) and its bank's.
    pub(super) banks: HashMap<(crate::planning::BankedFeedForward, crate::BankBinding), ExpertBankKernels>,
}

/// A streamed layer's decode route and resolve by its routed form.
#[derive(Clone, Debug)]
pub enum BankRouteKernels {
    /// The fused form's routing and shared product (`routed_route_shared`'s),
    /// by row range.
    Fused {
        activation: seismic::Element,
        route: RangedKernels<magnitude_kernels::routed_route_streamed::Entry>,
    },
    /// The general form's selection (`routed_select`'s).
    General {
        activation: seismic::Element,
        select: NativeKernel<magnitude_kernels::routed_select_streamed::Entry>,
    },
}

/// The routed form whose decode route a bank's entries take.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BankRouteForm {
    Fused,
    General,
}

/// A streamed routed layer's bank entries (`operators::routed::streamed`):
/// decode rows route, resolve and assign, then land the experts the host
/// reads (`land`, converting each into the bank as its read lands where the
/// bank places); larger rows set the step, request, and land a round at a
/// time (`round`, converting each conveyed record into the scratch as its
/// read lands). `seed` is per routed tensor of the record.
#[derive(Clone, Debug)]
pub struct ExpertBankKernels {
    pub route: BankRouteKernels,
    pub land: NativeKernel<magnitude_kernels::routed_land::Entry>,
    pub step: NativeKernel<magnitude_kernels::routed_step::Entry>,
    pub scratch_request: NativeKernel<magnitude_kernels::routed_scratch_request::Entry>,
    pub round: NativeKernel<magnitude_kernels::routed_round::Entry>,
    pub scratch_grids: NativeKernel<magnitude_kernels::routed_scratch_grids::Entry>,
    /// A merge set's pass's map and step resolved into device memory,
    /// which its expert entries read.
    pub pass_map: NativeKernel<magnitude_kernels::routed_pass_map::Entry>,
    /// The device's placements into the bank's records, whoever places
    /// (`BankBinding::placer`): a prompt group's seeds, copied from its
    /// scratch slots.
    pub placement: DevicePlacement,
    /// Its CPU site, where the bank has a host tier the CPU reads its
    /// misses from, the backend serves the site's entries, and, once
    /// qualified, the precision system admits its arithmetic
    /// ([`BankSite::admitted`]).
    pub site: Option<BankSite>,
    /// Its split decode combine (`BankCombine`), decoupled from `BankSite`
    /// for general routed layers so UMA (`bank.tier == 0`) layers can overlap
    /// early-hit `routed_down_project(mode=0)` with `routed_land` and finish
    /// landed misses in `routed_down_project(mode=3)` + `routed_down_sited`.
    pub combine: Option<BankCombine>,
    /// A streamed layer's decode expansion in passes over one product:
    /// `routed_gate_up_part` for gated experts, `routed_up_part` for plain
    /// experts.
    pub expansion: Option<BankExpansionPart>,
    /// Unified device-classified 3-tier decode staging + on-device self-gate
    /// (`routed_stage_host`, 4 CTAs x 256 threads), prepared on CUDA discrete
    /// (`bank.tier > 0`) banks.
    pub stage_host: Option<NativeKernel<magnitude_kernels::routed_stage_host::Entry>>,
}

/// A streamed layer's decode expansion in passes over one product:
/// `routed_gate_up_part` for gated experts, `routed_up_part` for plain experts.
#[derive(Clone, Debug)]
pub enum BankExpansionPart {
    Gated(RangedKernels<magnitude_kernels::routed_gate_up_part::Entry>),
    Plain(RangedKernels<magnitude_kernels::routed_up_part::Entry>),
}

/// A streamed layer's CPU site entry (streaming_words.seismic's request
/// and answer): its request (`routed_site_request`), after the route or its
/// landing launch and before gate/up, and the form the site's pool computes
/// in. Its split combine lives on [`ExpertBankKernels::combine`].
#[derive(Clone, Debug)]
pub struct BankSite {
    pub request: NativeKernel<magnitude_kernels::routed_site_request::Entry>,
    pub form: SiteForm,
    /// What the precision system admitted of the site, as the measurement
    /// job stored it; none until it has (`SiteRequest`), when the site is
    /// held but serves nothing.
    pub admitted: Option<SiteAdmission>,
}

/// A CPU site's stored admission (`SiteRequest::verdict`): the precision
/// system admitted the site's arithmetic against the reference, f32 math
/// over the stored weights.
#[derive(Clone, Copy, Debug)]
pub struct SiteAdmission;

impl BankCombine {
    /// Whether a streamed layer of feed-forward `slot` whose bank is `bank`
    /// prepares a split decode combine on `backend`:
    /// - General routed / parallel: any streamed layer whose backend declares
    ///   `routed_down_project` and `routed_down_sited` (independent of
    ///   `bank.tier > 0`, enabling layer-local overlap on UMA `Placer::Bank`).
    /// - Fused routed: only where the bank has a host tier (`bank.tier > 0`)
    ///   and the backend declares `routed_site_request` and its fused combine.
    pub(crate) fn served(
        slot: crate::planning::BankedFeedForward,
        bank: crate::BankBinding,
        backend: seismic::BackendName,
    ) -> bool {
        use crate::planning::BankedFeedForward;
        use magnitude_kernels::{
            routed_down_project, routed_down_sited, routed_output_project, routed_output_sited,
            routed_output_streamed, routed_site_request,
        };
        fn declares<E: seismic::EntryContract>(backend: seismic::BackendName) -> bool {
            E::contract_node_shape(backend).is_ok()
        }
        match slot {
            BankedFeedForward::Routed(_) => {
                bank.tier > 0
                    && declares::<routed_site_request::Entry>(backend)
                    && (declares::<routed_output_streamed::Entry>(backend)
                        || (declares::<routed_output_project::Entry>(backend)
                            && declares::<routed_output_sited::Entry>(backend)))
            }
            BankedFeedForward::GeneralRouted(_) | BankedFeedForward::Parallel(_) => {
                declares::<routed_down_project::Entry>(backend) && declares::<routed_down_sited::Entry>(backend)
            }
        }
    }
}

impl BankSite {
    /// Whether a streamed layer of feed-forward `slot` whose bank is `bank`
    /// has a CPU site on `backend`: the bank has a host tier (across a link;
    /// the route assigns its misses between the CPU and the link each step)
    /// and the backend serves the site's request and the combine of the
    /// layer's form. The one rule preparation and the graph's checked
    /// entries share.
    pub(crate) fn served(
        slot: crate::planning::BankedFeedForward,
        bank: crate::BankBinding,
        backend: seismic::BackendName,
    ) -> Result<bool, String> {
        use magnitude_kernels::routed_site_request;
        // The CPU computes a miss from its host tier record; unified memory
        // has no tier and no CPU site.
        Ok(bank.tier > 0
            && BankCombine::served(slot, bank, backend)
            && <routed_site_request::Entry as seismic::EntryContract>::contract_node_shape(backend).is_ok())
    }
}

/// A streamed layer's combine with the CPU's answer, by its routed form:
/// the GPU's projections (`project`, which run while the CPU computes its
/// misses; by row range, each range following its resident combine's), then
/// their sum waiting for the CPU's answer (`sited`): the fused form's output
/// (`routed_output_project`, `routed_output_sited`) or the general form's
/// down (`routed_down_project`, `routed_down_sited`).
#[derive(Clone, Debug)]
pub enum BankCombine {
    FusedInline(RangedKernels<magnitude_kernels::routed_output_streamed::Entry>),
    Fused {
        project: RangedKernels<magnitude_kernels::routed_output_project::Entry>,
        sited: NativeKernel<magnitude_kernels::routed_output_sited::Entry>,
    },
    General {
        project: RangedKernels<magnitude_kernels::routed_down_project::Entry>,
        sited: NativeKernel<magnitude_kernels::routed_down_sited::Entry>,
    },
}

/// What the CPU site's pool computes a layer's choices in: the element its
/// gate/up products are published in (`A`), its expansion's function (the
/// decode entries' `activation`) and clamp (their LB).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SiteForm {
    pub activation: seismic::Element,
    pub function: i32,
    pub limit: Option<magnitude_family_contracts::GluLimit>,
    /// Per-expert output RMSNorm epsilon as F32 bits, when present.
    #[serde(default)]
    pub expert_output_norm: Option<u32>,
    /// Whether routed expert weights are stored in the `rht256` rotated input
    /// basis.
    #[serde(default)]
    pub input_basis: bool,
}

impl SiteForm {
    /// The form a layer of feed-forward `slot` computes in.
    pub(crate) fn of(slot: crate::planning::BankedFeedForward) -> Self {
        use crate::planning::BankedFeedForward;
        match slot {
            BankedFeedForward::Routed(binding) => Self {
                activation: binding.activation,
                function: crate::operators::routed::FUSED_ACTIVATION,
                // The fused form's experts are unclamped (`is_fused`).
                limit: None,
                expert_output_norm: None,
                input_basis: binding.input_basis,
            },
            BankedFeedForward::GeneralRouted(binding)
            | BankedFeedForward::Parallel(crate::ParallelBinding { routed: binding, .. }) => Self {
                activation: binding.activation,
                function: binding.shape.experts_expansion.activation,
                limit: binding.shape.experts_expansion.limit,
                expert_output_norm: binding.shape.expert_output_norm_epsilon,
                input_basis: binding.shape.input_basis,
            },
        }
    }
}

/// The device's copies into a bank's records: a prompt group's seeding
/// (each routed tensor's copy from the scratch tier into the bank's records
/// on the seed list's grid, then the commit of each seeded record, which
/// the host then maps).
#[derive(Clone, Debug)]
pub struct DevicePlacement {
    pub seed: RecordTensors<NativeKernel<magnitude_kernels::routed_copy::Entry>>,
    pub seed_commit: NativeKernel<magnitude_kernels::routed_seed_commit::Entry>,
    /// The launch grid of the seed list's entries, which the seed copy
    /// launches on.
    pub list_grid: NativeKernel<magnitude_kernels::routed_list_grid::Entry>,
}

impl ExpertBankKernels {
    /// Whether `backend` declares every entry a bank of `form` prepares
    /// (`Preparation::bank`, one field of this struct each).
    pub(crate) fn declared(
        backend: seismic::BackendName,
        form: BankRouteForm,
    ) -> Result<bool, seismic::CheckedBundleError> {
        use magnitude_kernels::{
            routed_copy, routed_gate_up_part, routed_land, routed_list_grid,
            routed_pass_map, routed_round, routed_route_streamed, routed_scratch_grids, routed_scratch_request,
            routed_seed_commit, routed_select_streamed, routed_step, routed_up_part,
        };
        type Declares = fn(seismic::BackendName) -> bool;
        fn declares<E: seismic::EntryContract>(backend: seismic::BackendName) -> bool {
            E::contract_node_shape(backend).is_ok()
        }
        let route: Declares = match form {
            BankRouteForm::Fused => declares::<routed_route_streamed::Entry>,
            BankRouteForm::General => declares::<routed_select_streamed::Entry>,
        };
        let bank: [Declares; 12] = [
            route,
            declares::<routed_land::Entry>,
            declares::<routed_gate_up_part::Entry>,
            declares::<routed_up_part::Entry>,
            declares::<routed_step::Entry>,
            declares::<routed_scratch_request::Entry>,
            declares::<routed_round::Entry>,
            declares::<routed_scratch_grids::Entry>,
            declares::<routed_copy::Entry>,
            declares::<routed_seed_commit::Entry>,
            declares::<routed_list_grid::Entry>,
            declares::<routed_pass_map::Entry>,
        ];
        Ok(bank.iter().all(|declares| declares(backend)))
    }
}

/// An n-gram input sublayer (`operators::ngram`): the table rows of each
/// position (`rows`), read from the streamed table and decoded to
/// activations (`stored`), their key and value projections into F32, the
/// gate and the row op.
#[derive(Clone, Debug)]
pub struct NGramKernels {
    pub rows: NativeKernel<magnitude_kernels::ngram_rows::Entry>,
    pub stored: NativeKernel<magnitude_kernels::stored_rows::Entry>,
    pub rht: Option<NativeKernel<block_fwht_256::Entry>>,
    pub key: RangedKernels<project_rows::Entry>,
    pub value: RangedKernels<project_rows::Entry>,
    pub gate: NativeKernel<magnitude_kernels::ngram_gate::Entry>,
    pub output: NGramOutputKernel,
}

/// An n-gram input's row op: the gated value added into the streams, or
/// added with its convolution over the window.
#[derive(Clone, Debug)]
pub enum NGramOutputKernel {
    Add(NativeKernel<magnitude_kernels::ngram_add::Entry>),
    Inject(NativeKernel<magnitude_kernels::ngram_inject::Entry>),
}

/// A mix site's first stage (`operators::streams`): fused `stream_mix_down`
/// when neither weight uses an online input-basis rotation, or split
/// `stream_group_rms -> block_fwht_256 -> project_rows -> stream_mix_activate`.
#[derive(Clone, Debug)]
pub enum MixDownKernel {
    Fused {
        kernel: RangedKernels<magnitude_kernels::stream_mix_down::Entry>,
        rht_mode: u64,
    },
    Rotated {
        basis: magnitude_family_contracts::InputBasis,
        down_rht: bool,
        inject_rht: bool,
        rms: NativeKernel<magnitude_kernels::stream_group_rms::Entry>,
        rht: NativeKernel<block_fwht_256::Entry>,
        down: RangedKernels<project_rows::Entry>,
        inject: Option<RangedKernels<project_rows::Entry>>,
        activate: NativeKernel<magnitude_kernels::stream_mix_activate::Entry>,
    },
}

/// A mix site's second stage (`operators::streams`): fused `stream_mix_up`
/// when `up` does not use an online input-basis rotation, or split
/// `block_fwht_256 -> project_rows -> stream_mix_up_collapse`.
#[derive(Clone, Debug)]
pub enum MixUpKernel {
    Fused {
        kernel: RangedKernels<magnitude_kernels::stream_mix_up::Entry>,
        rht_mode: u64,
    },
    Rotated {
        basis: magnitude_family_contracts::InputBasis,
        rht: NativeKernel<block_fwht_256::Entry>,
        up: RangedKernels<project_rows::Entry>,
        collapse: NativeKernel<magnitude_kernels::stream_mix_up_collapse::Entry>,
    },
}

/// A mix site's entries (`operators::streams`): its first stage (`down`,
/// with inject values at a sublayer's site, without at the exit) and its
/// second (`up`).
#[derive(Clone, Debug)]
pub struct MixSiteKernels {
    pub down: MixDownKernel,
    pub up: MixUpKernel,
}

/// The entries of Sinkhorn streams (`operators::streams`): every site's
/// (`stream_mix_sinkhorn`), the exit's collapse, and the join of a
/// sublayer whose output entry joins nothing itself.
#[derive(Clone, Debug)]
pub struct SinkhornKernels {
    pub site: NativeKernel<magnitude_kernels::stream_mix_sinkhorn::Entry>,
    pub collapse: NativeKernel<magnitude_kernels::stream_collapse::Entry>,
    pub join: NativeKernel<magnitude_kernels::stream_join::Entry>,
}

/// The entries of static wide-residual streams (`operators::streams`):
/// `stream_read_static` at `W = 1, D = 0` (sublayer site), `W = 1, D = 1`
/// (fused pre-mixer + shortcut read), `W = 0, D = 0` (exit / read-only),
/// and `stream_join`.
#[derive(Clone, Debug)]
pub struct StaticStreamKernels {
    pub read_site: NativeKernel<magnitude_kernels::stream_read_static::Entry>,
    pub read_dual: NativeKernel<magnitude_kernels::stream_read_static::Entry>,
    pub read_only: NativeKernel<magnitude_kernels::stream_read_static::Entry>,
    pub join: NativeKernel<magnitude_kernels::stream_join::Entry>,
}

/// A block's mix sites' entries, by its streams' mixing: each low-rank
/// site's, at that site's own binding, the Sinkhorn entries, or static wide
/// residual entries.
#[derive(Clone, Debug)]
pub enum MixingKernels {
    LowRank(Sites<MixSiteKernels>),
    Sinkhorn(SinkhornKernels),
    Static(StaticStreamKernels),
}

/// A block's hyper-connection streams (`operators::streams`): its mix
/// sites' entries, the widening of the embedded rows (`repeat`), the stream
/// join (`H, SN=S, IN=join_width()`), and the single-stream extractor
/// (`stream_collapse` at `H, S, P=1`) used by sharded sublayers for both
/// low-rank and Sinkhorn mixing (including `SinkhornExit::Mean`).
#[derive(Clone, Debug)]
pub struct StreamsKernels {
    pub mixing: MixingKernels,
    pub repeat: NativeKernel<magnitude_kernels::repeat_rows::Entry>,
    pub join: NativeKernel<magnitude_kernels::stream_join::Entry>,
    pub extract: NativeKernel<magnitude_kernels::stream_collapse::Entry>,
}

/// The distinct streams entries of a program, each prepared once for every
/// site that binds it.
#[derive(Debug, Default)]
pub struct StreamsEntryKernels {
    pub(super) down: HashMap<MixDownBinding, MixDownKernel>,
    pub(super) up: HashMap<MixUpBinding, MixUpKernel>,
    pub(super) sinkhorn: HashMap<SinkhornBinding, SinkhornKernels>,
    pub(super) static_streams: HashMap<StaticBinding, StaticStreamKernels>,
    pub(super) join: HashMap<(u64, u64, u64), NativeKernel<magnitude_kernels::stream_join::Entry>>,
    pub(super) extract: HashMap<(u64, u64), NativeKernel<magnitude_kernels::stream_collapse::Entry>>,
    pub(super) repeat: Option<NativeKernel<magnitude_kernels::repeat_rows::Entry>>,
}

impl StreamsEntryKernels {
    /// The entries of `binding`'s sites; none when any was not prepared.
    pub(super) fn kernels(&self, binding: BlockStreams) -> Option<StreamsKernels> {
        let (h, s, join_w) = match binding {
            BlockStreams::LowRank(b) => (b.geometry.hidden, b.geometry.streams, b.geometry.streams),
            BlockStreams::Sinkhorn(b) => (b.hidden, b.streams, b.streams + b.streams * b.streams),
            BlockStreams::Static(b) => (b.hidden, b.streams, b.streams + b.streams * b.streams),
        };
        Some(StreamsKernels {
            mixing: match binding {
                BlockStreams::LowRank(binding) => MixingKernels::LowRank(
                    binding
                        .entries()
                        .map(|site| {
                            Some(MixSiteKernels {
                                down: self.down.get(&site.down)?.clone(),
                                up: self.up.get(&site.up)?.clone(),
                            })
                        })
                        .flatten()?,
                ),
                BlockStreams::Sinkhorn(binding) => MixingKernels::Sinkhorn(self.sinkhorn.get(&binding)?.clone()),
                BlockStreams::Static(binding) => MixingKernels::Static(self.static_streams.get(&binding)?.clone()),
            },
            repeat: self.repeat.clone()?,
            join: self.join.get(&(h, s, join_w))?.clone(),
            extract: self.extract.get(&(h, s))?.clone(),
        })
    }
}

/// A dense branch beside a general routed branch: the dense branch's
/// expansion and its down projection into F32, the routed branch summed onto
/// zeros, and `moe_tail`, which joins both through the sublayer's post-norm
/// tail.
#[derive(Clone, Debug)]
pub struct ParallelKernels {
    pub expand: RangedKernels<dense_expand::Entry>,
    pub down: RangedKernels<magnitude_kernels::project_rows::Entry>,
    pub routed: GeneralRoutedKernels,
    pub tail: NativeKernel<magnitude_kernels::moe_tail::Entry>,
}

/// The per-layer entry (Gemma PLE), one graph after the embedding and its
/// media overlays:
/// - the embedded rows rounded to activations (`import_dense` F32 → A) and
///   projected to every layer's channels (`project_rows` into F32);
/// - the batch rows' uploaded host-table rows converted to the table's
///   resident representation (`table`);
/// - their combination (`per_layer_inputs`), copied into the program's
///   per-layer rows every block reads (`conditioning_overlay`, an F32 row
///   copy).
#[derive(Clone, Debug)]
pub struct PerLayerEntryKernels {
    pub round: NativeKernel<magnitude_kernels::import_dense::Entry>,
    pub project: RangedKernels<magnitude_kernels::project_rows::Entry>,
    pub table: TableConversion,
    pub inputs: NativeKernel<magnitude_kernels::per_layer_inputs::Entry>,
    pub copy: NativeKernel<magnitude_kernels::conditioning_overlay::Entry>,
}

/// The conversion of uploaded host-table rows into their resident form.
#[derive(Clone, Debug)]
pub enum TableConversion {
    Dense(NativeKernel<magnitude_kernels::import_dense::Entry>),
    Repack(NativeKernel<magnitude_kernels::repack_weight::Entry>),
}

/// A per-layer input sublayer: the gate over the layer's slice of the
/// per-layer inputs, and the post-norm tail of its projection.
#[derive(Clone, Debug)]
pub struct PerLayerKernels {
    pub gate: RangedKernels<magnitude_kernels::per_layer_gate::Entry>,
    pub output: PostNormKernels,
}

/// A separate draft's target taps: the tap of a tapped block's (or the
/// readout's exit) residual rows, and the readout's fusion of the taps into
/// the draft's conditioning features.
#[derive(Clone, Debug)]
pub struct TapKernels {
    pub tap: NativeKernel<tap_rows::Entry>,
    /// Collapses multi-stream hyper-connection rows to their mean (`P = 0`)
    /// before `tap_rows`, when tapping a hyper-connection target.
    pub collapse: Option<NativeKernel<magnitude_kernels::stream_collapse::Entry>>,
    /// Block-256 Walsh-Hadamard transform applied to concatenated tap rows
    /// ahead of a rotated trellis `fc.weight` fusion projection.
    pub fusion_rht: Option<NativeKernel<block_fwht_256::Entry>>,
    pub fusion: RangedKernels<project_rows::Entry>,
    pub features: NativeKernel<feature_rows::Entry>,
}

/// The target readout: final-norm features, and the vocabulary projection
/// that normalizes its own rows, by the plan's head placement.
#[derive(Clone, Debug)]
pub struct ReadoutKernels {
    pub features: NativeKernel<readout_features_rows::Entry>,
    pub head: ReadoutHeadKernels,
}

/// The vocabulary projection's entries (`ReadoutHead`).
#[derive(Clone, Debug)]
pub enum ReadoutHeadKernels {
    /// The head GEMV, and its projection of selected vocabulary rows.
    /// When the packed head weight uses an online input basis (`RHT256`/`WHT256`),
    /// `rht` holds `(block_fwht_256, readout_project_rows)`.
    Packed {
        head: RangedKernels<readout_head_rows::Entry>,
        selected: RangedKernels<readout_selected_rows::Entry>,
        rht: Option<(
            NativeKernel<block_fwht_256::Entry>,
            RangedKernels<magnitude_kernels::readout_project_rows::Entry>,
        )>,
    },
    Qualified {
        packed: Box<ReadoutHeadKernels>,
        progressive: ProgressiveReadoutKernels,
    },
}

/// A progressive head's certified levels and its full exact pass.
#[derive(Clone, Debug)]
pub struct ProgressiveReadoutKernels {
    pub depth: magnitude_family_contracts::ProgressiveCodeDepth,
    pub top: NativeKernel<readout_top_rows::Entry>,
    pub refine: NativeKernel<readout_refine_rows::Entry>,
    pub exact: NativeKernel<readout_exact_rows::Entry>,
    pub planes: NativeKernel<readout_planes_rows::Entry>,
}

#[derive(Clone, Debug)]
pub struct RoutedKernels {
    /// Every row class of the expand form; the grouped row classes of the
    /// shared-route form.
    pub route: NativeKernel<routed_route::Entry>,
    /// Decode form (row classes up to the GEMV bound).
    pub decode: RoutedDecodeKernels,
    pub output: RangedKernels<routed_output::Entry>,
    /// The element `output` binds its operand norm at (`NW`): the layer's
    /// own norm's (`RoutedBinding::norm`).
    pub operand_norm: seismic::Element,
    /// Grouped form (larger row classes).
    pub group: NativeKernel<routed_group::Entry>,
    pub experts: RangedKernels<routed_experts::Entry>,
    pub combine: RangedKernels<routed_combine::Entry>,
    /// Block-256 Walsh-Hadamard transform for `rht256` / `wht256` routed expert inputs.
    pub rht: Option<NativeKernel<magnitude_kernels::block_fwht_256::Entry>>,
}

/// The decode rows' routing and expansions, by the backend's
/// `DecodeForm`; each projection's by row range.
#[derive(Clone, Debug)]
pub enum RoutedDecodeKernels {
    /// `routed_route`, then the choices' and the shared expert's gate/up.
    Expand(RangedKernels<routed_expand::Entry>),
    /// The routing with the shared expert's gate/up, then the choices'.
    SharedRoute {
        route: RangedKernels<routed_route_shared::Entry>,
        choices: RangedKernels<routed_gate_up::Entry>,
    },
}

/// An attention block: normed query/gate/key/value projection, the fused
/// attention entry over the block's history codec, output projection plus
/// residual.
#[derive(Clone, Debug)]
pub struct AttentionKernels {
    pub codec: magnitude_state::CodecSpec,
    pub project: RangedKernels<attention_project::Entry>,
    pub history: AttentionHistoryKernels,
    pub output: SublayerOutput<RangedKernels<attention_output::Entry>>,
    /// A grouped output's first product (`AttentionBinding::grouped`).
    pub grouped: Option<RangedKernels<project_rows::Entry>>,
    /// An absorbed query's per-head products (`AttentionBinding::absorbed`).
    pub absorbed: Option<RangedKernels<project_rows::Entry>>,
    /// A selected read's indexer and selected prefill
    /// (`AttentionBinding::selection`).
    pub selection: Option<SelectionKernels>,
    /// A low-rank query's up projection
    /// (`AttentionBinding::low_rank_query`).
    pub low_rank_query: Option<LowRankQueryKernels>,
    /// An indexing index-list source's rows and indexer
    /// (`AttentionBinding::picked`, `PickedBinding::Own` or `Reindex`).
    pub picked: Option<PickedKernels>,
    /// Online `RHT256`/`WHT256` input-basis rotation kernels for trellis projections.
    pub rht: Option<AttentionRhtKernels>,
}

/// Online `RHT256`/`WHT256` rotation kernels for an attention layer.
#[derive(Clone, Debug)]
pub struct AttentionRhtKernels {
    pub basis: magnitude_family_contracts::InputBasis,
    pub rht_in: bool,
    pub rht_out: bool,
    pub rht_ik: bool,
    pub rht_iq: bool,
    pub fused_in: u64,
    pub fused_out: u64,
    pub fused_ik: u64,
    pub fused_iq: u64,
    /// F32 `block_fwht_256` for rotating plain F32 hidden rows (or pre-normed indexer queries).
    pub rht_f32: Option<NativeKernel<block_fwht_256::Entry>>,
    /// Activation-element `block_fwht_256` for rotating `attended` before `o_proj`
    /// and pre-normalized single-stream hidden rows.
    pub rht_act: Option<NativeKernel<block_fwht_256::Entry>>,
    /// Pre-normalization `(readout_features_rows, widen_rows)` when `!plain_input`
    /// and external input rotation is active.
    pub pre_norm: Option<(
        NativeKernel<readout_features_rows::Entry>,
        NativeKernel<widen_rows::Entry>,
    )>,
}

/// An indexing index-list source's entries (`operators::attention::pooled`):
/// an own source's rows' (none for a Reindex source), and its indexer's.
#[derive(Clone, Debug)]
pub struct PickedKernels {
    pub rows: Option<PooledKernels>,
    pub indexer: IndexerKernels,
}

/// An own source's rows' entries: the tokens' `u` and `g` projections
/// (`attention_project`'s query and gate segments) in F32 (published so for
/// any grouped pool, else widened from A for an identity pool), its pooling,
/// and its index keys' projection and write.
#[derive(Clone, Debug)]
pub struct PooledKernels {
    pub project: RangedKernels<attention_project::Entry>,
    pub widen: Option<NativeKernel<widen_rows::Entry>>,
    pub pool: PoolKernel,
    pub key_project: RangedKernels<attention_project::Entry>,
    pub keys: NativeKernel<indexer_keys::Entry>,
}

/// An own source's pooling: `pool_rows` over its groups and their Window
/// domain, or at rate 1, whose tokens are their own rows and which has no
/// Window, `attention_append_dense` storing each as a window history stores
/// its keys.
#[derive(Clone, Debug)]
pub enum PoolKernel {
    Grouped(NativeKernel<pool_rows::Entry>),
    Identity(NativeKernel<attention_append_dense::Entry>),
}

/// Pre-projection norms for `IndexerQuery::pre_norm`: optional input RMSNorm
/// followed by centered LayerNorm (`vision_norm`).
#[derive(Clone, Debug)]
pub struct IndexerPreNormKernels {
    pub input_norm: NativeKernel<vision_norm::Entry>,
    pub pre_norm: NativeKernel<vision_norm::Entry>,
}

/// An indexer's entries (`operators::attention::selection`): its query and
/// (projected) head-weight projections, scores and picks, and a producing
/// indexer's candidate pool's block scores and rows.
#[derive(Clone, Debug)]
pub struct IndexerKernels {
    pub query_pre_norm: Option<IndexerPreNormKernels>,
    pub query_project: Option<RangedKernels<attention_project::Entry>>,
    pub weights_project: Option<RangedKernels<attention_project::Entry>>,
    pub score: NativeKernel<indexer_score::Entry>,
    pub topk: NativeKernel<rows_topk::Entry>,
    pub candidates: Option<CandidateKernels>,
}

/// A candidate pool's entries.
#[derive(Clone, Debug)]
pub struct CandidateKernels {
    pub blocks: NativeKernel<candidate_blocks::Entry>,
    pub rows: NativeKernel<candidate_rows::Entry>,
}

/// A low-rank query's entries after the attention projection: its `qr`
/// rows widened to F32 (`widen_rows`), then normalized and projected to the
/// query heads (`attention_project`, a query segment alone).
#[derive(Clone, Debug)]
pub struct LowRankQueryKernels {
    pub widen: NativeKernel<widen_rows::Entry>,
    pub project: RangedKernels<attention_project::Entry>,
}

/// A selected read's entries over token rows (`graph::select`): its keys'
/// projection, widening and pooling, its indexer, its reads (`unit_reads`
/// and `candidate_rows` listing a row's units), and the codec's prefill in
/// its WorkList form (`B` words) for the classes that score.
#[derive(Clone, Debug)]
pub struct SelectionKernels {
    pub keys: SelectionKeyKernels,
    pub indexer: IndexerKernels,
    pub reads: NativeKernel<unit_reads::Entry>,
    pub rows: NativeKernel<candidate_rows::Entry>,
    pub unit_segments: Option<NativeKernel<select_unit_segments::Entry>>,
    pub prefill: SelectedPrefillKernel,
}

/// How a selected read writes its indexer keys into the Block plane:
/// grouped pooling (`rate >= 2`, `pool_rows`) or rate-1 identity (`Pool::Identity`,
/// optional token centered LayerNorm + `attention_append_dense` in F32).
#[derive(Clone, Debug)]
pub enum SelectionKeyPoolKernel {
    Grouped(NativeKernel<pool_rows::Entry>),
    Identity {
        token_norm: Option<NativeKernel<vision_norm::Entry>>,
        append: NativeKernel<attention_append_dense::Entry>,
    },
}

/// A selected read's keys' entries: the tokens' `u` (and gated, `g`)
/// projection over `x` (`attention_project`, published directly in F32), and
/// the pooling or rate-1 write into F32 keys.
#[derive(Clone, Debug)]
pub struct SelectionKeyKernels {
    pub project: Option<RangedKernels<attention_project::Entry>>,
    pub pool: SelectionKeyPoolKernel,
}

/// The WorkList prefill of a selected read's history codec.
#[derive(Clone, Debug)]
pub enum SelectedPrefillKernel {
    Dense(NativeKernel<attention_prefill::Entry>),
    AffineK8V4 {
        prefill: NativeKernel<attention_prefill_k8v4::Entry>,
        prefill_listed: Option<NativeKernel<attention_prefill_k8v4::Entry>>,
    },
}

/// A sublayer's output entries by its `SublayerTail`: the operator's own
/// output projection plus residual (`K`), or the F32 projection and the
/// post-norm row op.
#[derive(Clone, Debug)]
pub enum SublayerOutput<K> {
    Residual(K),
    PostNorm(PostNormKernels),
    GatedPostNorm(GatedPostNormKernels),
}

#[derive(Clone, Debug)]
pub struct PostNormKernels {
    pub project: RangedKernels<project_rows::Entry>,
    pub residual: NativeKernel<post_norm_residual::Entry>,
}

#[derive(Clone, Debug)]
pub struct GatedPostNormKernels {
    pub project: RangedKernels<project_rows::Entry>,
    pub residual: NativeKernel<gated_post_norm_residual::Entry>,
}

/// The fused attention entries of one history codec: `decode` for decode row
/// classes, `prefill` for the rest. The codec fixes the history planes the
/// entries take, in the order of the codec's plane descriptors.
#[derive(Clone, Debug)]
pub enum AttentionHistoryKernels {
    Dense {
        append: NativeKernel<attention_append_dense::Entry>,
        decode: DenseDecodeKernels,
        prefill: NativeKernel<attention_prefill::Entry>,
    },
    AffineK8V4 {
        append: NativeKernel<attention_append_k8v4::Entry>,
        /// Every decode row's attention, ranged across decode row classes so
        /// `M = 1` and multi-row verify (`M >= 2`, shared-KV `partial_multi`)
        /// tune independently.
        decode: RangedKernels<attention_decode_k8v4::Entry>,
        /// The prefill of a launch that lists no history row tiles: it reads
        /// the history in place.
        prefill: NativeKernel<attention_prefill_k8v4::Entry>,
        /// The prefill of a launch that lists the history row tiles its rows
        /// see, where the entry's forms differ by it
        /// (`StateResourcePlan::lists_history_tiles`).
        prefill_listed: Option<NativeKernel<attention_prefill_k8v4::Entry>>,
    },
}

/// One entry's kernels by the rows its launches take: its distinct choices
/// over the ranges it is tuned at
/// ([`row_ranges`](super::tuning::ranged::row_ranges)), neighbouring ranges
/// tuned to one choice held as one kernel over the rows of them all
/// (`Specializer::tuned_ranges`). A node binds the kernel of the range its
/// rows lie in.
pub struct RangedKernels<E: Entry> {
    /// Ascending by range, the first starting at the entry's first row:
    /// each range's kernel serves every row from its start to the next
    /// range's.
    parts: Vec<(Range<u64>, NativeKernel<E>)>,
}

impl<E: Entry> Clone for RangedKernels<E> {
    fn clone(&self) -> Self {
        Self {
            parts: self.parts.clone(),
        }
    }
}

impl<E: Entry> std::fmt::Debug for RangedKernels<E> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_list().entries(&self.parts).finish()
    }
}

impl<E: Entry> RangedKernels<E> {
    /// `parts` are the entry's kernels by the rows each serves, ascending.
    ///
    /// # Panics
    ///
    /// Without a range, or with ranges out of order.
    pub fn new(parts: Vec<(Range<u64>, NativeKernel<E>)>) -> Self {
        assert!(!parts.is_empty(), "a ranged kernel holds a range");
        assert!(
            parts.windows(2).all(|pair| pair[0].0.end <= pair[1].0.start),
            "ranges ascend"
        );
        Self { parts }
    }

    /// The kernel of the lowest range: what a caller that reads only the
    /// entry's layout, which every range shares, binds.
    pub fn first(&self) -> &NativeKernel<E> {
        &self.parts[0].1
    }

    /// The kernel of the range `rows` lie in: the highest that starts at or
    /// below them. Each comparison is recorded, so a recorded graph holds
    /// the kernel only at the rows its trace checks.
    pub fn for_rows(&self, rows: &Dim) -> &NativeKernel<E> {
        self.parts[1..]
            .iter()
            .rev()
            .find(|(range, _)| rows.at_least(range.start))
            .map_or(&self.parts[0].1, |(_, kernel)| kernel)
    }

    /// The kernel of the range a static row count `rows` lies in.
    ///
    /// # Panics
    ///
    /// If `rows` lies outside every part's half-open range `[start, end)`.
    pub fn for_static_rows(&self, rows: u64) -> &NativeKernel<E> {
        self.parts
            .iter()
            .find(|(range, _)| range.contains(&rows))
            .map(|(_, kernel)| kernel)
            .unwrap_or_else(|| {
                let covered: Vec<_> = self
                    .parts
                    .iter()
                    .map(|(range, _)| format!("{}..{}", range.start, range.end))
                    .collect();
                panic!(
                    "RangedKernels::for_static_rows: rows={rows} lies outside covered ranges [{}]",
                    covered.join(", ")
                );
            })
    }
}

/// Lookup key for a prepared `project_rows` kernel: `(A, W, Y, G, K, N, WS, WB)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ProjectRowsKey {
    pub activation: seismic::Element,
    pub weight: seismic::Element,
    pub output: seismic::Element,
    pub groups: u64,
    pub k: u64,
    pub n: u64,
    pub scale_extent: u64,
    pub bound_extent: u64,
}

/// Lookup key for a prepared `project_segments` kernel (2-way, 3-way, or 4-way
/// segmented plain projection sharing one entry; unused segments have `n = 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ProjectSegmentsKey {
    pub activation: seismic::Element,
    pub output: seismic::Element,
    pub k: u64,
    pub segments: [(seismic::Element, u64, u64, u64); 4],
}

/// What attends a dense history's decode row classes
/// (`graph::dense_decodes`).
#[derive(Clone, Debug)]
pub enum DenseDecodeKernels {
    /// The decode entry, over every decode row, one or several.
    Decode(NativeKernel<attention_decode::Entry>),
    /// The prefill entry tuned on the decode row classes, where the decode
    /// entry holds no form of the shape.
    Prefill(NativeKernel<attention_prefill::Entry>),
}

#[derive(Clone, Debug)]
pub struct DenseRhtKernels {
    pub basis: magnitude_family_contracts::InputBasis,
    pub rht_up: bool,
    pub rht_down: bool,
    pub fused_up: u64,
    pub fused_down: u64,
    pub rht: Option<NativeKernel<block_fwht_256::Entry>>,
    pub pre_norm: Option<NativeKernel<readout_features_rows::Entry>>,
    pub gated_up: Option<(
        RangedKernels<magnitude_kernels::project_segments::Entry>,
        NativeKernel<magnitude_kernels::glu_rows::Entry>,
    )>,
}

#[derive(Clone, Debug)]
pub struct DenseKernels {
    pub expand: DenseExpansionKernel,
    pub output: SublayerOutput<RangedKernels<dense_output::Entry>>,
    pub rht: Option<DenseRhtKernels>,
}

/// A recurrent block: normed projection, the state advance publishing the
/// gated rows (row-sequential `step` for small row classes, chunked for the
/// rest), and the plain residual output projection.
#[derive(Clone, Debug)]
pub struct RecurrentKernels {
    pub form: RecurrentFormKernels,
    pub output: RangedKernels<attention_output::Entry>,
    /// Online `RHT256`/`WHT256` input-basis rotation kernels for trellis projections.
    pub rht: Option<RecurrentRhtKernels>,
}

/// Unrotated `(alpha, beta)` projection + in-place splice kernels when `qkv`/`gate`
/// are trellis-rotated while `alpha`/`beta` remain unrotated.
#[derive(Clone, Debug)]
pub struct RecurrentSpliceAbKernels {
    pub unrot_narrow: NativeKernel<readout_features_rows::Entry>,
    pub ab_project: RangedKernels<magnitude_kernels::project_segments::Entry>,
    pub splice: NativeKernel<magnitude_kernels::gated_delta_splice_ab::Entry>,
}

/// Online `RHT256`/`WHT256` rotation kernels for a recurrent layer.
#[derive(Clone, Debug)]
pub struct RecurrentRhtKernels {
    pub basis: magnitude_family_contracts::InputBasis,
    pub rht_qkv_gate: bool,
    pub rht_out: bool,
    pub fused_in: (u64, u64),
    pub fused_out: u64,
    pub rht_f32: Option<NativeKernel<block_fwht_256::Entry>>,
    pub rht_act: Option<NativeKernel<block_fwht_256::Entry>>,
    pub pre_norm: Option<(
        NativeKernel<readout_features_rows::Entry>,
        NativeKernel<widen_rows::Entry>,
    )>,
    pub splice_ab: Option<RecurrentSpliceAbKernels>,
}

/// The projection and state entries of a layer's `RecurrentForm`.
#[derive(Clone, Debug)]
pub enum RecurrentFormKernels {
    /// Gated DeltaNet.
    Gated {
        /// The chunked row classes' projection, and every row class's in
        /// the step form.
        project: RangedKernels<gated_delta_project::Entry>,
        /// The step row classes, by the backend's `StepForm`.
        step: RecurrentStepKernels,
        chunk: NativeKernel<gated_delta_chunk::Entry>,
    },
    /// Gated DeltaProduct (Mistral 5).
    DeltaProduct {
        project: RangedKernels<delta_product_project::Entry>,
        step: DeltaProductStepKernels,
        chunk: NativeKernel<delta_product_chunk::Entry>,
    },
    /// Kimi Delta Attention.
    Kimi(KimiKernels),
}

/// A Kimi Delta Attention layer's entries: the projection of q | k | v, the
/// gate's and decay's down products and beta (`attention_project`), their up
/// projections (`project_rows`) and the state entries.
#[derive(Clone, Debug)]
pub struct KimiKernels {
    pub project: RangedKernels<attention_project::Entry>,
    pub gate_up: RangedKernels<project_rows::Entry>,
    pub alpha_up: RangedKernels<project_rows::Entry>,
    pub step: NativeKernel<kimi_delta_step::Entry>,
    pub chunk: NativeKernel<kimi_delta_chunk::Entry>,
}

/// The step row classes' entries, by the backend's `StepForm`.
#[derive(Clone, Debug)]
pub enum RecurrentStepKernels {
    /// `gated_delta_project`, then the step that convolves.
    Step(NativeKernel<gated_delta_step::Entry>),
    /// The projection that also convolves, then the step over its channels.
    Convolved {
        project: RangedKernels<gated_delta_project_convolved::Entry>,
        step: NativeKernel<gated_delta_step_convolved::Entry>,
    },
}

/// The step row classes' entries for Gated DeltaProduct, by the backend's
/// `StepForm::delta_product`.
#[derive(Clone, Debug)]
pub enum DeltaProductStepKernels {
    /// `delta_product_project`, then `delta_product_step` which convolves.
    Step(NativeKernel<delta_product_step::Entry>),
    /// `delta_product_project_convolved`, then `delta_product_step_convolved`.
    Convolved {
        project: RangedKernels<delta_product_project_convolved::Entry>,
        step: NativeKernel<delta_product_step_convolved::Entry>,
    },
}

/// The routing/selection entry of a general routed feed-forward:
/// `routed_select` when the sublayer applies an input RMSNorm, or
/// `routed_route` (`PT = 1, NM = 0`) when the sublayer reads directly from a
/// normless HyperConnection mix site (`InputForm::PLAIN`).
#[derive(Clone, Debug)]
pub enum GeneralRoutedSelectKernel {
    Select(NativeKernel<routed_select::Entry>),
    PlainRoute(NativeKernel<routed_route::Entry>),
}

/// A general routed feed-forward (`operators::routed`); each projection's
/// kernels by row range.
#[derive(Clone, Debug)]
pub struct GeneralRoutedKernels {
    pub select: GeneralRoutedSelectKernel,
    pub experts: ExpertKernels,
    /// Decode rows: the weighted down projections onto the base.
    pub down: RangedKernels<routed_down::Entry>,
    /// Grouped rows: tiles, and the unpermuted weighted sum onto the base.
    pub group: NativeKernel<routed_group::Entry>,
    pub scatter: NativeKernel<routed_scatter::Entry>,
    /// The shared expert: expansion, then its down projection (or post-norm
    /// tail when `SharedExpert::output_norm` is present) onto the root.
    pub shared: Option<(
        DenseExpansionKernel,
        SublayerOutput<RangedKernels<dense_output::Entry>>,
    )>,
    /// A latent operator's down projection (into activations) and up
    /// projection onto the base.
    pub latent: Option<(
        RangedKernels<project_rows::Entry>,
        RangedKernels<dense_output::Entry>,
    )>,
    /// Post-sum latent RMSNorm (`LatentExperts::norm`), applied to the F32
    /// latent sum `[M, latent_width]` before `LatentUp`.
    pub latent_norm: Option<NativeKernel<readout_features_rows::Entry>>,
    /// Per-expert output RMSNorm (`RoutedFfn::expert_output_norm`), together
    /// with the resident split-down kernels (`routed_down_project` +
    /// `routed_down_sited` at `FLIGHT = 0`) used on decode rows.
    pub expert_norm: Option<ExpertOutputNormKernels>,
    /// Online `rht256` input-basis rotation kernel (`block_fwht_256`), present
    /// when `GeneralRoutedShape::input_basis` or `shared_uses_rht` is active.
    pub rht: Option<NativeKernel<block_fwht_256::Entry>>,
    /// Online `RHT256`/`WHT256` rotation support for the shared expert.
    pub shared_rht: Option<SharedRhtKernels>,
    /// Sigmoid shared-expert gate kernels (`project_rows` + `scale_inject`)
    /// used when `shape.shared_gate` is true outside `PlainRoute`.
    pub shared_gate: Option<SharedGateKernels>,
    /// Sublayer post-norm or gated post-norm tail over the branch sum.
    pub tail: Option<GeneralRoutedTailKernel>,
}

/// Online `RHT256`/`WHT256` kernels for a general routed layer's shared expert.
#[derive(Clone, Debug)]
pub struct SharedRhtKernels {
    pub basis: magnitude_family_contracts::InputBasis,
    pub rht_up: bool,
    pub rht_down: bool,
    /// Pre-normalization (`readout_features_rows`) used when the shared expert
    /// runs without a pre-normalized activation buffer (e.g. `Split::Combine`).
    pub pre_norm: NativeKernel<readout_features_rows::Entry>,
    /// Split gated expansion (`project_segments(SharedGate, SharedUp)` + `glu_rows`)
    /// when `rht_up` is true on a gated shared expert.
    pub gated_up: Option<(
        RangedKernels<magnitude_kernels::project_segments::Entry>,
        NativeKernel<magnitude_kernels::glu_rows::Entry>,
    )>,
}

/// Sigmoid gate kernels (`sigmoid(dot(x, shared_router))`) for a general routed
/// layer's shared expert when `routed_route` didn't compute it.
#[derive(Clone, Debug)]
pub struct SharedGateKernels {
    pub pre_norm: NativeKernel<readout_features_rows::Entry>,
    pub project: RangedKernels<project_rows::Entry>,
    pub scale_inject: NativeKernel<magnitude_kernels::scale_inject::Entry>,
}

/// Per-expert output RMSNorm and its unsited decode split-down + fused norm-combine kernels.
#[derive(Clone, Debug)]
pub struct ExpertOutputNormKernels {
    pub norm: NativeKernel<routed_expert_norm::Entry>,
    pub project: RangedKernels<routed_down_project::Entry>,
    pub combine: NativeKernel<routed_down_norm_combine::Entry>,
}

/// Post-norm or gated post-norm tail applied to a general routed branch's F32 output.
#[derive(Clone, Debug)]
pub enum GeneralRoutedTailKernel {
    PostNorm(NativeKernel<post_norm_residual::Entry>),
    GatedPostNorm(NativeKernel<gated_post_norm_residual::Entry>),
}

/// The routed experts' expansion entries: decode, then grouped.
#[derive(Clone, Debug)]
pub enum ExpertKernels {
    Gated {
        decode: RangedKernels<routed_gate_up::Entry>,
        grouped: RangedKernels<routed_experts::Entry>,
    },
    Plain {
        decode: RangedKernels<routed_up::Entry>,
        grouped: RangedKernels<routed_experts_up::Entry>,
    },
}

/// A dense expansion: gated (`dense_expand`) or up-only (`dense_up`).
#[derive(Clone, Debug)]
pub enum DenseExpansionKernel {
    Gated(RangedKernels<dense_expand::Entry>),
    Plain(RangedKernels<dense_up::Entry>),
}

/// A state-space block (`operators::state_space`): the normed projection
/// row, the state advance (`step` for small row classes, chunked for the
/// rest), the gated group norm, and the output projection plus residual.
#[derive(Clone, Debug)]
pub struct StateSpaceKernels {
    pub project: RangedKernels<attention_project::Entry>,
    pub step: NativeKernel<state_space_step::Entry>,
    pub chunk: NativeKernel<state_space_chunk::Entry>,
    pub gate: NativeKernel<state_space_gate::Entry>,
    pub output: RangedKernels<attention_output::Entry>,
}

/// A short-convolution block (`operators::short_conv`): the normed
/// `u | C` projection, the gated convolution with its window publication,
/// and the output projection plus residual.
#[derive(Clone, Debug)]
pub struct ShortConvKernels {
    pub project: RangedKernels<short_conv_project::Entry>,
    pub rows: NativeKernel<short_conv_rows::Entry>,
    pub output: SublayerOutput<RangedKernels<attention_output::Entry>>,
}

#[cfg(test)]
mod tests {
    use magnitude_kernels::{routed_down, routed_expand, routed_gate_up, routed_output, routed_up};
    use seismic::{BackendName, RecordPort};

    /// Whether every launch of `E` on `backend` reads expert stack `stack`
    /// through its records' address table: lists it among its record ports.
    fn reads_records<E: seismic::Entry>(backend: BackendName, stack: &str) -> bool {
        let native = seismic::generated::native_implementation_for_backend::<E>(backend)
            .unwrap()
            .unwrap_or_else(|| panic!("{backend:?} declares every routed launch"));
        let port = RecordPort::Parameter(stack.to_owned());
        (0..native.launches.len()).all(|launch| native.launch_records(launch).contains(&port))
    }

    /// Every backend's routed decode launches read each expert stack
    /// through its records' address table, so one rule serves a held
    /// layer's stacks and a whole bank's home records, slabs of a granule
    /// pool, alike (`ExpertBankPlan::resident`).
    #[test]
    fn every_routed_decode_launch_reads_expert_stacks_as_records() {
        for backend in [BackendName::Metal, BackendName::Cuda, BackendName::Vulkan, BackendName::Cpu] {
            let declared = [
                reads_records::<routed_expand::Entry>(backend, "expert_gate"),
                reads_records::<routed_expand::Entry>(backend, "expert_up"),
                reads_records::<routed_gate_up::Entry>(backend, "expert_gate"),
                reads_records::<routed_gate_up::Entry>(backend, "expert_up"),
                reads_records::<routed_up::Entry>(backend, "expert_up"),
                reads_records::<routed_down::Entry>(backend, "expert_down"),
                reads_records::<routed_output::Entry>(backend, "expert_down"),
            ];
            assert!(declared.iter().all(|&reads| reads), "{backend:?}: {declared:?}");
        }
    }

    /// Fused `Routed` MoE layers with Elastic (`rht256`/`wht256`) routed
    /// experts and a non-Elastic shared expert (`shared_rht_up/down == 0`)
    /// must propagate `binding.input_basis` into `SiteForm` so `CpuForm::of`
    /// and `SiteShape::of` agree with `BankLayer::input_basis`.
    #[test]
    fn site_form_propagates_routed_input_basis_for_hybrid_elastic_moe() {
        use crate::assessment::CpuForm;
        use crate::experts::SiteShape;
        use crate::planning::{BankBinding, BankedFeedForward, Placer, RecordTensor, RecordTensors, RegionWords};
        use crate::{ExpertScales, RoutedBinding};
        use seismic::{Element, Layout};

        let bf16 = Element::bf16();
        let q8 = Element::stored("q8g32s", Layout::Mma16).expect("q8g32s@mma16");
        let el4 = Element::stored("el4p4", Layout::Mma16).expect("el4p4@mma16");
        let make_binding = |input_basis: bool| RoutedBinding {
            hidden: 2048,
            experts: 256,
            local_experts: 256,
            selected: 8,
            features: 512,
            shared: 512,
            normalize_selected: true,
            norm: bf16,
            router: bf16,
            expert_gate: if input_basis { el4 } else { q8 },
            expert_up: if input_basis { el4 } else { q8 },
            expert_down: if input_basis { el4 } else { q8 },
            // Hybrid Elastic MoE: non-Elastic Q8_0 shared expert (`shared_rht_* == 0`).
            shared_gate: q8,
            shared_up: q8,
            shared_down: q8,
            activation: bf16,
            scales: ExpertScales::default(),
            shared_scales: [0, 0, 0],
            input_basis,
            expert_rht: u64::from(input_basis),
            shared_rht_up: 0,
            shared_rht_down: 0,
        };
        let rec = |resident, matrix| RecordTensor { source: resident, resident, matrix };
        let bank_binding = |resident| BankBinding {
            record: RecordTensors {
                gate: Some(rec(resident, [512, 2048])),
                up: rec(resident, [512, 2048]),
                down: rec(resident, [2048, 512]),
            },
            records: 32,
            experts: 256,
            selected: 8,
            staging: 16,
            round_records: 8,
            widest: 256,
            window_slots: 16,
            window_rounds: 2,
            conveyor: 16,
            tier: 256,
            placer: Placer::Tier,
            words: RegionWords {
                choices: 8 * magnitude_kernels::constants::VERIFY_ROWS,
                rounds: 2,
                flight: 2,
                sites: 2,
            },
        };

        let fixed_basis = Some((
            magnitude_kernels::constants::RHT_FIXED_SEED,
            magnitude_kernels::constants::RHT_LAYER_RHT256_FIXED as u32,
        ));
        let elastic_form = super::SiteForm::of(BankedFeedForward::Routed(make_binding(true)));
        assert!(elastic_form.input_basis, "fused Elastic routed binding must set SiteForm.input_basis");
        let elastic_cpu = CpuForm::of(&bank_binding(el4), elastic_form);
        let elastic_shape = SiteShape::of(&elastic_cpu, fixed_basis)
            .expect("hybrid Elastic routed + plain shared expert SiteShape must admit");
        assert_eq!(elastic_shape.input_basis, fixed_basis);
        assert!(
            SiteShape::of(&elastic_cpu, None).is_err(),
            "rotated SiteForm must reject layer without input_basis"
        );

        let plain_form = super::SiteForm::of(BankedFeedForward::Routed(make_binding(false)));
        assert!(!plain_form.input_basis, "plain routed binding must keep SiteForm.input_basis = false");
        let plain_cpu = CpuForm::of(&bank_binding(q8), plain_form);
        let plain_shape = SiteShape::of(&plain_cpu, None)
            .expect("plain routed SiteShape must admit");
        assert_eq!(plain_shape.input_basis, None);
        assert!(
            SiteShape::of(&plain_cpu, fixed_basis).is_err(),
            "unrotated SiteForm must reject layer with input_basis"
        );
    }
}
