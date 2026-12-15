//! Header-only conditional device quotes. The target decoder consumes the same step
//! inputs and selected region plan as serving. A draft graph runs individually
//! prepared entries whose physical dispatch count comes from their artifacts.

use crate::inventory::KernelSpecialization;
use crate::programs::decoder::{
    CompiledPlanKey, FfnStageNodes, StepGraphLayout, StepPlanKey, TargetStepInputs,
    bind::RegionWeights,
};
use crate::{ModelLoadPlan, TargetProgramPlan};
use magnitude_batching::{ClassLimits, Demand, LaunchClass};
use magnitude_cost_model::{ClassQuote, HistoryDomain, RoutedKind, StepLaunches};
use magnitude_family_contracts::Decoder;
use seismic::{BackendName, PrecisionContract};
use seismic::{DeviceId, DeviceSpec};
use seismic::step::assessment::{QuoteCache, RegionQuote, quote_region_entries_cached};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::{Arc, OnceLock};

pub use magnitude_cost_model::Launches;

/// Source entry of a logical call in the serving graph.
#[derive(Clone, PartialEq, Eq)]
pub struct Kernel(std::sync::Arc<str>);

impl Kernel {
    pub(crate) fn named(name: &str) -> Self {
        Self(name.into())
    }

    pub fn name(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Kernel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// A physical planning target, carried explicitly across the assessment pool.
#[derive(Clone)]
pub enum QuoteTarget {
    /// Cold topology-only snapshot: establishes kernel lowering legality and
    /// physical dispatch counts, never empirical launch overhead or service rates.
    LegalityOnly {
        device: Arc<DeviceSpec>,
        precision: PrecisionContract,
    },
    /// Calibrated snapshot carrying measured `DevicePhysics` without requiring
    /// a live opened device handle.
    Calibrated {
        physics: Arc<seismic::DevicePhysics>,
        precision: PrecisionContract,
    },
    /// Live opened device handle carrying its calibrated `DevicePhysics`.
    Live {
        device: seismic::Device,
        precision: PrecisionContract,
    },
}

impl QuoteTarget {
    /// Topology-only target for lowering legality and dispatch counts prior to
    /// device calibration. Never carries an empirical launch observation.
    pub fn for_legality_only(executor: &seismic::Executor, precision: PrecisionContract) -> Self {
        Self::LegalityOnly {
            device: Arc::new(seismic::step::assessment::device_spec_from_topology(executor)),
            precision,
        }
    }

    /// Calibrated planning target from measured `DevicePhysics` (always carries
    /// a calibrated launch observation by construction).
    pub fn for_calibrated(
        physics: Arc<seismic::DevicePhysics>,
        precision: PrecisionContract,
    ) -> Self {
        Self::Calibrated { physics, precision }
    }

    /// A load quotes with the same live opened device and calibrated snapshot
    /// used for formation.
    pub fn for_device(device: &seismic::Device, profile: &crate::ResolvedNumericalProfile) -> Self {
        Self::Live {
            device: device.clone(),
            precision: profile.contract(),
        }
    }

    fn search(&self) -> seismic::step::assessment::PlanningTarget<'_> {
        match self {
            Self::LegalityOnly { device, .. } => device.into(),
            Self::Calibrated { physics, .. } => physics.into(),
            Self::Live { device, .. } => device.device_physics().into(),
        }
    }

    pub(super) fn backend(&self) -> BackendName {
        seismic::step::assessment::backend_of_device_spec(self.search().spec())
    }

    pub(super) fn precision(&self) -> &PrecisionContract {
        match self {
            Self::LegalityOnly { precision, .. }
            | Self::Calibrated { precision, .. }
            | Self::Live { precision, .. } => precision,
        }
    }
}

/// Legality-only target from a discovered executor when no calibrated
/// [`seismic::DevicePhysics`] is available.
impl From<&seismic::Executor> for QuoteTarget {
    fn from(executor: &seismic::Executor) -> Self {
        Self::for_legality_only(executor, crate::ResolvedNumericalProfile::standard().contract())
    }
}

#[cfg(test)]
impl From<BackendName> for QuoteTarget {
    fn from(backend: BackendName) -> Self {
        use seismic::step::assessment::InspectionTarget;
        let device = match backend {
            BackendName::Cuda => InspectionTarget::Cuda { properties: None, capability: (8, 6) },
            BackendName::Metal => InspectionTarget::Metal { properties: None, tensor_operations: false },
            BackendName::Vulkan => InspectionTarget::Vulkan(None),
            BackendName::Cpu => InspectionTarget::X86Baseline(None),
        }.spec();
        Self::LegalityOnly { device: Arc::new(device), precision: crate::ResolvedNumericalProfile::standard().contract() }
    }
}

fn classes() -> impl Iterator<Item = u64> {
    magnitude_batching::row_classes(magnitude_batching::MAX_CLASS_ROWS)
        .into_iter()
        .map(|rows| rows as u64)
}

/// Build one unmasked decode graph for both logical work and launch selection.
pub(super) fn target_inputs(
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    load: &ModelLoadPlan,
    service: crate::ResourceLimits,
    rows: usize,
    precision: &PrecisionContract,
) -> Result<TargetStepInputs, String> {
    let limits = ClassLimits {
        rows,
        slots: rows,
        segments: 1,
    };
    let class = LaunchClass::covering(rows, 1, Demand::SELECT, limits)
        .map_err(|error| format!("decode row class: {error:?}"))?;
    let step = StepPlanKey::from_launch_class(class);
    let key = CompiledPlanKey::unmasked(plan, step, precision);
    TargetStepInputs::build(
        DeviceId(0),
        decoder,
        plan,
        RegionWeights::Planned(load),
        None,
        &key,
        load.target_graph_capture(key.row_class().rows(), service),
        None,
    )
    .map_err(|error| format!("decode at {rows} rows: {error}"))
}

/// Quote unmasked token selection over a single contiguous history, the
/// ordinary decode prior. A whole bank selects the decoder's resident graph.
pub(crate) fn target_launches(
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    load: &ModelLoadPlan,
    service: crate::ResourceLimits,
    target: QuoteTarget,
    resident: bool,
    histories: BTreeMap<usize, seismic::measure::pricing::HistoryRead>,
) -> Launches {
    let decoder = decoder.clone();
    let load = load.clone();
    let plan = plan.clone().with_expert_residency(resident);
    // Block identity is stable even when adding a general routed pass
    // shifts a later attention entry in another class.
    let history_domain = match histories
        .values()
        .map(|read| read.saturation(magnitude_batching::MAX_CLASS_ROWS as u64))
        .max()
    {
        Some(max_history) => HistoryDomain::ContextWindow { max_history },
        None => HistoryDomain::Stateless,
    };
    // A calibrated `DevicePhysics` (via `Calibrated` or `Live`) always carries a
    // launch observation by construction; a cold `LegalityOnly` snapshot carries
    // zero empirical rates.
    let missing_launch =
        !decoder.blocks.is_empty() && matches!(target, QuoteTarget::LegalityOnly { .. });
    let cached: Arc<std::sync::Mutex<HashMap<usize, (Arc<TargetStepInputs>, QuoteCache)>>> =
        Arc::new(std::sync::Mutex::new(HashMap::new()));
    let launches = Launches::for_workloads(
        magnitude_kernels::entries::constants::VERIFY_ROWS,
        classes(),
        history_domain,
        move |rows, depth| {
            let rows = rows as usize;
            let mut guard = cached.lock().expect("target launch quote cache poisoned");
            if !guard.contains_key(&rows) {
                let built = Arc::new(target_inputs(
                    &decoder,
                    &plan,
                    &load,
                    service,
                    rows,
                    target.precision(),
                )?);
                guard.insert(rows, (built, QuoteCache::default()));
            }
            let (inputs, quote_cache) = guard.get_mut(&rows).expect("inserted above");
            let prefill = rows as u64 > magnitude_kernels::entries::constants::VERIFY_ROWS;
            let history = inputs.layout.observed_history(&inputs.graph, |block| {
                histories[&block].observation(rows as u32, depth.tokens()?, prefill)
            });
            let search = quote_region_entries_cached(
                &inputs.regions.entry_specs,
                inputs.layout.row_class.regime(),
                rows as u32,
                target.search(),
                target.precision(),
                &history,
                Some(&inputs.graph),
                quote_cache,
            )
            .map_err(|error| format!("decode at {rows} rows: {error}"))?;
            let routed = routed_nodes(&inputs.layout, &load, resident);
            selected_quote(&search, &routed)
        },
    );
    if missing_launch { launches.with_missing_launch_observation() } else { launches }
}

type Layer = (RoutedKind, usize);

/// The independently priced work of a routed layer is its expert expansion
/// and down projection. A separate join consumes published rows even when
/// a CPU site serves every choice. It stays in the whole-step quote.
pub(super) fn routed_nodes(
    layout: &StepGraphLayout,
    load: &ModelLoadPlan,
    resident: bool,
) -> BTreeMap<usize, Layer> {
    let mut routed = BTreeMap::new();
    let Some(bank) = load.expert_bank().filter(|_| !resident) else {
        return routed;
    };
    let kinds = bank.routed_kinds();
    for block in &layout.blocks {
        let Some(layer) = bank.block_layer(block.block_index) else {
            continue;
        };
        let (expand, output) = match block.ffn {
            Some(FfnStageNodes::Routed(nodes)) => (nodes.experts, nodes.output),
            Some(FfnStageNodes::GeneralRouted(nodes)) => (nodes.experts, nodes.down_projection()),
            Some(FfnStageNodes::Parallel(nodes)) => (nodes.routed.experts, nodes.routed.down_projection()),
            _ => continue,
        };
        for node in [expand, output] {
            routed.insert(node.0 as usize, (kinds[layer], layer));
        }
    }
    routed
}

/// Whole-step economics and dispatches come directly from the winning
/// DAG, including conversions outside regions. Only an isolated routed
/// counterfactual needs ownership information from source regions.
fn selected_quote(
    search: &RegionQuote,
    nodes: &BTreeMap<usize, Layer>,
) -> Result<ClassQuote, String> {
    use seismic::measure::pricing::PriceError;
    if search.total_launch_count() == 0 {
        return Err("selected decoder step contains no physical launches".into());
    }
    let mut isolated = RoutedDispatches::default();
    if !nodes.is_empty() {
        for origins in search.kernel_origins() {
            isolated.record(origins.map(|node| nodes.get(&node).copied()));
        }
    }
    let routed = isolated.finish();
    match search.conditional_quote() {
        Ok(estimate) => Ok(ClassQuote::Selected { estimate: Arc::new(estimate), routed }),
        Err(PriceError::MissingRates(missing)) => Ok(ClassQuote::Unpriced {
            counts: StepLaunches { total: search.total_launch_count(), routed },
            missing,
        }),
        Err(error) => Err(error.to_string()),
    }
}

#[derive(Default)]
struct RoutedDispatches {
    layers: BTreeMap<Layer, u64>,
    ambiguous: BTreeSet<RoutedKind>,
}

impl RoutedDispatches {
    fn record(&mut self, mut owners: impl Iterator<Item = Option<Layer>>) {
        let Some(first) = owners.next() else { return };
        for other in owners {
            if other != first {
                self.ambiguous
                    .extend([first, other].into_iter().flatten().map(|(kind, _)| kind));
            }
        }
        if let Some(owner) = first {
            *self.layers.entry(owner).or_default() += 1;
        }
    }

    fn finish(mut self) -> BTreeMap<RoutedKind, u64> {
        let mut routed = BTreeMap::new();
        for ((kind, _), count) in self.layers {
            if routed.insert(kind, count).is_some_and(|n| n != count) {
                self.ambiguous.insert(kind);
            }
        }
        // A shared dispatch counts once in the total. It cannot also
        // establish the price of either source subgraph in isolation.
        routed.retain(|kind, _| !self.ambiguous.contains(kind));
        routed
    }
}

/// A draft graph can invoke the same specialization many times per width.
/// Share the deferred physical count across all widths and slot classes.
struct DraftDispatch {
    kernel: KernelSpecialization,
    count: OnceLock<Result<u64, String>>,
}

pub(crate) struct DraftQuotes<'a> {
    device: Arc<DeviceSpec>,
    entries: HashMap<&'a KernelSpecialization, Arc<DraftDispatch>>,
}

impl<'a> DraftQuotes<'a> {
    pub(crate) fn new(target: QuoteTarget) -> Self {
        Self {
            device: match target {
                QuoteTarget::LegalityOnly { device, .. } => device,
                QuoteTarget::Calibrated { physics, .. } => Arc::clone(physics.spec()),
                QuoteTarget::Live { device, .. } => Arc::clone(device.device_physics().spec()),
            },
            entries: HashMap::new(),
        }
    }

    /// Class keys already include the drafter's expansion of each padded
    /// slot. Do not evaluate an unadmitted graph by changing its dimensions.
    pub(crate) fn launches(
        &mut self,
        classes: BTreeMap<u64, Vec<&'a KernelSpecialization>>,
    ) -> Launches {
        let by_class: BTreeMap<_, Vec<_>> = classes
            .into_iter()
            .map(|(rows, calls)| {
                let dispatches = calls
                    .into_iter()
                    .map(|kernel| {
                        let entry = self.entries.entry(kernel).or_insert_with(|| {
                            Arc::new(DraftDispatch {
                                kernel: kernel.clone(),
                                count: OnceLock::new(),
                            })
                        });
                        Arc::clone(entry)
                    })
                    .collect();
                (rows, dispatches)
            })
            .collect();
        let device = Arc::clone(&self.device);
        let rows: Vec<_> = by_class.keys().copied().collect();
        let max_rows = *rows.last().expect("every draft width has a slot class");
        Launches::for_classes(
            magnitude_kernels::entries::constants::VERIFY_ROWS.min(max_rows),
            rows,
            move |rows| {
                let mut total = 0_u64;
                for dispatch in &by_class[&rows] {
                    let count = dispatch
                        .count
                        .get_or_init(|| dispatch.kernel.launch_count(&device));
                    let count = count.as_ref().map_err(|e| {
                        format!("draft `{}` at {rows} rows: {e}", dispatch.kernel.entry())
                    })?;
                    total = total
                        .checked_add(*count)
                        .ok_or("draft launch count overflow")?;
                }
                Ok(StepLaunches {
                    total,
                    routed: BTreeMap::new(),
                })
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic::step::assessment::quote_region_entries;
    use crate::programs::decoder::bind::RegionEntries;
    use magnitude_kernels::entries;
    use seismic::{
        Element,
        kernel::{KernelEntry, RowRegime},
    };

    #[test]
    fn draft_slots_are_padded_before_expanding_non_power_of_two_blocks() {
        let mut quotes = DraftQuotes::new(QuoteTarget::from(BackendName::Cpu));
        let spec = entries::routed_output::Spec {
            a: Element::bf16(),
            edw: Element::bf16(),
            sdw: Element::bf16(),
            has_inject: false,
            has_tier_down: false,
            precision: PrecisionContract::default(),
        };
        let entry =
            KernelSpecialization::of::<entries::routed_output::Entry>(&spec, RowRegime::General);
        let launches = quotes.launches(BTreeMap::from([
            (5, vec![&entry]),
            (10, vec![&entry, &entry]),
            (20, vec![&entry; 4]),
        ]));
        assert_eq!(quotes.entries.len(), 1);
        // The plan emits two kernels per call. All classes share one count.
        quotes.entries[&entry].count.set(Ok(2)).unwrap();
        assert_eq!(launches.at(5).unwrap().launches(), 2);
        assert_eq!(launches.at(10).unwrap().launches(), 4);
        assert_eq!(launches.at(3 * 5).unwrap().launches(), 8);
        assert!(launches.at(21).is_err());
    }

    #[test]
    fn fused_experts_and_split_regions_are_charged_once() {
        let kind = RoutedKind(0);
        let a = Some((kind, 0));
        let b = Some((kind, 1));
        let mut tally = RoutedDispatches::default();
        tally.record([None].into_iter());
        tally.record([None].into_iter());
        tally.record([a, a].into_iter());
        tally.record([None].into_iter());
        tally.record([b, b].into_iter());
        let quote = tally.finish();
        assert_eq!(quote, BTreeMap::from([(kind, 1)]));
        let mut shared = RoutedDispatches::default();
        shared.record([None, a, a].into_iter());
        shared.record([b].into_iter());
        let quote = shared.finish();
        assert!(!quote.contains_key(&kind));
        assert!(RoutedDispatches::default().finish().is_empty());
    }

    fn planned<E: KernelEntry + Send + Sync>(
        backend: BackendName,
        rows: u32,
        spec: E::Spec,
        dims: &[(&str, u32)],
    ) -> ClassQuote
    where
        E::Spec: Send + Sync + 'static,
    {
        let target = QuoteTarget::from(backend);
        let mut entry = RegionEntries::default().entry::<E>(&spec, Vec::new(), Default::default());
        entry
            .bindings
            .known_dims
            .extend(dims.iter().map(|(n, v)| (n.to_string(), *v)));
        let regime = if rows == 1 {
            RowRegime::Decode
        } else {
            RowRegime::Prefill
        };
        let search = quote_region_entries(
            &[entry],
            regime,
            rows,
            target.search(),
            E::spec_precision(&spec),
            &BTreeMap::new(),
            None,
        )
        .unwrap_or_else(|error| panic!("{} at {rows} rows on {backend:?}: {error}", E::NAME));
        let quote = selected_quote(&search, &BTreeMap::new()).unwrap();
        match &quote {
            ClassQuote::Selected { estimate, .. } => {
                assert_eq!(estimate.precision_digest, E::spec_precision(&spec).stable_digest());
                assert_eq!(estimate.class_rows, rows);
                assert_eq!(estimate.wall_us, search.predicted_us().unwrap());
                assert!(search.missing_rates().is_empty());
            }
            ClassQuote::Unpriced { missing, .. } => {
                assert_eq!(*missing, search.missing_rates());
                assert!(!missing.is_empty());
            }
            ClassQuote::Forecast(_) => panic!("selected plans cannot be call forecasts"),
        }
        assert_eq!(quote.launches(), search.total_launch_count());
        assert!(quote.launches() > 0, "{} must dispatch work", E::NAME);
        quote
    }

    #[test]
    fn vulkan_quantized_attention_projection_handles_decode_and_prefill() {
        let q8 = Element::named("gguf_q8_0").unwrap();
        for rows in [1, 24] {
            for a in [Element::f16(), Element::bf16()] {
                let spec = entries::attention_project::Spec {
                    mode: entries::attention_project::ProjectMode::Full,
                    a,
                    nw: Element::f32(),
                    y: a,
                    iy: a,
                    qw: q8,
                    gw: q8,
                    kw: q8,
                    vw: q8,
                    iqw: q8,
                    ikw: q8,
                    has_input_norm: true,
                    has_query_weight: true,
                    has_gate_weight: false,
                    has_key_weight: true,
                    has_value_weight: true,
                    has_indexer_query_weight: false,
                    has_indexer_key_weight: false,
                    has_query_scale: false,
                    has_gate_scale: false,
                    has_key_scale: false,
                    has_value_scale: false,
                    has_query_bound: false,
                    has_gate_bound: false,
                    has_key_bound: false,
                    has_value_bound: false,
                    has_query_out: true,
                    has_gate_out: false,
                    has_key_out: true,
                    has_value_out: true,
                    has_indexer_query_out: false,
                    has_indexer_key_out: false,
                    precision: PrecisionContract::default(),
                };
                planned::<entries::attention_project::Entry>(
                    BackendName::Vulkan,
                    rows,
                    spec,
                    &[("D", 2048), ("Q", 2048), ("K", 512), ("V", 512)],
                );
            }
        }
    }

    #[test]
    fn quantized_expert_projection_and_landing_static_and_dynamic() {
        let backend = BackendName::Cuda;
        for (source, resident) in [("gguf_q4_k", "q4k@mma16"), ("gguf_iq2_xs", "iq2xs@mma16")] {
            let src = Element::named(source).unwrap();
            let dst = Element::named(resident).unwrap();
            planned::<entries::routed_gate_up::Entry>(
                backend,
                1,
                entries::routed_gate_up::Spec {
                    act: entries::routed_gate_up::GluActivation::Silu,
                    glu_limit: None,
                    gate_cap: None,
                    up_cap: None,
                    a: Element::bf16(),
                    egw: dst,
                    euw: dst,
                    has_tier_gate: false,
                    has_tier_up: false,
                    has_gate_scale: false,
                    has_up_scale: false,
                    precision: PrecisionContract::default(),
                },
                &[("H", 2048), ("E", 256), ("K", 8), ("F", 512)],
            );
            let spec = entries::routed_land::Spec {
                sg: src,
                su: src,
                sd: src,
                ug: dst,
                uu: dst,
                ud: dst,
                has_file_ticket: true,
                has_gate_dst: true,
                precision: PrecisionContract::default(),
            };
            planned::<entries::routed_land::Entry>(backend, 1, spec.clone(), &[("K", 8)]);
            planned::<entries::routed_land::Entry>(
                backend,
                1,
                spec,
                &[
                    ("K", 8),
                    ("L", 8),
                    ("V", 8),
                    ("S", 32),
                    ("F", 512),
                    ("H", 2048),
                ],
            );
        }
    }

    #[test]
    fn routed_output_formats_and_optional_ngram_norm() {
        let backend = BackendName::Cuda;
        for element in [
            "iq3xxs@mma16",
            "iq3s@mma16",
            "iq2s@mma16",
            "iq2xxs@mma16",
            "iq2xs@mma16",
            "iq1m@mma16",
            "iq1s@mma16",
        ] {
            planned::<entries::routed_output::Entry>(
                backend,
                1,
                entries::routed_output::Spec {
                    a: Element::bf16(),
                    edw: Element::named(element).unwrap(),
                    sdw: Element::named("q6k@mma16").unwrap(),
                    has_inject: false,
                    has_tier_down: false,
                    precision: PrecisionContract::default(),
                },
                &[
                    ("H", 2048),
                    ("SN", 1),
                    ("E", 256),
                    ("K", 8),
                    ("F", 512),
                    ("S", 512),
                ],
            );
        }
        for has_query_norm in [false, true] {
            let quote = planned::<entries::ngram_gate::Entry>(
                backend,
                1,
                entries::ngram_gate::Spec {
                    nw: Element::f32(),
                    has_query_norm,
                    has_media_mask: false,
                    precision: PrecisionContract::default(),
                },
                &[("H", 2048), ("S", 4)],
            );
            assert_eq!(quote.launches(), 1);
        }
    }

    #[test]
    fn streamed_experts_and_ring_sizes_use_checked_entries() {
        use crate::planning::RegionWords;
        let backend = BackendName::Cuda;
        let a = Element::bf16();
        let src = Element::named("gguf_q4_k").unwrap();
        let u = Element::named("q4k@mma16").unwrap();
        let spec = entries::routed_round::Spec {
            sg: src,
            su: src,
            sd: src,
            u,
            has_prev_ready: true,
            has_site_ticket: true,
            has_gate_dst: true,
            precision: PrecisionContract::default(),
        };
        planned::<entries::routed_round::Entry>(backend, 1, spec.clone(), &[]);
        for (flight, sites) in [(4, 2), (2, 1), (16, 2)] {
            let table = RegionWords {
                choices: 128,
                rounds: 64,
                flight,
                sites,
            }
            .scratch();
            planned::<entries::routed_round::Entry>(
                backend,
                1,
                spec.clone(),
                &[
                    ("FLIGHT", table.slots().try_into().unwrap()),
                    ("LANES", table.lanes().try_into().unwrap()),
                ],
            );
        }
        let dims = &[("H", 2048), ("K", 8)];
        planned::<entries::routed_down_sited::Entry>(
            backend,
            1,
            entries::routed_down_sited::Spec {
                a,
                r: Element::f32(),
                has_site_ticket: true,
                precision: PrecisionContract::default(),
            },
            dims,
        );
        planned::<entries::routed_output_sited::Entry>(
            backend,
            1,
            entries::routed_output_sited::Spec {
                a,
                has_inject: false,
                has_site_ticket: true,
                precision: PrecisionContract::default(),
            },
            dims,
        );
        planned::<entries::routed_output_streamed::Entry>(
            backend,
            1,
            entries::routed_output_streamed::Spec {
                a,
                edw: u,
                sdw: Element::named("q6k@mma16").unwrap(),
                has_inject: false,
                has_tier_down: false,
                has_site_ticket: true,
                precision: PrecisionContract::default(),
            },
            &[
                ("H", 2048),
                ("SN", 1),
                ("E", 256),
                ("K", 8),
                ("F", 512),
                ("S", 512),
            ],
        );
    }

    #[test]
    fn dense_expansion_is_planned_on_metal() {
        let a = Element::bf16();
        let profile = crate::NumericalProfile {
            margin_bits: seismic::Finite::from_finite(0.125),
            ..crate::NumericalProfile::standard()
        }.resolve().unwrap();
        assert_ne!(profile.contract(), PrecisionContract::default());
        let quote = planned::<entries::dense_expand::Entry>(
            BackendName::Metal,
            1,
            entries::dense_expand::Spec {
                act: entries::dense_expand::GluActivation::Silu,
                glu_limit: None,
                gate_cap: None,
                up_cap: None,
                a,
                nw: Element::f32(),
                gw: a,
                uw: a,
                has_norm: true,
                has_gate_scale: false,
                has_up_scale: false,
                has_gate_bound: false,
                has_up_bound: false,
                precision: profile.contract(),
            },
            &[("H", 256), ("F", 512)],
        );
        // Topology alone establishes a legal graph. An available call
        // forecast cannot fill in its missing device service prices.
        use seismic::measure::pricing::{PriceError, Pricing, Work};
        let ClassQuote::Unpriced { missing, .. } = &quote else { panic!("no measured rates") };
        let expected = PriceError::MissingRates(*missing);
        let launches = Launches::for_workloads(1, [1], HistoryDomain::Stateless, move |_, _| Ok(quote.clone()));
        let census = magnitude_cost_model::Census::new([(Work::default(), None)], 2, launches);
        let mut figures = crate::assessment::fixtures::costs().figures(&[&census]);
        figures.composition = Ok(1.0);
        figures.rates.launch = 1.0;
        let pricing = Pricing { figures: &figures, lookahead: true };
        assert_eq!(magnitude_cost_model::step_seconds(&census, &pricing, 1, 4096), Err(expected));
    }

    #[test]
    fn quote_target_variants_gate_missing_launch_on_legality_only() {
        use seismic::measure::pricing::{MissingServiceRates, PriceError};
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let release = crate::platform::ReleaseRate::of_machine(None);
        let selected = crate::platform::select_device(
            &catalog,
            crate::ExecutionPath::Native,
            crate::platform::DeviceRequest::Backend(BackendName::Cpu),
            &release,
        )
        .unwrap();
        let device = catalog
            .open(catalog.resolve(selected.info.selector()).unwrap())
            .unwrap();
        let definition = crate::fixtures::tiny_definition();
        let manifest = crate::fixtures::tiny_manifest(&definition);
        let draft = crate::ExecutionPlanner::prepare(
            &selected,
            &manifest,
            &definition,
            crate::ComponentSelection { head: false, vision: false },
            crate::ExecutionPath::Native,
            crate::PlannedMethod::Plain,
            magnitude_state::KvCodec::Dense,
            crate::fixtures::limits(2, 1, false),
        )
        .unwrap();
        let profile = crate::ResolvedNumericalProfile::standard();
        let costs = crate::assessment::synthetic::costs();

        let legality = QuoteTarget::for_legality_only(draft.device().executor(), profile.contract());
        assert!(matches!(legality, QuoteTarget::LegalityOnly { .. }));
        let legality_lp = crate::assessment::launch_prices(&definition, &draft, &draft, &costs, &legality).unwrap();
        assert_eq!(
            legality_lp.launch(1, 0),
            Err(PriceError::Uninspected { missing: MissingServiceRates::LAUNCH }),
            "LegalityOnly target must fail closed on missing launch observation"
        );

        let calibrated = QuoteTarget::for_calibrated(
            Arc::clone(device.device_physics()),
            profile.contract(),
        );
        assert!(matches!(calibrated, QuoteTarget::Calibrated { .. }));
        let calibrated_lp = crate::assessment::launch_prices(&definition, &draft, &draft, &costs, &calibrated).unwrap();
        let cal_launch = calibrated_lp.launch(1, 0);
        assert!(
            !matches!(
                cal_launch,
                Err(PriceError::Uninspected {
                    missing: MissingServiceRates::LAUNCH
                })
            ),
            "Calibrated target must never fail with MissingServiceRates::LAUNCH, got {cal_launch:?}"
        );
        if let Err(PriceError::MissingRates(missing)) = &cal_launch {
            assert!(
                !missing.contains(MissingServiceRates::LAUNCH),
                "Calibrated target must carry measured launch_overhead_us, got {missing:?}"
            );
        }

        let live = QuoteTarget::for_device(&device, profile);
        assert!(matches!(live, QuoteTarget::Live { .. }));
        let live_lp = crate::assessment::launch_prices(&definition, &draft, &draft, &costs, &live).unwrap();
        let live_launch = live_lp.launch(1, 0);
        assert_eq!(
            cal_launch, live_launch,
            "Calibrated and Live targets for the same opened DevicePhysics must quote identically"
        );
    }

    #[test]
    fn qwen35_4b_silicon_gate_cuda_sm120_and_apple10_metal() {
        use seismic::measure::pricing::{HistoryTraversal, ObservedHistory};
        use seismic::step::assessment::InspectionTarget;
        use std::time::Instant;

        let cuda_spec = InspectionTarget::Cuda {
            properties: None,
            capability: (12, 0),
        }
        .spec();
        let metal_spec = InspectionTarget::Metal {
            properties: None,
            tensor_operations: true,
        }
        .spec();
        let make_physics = |spec: &DeviceSpec| -> Arc<seismic::DevicePhysics> {
            Arc::new(
                seismic::DevicePhysics::test_fixture(spec, |_| Ok(1.0))
                    .expect("synthetic calibrated DevicePhysics"),
            )
        };
        let targets: [(&str, Arc<seismic::DevicePhysics>); 2] = [
            ("cuda_sm120", make_physics(&cuda_spec)),
            ("apple10_metal", make_physics(&metal_spec)),
        ];

        let precision = crate::ResolvedNumericalProfile::standard().contract();
        let bf16 = Element::bf16();
        let f32_el = Element::f32();
        let q4_k = Element::named("q4k@mma16").unwrap_or_else(|| Element::named("gguf_q4_k").unwrap());
        let q6_k = Element::named("q6k@mma16").unwrap_or_else(|| Element::named("gguf_q6_k").unwrap());
        let q8_0 = Element::named("gguf_q8_0").unwrap();

        let mut failures: Vec<String> = Vec::new();
        let mut check = |target_name: &str,
                         physics: &Arc<seismic::DevicePhysics>,
                         entry: seismic::kernel::RegionEntrySourceSpec,
                         label: &str,
                         rows: u32,
                         history: Option<ObservedHistory>,
                         scan_visits: Option<seismic::measure::pricing::RecurrentScanVisits>| {
            let t0 = Instant::now();
            let regime = if rows == 1 { RowRegime::Decode } else { RowRegime::Prefill };
            let mut histories = BTreeMap::new();
            if let Some(h) = history {
                histories.insert(0usize, h);
            }
            let mut scans = BTreeMap::new();
            if let Some(sv) = scan_visits {
                scans.insert(0usize, sv);
            }
            match seismic::step::assessment::quote_region_entries_with_scan_visits(
                &[entry],
                regime,
                rows,
                physics,
                &precision,
                &histories,
                &scans,
                None,
            ) {
                Ok(search) => {
                    let dt_ms = t0.elapsed().as_millis();
                    let missing = search.missing_rates();
                    let pred = search.predicted_us();
                    let launches = search.total_launch_count();
                    eprintln!(
                        "[QWEN35_GATE] {target_name:13} {label:28} M={rows:4} launches={launches:2} pred_us={pred:?} missing={missing:?} ({dt_ms}ms)"
                    );
                    let work_envelope_ok = missing.only_work_envelope();
                    if (!missing.is_empty() && !work_envelope_ok) || (pred.is_err() && !work_envelope_ok) || launches == 0 {
                        failures.push(format!(
                            "{target_name} {label} M={rows}: launches={launches} pred={pred:?} missing={missing:?}"
                        ));
                    }
                    if dt_ms > 15_000 {
                        failures.push(format!(
                            "{target_name} {label} M={rows}: SLOW compile {dt_ms}ms (>15000ms)"
                        ));
                    }
                }
                Err(err) => {
                    let dt_ms = t0.elapsed().as_millis();
                    eprintln!(
                        "[QWEN35_GATE] {target_name:13} {label:28} M={rows:4} ERROR ({dt_ms}ms): {err}"
                    );
                    failures.push(format!("{target_name} {label} M={rows}: ERROR: {err}"));
                }
            }
        };

        let mk_entry = |mut e: seismic::kernel::RegionEntrySourceSpec, dims: &[(&str, u32)]| {
            e.bindings
                .known_dims
                .extend(dims.iter().map(|(k, v)| ((*k).to_string(), *v)));
            e
        };

        // Qwen3.5-4B real geometry: D=2560, F=9216, Q=16*256=4096, KV=4, G=4, W=256 (P=32, S=192),
        // GatedDelta: NK=16, NV=32, W_gd=128, C=4, V=248320.
        for (target_name, physics) in &targets {
            for rows in [1u32, 1024u32] {
                // 1. embedding_rows
                check(
                    target_name,
                    physics,
                    mk_entry(
                        RegionEntries::default().entry::<entries::embedding_rows::Entry>(
                            &entries::embedding_rows::Spec {
                                normalize: false,
                                a: bf16,
                                ew: q6_k,
                                has_directory: false,
                                precision: precision.clone(),
                            },
                            Vec::new(),
                            Default::default(),
                        ),
                        &[("M", rows), ("V", 248320), ("D", 2560), ("R", 1), ("F", 1), ("X", 0)],
                    ),
                    "embedding_rows",
                    rows,
                    None,
                    None,
                );
                // 2. conditioning_overlay
                check(
                    target_name,
                    physics,
                    mk_entry(
                        RegionEntries::default().entry::<entries::conditioning_overlay::Entry>(
                            &entries::conditioning_overlay::Spec { precision: precision.clone() },
                            Vec::new(),
                            Default::default(),
                        ),
                        &[("M", rows), ("D", 2560)],
                    ),
                    "conditioning_overlay",
                    rows,
                    None,
                    None,
                );
                // 3. repeat_rows
                check(
                    target_name,
                    physics,
                    mk_entry(
                        RegionEntries::default().entry::<entries::repeat_rows::Entry>(
                            &entries::repeat_rows::Spec { precision: precision.clone() },
                            Vec::new(),
                            Default::default(),
                        ),
                        &[("M", rows), ("H", 2560), ("S", 4)],
                    ),
                    "repeat_rows",
                    rows,
                    None,
                    None,
                );
                // 4. copy_rows
                check(
                    target_name,
                    physics,
                    mk_entry(
                        RegionEntries::default().entry::<entries::copy_rows::Entry>(
                            &entries::copy_rows::Spec { a: bf16, precision: precision.clone() },
                            Vec::new(),
                            Default::default(),
                        ),
                        &[("N", rows), ("T", 4096), ("KV", 4), ("W", 256)],
                    ),
                    "copy_rows",
                    rows,
                    None,
                    None,
                );
                // 5. gated_delta_project
                check(
                    target_name,
                    physics,
                    mk_entry(
                        RegionEntries::default().entry::<entries::gated_delta_project::Entry>(
                            &entries::gated_delta_project::Spec {
                                a: bf16,
                                nw: f32_el,
                                qw: q4_k,
                                gw: q4_k,
                                aw: q8_0,
                                bw: q8_0,
                                has_input_norm: true,
                                has_qkv_bound: false,
                                has_gate_bound: false,
                                precision: precision.clone(),
                            },
                            Vec::new(),
                            Default::default(),
                        ),
                        &[
                            ("M", rows), ("H", 2560), ("PT", 1), ("NK", 16), ("NV", 32), ("W", 128),
                            ("QKV_RUNS", 0), ("GATE_RUNS", 0),
                        ],
                    ),
                    "gated_delta_project",
                    rows,
                    None,
                    None,
                );
                // 6. gated_delta
                check(
                    target_name,
                    physics,
                    mk_entry(
                        RegionEntries::default().entry::<entries::gated_delta::Entry>(
                            &entries::gated_delta::Spec {
                                grouped: false,
                                gate_fn: entries::gated_delta::GateFunction::Silu,
                                a: bf16,
                                rn: f32_el,
                                precision: precision.clone(),
                            },
                            Vec::new(),
                            Default::default(),
                        ),
                        &[
                            ("M", rows), ("B", 1), ("S", 1), ("NK", 16), ("NV", 32),
                            ("W", 128), ("C", 4), ("T", rows),
                        ],
                    ),
                    "gated_delta",
                    rows,
                    None,
                    Some(seismic::measure::pricing::RecurrentScanVisits::from_offsets(&[0, u64::from(rows)]).unwrap()),
                );
                // 7. attention_project
                check(
                    target_name,
                    physics,
                    mk_entry(
                        RegionEntries::default().entry::<entries::attention_project::Entry>(
                            &entries::attention_project::Spec {
                                mode: entries::attention_project::ProjectMode::Full,
                                a: bf16,
                                nw: f32_el,
                                y: bf16,
                                iy: bf16,
                                qw: q4_k,
                                gw: q4_k,
                                kw: q4_k,
                                vw: q4_k,
                                iqw: bf16,
                                ikw: bf16,
                                has_input_norm: true,
                                has_query_weight: true,
                                has_gate_weight: false,
                                has_key_weight: true,
                                has_value_weight: true,
                                has_indexer_query_weight: false,
                                has_indexer_key_weight: false,
                                has_query_scale: false,
                                has_gate_scale: false,
                                has_key_scale: false,
                                has_value_scale: false,
                                has_query_bound: false,
                                has_gate_bound: false,
                                has_key_bound: false,
                                has_value_bound: false,
                                has_query_out: true,
                                has_gate_out: false,
                                has_key_out: true,
                                has_value_out: true,
                                has_indexer_query_out: false,
                                has_indexer_key_out: false,
                                precision: precision.clone(),
                            },
                            Vec::new(),
                            Default::default(),
                        ),
                        &[
                            ("M", rows), ("D", 2560), ("Q", 8192), ("GR", 0), ("K", 1024), ("V", 1024),
                            ("IQ", 0), ("IK", 0), ("QUERY_RUNS", 0), ("GATE_RUNS", 0),
                            ("KEY_RUNS", 0), ("VALUE_RUNS", 0),
                        ],
                    ),
                    "attention_project",
                    rows,
                    None,
                    None,
                );
                // 8. attention_kv (Qwen3.5-4B interleaved sigmoid gate, QK-norm, partial RoPE P=32 S=192)
                let attn_hist = if rows == 1 {
                    ObservedHistory {
                        primary: HistoryTraversal::Uniform(1024),
                        picked: None,
                    }
                } else {
                    ObservedHistory {
                        primary: HistoryTraversal::Segmented {
                            cached: vec![Arc::from([0u32]); rows as usize].into(),
                            fresh: (1..=rows).collect::<Vec<u32>>().into(),
                            nested: true,
                        },
                        picked: None,
                    }
                };
                check(
                    target_name,
                    physics,
                    mk_entry(
                        RegionEntries::default().entry::<entries::attention_kv::Entry>(
                            &entries::attention_kv::Spec {
                                rotary_layout: entries::attention_kv::RotaryLayout::HalfSplit,
                                rotary_placement: entries::attention_kv::RotaryPlacement::Leading,
                                output_rotary: false,
                                stored_key_value: false,
                                key_rounding: false,
                                gate_fn: entries::attention_kv::GateFunction::Sigmoid,
                                interleaved_gate: true,
                                a: bf16,
                                k: bf16,
                                v: bf16,
                                has_gate: false,
                                has_fresh_k: true,
                                has_fresh_v: true,
                                has_query_norm: true,
                                has_key_norm: true,
                                has_value_norm: false,
                                has_sinks: false,
                                has_selection: false,
                                has_selected_rows: false,
                                has_selected: false,
                                has_history_v: true,
                                precision: precision.clone(),
                            },
                            Vec::new(),
                            Default::default(),
                        ),
                        &[
                            ("M", rows), ("T", 4096), ("KV", 4), ("G", 4), ("P", 32), ("S", 192),
                            ("I", 256), ("U", 0), ("R", 1), ("B", 0), ("KS", 0), ("TS", 0),
                        ],
                    ),
                    "attention_kv",
                    rows,
                    Some(attn_hist),
                    None,
                );
                // 9. attention_output
                check(
                    target_name,
                    physics,
                    mk_entry(
                        RegionEntries::default().entry::<entries::attention_output::Entry>(
                            &entries::attention_output::Spec {
                                unrounded: false,
                                a: bf16,
                                ow: q4_k,
                                has_output_scale: false,
                                has_output_bound: false,
                                precision: precision.clone(),
                            },
                            Vec::new(),
                            Default::default(),
                        ),
                        &[("M", rows), ("D", 2560), ("Q", 16), ("W", 256), ("OUTPUT_RUNS", 0)],
                    ),
                    "attention_output",
                    rows,
                    None,
                    None,
                );
                // 10. dense_expand
                check(
                    target_name,
                    physics,
                    mk_entry(
                        RegionEntries::default().entry::<entries::dense_expand::Entry>(
                            &entries::dense_expand::Spec {
                                act: entries::dense_expand::GluActivation::Silu,
                                glu_limit: None,
                                gate_cap: None,
                                up_cap: None,
                                a: bf16,
                                nw: f32_el,
                                gw: q4_k,
                                uw: q4_k,
                                has_norm: true,
                                has_gate_scale: false,
                                has_up_scale: false,
                                has_gate_bound: false,
                                has_up_bound: false,
                                precision: precision.clone(),
                            },
                            Vec::new(),
                            Default::default(),
                        ),
                        &[
                            ("M", rows), ("O", rows), ("H", 2560), ("F", 9216),
                            ("GATE_RUNS", 0), ("UP_RUNS", 0),
                        ],
                    ),
                    "dense_expand",
                    rows,
                    None,
                    None,
                );
                // 11. dense_output
                check(
                    target_name,
                    physics,
                    mk_entry(
                        RegionEntries::default().entry::<entries::dense_output::Entry>(
                            &entries::dense_output::Spec {
                                a: bf16,
                                dw: q4_k,
                                has_inject: false,
                                has_down_scale: false,
                                has_down_bound: false,
                                precision: precision.clone(),
                            },
                            Vec::new(),
                            Default::default(),
                        ),
                        &[
                            ("M", rows), ("O", rows), ("H", 2560), ("SN", 1), ("IN", 0),
                            ("F", 9216), ("DOWN_RUNS", 0),
                        ],
                    ),
                    "dense_output",
                    rows,
                    None,
                    None,
                );
                // 12. readout_features_rows
                check(
                    target_name,
                    physics,
                    mk_entry(
                        RegionEntries::default().entry::<entries::readout_features_rows::Entry>(
                            &entries::readout_features_rows::Spec {
                                a: bf16,
                                nw: f32_el,
                                has_norm: true,
                                precision: precision.clone(),
                            },
                            Vec::new(),
                            Default::default(),
                        ),
                        &[("M", rows), ("O", rows), ("D", 2560), ("PT", 1)],
                    ),
                    "readout_features_rows",
                    rows,
                    None,
                    None,
                );
                // 13. readout_head_rows
                check(
                    target_name,
                    physics,
                    mk_entry(
                        RegionEntries::default().entry::<entries::readout_head_rows::Entry>(
                            &entries::readout_head_rows::Spec {
                                softcap: None,
                                a: bf16,
                                nw: f32_el,
                                ow: q6_k,
                                has_norm: true,
                                has_weight_scale: false,
                                precision: precision.clone(),
                            },
                            Vec::new(),
                            Default::default(),
                        ),
                        &[("M", rows), ("O", rows), ("V", 248320), ("D", 2560), ("PT", 1)],
                    ),
                    "readout_head_rows",
                    rows,
                    None,
                    None,
                );
                // 14. sample_rows (decode M=1)
                if rows == 1 {
                    check(
                        target_name,
                        physics,
                        mk_entry(
                            RegionEntries::default().entry::<entries::sample_rows::Entry>(
                                &entries::sample_rows::Spec {
                                    has_mask: false,
                                    precision: precision.clone(),
                                },
                                Vec::new(),
                                Default::default(),
                            ),
                            &[("SX", 1), ("V", 248320)],
                        ),
                        "sample_rows",
                        rows,
                        None,
                        None,
                    );
                }
            }
        }
        assert!(
            failures.is_empty(),
            "Qwen3.5-4B silicon gate failures ({}):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
}
