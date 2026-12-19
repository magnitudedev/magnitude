//! Configuration split by authority and resolution time.
//!
//! Package selection is resolved by the host. Model policy is resolved against
//! a validated family definition. The resulting execution manifest is the only value
//! transported into the numerical worker.

use magnitude_artifacts::{Package, PackageIdentity, PackageManifest};
use magnitude_chat::generation::MethodPolicy;
use magnitude_executor::{
    ExecutionPath, MAX_DRAFT_PROPOSALS, ResourcePlan, TuningSettings,
    platform::{DeviceRequest, ReleaseRate},
};
use magnitude_family_contracts::{DraftVariant, HeadHistory, ModelDefinition, ModelFamily};
use magnitude_generation::{DFlash, Method, Mtp, Plain};
pub use magnitude_generation::{DraftBudget, DraftPolicy};

use crate::census::AllocationCensus;
use magnitude_scheduler::ServiceLimits;
use magnitude_state::KvCodec;
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

/// The standalone engine's service limits. Loading and metadata-only
/// assessment use the same token and time-share policy.
pub fn standard_service_limits() -> ServiceLimits {
    ServiceLimits {
        prefill: magnitude_scheduler::PrefillAllowance::Auto,
        decode_tokens: 32,
        decode_share: 0.5,
        locality_seconds: 1.0,
        conversations: std::num::NonZeroUsize::MIN,
    }
}

/// The conversations a serving profile decodes at once, which assessment
/// estimates its decode speed at (device topology spec §2.14): a profile
/// serves one conversation, so its speed is that conversation's.
pub const PROFILE_SEQUENCES: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectorSelection {
    Discover,
    Disabled,
    Explicit(PathBuf),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageOptions {
    /// Target GGUF file(s) in shard order: one file for an unsplit GGUF or a
    /// standard-named split's first shard, or every shard explicitly.
    pub target_shards: Vec<PathBuf>,
    pub projector: ProjectorSelection,
    /// A separate draft model (DFlash, DSpark) for the target.
    pub draft: Option<PathBuf>,
}

impl PackageOptions {
    pub fn single(
        target: PathBuf,
        projector: ProjectorSelection,
        draft: Option<PathBuf>,
    ) -> Self {
        Self {
            target_shards: vec![target],
            projector,
            draft,
        }
    }

    pub fn target(&self) -> &Path {
        self.target_shards
            .first()
            .map(PathBuf::as_path)
            .unwrap_or_else(|| Path::new(""))
    }

    pub fn open(&self) -> Result<Package, magnitude_artifacts::Error> {
        let package = match &self.projector {
            ProjectorSelection::Discover => {
                Package::open_target_shards_discovering_projector(&self.target_shards)
            }
            ProjectorSelection::Disabled => {
                Package::open_target_shards(&self.target_shards, None)
            }
            ProjectorSelection::Explicit(projector) => {
                Package::open_target_shards(&self.target_shards, Some(projector))
            }
        }?;
        match &self.draft {
            Some(draft) => package.with_draft(draft),
            None => Ok(package),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum ModelMethod {
    /// A package's separate draft when it has one, else its draft head,
    /// else plain generation.
    #[default]
    Auto,
    Plain,
    Mtp,
    /// A separate draft of the named variant. The draft's own definition
    /// decides its variant; requesting one the package's draft is not fails.
    DFlash,
    DSpark,
    DFlash2,
    LiLiCorr,
}

impl ModelMethod {
    /// The separate-draft variant this method requests, if it requests one.
    pub fn draft_variant(self) -> Option<DraftVariant> {
        match self {
            Self::DFlash => Some(DraftVariant::DFlash),
            Self::DSpark => Some(DraftVariant::DSpark),
            Self::DFlash2 => Some(DraftVariant::DFlash2),
            Self::LiLiCorr => Some(DraftVariant::LiLiCorr),
            Self::Auto | Self::Plain | Self::Mtp => None,
        }
    }

    /// Every method, in the order a host lists them.
    pub const ALL: [Self; 7] = [
        Self::Auto,
        Self::Plain,
        Self::Mtp,
        Self::DFlash,
        Self::DSpark,
        Self::DFlash2,
        Self::LiLiCorr,
    ];

    /// The method's name, as a host takes it and reports what it serves.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Plain => "plain",
            Self::Mtp => "mtp",
            Self::DFlash => "dflash",
            Self::DSpark => "dspark",
            Self::DFlash2 => "dflash2",
            Self::LiLiCorr => "lilicorr",
        }
    }

    /// The method of `name` (`name`'s inverse).
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|method| method.name() == name)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ModelPolicy {
    /// How each round takes the proposals it generates and offers to
    /// verification. None with an explicit `mtp_proposals` generates and
    /// offers that whole width every round. None without one is adaptive.
    pub draft_policy: Option<DraftPolicy>,
    pub method: ModelMethod,
    /// Explicit proposal width of the drafter (MTP or DFlash) for both greedy
    /// and sampled requests. When absent, the width is the widest the drafter
    /// has: all a separate draft's block holds, or all a head chains.
    pub mtp_proposals: Option<u8>,
    /// The host's KV policy for unrounded per-token history, when named;
    /// the serving default otherwise. The model's rounded rows keep their
    /// own store, and a lossy policy named for them is refused
    /// (`magnitude_state::kv_codec_policy`).
    #[serde(serialize_with = "optional_kv_codec")]
    pub kv_codec: Option<KvCodec>,
    /// Queue each plain decode step's successor on the device before the
    /// step completes (cross-step pipelining).
    pub lookahead: bool,
    /// Rows one launch may export full logits for: zero for serving, which
    /// never reads them; set by diagnostics that do.
    pub exported_logits_rows: usize,
    /// The caller's numerical requirement (α and the allowed deviation
    /// classes); the engine's standard profile when absent.
    pub numerical_profile: Option<magnitude_executor::NumericalProfile>,
    /// An optional bound on the load's weights, one kind at once
    /// ([`magnitude_executor::WeightBound`]): a weight cap bounds every weight
    /// byte the load holds, wherever it lies, its expert bank growing no
    /// further than the cap holds and a host tier holding what it leaves
    /// beside the bank at its ceiling, its landing reserve aside as staging;
    /// a device room bounds only what the device holds, a discrete GPU's host
    /// tier sized by host memory alone (`ExecutionPlanDraft::bank_ceiling`).
    pub weight_bound: Option<magnitude_executor::WeightBound>,
    /// Record every decode-form step's choices and every row's selection key
    /// of every expert at each streamed layer, and its front rows' verdicts
    /// (`ExecutorDomain::take_routes`): a diagnostic, which only a streamed
    /// load serves; none for serving.
    pub record_routes: bool,
}

impl Default for ModelPolicy {
    fn default() -> Self {
        Self {
            method: ModelMethod::Auto,
            draft_policy: None,
            mtp_proposals: None,
            kv_codec: None,
            lookahead: true,
            exported_logits_rows: 0,
            numerical_profile: None,
            weight_bound: None,
            record_routes: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResolvedMethod {
    Plain,
    Mtp {
        greedy_proposals: u8,
        sampled_proposals: u8,
        /// The history the bound draft head reads: its own, primed from
        /// committed rows, or the target's, which it never primes.
        history: HeadHistory,
    },
    /// A separate draft drafting `proposals` tokens per block.
    DFlash {
        proposals: u8,
    },
}

impl ResolvedMethod {
    /// The widest draft any request may use: the head graphs are sealed for
    /// every width up to it. Zero for plain generation.
    pub fn proposals(self) -> usize {
        match self {
            Self::Plain => 0,
            Self::Mtp {
                greedy_proposals,
                sampled_proposals,
                ..
            } => usize::from(greedy_proposals.max(sampled_proposals)),
            Self::DFlash { proposals } => usize::from(proposals),
        }
    }

    pub const fn policy(self) -> MethodPolicy {
        match self {
            Self::Plain => MethodPolicy::Plain,
            Self::Mtp {
                greedy_proposals,
                sampled_proposals,
                ..
            } => MethodPolicy::Mtp {
                greedy_proposals,
                sampled_proposals,
            },
            Self::DFlash { proposals } => MethodPolicy::DFlash { proposals },
        }
    }

    pub fn factory(self, artifact_identity: &str) -> Result<Arc<dyn Method>, String> {
        match self {
            Self::Plain => Ok(Arc::new(Plain)),
            Self::Mtp { history, .. } => {
                Ok(Arc::new(mtp(history, artifact_identity, self.proposals())?))
            }
            Self::DFlash { .. } => Ok(Arc::new(DFlash::new(artifact_identity, self.proposals())?)),
        }
    }

    /// Cap this resolved method's proposal counts to at most `max_proposals`,
    /// matching what the loaded executor domain actually prepared (e.g. after
    /// a tight-memory `decode_rows` step-down from 16 to 8).
    pub fn capped_to(self, max_proposals: u8) -> Self {
        if max_proposals == 0 {
            return Self::Plain;
        }
        match self {
            Self::Plain => Self::Plain,
            Self::Mtp {
                greedy_proposals,
                sampled_proposals,
                history,
            } => Self::Mtp {
                greedy_proposals: greedy_proposals.min(max_proposals),
                sampled_proposals: sampled_proposals.min(max_proposals),
                history,
            },
            Self::DFlash { proposals } => Self::DFlash {
                proposals: proposals.min(max_proposals),
            },
        }
    }

    /// The definition a load of this method executes: it carries at most
    /// the drafter the method runs (a plain load keeps its draft head, which
    /// it never selects).
    pub fn executed(self, definition: ModelDefinition) -> ModelDefinition {
        match self {
            Self::DFlash { .. } => ModelDefinition {
                head: None,
                ..definition
            },
            Self::Plain | Self::Mtp { .. } => ModelDefinition {
                draft: None,
                ..definition
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedModelPolicy {
    pub draft_policy: Option<DraftPolicy>,
    pub method: ResolvedMethod,
    #[serde(with = "KvCodecEncoding")]
    pub kv_codec: KvCodec,
    pub lookahead: bool,
    pub exported_logits_rows: usize,
    /// The caller's profile, checked before device opening.
    pub numerical_profile: Option<magnitude_executor::NumericalProfile>,
    /// The caller's bound on the load's weights (`ModelPolicy::weight_bound`).
    pub weight_bound: Option<magnitude_executor::WeightBound>,
    /// Whether the load records its routing (`ModelPolicy::record_routes`).
    pub record_routes: bool,
}

impl ResolvedModelPolicy {
    /// The method a load of this policy serves its decode with, of the
    /// definition it resolved against: plain, the head's MTP, or a separate
    /// draft's own variant. A drafter that could not be admitted resolves as
    /// plain (`ModelPolicy::resolve_admitted`), so a host reporting this
    /// reports a load that drafts with nothing.
    pub fn served_method(&self, definition: &ModelDefinition) -> Result<ModelMethod, String> {
        match self.method {
            ResolvedMethod::Plain => Ok(ModelMethod::Plain),
            ResolvedMethod::Mtp { .. } => Ok(ModelMethod::Mtp),
            ResolvedMethod::DFlash { .. } => {
                let variant = definition
                    .draft
                    .as_ref()
                    .ok_or("a separate-draft method resolved without the package's draft")?
                    .method
                    .variant();
                ModelMethod::ALL
                    .into_iter()
                    .find(|method| method.draft_variant() == Some(variant))
                    .ok_or_else(|| format!("no method names the {variant} draft"))
            }
        }
    }

    /// The method a load of this policy serves with, of a load that
    /// `fronts` where it does (`magnitude_executor::ExecutorDomain::fronts`):
    /// there its MTP head of its own history drafts nothing, its
    /// generations decoding in front passes (`Mtp::fronting`), whatever the
    /// draft policy.
    pub fn factory(&self, artifact_identity: &str, fronts: bool) -> Result<Arc<dyn Method>, String> {
        self.factory_with_verify_limit(artifact_identity, fronts, self.method.proposals())
    }

    /// Like [`Self::factory`], allowing adaptive block drafters (`DFlash` /
    /// `DSpark`) to verify up to `max_verify` proposals (e.g. `15` for
    /// zero-cost PLD leaf-grafting) when the prepared executor domain supports
    /// that linear verify width.
    pub fn factory_with_verify_limit(
        &self,
        artifact_identity: &str,
        fronts: bool,
        max_verify: usize,
    ) -> Result<Arc<dyn Method>, String> {
        self.factory_for_domain(artifact_identity, fronts, max_verify, None, false, None)
    }

    pub fn factory_for_domain(
        &self,
        artifact_identity: &str,
        fronts: bool,
        max_verify: usize,
        max_entry_rows: Option<usize>,
        defer_prefill_priming: bool,
        head_window: Option<usize>,
    ) -> Result<Arc<dyn Method>, String> {
        if fronts {
            let ResolvedMethod::Mtp { history, .. } = self.method else {
                return Err("a load fronts only through its MTP head".into());
            };
            let mut method = mtp(history, artifact_identity, self.method.proposals())?.fronting()?;
            if let Some(cap) = max_entry_rows {
                method = method.with_max_entry_rows(cap);
            }
            return Ok(Arc::new(method));
        }
        match (self.method, self.draft_policy) {
            (ResolvedMethod::Mtp { history, .. }, policy) => {
                let mut method = mtp(history, artifact_identity, self.method.proposals())?;
                if let Some(cap) = max_entry_rows {
                    method = if defer_prefill_priming {
                        method.with_deferred_prefill_priming(cap)
                    } else {
                        method.with_max_entry_rows(cap)
                    };
                }
                Ok(Arc::new(match policy {
                    Some(DraftPolicy::Fixed(budget)) => method.with_budget(budget)?,
                    Some(DraftPolicy::Adaptive) => method.adaptive(),
                    None => method,
                }))
            }
            (ResolvedMethod::DFlash { .. }, policy) => {
                let proposals = self.method.proposals();
                let mut method = DFlash::new(artifact_identity, proposals)?;
                if let Some(window) = head_window {
                    method = method.with_history_window(window);
                }
                if let Some(cap) = max_entry_rows {
                    method = if defer_prefill_priming {
                        method.with_deferred_prefill_priming(cap)
                    } else {
                        method.with_max_entry_rows(cap)
                    };
                }
                Ok(Arc::new(match policy {
                    Some(DraftPolicy::Fixed(budget)) => method.with_budget(budget)?,
                    Some(DraftPolicy::Adaptive) => method
                        .with_max_verify_proposals(max_verify.max(proposals))?
                        .adaptive(),
                    None => method,
                }))
            }
            _ => self.method.factory(artifact_identity),
        }
    }

    /// Align this resolved policy with the drafting width actually prepared by
    /// the loaded executor domain (`ExecutorDomain::execution_method`), so
    /// generation never proposes a block width the loaded graphs did not seal.
    pub fn capped_to_execution_method(
        &self,
        prepared: magnitude_executor::PlannedMethod,
    ) -> Self {
        let cap_usize = prepared.draft_rows().min(usize::from(u8::MAX));
        let cap = cap_usize as u8;
        let method = self.method.capped_to(cap);
        let draft_policy = self.draft_policy.map(|policy| match policy {
            DraftPolicy::Adaptive => DraftPolicy::Adaptive,
            DraftPolicy::Fixed(budget) => {
                let generated = budget.generated.min(cap_usize);
                let verified = budget.verified.min(generated);
                DraftPolicy::Fixed(DraftBudget {
                    generated,
                    verified: if generated == 0 { 0 } else { verified.max(1) },
                })
            }
        });
        Self {
            method,
            draft_policy,
            ..self.clone()
        }
    }
}

impl ModelPolicy {
    /// Optional draft admission is host policy, never a numerical model
    /// property: when the package's separate draft is unavailable, `Auto` (and
    /// `Mtp` on a target without its own draft head) resolves as plain
    /// generation, while an explicitly requested separate-draft method
    /// (`DFlash`, `DSpark`, `DFlash2`, `LiLiCorr`) fails instead of silently
    /// downgrading. Assessment reports that drafter `Rejected` from the same
    /// binding.
    pub(crate) fn resolve_admitted(
        &self,
        definition: &ModelDefinition,
        draft_unavailable: Option<&crate::host::DraftUnavailable>,
    ) -> Result<ResolvedModelPolicy, String> {
        if let Some(reason) = draft_unavailable {
            if let Some(variant) = self.method.draft_variant() {
                return Err(format!(
                    "{variant} draft requested, but the package's draft is unavailable: {reason}"
                ));
            }
            let drafts_with_separate = match self.method {
                ModelMethod::Auto => true,
                ModelMethod::Mtp => definition.head.is_none(),
                ModelMethod::Plain => false,
                ModelMethod::DFlash
                | ModelMethod::DSpark
                | ModelMethod::DFlash2
                | ModelMethod::LiLiCorr => unreachable!("handled by draft_variant"),
            };
            if drafts_with_separate {
                return Self {
                    method: ModelMethod::Plain,
                    draft_policy: None,
                    mtp_proposals: None,
                    ..self.clone()
                }
                .resolve(definition);
            }
        }
        self.resolve(definition)
    }

    pub fn resolve(&self, definition: &ModelDefinition) -> Result<ResolvedModelPolicy, String> {
        definition.validate().map_err(|error| error.to_string())?;
        let method = resolve_method(self.method, self.mtp_proposals, definition)?;
        if let Some(policy) = &self.draft_policy {
            if method == ResolvedMethod::Plain {
                return Err("draft_policy requires an admitted speculative method".into());
            }
            if let DraftPolicy::Fixed(budget) = policy {
                budget.validate(method.proposals())?;
            }
        }
        if let Some(profile) = &self.numerical_profile {
            profile.resolve()?;
        }
        // A drafter given neither a width nor a budget chooses each round's
        // budget itself. An explicit width alone is that fixed width.
        let adaptive = method != ResolvedMethod::Plain
            && self.mtp_proposals.is_none()
            && self.draft_policy.is_none();
        Ok(ResolvedModelPolicy {
            draft_policy: if adaptive {
                Some(DraftPolicy::Adaptive)
            } else {
                self.draft_policy
            },
            method,
            kv_codec: magnitude_state::kv_codec_policy(&definition.decoder, self.kv_codec)?,
            // A per-layer entry gathers host-table rows by host tokens, so
            // its steps cannot chain on device-selected tokens.
            lookahead: self.lookahead && definition.decoder.entry.per_layer.is_none(),
            exported_logits_rows: self.exported_logits_rows,
            numerical_profile: self.numerical_profile.clone(),
            weight_bound: self.weight_bound,
            record_routes: self.record_routes,
        })
    }
}

/// Unified single- or multi-device selection carried on [`ExecutionManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceSelection {
    /// Single-device execution (`P == 1`) via [`DeviceRequest`].
    Single(DeviceRequest),
    /// Explicit ordered list of devices (`P >= 1`) forming a unified mesh.
    Mesh(Vec<seismic::ExecutorSelector>),
    /// Automatic multi-device selection across all usable GPUs of `backend`
    /// (or the first usable backend when `None`).
    AutoMesh {
        backend: Option<seismic::BackendName>,
    },
}

impl Default for DeviceSelection {
    fn default() -> Self {
        Self::Single(DeviceRequest::Automatic)
    }
}

impl DeviceSelection {
    /// True iff this selection explicitly targets a single device (`P == 1`).
    pub fn is_single(&self) -> bool {
        match self {
            Self::Single(_) => true,
            Self::Mesh(selectors) => selectors.len() <= 1,
            Self::AutoMesh { .. } => false,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ExecutionManifest {
    pub package: PackageManifest,
    pub definition: ModelDefinition,
    pub model: ResolvedModelPolicy,
    pub service: ServiceLimits,
    pub path: ExecutionPath,
    pub device: DeviceRequest,
    /// Multi-device or single-device selection (`DeviceSelection::Single(device)`
    /// for `P == 1`).
    pub device_selection: DeviceSelection,
    /// The kernel cache directory the host names; `None` caches nothing.
    pub kernel_cache: Option<PathBuf>,
    /// The model store of the opened target (`Package::store`): where the
    /// measurement job reads the store's line and a streamed load prices
    /// its reads. None of a manifest no package was opened for (an
    /// assessment's, of headers), which no load is resolved from.
    pub model_store: Option<PathBuf>,
    /// The machine's page-release rate, which a load's searches price giving
    /// memory back by.
    pub release: ReleaseRate,
    /// How the model's Prepare tunes, and the budget its load reads records
    /// under: [`TuningSettings::STANDARD`] unless a diagnostic host chooses
    /// a budget or fresh tuning. A load never searches and reads stored
    /// records whether or not its Prepare searched afresh.
    pub tuning: TuningSettings,
    /// Where the Prepare and the load each append their tuning trace (JSON
    /// Lines); `None` records none.
    pub tuning_trace: Option<PathBuf>,
    /// The plan form decided once at load preview (`Whole` vs `Streamed`),
    /// stamped onto the manifest before Prepare/Load so both tune and execute
    /// the exact same form. `None` when not yet decided.
    pub plan_form: Option<magnitude_executor::PlanForm>,
    /// User-configured RAM/VRAM limits overlaid onto the worker's device catalog
    /// so service assessment, preview, and worker runtime enforcement share the
    /// exact same limits.
    #[serde(default)]
    pub memory_limits: seismic::MemoryLimits,
}

fn canonical_device_for_selection(selection: &DeviceSelection) -> Option<DeviceRequest> {
    match selection {
        DeviceSelection::Single(req) => Some(*req),
        DeviceSelection::Mesh(selectors) => {
            selectors.first().copied().map(DeviceRequest::Selector)
        }
        DeviceSelection::AutoMesh { backend } => Some(match backend {
            Some(b) => DeviceRequest::Backend(*b),
            None => DeviceRequest::Automatic,
        }),
    }
}

/// Reconcile `device` and `device_selection`, upgrading legacy direct
/// `.device = d` mutations over `Single(Automatic)` into `Single(d)` while
/// rejecting genuinely conflicting explicit pairs.
fn reconcile_device_selection(
    device: DeviceRequest,
    selection: DeviceSelection,
) -> Result<DeviceSelection, String> {
    match selection {
        DeviceSelection::Single(DeviceRequest::Automatic) => Ok(DeviceSelection::Single(device)),
        other => {
            if let Some(expected) = canonical_device_for_selection(&other) {
                if device != expected {
                    return Err(format!(
                        "manifest device `{device}` disagrees with device_selection {other:?}"
                    ));
                }
            }
            Ok(other)
        }
    }
}

impl<'de> serde::Deserialize<'de> for ExecutionManifest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::{self, IgnoredAny, MapAccess, SeqAccess, Visitor};
        use std::fmt;

        const FIELDS: &[&str] = &[
            "package",
            "definition",
            "model",
            "service",
            "path",
            "device",
            "device_selection",
            "kernel_cache",
            "model_store",
            "release",
            "tuning",
            "tuning_trace",
            "plan_form",
            "memory_limits",
        ];

        enum Field {
            Package,
            Definition,
            Model,
            Service,
            Path,
            Device,
            DeviceSelection,
            KernelCache,
            ModelStore,
            Release,
            Tuning,
            TuningTrace,
            PlanForm,
            MemoryLimits,
            Ignore,
        }

        impl<'de> serde::Deserialize<'de> for Field {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct FieldVisitor;
                impl Visitor<'_> for FieldVisitor {
                    type Value = Field;

                    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                        formatter.write_str("field identifier")
                    }

                    fn visit_str<E: de::Error>(self, value: &str) -> Result<Field, E> {
                        Ok(match value {
                            "package" => Field::Package,
                            "definition" => Field::Definition,
                            "model" => Field::Model,
                            "service" => Field::Service,
                            "path" => Field::Path,
                            "device" => Field::Device,
                            "device_selection" => Field::DeviceSelection,
                            "kernel_cache" => Field::KernelCache,
                            "model_store" => Field::ModelStore,
                            "release" => Field::Release,
                            "tuning" => Field::Tuning,
                            "tuning_trace" => Field::TuningTrace,
                            "plan_form" => Field::PlanForm,
                            "memory_limits" => Field::MemoryLimits,
                            _ => Field::Ignore,
                        })
                    }
                }
                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct ExecutionManifestVisitor;

        impl<'de> Visitor<'de> for ExecutionManifestVisitor {
            type Value = ExecutionManifest;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("struct ExecutionManifest")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<ExecutionManifest, A::Error> {
                let package = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let definition = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                let model = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(2, &self))?;
                let service = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(3, &self))?;
                let path = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(4, &self))?;
                let device = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(5, &self))?;
                let device_selection = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(6, &self))?;
                let kernel_cache = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(7, &self))?;
                let model_store = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(8, &self))?;
                let release = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(9, &self))?;
                let tuning = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(10, &self))?;
                let tuning_trace = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(11, &self))?;
                let plan_form = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(12, &self))?;
                let memory_limits = seq.next_element()?.unwrap_or_default();
                let device_selection = reconcile_device_selection(device, device_selection)
                    .map_err(de::Error::custom)?;
                Ok(ExecutionManifest {
                    package,
                    definition,
                    model,
                    service,
                    path,
                    device,
                    device_selection,
                    kernel_cache,
                    model_store,
                    release,
                    tuning,
                    tuning_trace,
                    plan_form,
                    memory_limits,
                })
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<ExecutionManifest, A::Error> {
                let mut package = None;
                let mut definition = None;
                let mut model = None;
                let mut service = None;
                let mut path = None;
                let mut device = None;
                let mut device_selection = None;
                let mut kernel_cache = None;
                let mut model_store = None;
                let mut release = None;
                let mut tuning = None;
                let mut tuning_trace = None;
                let mut plan_form = None;
                let mut memory_limits = None;

                while let Some(key) = map.next_key()? {
                    match key {
                        Field::Package => {
                            if package.is_some() {
                                return Err(de::Error::duplicate_field("package"));
                            }
                            package = Some(map.next_value()?);
                        }
                        Field::Definition => {
                            if definition.is_some() {
                                return Err(de::Error::duplicate_field("definition"));
                            }
                            definition = Some(map.next_value()?);
                        }
                        Field::Model => {
                            if model.is_some() {
                                return Err(de::Error::duplicate_field("model"));
                            }
                            model = Some(map.next_value()?);
                        }
                        Field::Service => {
                            if service.is_some() {
                                return Err(de::Error::duplicate_field("service"));
                            }
                            service = Some(map.next_value()?);
                        }
                        Field::Path => {
                            if path.is_some() {
                                return Err(de::Error::duplicate_field("path"));
                            }
                            path = Some(map.next_value()?);
                        }
                        Field::Device => {
                            if device.is_some() {
                                return Err(de::Error::duplicate_field("device"));
                            }
                            device = Some(map.next_value()?);
                        }
                        Field::DeviceSelection => {
                            if device_selection.is_some() {
                                return Err(de::Error::duplicate_field("device_selection"));
                            }
                            device_selection = Some(map.next_value()?);
                        }
                        Field::KernelCache => {
                            if kernel_cache.is_some() {
                                return Err(de::Error::duplicate_field("kernel_cache"));
                            }
                            kernel_cache = Some(map.next_value()?);
                        }
                        Field::ModelStore => {
                            if model_store.is_some() {
                                return Err(de::Error::duplicate_field("model_store"));
                            }
                            model_store = Some(map.next_value()?);
                        }
                        Field::Release => {
                            if release.is_some() {
                                return Err(de::Error::duplicate_field("release"));
                            }
                            release = Some(map.next_value()?);
                        }
                        Field::Tuning => {
                            if tuning.is_some() {
                                return Err(de::Error::duplicate_field("tuning"));
                            }
                            tuning = Some(map.next_value()?);
                        }
                        Field::TuningTrace => {
                            if tuning_trace.is_some() {
                                return Err(de::Error::duplicate_field("tuning_trace"));
                            }
                            tuning_trace = Some(map.next_value()?);
                        }
                        Field::PlanForm => {
                            if plan_form.is_some() {
                                return Err(de::Error::duplicate_field("plan_form"));
                            }
                            plan_form = Some(map.next_value()?);
                        }
                        Field::MemoryLimits => {
                            if memory_limits.is_some() {
                                return Err(de::Error::duplicate_field("memory_limits"));
                            }
                            memory_limits = Some(map.next_value()?);
                        }
                        Field::Ignore => {
                            let _: IgnoredAny = map.next_value()?;
                        }
                    }
                }

                let package = package.ok_or_else(|| de::Error::missing_field("package"))?;
                let definition =
                    definition.ok_or_else(|| de::Error::missing_field("definition"))?;
                let model = model.ok_or_else(|| de::Error::missing_field("model"))?;
                let service = service.ok_or_else(|| de::Error::missing_field("service"))?;
                let path = path.ok_or_else(|| de::Error::missing_field("path"))?;
                let device: DeviceRequest =
                    device.ok_or_else(|| de::Error::missing_field("device"))?;
                let device_selection = reconcile_device_selection(
                    device,
                    device_selection.unwrap_or(DeviceSelection::Single(device)),
                )
                .map_err(de::Error::custom)?;
                let kernel_cache = kernel_cache.unwrap_or(None);
                let model_store = model_store.unwrap_or(None);
                let release = release.ok_or_else(|| de::Error::missing_field("release"))?;
                let tuning = tuning.ok_or_else(|| de::Error::missing_field("tuning"))?;
                let tuning_trace = tuning_trace.unwrap_or(None);
                let plan_form = plan_form.unwrap_or(None);
                let memory_limits = memory_limits.unwrap_or_default();

                Ok(ExecutionManifest {
                    package,
                    definition,
                    model,
                    service,
                    path,
                    device,
                    device_selection,
                    kernel_cache,
                    model_store,
                    release,
                    tuning,
                    tuning_trace,
                    plan_form,
                    memory_limits,
                })
            }
        }

        deserializer.deserialize_struct("ExecutionManifest", FIELDS, ExecutionManifestVisitor)
    }
}

/// Device-free readiness evidence returned only after worker construction has
/// committed the complete resource plan and qualified execution pack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourcePlanSummary {
    pub domain_capacity_bytes: u64,
    /// Planned charges when every selected component is resident, not the
    /// opened device's current Seismic charge.
    pub planned_bytes: u64,
    pub immutable_bytes: u64,
    pub state_bytes: u64,
    pub scratch_bytes: u64,
    pub active_sequences: usize,
    pub in_flight_sequences: usize,
    pub retained_sequences: usize,
    pub retention_entries: usize,
    pub history_rows: usize,
}

impl ResourcePlanSummary {
    pub fn from_plan(plan: &ResourcePlan) -> Result<Self, String> {
        let bytes = plan.bytes();
        let capacity = plan.capacity();
        Ok(Self {
            domain_capacity_bytes: plan.domain_capacity_bytes(),
            planned_bytes: bytes.total()?,
            immutable_bytes: bytes
                .target_weights
                .checked_add(bytes.head_weights)
                .and_then(|total| total.checked_add(bytes.vision_weights))
                .ok_or("immutable resource summary overflow")?,
            state_bytes: bytes
                .history
                .checked_add(bytes.recurrent_banks)
                .ok_or("state resource summary overflow")?,
            scratch_bytes: bytes.scratch,
            active_sequences: capacity.live_requests,
            in_flight_sequences: capacity.live_requests,
            retained_sequences: capacity
                .checkpoints
                .checked_add(capacity.retention_entries)
                .ok_or("retained sequence summary overflow")?,
            retention_entries: capacity.retention_entries,
            history_rows: capacity.history_rows,
        })
    }
}

/// The inputs a model accepts besides text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputModalities {
    /// Images: the definition has a vision component and its family renders
    /// images in the chat template.
    pub image: bool,
}

impl InputModalities {
    pub fn of(family: &dyn ModelFamily, definition: &ModelDefinition) -> Self {
        Self {
            image: definition.vision.is_some() && family.media_placeholder(definition).is_some(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReadyInfo {
    pub package: PackageIdentity,
    /// [`magnitude_chat::TemplateInspection::fingerprint`] of the chat
    /// templates the worker read from its own opened package.
    pub template_fingerprint: String,
    /// The inputs the worker's loaded model accepts, from its own opened
    /// package's family and the definition it executes.
    pub modalities: InputModalities,
    pub model: ResolvedModelPolicy,
    pub service: ServiceLimits,
    pub resources: ResourcePlanSummary,
    pub path: ExecutionPath,
    /// The device the worker resolved and opened (rank 0 for multi-device loads).
    pub device: seismic::ExecutorSelector,
    /// All active execution devices in rank order (`[device]` for single-device loads,
    /// every participating GPU for sharded multi-GPU loads).
    #[serde(default)]
    pub active_devices: Vec<seismic::ExecutorSelector>,
    /// Per-rank weight share percentages (summing to 100) for sharded multi-GPU loads;
    /// empty for single-device loads.
    #[serde(default)]
    pub split_percents: Vec<u8>,
    /// Physical interconnect used across active devices when `active_devices.len() > 1`.
    #[serde(default)]
    pub interconnect: Option<seismic::InterconnectKind>,
    /// When multiple GPUs were available to the load but the placement solver kept it on
    /// one GPU, a short user-facing explanation.
    #[serde(default)]
    pub single_gpu_reason: Option<String>,
    #[serde(default)]
    pub logprobs: bool,
    /// The backend of the opened device the native path executes on.
    pub backend: seismic::BackendName,
    /// The memory heap's standing when readiness was published.
    pub census: AllocationCensus,
}

/// The serialized form of [`KvCodec`] (a state value).
#[derive(Serialize, Deserialize)]
#[serde(remote = "KvCodec")]
enum KvCodecEncoding {
    Dense,
    AffineK8V4,
    RotatedK4V4,
}

/// A named KV policy in [`KvCodecEncoding`], or none.
fn optional_kv_codec<S: serde::Serializer>(
    codec: &Option<KvCodec>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct Named(#[serde(with = "KvCodecEncoding")] KvCodec);
    codec.map(Named).serialize(serializer)
}

impl ExecutionManifest {
    /// The model store a load's requests and prices read
    /// ([`Self::model_store`]).
    ///
    /// # Panics
    /// For a manifest no package was opened for, which no load is resolved
    /// from.
    pub fn store(&self) -> &std::path::Path {
        self.model_store.as_deref().expect("a load's manifest is resolved from its opened package")
    }

    pub fn new(
        package: PackageManifest,
        definition: ModelDefinition,
        model: ResolvedModelPolicy,
        service: ServiceLimits,
        path: ExecutionPath,
        device: DeviceRequest,
        kernel_cache: Option<PathBuf>,
        model_store: Option<PathBuf>,
        release: ReleaseRate,
    ) -> Result<Self, String> {
        let definition = model.method.executed(definition);
        definition.validate().map_err(|error| error.to_string())?;
        service.validate()?;
        if package.identity != definition.artifact_identity {
            return Err("package manifest and model definition identities differ".into());
        }
        Ok(Self {
            package,
            definition,
            model,
            service,
            path,
            device,
            device_selection: DeviceSelection::Single(device),
            kernel_cache,
            model_store,
            release,
            tuning: TuningSettings::STANDARD,
            tuning_trace: None,
            plan_form: None,
            memory_limits: seismic::MemoryLimits::default(),
        })
    }

    /// Return a copy of this manifest stamped with configured [`seismic::MemoryLimits`].
    pub fn with_memory_limits(mut self, memory_limits: seismic::MemoryLimits) -> Self {
        self.memory_limits = memory_limits;
        self
    }

    /// Return a copy of this manifest stamped with the decided [`PlanForm`].
    pub fn with_plan_form(mut self, form: magnitude_executor::PlanForm) -> Self {
        self.plan_form = Some(form);
        self
    }

    /// Return a copy of this manifest configured with `selection` (`P >= 1`).
    pub fn with_device_selection(mut self, selection: DeviceSelection) -> Self {
        if let Some(req) = canonical_device_for_selection(&selection) {
            self.device = req;
        }
        self.device_selection = selection;
        self
    }

    /// Single canonical device request resolved from `device_selection` (and
    /// preserving direct legacy `.device` mutations over an `Automatic` base).
    pub fn primary_device_request(&self) -> DeviceRequest {
        match &self.device_selection {
            DeviceSelection::Single(req) => {
                if self.device != *req && *req == DeviceRequest::Automatic {
                    self.device
                } else {
                    *req
                }
            }
            DeviceSelection::Mesh(selectors) => selectors
                .first()
                .copied()
                .map(DeviceRequest::Selector)
                .unwrap_or(self.device),
            DeviceSelection::AutoMesh { backend } => match self.device {
                DeviceRequest::Selector(_) => self.device,
                _ => backend.map_or(DeviceRequest::Automatic, DeviceRequest::Backend),
            },
        }
    }
}

fn resolve_method(
    requested: ModelMethod,
    override_width: Option<u8>,
    definition: &ModelDefinition,
) -> Result<ResolvedMethod, String> {
    let head = definition.head.as_ref();
    let use_draft = match requested {
        ModelMethod::Auto => definition.draft.is_some(),
        ModelMethod::DFlash
        | ModelMethod::DSpark
        | ModelMethod::DFlash2
        | ModelMethod::LiLiCorr => true,
        ModelMethod::Plain | ModelMethod::Mtp => false,
    };
    if use_draft {
        let draft = definition
            .draft
            .as_ref()
            .ok_or("a separate-draft method was requested but the package has no draft")?;
        let variant = draft.method.variant();
        if let Some(requested) = requested.draft_variant() {
            if requested != variant {
                return Err(format!(
                    "{requested} was requested but the package's draft is {variant}"
                ));
            }
        }
        let bound = magnitude_executor::draft_proposals(draft);
        let proposals = match override_width {
            Some(0) => return Err("mtp_proposals must be positive".into()),
            Some(width) if width > bound => {
                return Err(format!(
                    "the draft proposes at most {bound} tokens per round"
                ));
            }
            Some(width) => width,
            // Unless a width is asked for, a separate draft's rounds choose
            // theirs among all its block holds (`ModelPolicy::resolve`).
            None => bound,
        };
        return Ok(ResolvedMethod::DFlash { proposals });
    }
    let use_mtp = match requested {
        // A head this executor does not run leaves the model plain, as
        // assessment reports by rejecting that head as the drafter.
        ModelMethod::Auto => magnitude_executor::head_admitted(definition),
        ModelMethod::Plain
        | ModelMethod::DFlash
        | ModelMethod::DSpark
        | ModelMethod::DFlash2
        | ModelMethod::LiLiCorr => false,
        ModelMethod::Mtp => true,
    };
    if !use_mtp {
        if override_width.is_some() {
            return Err("mtp_proposals requires the MTP method".into());
        }
        return Ok(ResolvedMethod::Plain);
    }
    let history = head
        .ok_or("MTP was requested but the artifact has no draft head")?
        .history;
    let (greedy_proposals, sampled_proposals) = match override_width {
        Some(0) => return Err("mtp_proposals must be positive".into()),
        Some(width) if width > MAX_DRAFT_PROPOSALS => {
            return Err(format!("mtp_proposals exceeds {MAX_DRAFT_PROPOSALS}"));
        }
        Some(width) => (width, width),
        // Unless a width is asked for, a head's rounds choose theirs among
        // all it chains (`ModelPolicy::resolve`).
        None => (MAX_DRAFT_PROPOSALS, MAX_DRAFT_PROPOSALS),
    };
    Ok(ResolvedMethod::Mtp {
        greedy_proposals,
        sampled_proposals,
        history,
    })
}

/// The MTP method driving a head of `history`: a head reading the target's
/// history is never primed and drafts from the anchor and the target feature
/// that selected it.
fn mtp(history: HeadHistory, artifact_identity: &str, proposals: usize) -> Result<Mtp, String> {
    match history {
        HeadHistory::Own => Mtp::new(artifact_identity, proposals),
        HeadHistory::Target => Mtp::reading_target(artifact_identity, proposals),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::host::DraftUnavailable;
    use magnitude_artifacts::PackageIdentity;
    use magnitude_family_contracts::{
        ActivationDType, ActivationFunction, Attention, AttentionGate, Block, Decoder, DenseFfn,
        EmbeddingScale, EntryForm, ExitForm, ExitNorm, FeedForwardUp, GateFunction, Head,
        HeadBlock, HeadChain, HeadComponent, HeadHistory, HeadInput, HeadNorm, HeadReadout,
        HistoryRows, HistorySource, InputNorm, MediaRowAttention, Operator, OutputForm,
        OutputProjection, ProjectedRows, QueryKeys, QueryProjection, ResidualForm, RmsNorm, Rotary,
        RowProducer, RowRounding, Sublayer, TokenDomain, ValueNorm, ValueSource,
        VocabularyProjection, WeightDescriptor,
    };

    fn weight(name: &str, shape: &[u64]) -> WeightDescriptor {
        WeightDescriptor::stored(name, shape)
    }

    fn rms(name: &str) -> RmsNorm {
        RmsNorm {
            weight: weight(name, &[2]),
            epsilon: 1e-6,
        }
    }

    /// One attention and one dense sublayer, their weights named with `p`.
    fn block(p: &str) -> Block {
        let attention = Attention {
            heads: 1,
            kv_heads: 1,
            width: 2,
            query: QueryProjection::Full(weight(&format!("{p}qg"), &[4, 2])),
            query_keys: QueryKeys::Direct,
            gate: AttentionGate::Interleaved {
                function: GateFunction::Sigmoid,
            },
            query_norm: HeadNorm::Rms(rms(&format!("{p}qn"))),
            history: vec![HistorySource::visible(HistoryRows::Own(RowProducer::Projected(
                ProjectedRows {
                    key: weight(&format!("{p}k"), &[2, 2]),
                    value: ValueSource::Projected(weight(&format!("{p}v"), &[2, 2])),
                    key_conv: None,
                    value_conv: None,
                    key_norm: HeadNorm::Rms(rms(&format!("{p}kn"))),
                    value_norm: ValueNorm::None,
                    domain: TokenDomain::Token,
                    rounding: RowRounding::None,
                },
            )))],
            rotary: Rotary::Interleaved {
                width: 2,
                base: 10_000.0,
                sections: vec![1],
                axis_pattern: vec![0],
            },
            relative_bias: None,
            log_scale: None,
            scale: 1.0 / 2f64.sqrt(),
            media_rows: MediaRowAttention::Causal,
            sinks: magnitude_family_contracts::AttentionSinks::None,
            output: OutputProjection::Full(weight(&format!("{p}o"), &[2, 2])),
        };
        let dense = DenseFfn {
            intermediate: 4,
            up: FeedForwardUp::Gated {
                activation: ActivationFunction::Silu,
                limit: None,
                gate: weight(&format!("{p}g"), &[4, 2]),
                up: weight(&format!("{p}u"), &[4, 2]),
            },
            down: weight(&format!("{p}d"), &[2, 4]),
        };
        Block {
            transition: None,
            sublayers: vec![
                Sublayer {
                    input: InputNorm::Rms(rms(&format!("{p}in"))),
                    op: Operator::Attention(Box::new(attention)),
                    post_conv: None,
                    output: OutputForm::Residual,
                },
                Sublayer {
                    input: InputNorm::Rms(rms(&format!("{p}fn"))),
                    op: Operator::DenseFfn(Box::new(dense)),
                    post_conv: None,
                    output: OutputForm::Residual,
                },
            ],
        }
    }

    fn definition(with_head: bool) -> ModelDefinition {
        let head = with_head.then(|| Head {
            blocks: vec![HeadBlock {
                residual: magnitude_family_contracts::ResidualForm::Single,
                input: HeadInput::Combine {
                    embedding_norm: rms("en"),
                    hidden_norm: rms("hn"),
                    combine: weight("combine", &[2, 4]),
                },
                blocks: vec![block("h")],
                output_norm: ExitNorm::Rms(rms("hon")),
                readout: HeadReadout::full(VocabularyProjection::Target),
                chain: HeadChain::Output,
            }],
            history: HeadHistory::Own,
            component: HeadComponent::Target,
        });
        ModelDefinition {
            family: magnitude_family_contracts::FamilyId("fixture".into()),
            artifact_identity: PackageIdentity {
                target: magnitude_artifacts::ArtifactIdentity([1; 32]),
                projector: None,
            },
            inputs: magnitude_family_contracts::InputSemantics { coordinate_axes: 1 },
            decoder: Decoder {
                activation_dtype: ActivationDType::BF16,
                hidden: 2,
                vocabulary: 8,
                context_limit: 128,
                residual: ResidualForm::Single,
                entry: EntryForm {
                    embedding: weight("embedding", &[8, 2]),
                    scale: EmbeddingScale::Unit,
                    norm: None,
                    per_layer: None,
                },
                blocks: vec![block("")],
                exit: ExitForm {
                    norm: ExitNorm::Rms(rms("on")),
                    output: weight("out", &[8, 2]),
                    softcap: None,
                    unpadded_vocabulary: None,
                },
                input_basis: None,
            },
            head,
            vision: None,
            draft: None,
        }
    }

    #[test]
    fn draft_budget_is_shared_bounded_and_opt_in() {
        let budget = DraftBudget {
            generated: 3,
            verified: 1,
        };
        for (method, model) in [
            (ModelMethod::Mtp, definition(true)),
            (
                ModelMethod::DFlash,
                with_draft(magnitude_family_contracts::DraftMethod::DFlash),
            ),
        ] {
            let policy = ModelPolicy {
                method,
                draft_policy: Some(DraftPolicy::Fixed(budget)),
                ..ModelPolicy::default()
            };
            let resolved = policy.resolve(&model).unwrap();
            assert_eq!(resolved.draft_policy, Some(DraftPolicy::Fixed(budget)));
            let adaptive = ModelPolicy {
                draft_policy: Some(DraftPolicy::Adaptive),
                ..policy.clone()
            }
            .resolve(&model)
            .unwrap()
            .factory("test", false)
            .unwrap();
            assert!(adaptive.identity().ends_with(":adaptive"));
            let configured = resolved.factory("test", false).unwrap();
            let default = ModelPolicy {
                method,
                ..ModelPolicy::default()
            }
            .resolve(&model)
            .unwrap()
            .factory("test", false)
            .unwrap();
            assert_ne!(configured.identity(), default.identity());
            let encoded = serde_json::to_vec(&resolved).unwrap();
            assert_eq!(
                serde_json::from_slice::<ResolvedModelPolicy>(&encoded).unwrap(),
                resolved
            );
            let over = ModelPolicy {
                // Wider than a head chains and than this draft's block holds.
                draft_policy: Some(DraftPolicy::Fixed(DraftBudget {
                    generated: usize::from(MAX_DRAFT_PROPOSALS) + 1,
                    verified: 1,
                })),
                ..policy
            };
            assert!(over.resolve(&model).is_err());
        }
        let plain = ModelPolicy {
            method: ModelMethod::Plain,
            draft_policy: Some(DraftPolicy::Fixed(budget)),
            ..ModelPolicy::default()
        };
        assert!(plain.resolve(&definition(false)).is_err());
        assert!(
            plain
                .resolve_admitted(
                    &definition(false),
                    Some(&DraftUnavailable::Block(
                        magnitude_family_dflash::Error::MissingCausality
                    ))
                )
                .is_err()
        );
        let auto_fallback = ModelPolicy {
            method: ModelMethod::Auto,
            ..plain.clone()
        };
        assert!(
            auto_fallback
                .resolve_admitted(
                    &definition(true),
                    Some(&DraftUnavailable::Block(
                        magnitude_family_dflash::Error::MissingCausality
                    ))
                )
                .unwrap()
                .draft_policy
                .is_none()
        );
        let explicit = ModelPolicy {
            method: ModelMethod::DFlash,
            ..plain
        };
        assert!(
            explicit
                .resolve_admitted(
                    &definition(true),
                    Some(&DraftUnavailable::Block(
                        magnitude_family_dflash::Error::MissingCausality
                    ))
                )
                .is_err()
        );
    }

    #[test]
    fn unavailable_separate_draft_resolves_plain_for_auto_and_errors_for_explicit_methods() {
        let missing = DraftUnavailable::Block(magnitude_family_dflash::Error::MissingCausality);
        let malformed = DraftUnavailable::Block(magnitude_family_dflash::Error::Metadata {
            key: "dflash.attention.causal".into(),
            expected: "BOOL",
        });
        for reason in [&missing, &malformed] {
            let auto_policy = ModelPolicy {
                method: ModelMethod::Auto,
                mtp_proposals: Some(3),
                ..ModelPolicy::default()
            };
            assert_eq!(
                auto_policy
                    .resolve_admitted(&definition(true), Some(reason))
                    .unwrap()
                    .method,
                ResolvedMethod::Plain
            );
            for method in [
                ModelMethod::DFlash,
                ModelMethod::DSpark,
                ModelMethod::DFlash2,
                ModelMethod::LiLiCorr,
            ] {
                let policy = ModelPolicy {
                    method,
                    mtp_proposals: Some(3),
                    ..ModelPolicy::default()
                };
                assert!(
                    policy
                        .resolve_admitted(&definition(true), Some(reason))
                        .is_err(),
                    "explicit {method:?} must return Err when draft is unavailable"
                );
            }
        }
        let policy = ModelPolicy {
            method: ModelMethod::Mtp,
            ..ModelPolicy::default()
        };
        assert!(matches!(
            policy
                .resolve_admitted(&definition(true), Some(&missing))
                .unwrap()
                .method,
            ResolvedMethod::Mtp { .. }
        ));
    }

    #[test]
    fn unavailable_draft_leaves_a_headless_target_plain_for_mtp() {
        let unavailable = DraftUnavailable::Architecture(Some("eagle3".into()));
        for method in [ModelMethod::Auto, ModelMethod::Mtp] {
            let policy = ModelPolicy {
                method,
                ..ModelPolicy::default()
            };
            assert_eq!(
                policy
                    .resolve_admitted(&definition(false), Some(&unavailable))
                    .unwrap()
                    .method,
                ResolvedMethod::Plain
            );
        }
        // Without an unavailable draft, MTP on a headless target is an error.
        assert!(
            ModelPolicy {
                method: ModelMethod::Mtp,
                ..ModelPolicy::default()
            }
            .resolve_admitted(&definition(false), None)
            .is_err()
        );
    }

    #[test]
    fn defaults_resolve_after_artifact_inspection() {
        let plain = ModelPolicy::default().resolve(&definition(false)).unwrap();
        assert_eq!(plain.method, ResolvedMethod::Plain);
        assert_eq!(plain.kv_codec, KvCodec::AffineK8V4);

        let mtp = ModelPolicy::default().resolve(&definition(true)).unwrap();
        assert_eq!(
            mtp.method,
            ResolvedMethod::Mtp {
                greedy_proposals: MAX_DRAFT_PROPOSALS,
                sampled_proposals: MAX_DRAFT_PROPOSALS,
                history: HeadHistory::Own,
            }
        );
        assert_eq!(mtp.draft_policy, Some(DraftPolicy::Adaptive));
    }

    #[test]
    fn explicit_method_and_budget_are_strict() {
        let mut options = ModelPolicy {
            method: ModelMethod::Mtp,
            mtp_proposals: Some(2),
            ..ModelPolicy::default()
        };
        assert!(options.resolve(&definition(false)).is_err());
        assert!(options.resolve(&definition(true)).is_ok());
        options.mtp_proposals = Some(MAX_DRAFT_PROPOSALS + 1);
        assert!(options.resolve(&definition(true)).is_err());
        options.method = ModelMethod::Plain;
        assert!(options.resolve(&definition(true)).is_err());
    }

    fn with_draft(method: magnitude_family_contracts::DraftMethod) -> ModelDefinition {
        use magnitude_family_contracts::{
            BlockAttention, BlockLayout, DraftDefinition, DraftEmbedding, DraftFusion, DraftMask,
            SublayerIndex, TapPoint, TokenId,
        };
        ModelDefinition {
            draft: Some(DraftDefinition {
                method,
                convolutions: None,
                taps: vec![TapPoint::Sublayer(SublayerIndex {
                    block: 0,
                    sublayer: 0,
                })],
                fusion: DraftFusion::Linear {
                    projection: weight("fc", &[2, 2]),
                    norm: rms("enc"),
                },
                embedding: DraftEmbedding::Target,
                output: None,
                embedding_scale: 1.0,
                residual: magnitude_family_contracts::ResidualForm::Single,
                blocks: vec![block("d")],
                context_projections: None,
                block_attention: vec![BlockAttention::Bidirectional],
                output_norm: rms("don"),
                logit_softcap: None,
                block_size: 4,
                mask: DraftMask::Token(TokenId(7)),
                layout: BlockLayout::MaskSlots,
                input_basis: None,
            }),
            ..definition(true)
        }
    }

    /// Every method is named once, and the method a load serves is a
    /// separate draft's own variant's, the head's MTP, or plain.
    #[test]
    fn a_load_serves_the_method_its_definition_resolves_to() {
        use magnitude_family_contracts::DraftMethod;
        for method in ModelMethod::ALL {
            assert_eq!(ModelMethod::named(method.name()), Some(method));
        }
        assert_eq!(ModelMethod::named("speculative"), None);
        let draft = with_draft(DraftMethod::DFlash);
        let served = |method, definition: &ModelDefinition| {
            ModelPolicy {
                method,
                ..ModelPolicy::default()
            }
            .resolve(definition)
            .unwrap()
            .served_method(definition)
            .unwrap()
        };
        assert_eq!(served(ModelMethod::Auto, &draft), ModelMethod::DFlash);
        assert_eq!(served(ModelMethod::Plain, &draft), ModelMethod::Plain);
        assert_eq!(served(ModelMethod::Mtp, &definition(true)), ModelMethod::Mtp);
    }

    /// A separate-draft method names the draft's variant; the package's
    /// draft must be of it, and `auto` takes whichever the draft is.
    #[test]
    fn a_requested_draft_variant_must_be_the_packages() {
        use magnitude_family_contracts::DraftMethod;
        let draft = with_draft(DraftMethod::DFlash);
        let policy = |method| ModelPolicy {
            method,
            ..ModelPolicy::default()
        };
        for method in [ModelMethod::Auto, ModelMethod::DFlash] {
            assert_eq!(
                policy(method).resolve(&draft).unwrap().method,
                ResolvedMethod::DFlash { proposals: 3 }
            );
        }
        // Given neither a width nor a budget, a separate draft's rounds
        // choose their own; a width alone is that fixed width.
        assert_eq!(
            policy(ModelMethod::Auto)
                .resolve(&draft)
                .unwrap()
                .draft_policy,
            Some(DraftPolicy::Adaptive)
        );
        let fixed = ModelPolicy {
            mtp_proposals: Some(2),
            ..ModelPolicy::default()
        }
        .resolve(&draft)
        .unwrap();
        assert_eq!(
            (fixed.method, fixed.draft_policy),
            (ResolvedMethod::DFlash { proposals: 2 }, None)
        );
        assert_eq!(
            policy(ModelMethod::Mtp)
                .resolve(&definition(true))
                .unwrap()
                .draft_policy,
            Some(DraftPolicy::Adaptive)
        );
        for method in [
            ModelMethod::DSpark,
            ModelMethod::DFlash2,
            ModelMethod::LiLiCorr,
        ] {
            let error = policy(method).resolve(&draft).unwrap_err();
            assert!(error.contains("the package's draft is DFlash"), "{error}");
        }
        assert!(
            policy(ModelMethod::DFlash)
                .resolve(&definition(true))
                .is_err()
        );
        // Plain and MTP loads ignore the draft.
        assert_eq!(
            policy(ModelMethod::Plain).resolve(&draft).unwrap().method,
            ResolvedMethod::Plain
        );
    }

    #[test]
    fn execution_manifest_is_worker_transportable() {
        fn assert_send<T: Send>() {}
        assert_send::<ExecutionManifest>();
    }

    /// An in-memory byte stream for testing worker IPC framing.
    #[derive(Clone, Default)]
    struct TestIpcStream(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for TestIpcStream {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn round_trip_host_messages(
        messages: Vec<crate::worker::protocol::HostMessage>,
    ) -> Vec<crate::worker::protocol::HostMessage> {
        use crate::worker::protocol::{HostMessage, WorkerMessage};
        use crate::worker::transport::{FramedTransport, MessageReceiver, MessageSender, Transport};

        let stream = TestIpcStream::default();
        let (_, mut sender) =
            FramedTransport::<std::io::Empty, TestIpcStream, WorkerMessage, HostMessage>::new(
                std::io::empty(),
                stream.clone(),
            )
            .split();
        for message in messages {
            sender.send(message).unwrap();
        }
        let bytes = stream.0.lock().unwrap().clone();
        let (mut receiver, _) = FramedTransport::<_, std::io::Sink, HostMessage, WorkerMessage>::new(
            std::io::Cursor::new(bytes),
            std::io::sink(),
        )
        .split();
        let mut decoded = Vec::new();
        while let Some(message) = receiver.receive().unwrap() {
            decoded.push(message);
        }
        decoded
    }

    /// The manifest crosses to a worker process in the protocol encoding, as
    /// the `Load` the host frames for it (`FramedTransport`), and arrives
    /// unchanged, whichever of its optional parts are known: every path the
    /// host may or may not name. Postcard is positional, so a field a
    /// serializer omits when absent (`skip_serializing_if`) misreads
    /// everything after it; every field is compared, not just the encoding.
    #[test]
    fn execution_manifest_round_trips_through_the_worker_encoding() {
        use crate::worker::protocol::HostMessage;
        let path = |known: bool, name: &str| known.then(|| PathBuf::from(name));
        for known in [false, true] {
            let mut manifest = manifest_with_kernel_cache(path(known, "/cache/kernels"));
            manifest.model_store = path(known, "/models");
            manifest.tuning_trace = path(known, "/traces/tuning.jsonl");
            let case = format!("paths known {known}");
            let mut decoded_msgs = round_trip_host_messages(vec![HostMessage::Load {
                manifest: manifest.clone(),
                unprepared: magnitude_executor::UnpreparedUnits::Report,
            }]);
            assert_eq!(decoded_msgs.len(), 1, "{case}: one frame");
            let HostMessage::Load { manifest: decoded, .. } = decoded_msgs.pop().unwrap() else {
                panic!("{case}: the frame is not the Load sent");
            };
            assert_eq!(decoded.package, manifest.package, "{case}");
            assert_eq!(decoded.definition, manifest.definition, "{case}");
            assert_eq!(decoded.model, manifest.model, "{case}");
            assert_eq!(format!("{:?}", decoded.service), format!("{:?}", manifest.service), "{case}");
            assert_eq!(decoded.path, manifest.path, "{case}");
            assert_eq!(decoded.device, manifest.device, "{case}");
            assert_eq!(decoded.kernel_cache, manifest.kernel_cache, "{case}");
            assert_eq!(decoded.model_store, manifest.model_store, "{case}");
            assert_eq!(decoded.release, manifest.release, "{case}");
            assert_eq!(decoded.tuning, manifest.tuning, "{case}");
            assert_eq!(decoded.tuning_trace, manifest.tuning_trace, "{case}");
        }
    }

    /// A fixture manifest whose host named `kernel_cache`.
    pub(crate) fn manifest_with_kernel_cache(kernel_cache: Option<PathBuf>) -> ExecutionManifest {
        use magnitude_artifacts::{
            ComponentFile, ComponentManifest,
            gguf::{Encoding, TensorDescriptor},
        };
        let definition = definition(true);
        let package = PackageManifest {
            identity: definition.artifact_identity,
            target: ComponentManifest {
                files: vec![ComponentFile {
                    path: PathBuf::from("/models/fixture.gguf"),
                    size: 4096,
                }],
                identity: definition.artifact_identity.target,
                tensors: vec![TensorDescriptor {
                    name: "embedding".into(),
                    shape: vec![8, 2],
                    encoding: Encoding::F32,
                    offset: 0,
                    nbytes: 64,
                }],
            },
            projector: None,
            draft: None,
        };
        let model = ModelPolicy::default().resolve(&definition).unwrap();
        ExecutionManifest::new(
            package,
            definition,
            model,
            standard_service_limits(),
            ExecutionPath::Native,
            "metal:00000001000004a5".parse().unwrap(),
            kernel_cache,
            Some(PathBuf::from("/models")),
            ReleaseRate::of_machine(None),
        )
        .unwrap()
    }

    #[test]
    fn capped_to_execution_method_aligns_dflash_mtp_and_plain() {
        use magnitude_executor::{DraftWidths, PlannedMethod};
        let base = ResolvedModelPolicy {
            draft_policy: Some(DraftPolicy::Fixed(DraftBudget {
                generated: 15,
                verified: 15,
            })),
            method: ResolvedMethod::DFlash { proposals: 15 },
            kv_codec: KvCodec::Dense,
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound: None,
            record_routes: false,
        };
        let stepped = base.capped_to_execution_method(PlannedMethod::DFlash {
            proposals: 7,
            widths: DraftWidths::Adaptive,
        });
        assert_eq!(stepped.method, ResolvedMethod::DFlash { proposals: 7 });
        assert_eq!(
            stepped.draft_policy,
            Some(DraftPolicy::Fixed(DraftBudget {
                generated: 7,
                verified: 7,
            }))
        );
        assert!(stepped.factory("test-artifact", false).is_ok());

        let mtp_fronting = ResolvedModelPolicy {
            draft_policy: Some(DraftPolicy::Fixed(DraftBudget {
                generated: 0,
                verified: 0,
            })),
            method: ResolvedMethod::Mtp {
                greedy_proposals: 1,
                sampled_proposals: 1,
                history: HeadHistory::Own,
            },
            ..base.clone()
        };
        let kept = mtp_fronting.capped_to_execution_method(PlannedMethod::Mtp {
            greedy_proposals: 1,
            sampled_proposals: 1,
            widths: DraftWidths::Fixed(0),
        });
        assert_eq!(kept.method, mtp_fronting.method);
        assert_eq!(kept.draft_policy, mtp_fronting.draft_policy);
        assert!(kept.factory("test-artifact", true).is_ok());

        let plain = base.capped_to_execution_method(PlannedMethod::Plain);
        assert_eq!(plain.method, ResolvedMethod::Plain);
        assert!(plain.factory("test-artifact", false).is_ok());
    }

    #[test]
    fn legacy_execution_manifest_json_derives_device_selection_and_rejects_mismatch() {
        let selector: seismic::ExecutorSelector = "cuda:00112233-4455-6677-8899-aabbccddeeff"
            .parse()
            .unwrap();
        let other_selector: seismic::ExecutorSelector =
            "cuda:ffeeddcc-bbaa-9988-7766-554433221100"
                .parse()
                .unwrap();
        let base = manifest_with_kernel_cache(None)
            .with_device_selection(DeviceSelection::Single(DeviceRequest::Selector(selector)));
        let mut json_val = serde_json::to_value(&base).unwrap();
        let obj = json_val.as_object_mut().unwrap();
        obj.remove("device_selection");
        obj.remove("plan_form");

        let decoded: ExecutionManifest = serde_json::from_value(json_val.clone()).unwrap();
        assert_eq!(decoded.device, DeviceRequest::Selector(selector));
        assert_eq!(
            decoded.device_selection,
            DeviceSelection::Single(DeviceRequest::Selector(selector))
        );
        assert_eq!(decoded.plan_form, None);

        // Valid legacy P = 1 JSON omitting all Option<_> fields and `device_selection`
        // must deserialize cleanly with every omitted Option as `None`.
        let mut minimal_p1 = json_val.clone();
        let minimal_obj = minimal_p1.as_object_mut().unwrap();
        minimal_obj.remove("kernel_cache");
        minimal_obj.remove("model_store");
        minimal_obj.remove("tuning_trace");
        let decoded_minimal: ExecutionManifest = serde_json::from_value(minimal_p1).unwrap();
        assert_eq!(decoded_minimal.device, DeviceRequest::Selector(selector));
        assert_eq!(
            decoded_minimal.device_selection,
            DeviceSelection::Single(DeviceRequest::Selector(selector))
        );
        assert_eq!(decoded_minimal.kernel_cache, None);
        assert_eq!(decoded_minimal.model_store, None);
        assert_eq!(decoded_minimal.tuning_trace, None);
        assert_eq!(decoded_minimal.plan_form, None);

        // Inconsistent explicit device vs device_selection must be rejected.
        let mut mismatch_single = json_val.clone();
        mismatch_single["device_selection"] = serde_json::to_value(DeviceSelection::Single(
            DeviceRequest::Selector(other_selector),
        ))
        .unwrap();
        let err = serde_json::from_value::<ExecutionManifest>(mismatch_single)
            .expect_err("conflicting explicit Single(Selector(B)) must be rejected");
        assert!(err.to_string().contains("disagrees"), "unexpected err: {err}");

        let mut mismatch_auto_vs_explicit = json_val.clone();
        mismatch_auto_vs_explicit["device"] =
            serde_json::to_value(DeviceRequest::Automatic).unwrap();
        mismatch_auto_vs_explicit["device_selection"] =
            serde_json::to_value(DeviceSelection::Single(DeviceRequest::Selector(selector)))
                .unwrap();
        assert!(
            serde_json::from_value::<ExecutionManifest>(mismatch_auto_vs_explicit).is_err(),
            "conflicting Automatic device vs Single(Selector) must be rejected"
        );

        let mut mismatch_mesh = json_val.clone();
        mismatch_mesh["device_selection"] = serde_json::to_value(DeviceSelection::Mesh(vec![
            seismic::ExecutorSelector::HostCpu,
            selector,
        ]))
        .unwrap();
        assert!(
            serde_json::from_value::<ExecutionManifest>(mismatch_mesh).is_err(),
            "mismatched Mesh primary device must be rejected"
        );

        let mut mismatch_automesh = json_val;
        mismatch_automesh["device_selection"] = serde_json::to_value(DeviceSelection::AutoMesh {
            backend: Some(seismic::BackendName::Cuda),
        })
        .unwrap();
        assert!(
            serde_json::from_value::<ExecutionManifest>(mismatch_automesh).is_err(),
            "mismatched AutoMesh backend vs device must be rejected"
        );

        // Consistent Mesh & AutoMesh manifests round-trip through JSON and postcard.
        let mesh_manifest = base
            .clone()
            .with_device_selection(DeviceSelection::Mesh(vec![
                selector,
                seismic::ExecutorSelector::HostCpu,
            ]));
        let mesh_json = serde_json::to_string(&mesh_manifest).unwrap();
        let mesh_rt: ExecutionManifest = serde_json::from_str(&mesh_json).unwrap();
        assert_eq!(mesh_rt.device, DeviceRequest::Selector(selector));
        assert_eq!(mesh_rt.device_selection, mesh_manifest.device_selection);

        let auto_manifest = base.with_device_selection(DeviceSelection::AutoMesh {
            backend: Some(seismic::BackendName::Cuda),
        });
        let auto_json = serde_json::to_string(&auto_manifest).unwrap();
        let auto_rt: ExecutionManifest = serde_json::from_str(&auto_json).unwrap();
        assert_eq!(
            auto_rt.device,
            DeviceRequest::Backend(seismic::BackendName::Cuda)
        );
        assert_eq!(auto_rt.device_selection, auto_manifest.device_selection);
    }

    #[test]
    fn legacy_direct_device_mutation_over_single_automatic_round_trips_ipc_and_json() {
        use crate::worker::protocol::HostMessage;

        let selector: seismic::ExecutorSelector = "cuda:00112233-4455-6677-8899-aabbccddeeff"
            .parse()
            .unwrap();
        let mut manifest = manifest_with_kernel_cache(None)
            .with_device_selection(DeviceSelection::Single(DeviceRequest::Automatic));
        // Direct legacy `.device = Selector(X)` mutation without updating `device_selection`.
        manifest.device = DeviceRequest::Selector(selector);
        assert_eq!(
            manifest.primary_device_request(),
            DeviceRequest::Selector(selector)
        );

        // JSON round-trip normalizes `device_selection` to `Single(Selector(X))`.
        let json = serde_json::to_string(&manifest).unwrap();
        let json_decoded: ExecutionManifest = serde_json::from_str(&json).unwrap();
        assert_eq!(json_decoded.device, DeviceRequest::Selector(selector));
        assert_eq!(
            json_decoded.device_selection,
            DeviceSelection::Single(DeviceRequest::Selector(selector))
        );
        assert_eq!(
            json_decoded.primary_device_request(),
            DeviceRequest::Selector(selector)
        );

        // Worker IPC (`postcard` via `FramedTransport`) round-trips `Load` and `Prepare`.
        let decoded = round_trip_host_messages(vec![
            HostMessage::Load {
                manifest: manifest.clone(),
                unprepared: magnitude_executor::UnpreparedUnits::Report,
            },
            HostMessage::Prepare { manifest },
        ]);
        assert_eq!(decoded.len(), 2);
        let HostMessage::Load {
            manifest: ipc_load, ..
        } = &decoded[0]
        else {
            panic!("expected HostMessage::Load");
        };
        assert_eq!(ipc_load.device, DeviceRequest::Selector(selector));
        assert_eq!(
            ipc_load.device_selection,
            DeviceSelection::Single(DeviceRequest::Selector(selector))
        );

        let HostMessage::Prepare {
            manifest: ipc_prepare,
        } = &decoded[1]
        else {
            panic!("expected HostMessage::Prepare");
        };
        assert_eq!(ipc_prepare.device, DeviceRequest::Selector(selector));
        assert_eq!(
            ipc_prepare.device_selection,
            DeviceSelection::Single(DeviceRequest::Selector(selector))
        );
    }
}
