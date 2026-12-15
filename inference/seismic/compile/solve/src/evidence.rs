//! Monotone scoped evidence store owned by `seismic-solve`.
//!
//! Enforces Theorem M1f evidence discipline:
//! - Observations are keyed by exact [`EvidenceScope`] / [`LoweringScopeKey`]
//!   and NEVER cross targets, compiler options, device legality hashes, driver
//!   epochs, or unproved parameter subdomains.
//! - [`EvidenceStore::epoch`] increments strictly when a genuinely new
//!   observation settles a previously unsettled fact (guaranteeing well-founded
//!   termination and exact cache invalidation).
//! - Coupled refusals (`DriverObservation::Refused { coupled_tuple: Some(key), .. }`)
//!   forbid ONLY the demonstrated coupled combination without cross-contaminating
//!   sibling combinations on the same axes.
//! - Compiler-proof contradictions (a subsequent observation contradicting a
//!   previously verified geometry or settled resource report on the same scope)
//!   panic as hard invariant violations (EP3).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use seismic_schedule::identity::{
    legal_param_domains_intersect, CodeFamilyKey, EvidenceScope,
};
use seismic_schedule::planner::FormedKernelResources;
use seismic_schedule::planning::family::{LegalParamDomain, ParamBinding};

use crate::space::{subtract_domain, ChoiceCoord, CoupledRefusalKey};
use crate::template::TemplateId;

/// Compiler-verified concrete launch geometry for one lowered seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VerifiedGeometry {
    pub block_threads: u32,
    pub dynamic_shared_bytes: u32,
    pub launch_count: u32,
}

/// Scoped key for lowering observations — never crosses templates, topologies,
/// groups, code families, targets, or compiler options.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LoweringScopeKey {
    pub template_id: TemplateId,
    pub topology: u32,
    pub group: usize,
    pub code_family: CodeFamilyKey,
    pub target_hash: [u8; 32],
    pub options_hash: [u8; 32],
}

/// Scoped observation emitted by runtime lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoweringObservation {
    /// Proves lowering for one concrete seed coordinate ONLY (never certifies
    /// unproved sibling split counts without an explicit `ParametricProved`).
    SeedVerified {
        coord: ChoiceCoord,
        code_family: CodeFamilyKey,
        verified_geometry: VerifiedGeometry,
    },
    /// Proves parametric geometry/barrier laws across an explicit
    /// [`LegalParamDomain`] (leaving any complement subdomain live/unproved).
    ParametricProved {
        family_idx: u32,
        domain: LegalParamDomain,
    },
    /// Proves infeasibility on an exact [`EvidenceScope`].
    Infeasible {
        scope: EvidenceScope,
        reason: String,
    },
}

/// Scoped observation emitted by live driver formation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum DriverObservation {
    /// Loaded function and block residency reports valid across `scope`,
    /// one entry per physical launch in the code family (e.g. `[single]` for
    /// 1-launch kernels or `[partial, merge]` for 2-launch parametric families).
    Formed {
        launches: Arc<[FormedKernelResources]>,
    },
    /// Driver refusal:
    /// - `coupled_tuple: None` refuses the family across `scope.proved_domain`.
    /// - `coupled_tuple: Some(key)` refuses ONLY the coupled combination `key`,
    ///   leaving all other tuples on the same axes live!
    Refused {
        scope: EvidenceScope,
        reason: String,
        coupled_tuple: Option<CoupledRefusalKey>,
    },
}

impl DriverObservation {
    /// Construct a single-launch `Formed` observation.
    pub fn formed_single(res: FormedKernelResources) -> Self {
        Self::Formed {
            launches: Arc::from([res]),
        }
    }

    /// Construct a multi-launch `Formed` observation (e.g. `[partial, merge]`).
    ///
    /// # Panics
    /// Panics if `launches` is empty.
    pub fn formed_multi(launches: impl Into<Arc<[FormedKernelResources]>>) -> Self {
        let launches: Arc<[FormedKernelResources]> = launches.into();
        assert!(
            !launches.is_empty(),
            "DriverObservation::formed_multi requires at least one FormedKernelResources entry"
        );
        Self::Formed { launches }
    }

    /// First launch's [`FormedKernelResources`], if this observation is `Formed`.
    #[inline]
    pub fn first_launch(&self) -> Option<FormedKernelResources> {
        match self {
            Self::Formed { launches } => launches.first().copied(),
            Self::Refused { .. } => None,
        }
    }

    /// Launch `idx`'s [`FormedKernelResources`], if this observation is `Formed`
    /// and `idx < launches.len()`.
    #[inline]
    pub fn launch(&self, idx: usize) -> Option<FormedKernelResources> {
        match self {
            Self::Formed { launches } => launches.get(idx).copied(),
            Self::Refused { .. } => None,
        }
    }

    /// All per-launch [`FormedKernelResources`] reports, if this observation is `Formed`.
    #[inline]
    pub fn launches(&self) -> Option<&[FormedKernelResources]> {
        match self {
            Self::Formed { launches } => Some(launches.as_ref()),
            Self::Refused { .. } => None,
        }
    }
}

/// Concrete seed witness requested by `seismic-solve` to acquire a genuinely
/// new, currently-unsettled driver or lowering fact.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FormationRequest {
    pub scope: EvidenceScope,
    pub template_id: TemplateId,
    pub seed_coord: ChoiceCoord,
}

/// Immutable target/options/device/driver-epoch environment bounding all
/// evidence lookups in a query.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EvidenceEnvironment {
    pub target_hash: [u8; 32],
    pub options_hash: [u8; 32],
    pub device_legality_hash: [u8; 32],
    pub driver_epoch: u64,
}

impl EvidenceEnvironment {
    /// Extract the environment component of an [`EvidenceScope`].
    #[inline]
    pub fn from_scope(scope: &EvidenceScope) -> Self {
        Self {
            target_hash: scope.target_hash,
            options_hash: scope.options_hash,
            device_legality_hash: scope.device_legality_hash,
            driver_epoch: scope.driver_epoch,
        }
    }

    /// Build an exact [`EvidenceScope`] for `(code_family, proved_domain)` under
    /// this environment.
    pub fn scope_for(
        &self,
        code_family: CodeFamilyKey,
        proved_domain: LegalParamDomain,
    ) -> EvidenceScope {
        EvidenceScope {
            code_family,
            target_hash: self.target_hash,
            options_hash: self.options_hash,
            device_legality_hash: self.device_legality_hash,
            driver_epoch: self.driver_epoch,
            proved_domain,
        }
    }

    /// True iff `scope` matches this environment's target, compiler options,
    /// device legality, and driver epoch.
    #[inline]
    pub fn matches_scope(&self, scope: &EvidenceScope) -> bool {
        scope.target_hash == self.target_hash
            && scope.options_hash == self.options_hash
            && scope.device_legality_hash == self.device_legality_hash
            && scope.driver_epoch == self.driver_epoch
    }
}

static NEXT_EVIDENCE_STORE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_evidence_store_id() -> u64 {
    NEXT_EVIDENCE_STORE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Compact cache-key token capturing the exact store identity, monotone
/// evidence snapshot, and environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EvidenceEpochKey {
    pub store_id: u64,
    pub epoch: u64,
    pub env: EvidenceEnvironment,
}

/// Monotone evidence store owned exclusively by `seismic-solve`.
#[derive(Debug)]
pub struct EvidenceStore {
    store_id: u64,
    lowering: HashMap<LoweringScopeKey, Vec<LoweringObservation>>,
    driver: HashMap<EvidenceScope, DriverObservation>,
    /// Index from `(code_family, target, options, device, driver_epoch)` to
    /// scopes recorded in `self.driver`, kept in deterministic canonical order
    /// for order-independent lookup.
    driver_index: HashMap<(CodeFamilyKey, EvidenceEnvironment), Vec<EvidenceScope>>,
    /// Scoped coupled refusals keyed strictly by [`EvidenceEnvironment`]:
    /// forbids ONLY the demonstrated failing combination within its own
    /// target/options/device/driver_epoch environment, leaving all sibling
    /// combinations and other environments completely unaffected.
    coupled_refusals: HashMap<EvidenceEnvironment, HashSet<CoupledRefusalKey>>,
    /// Strictly incremented ONLY when a genuinely new observation settles a
    /// previously unsettled fact.
    epoch: u64,
}

impl Default for EvidenceStore {
    fn default() -> Self {
        Self {
            store_id: next_evidence_store_id(),
            lowering: HashMap::new(),
            driver: HashMap::new(),
            driver_index: HashMap::new(),
            coupled_refusals: HashMap::new(),
            epoch: 0,
        }
    }
}

impl Clone for EvidenceStore {
    fn clone(&self) -> Self {
        Self {
            store_id: next_evidence_store_id(),
            lowering: self.lowering.clone(),
            driver: self.driver.clone(),
            driver_index: self.driver_index.clone(),
            coupled_refusals: self.coupled_refusals.clone(),
            epoch: self.epoch,
        }
    }
}

impl EvidenceStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Unique identity of this store instance (distinct across `new`, `default`,
    /// and `clone` so cache entries can never alias across independent stores).
    #[inline]
    pub fn store_id(&self) -> u64 {
        self.store_id
    }

    /// Monotone evidence epoch (incremented strictly on genuinely new facts).
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Cache-key token for the current snapshot under `env`.
    #[inline]
    pub fn epoch_key(&self, env: EvidenceEnvironment) -> EvidenceEpochKey {
        EvidenceEpochKey {
            store_id: self.store_id,
            epoch: self.epoch,
            env,
        }
    }

    /// Record a scoped [`LoweringObservation`].
    ///
    /// Returns `true` iff this observation settled a genuinely new fact (and
    /// incremented [`Self::epoch`]).
    ///
    /// # Panics
    /// Panics if a `SeedVerified` observation contradicts a previously recorded
    /// `VerifiedGeometry` for the same `(key, coord, code_family)` (EP3 hard
    /// compiler-proof contradiction).
    pub fn record_lowering(
        &mut self,
        key: LoweringScopeKey,
        observation: LoweringObservation,
    ) -> bool {
        let bucket = self.lowering.entry(key).or_default();
        if let LoweringObservation::SeedVerified {
            ref coord,
            code_family,
            verified_geometry,
        } = observation
        {
            for existing in bucket.iter() {
                if let LoweringObservation::SeedVerified {
                    coord: ex_coord,
                    code_family: ex_cf,
                    verified_geometry: ex_geom,
                } = existing
                {
                    if ex_coord == coord && *ex_cf == code_family {
                        assert_eq!(
                            *ex_geom, verified_geometry,
                            "compiler-proof contradiction: SeedVerified geometry mismatch ({ex_geom:?} vs {verified_geometry:?})"
                        );
                        return false;
                    }
                }
            }
        }
        if bucket.contains(&observation) {
            return false;
        }
        bucket.push(observation);
        self.epoch += 1;
        true
    }

    /// Record a scoped [`DriverObservation`].
    ///
    /// - `DriverObservation::Refused { coupled_tuple: Some(refusal), .. }`
    ///   records ONLY `refusal` in `coupled_refusals` scoped to `scope`'s
    ///   [`EvidenceEnvironment`] (never poisoning the underlying family for
    ///   unrelated off-diagonal tuples or leaking across environments!).
    /// - `DriverObservation::Formed { launches }` and uncoupled
    ///   `Refused { coupled_tuple: None, .. }` record family-level facts scoped
    ///   strictly to `scope`, enforcing order & subdivision invariance across
    ///   all intersecting domains on `(code_family, env)`.
    ///
    /// Returns `true` iff a genuinely new fact was settled (and incremented
    /// [`Self::epoch`]).
    ///
    /// # Panics
    /// Panics if a `Formed` observation has zero launches, or if a new
    /// family-level `DriverObservation` contradicts ANY already-recorded
    /// observation on an intersecting [`LegalParamDomain`] for the same
    /// `(code_family, env)` (`Formed(r1) != Formed(r2)` or `Formed` vs
    /// `Refused`) (EP3).
    pub fn record_driver(
        &mut self,
        scope: EvidenceScope,
        observation: DriverObservation,
    ) -> bool {
        let env = EvidenceEnvironment::from_scope(&scope);
        match &observation {
            DriverObservation::Refused {
                coupled_tuple: Some(key),
                ..
            } => {
                if self
                    .coupled_refusals
                    .entry(env)
                    .or_default()
                    .insert(key.clone())
                {
                    self.epoch += 1;
                    true
                } else {
                    false
                }
            }
            DriverObservation::Formed { launches } => {
                assert!(
                    !launches.is_empty(),
                    "DriverObservation::Formed requires at least one FormedKernelResources entry"
                );
                self.record_family_driver(env, scope, observation)
            }
            DriverObservation::Refused {
                coupled_tuple: None,
                ..
            } => self.record_family_driver(env, scope, observation),
        }
    }

    fn record_family_driver(
        &mut self,
        env: EvidenceEnvironment,
        scope: EvidenceScope,
        observation: DriverObservation,
    ) -> bool {
        if scope.proved_domain.is_empty() {
            return false;
        }

        // Check ALL existing observations on `(code_family, env)` whose
        // `proved_domain` intersects `scope.proved_domain` for contradictions,
        // and simultaneously track whether any subset of `scope.proved_domain`
        // is genuinely newly settled.
        let mut uncovered = vec![scope.proved_domain.clone()];
        if let Some(existing_scopes) = self.driver_index.get(&(scope.code_family, env)) {
            for ex_scope in existing_scopes {
                if !legal_param_domains_intersect(&ex_scope.proved_domain, &scope.proved_domain) {
                    continue;
                }
                let ex_obs = self
                    .driver
                    .get(ex_scope)
                    .expect("driver_index scope must exist in driver map");
                match (ex_obs, &observation) {
                    (
                        DriverObservation::Formed { launches: l1 },
                        DriverObservation::Formed { launches: l2 },
                    ) => {
                        assert_eq!(
                            l1, l2,
                            "contradictory DriverObservation::Formed on intersecting domains ({:?} vs {:?})",
                            ex_scope.proved_domain, scope.proved_domain
                        );
                    }
                    (
                        DriverObservation::Refused {
                            coupled_tuple: None,
                            ..
                        },
                        DriverObservation::Refused {
                            coupled_tuple: None,
                            ..
                        },
                    ) => {}
                    (DriverObservation::Formed { .. }, DriverObservation::Refused { .. })
                    | (DriverObservation::Refused { .. }, DriverObservation::Formed { .. }) => {
                        panic!(
                            "contradictory DriverObservation (Formed vs Refused) on intersecting domains ({:?} vs {:?})",
                            ex_scope.proved_domain, scope.proved_domain
                        );
                    }
                    _ => unreachable!("coupled refusals are never stored in driver_index"),
                }

                if !uncovered.is_empty() {
                    let mut next_uncovered = Vec::with_capacity(uncovered.len());
                    for piece in uncovered {
                        next_uncovered.extend(subtract_domain(&piece, &ex_scope.proved_domain));
                    }
                    uncovered = next_uncovered;
                }
            }
        }

        if uncovered.is_empty() {
            return false;
        }

        let index_entry = self.driver_index.entry((scope.code_family, env)).or_default();
        index_entry.push(scope.clone());
        index_entry.sort_by(|a, b| cmp_domains(&a.proved_domain, &b.proved_domain));
        self.driver.insert(scope, observation);
        self.epoch += 1;
        true
    }

    /// Record a standalone [`CoupledRefusalKey`] scoped to `env`. Returns `true` iff new.
    pub fn record_coupled_refusal(
        &mut self,
        env: EvidenceEnvironment,
        key: CoupledRefusalKey,
    ) -> bool {
        if self.coupled_refusals.entry(env).or_default().insert(key) {
            self.epoch += 1;
            true
        } else {
            false
        }
    }

    /// All recorded family-level `(scope, observation)` entries for `(env, code_family)`,
    /// enabling O(1) hoisted lookup outside parametric `S` streaming loops.
    pub fn driver_entries_for(
        &self,
        env: &EvidenceEnvironment,
        code_family: CodeFamilyKey,
    ) -> Vec<(&EvidenceScope, &DriverObservation)> {
        let Some(scopes) = self.driver_index.get(&(code_family, *env)) else {
            return Vec::new();
        };
        scopes
            .iter()
            .filter_map(|s| self.driver.get(s).map(|obs| (s, obs)))
            .collect()
    }

    /// True iff any lowering `Infeasible` observation exists for `(env, code_family)`.
    pub fn has_lowering_infeasible_for(
        &self,
        env: &EvidenceEnvironment,
        code_family: CodeFamilyKey,
    ) -> bool {
        self.lowering.values().any(|observations| {
            observations.iter().any(|obs| {
                matches!(
                    obs,
                    LoweringObservation::Infeasible { scope, .. }
                        if scope.code_family == code_family && env.matches_scope(scope)
                )
            })
        })
    }

    /// Lookup a family-level [`DriverObservation`] covering `(env, code_family, param)`.
    ///
    /// Strictly order- and subdivision-independent across intervals, overlapping
    /// subsets, and points, and guarantees NEVER crossing targets, compiler
    /// options, devices, driver epochs, or unproved parameter subdomains.
    pub fn driver_for(
        &self,
        env: &EvidenceEnvironment,
        code_family: CodeFamilyKey,
        param: ParamBinding,
    ) -> Option<&DriverObservation> {
        let scopes = self.driver_index.get(&(code_family, *env))?;
        let mut best: Option<(&EvidenceScope, &DriverObservation)> = None;
        for scope in scopes {
            if !scope.covers_param(param) {
                continue;
            }
            let Some(obs) = self.driver.get(scope) else {
                continue;
            };
            match obs {
                // By contradiction-free invariant, all intersecting `Formed`
                // observations carry identical `launches`, so any covering
                // `Formed` observation is order- and subdivision-invariant.
                DriverObservation::Formed { .. } => return Some(obs),
                DriverObservation::Refused { reason, .. } => {
                    let take = match best {
                        None => true,
                        Some((best_scope, DriverObservation::Refused { reason: best_reason, .. })) => {
                            reason
                                .as_str()
                                .cmp(best_reason.as_str())
                                .then_with(|| cmp_domains(&scope.proved_domain, &best_scope.proved_domain))
                                == std::cmp::Ordering::Less
                        }
                        Some((_, DriverObservation::Formed { .. })) => false,
                    };
                    if take {
                        best = Some((scope, obs));
                    }
                }
            }
        }
        best.map(|(_, obs)| obs)
    }

    /// Return all per-launch loaded [`FormedKernelResources`] iff
    /// `(env, code_family, param)` is driver-proved `Formed`.
    pub fn formed_launches(
        &self,
        env: &EvidenceEnvironment,
        code_family: CodeFamilyKey,
        param: ParamBinding,
    ) -> Option<&[FormedKernelResources]> {
        match self.driver_for(env, code_family, param) {
            Some(DriverObservation::Formed { launches }) => Some(launches.as_ref()),
            _ => None,
        }
    }

    /// Return the first launch's loaded [`FormedKernelResources`] iff
    /// `(env, code_family, param)` is driver-proved `Formed`.
    pub fn formed_resources(
        &self,
        env: &EvidenceEnvironment,
        code_family: CodeFamilyKey,
        param: ParamBinding,
    ) -> Option<FormedKernelResources> {
        self.formed_launches(env, code_family, param)
            .and_then(|launches| launches.first().copied())
    }

    /// True iff `(env, code_family, param)` has a family-level uncoupled driver
    /// refusal (`Refused { coupled_tuple: None, .. }`) or lowering `Infeasible`.
    pub fn is_family_refused(
        &self,
        env: &EvidenceEnvironment,
        code_family: CodeFamilyKey,
        param: ParamBinding,
    ) -> Option<&str> {
        if let Some(DriverObservation::Refused {
            reason,
            coupled_tuple: None,
            ..
        }) = self.driver_for(env, code_family, param)
        {
            return Some(reason.as_str());
        }
        for observations in self.lowering.values() {
            for obs in observations {
                if let LoweringObservation::Infeasible { scope, reason } = obs {
                    if scope.code_family == code_family
                        && env.matches_scope(scope)
                        && scope.covers_param(param)
                    {
                        return Some(reason.as_str());
                    }
                }
            }
        }
        None
    }

    /// True iff `(env, code_family, param)` has a settled family-level driver
    /// fact (`Formed` or uncoupled `Refused`).
    #[inline]
    pub fn is_driver_settled(
        &self,
        env: &EvidenceEnvironment,
        code_family: CodeFamilyKey,
        param: ParamBinding,
    ) -> bool {
        self.driver_for(env, code_family, param).is_some()
    }

    /// True iff `(key, coord, param)` is covered by either a `SeedVerified`
    /// observation for `coord` or a `ParametricProved` observation covering `param`.
    pub fn is_lowering_proved(
        &self,
        key: &LoweringScopeKey,
        coord: &ChoiceCoord,
        family_idx: u32,
        param: ParamBinding,
    ) -> bool {
        let Some(observations) = self.lowering.get(key) else {
            return false;
        };
        observations.iter().any(|obs| match obs {
            LoweringObservation::SeedVerified {
                coord: verified_coord,
                code_family,
                ..
            } => verified_coord == coord && *code_family == key.code_family,
            LoweringObservation::ParametricProved {
                family_idx: proved_fi,
                domain,
            } => *proved_fi == family_idx && domain.contains_binding(param),
            LoweringObservation::Infeasible { .. } => false,
        })
    }

    /// True iff any recorded [`CoupledRefusalKey`] under `env` forbids `(template_id, coord)`.
    pub fn is_coupled_refused(
        &self,
        env: &EvidenceEnvironment,
        template_id: TemplateId,
        coord: &ChoiceCoord,
    ) -> bool {
        self.coupled_refusals
            .get(env)
            .is_some_and(|set| set.iter().any(|r| r.matches(template_id, coord)))
    }

    /// All recorded [`CoupledRefusalKey`]s scoped to `(env, template_id)`.
    pub fn coupled_refusals_for(
        &self,
        env: &EvidenceEnvironment,
        template_id: TemplateId,
    ) -> Vec<&CoupledRefusalKey> {
        self.coupled_refusals
            .get(env)
            .map(|set| {
                set.iter()
                    .filter(|r| r.template_id == template_id)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// All recorded [`CoupledRefusalKey`]s scoped to `env`.
    pub fn all_coupled_refusals(
        &self,
        env: &EvidenceEnvironment,
    ) -> impl Iterator<Item = &CoupledRefusalKey> {
        self.coupled_refusals
            .get(env)
            .into_iter()
            .flat_map(|set| set.iter())
    }
}

/// Canonical total order over [`LegalParamDomain`] so `driver_index` and
/// lookup results are strictly independent of insertion order.
fn cmp_domains(a: &LegalParamDomain, b: &LegalParamDomain) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (a, b) {
        (LegalParamDomain::Unit, LegalParamDomain::Unit) => Ordering::Equal,
        (LegalParamDomain::Unit, _) => Ordering::Less,
        (_, LegalParamDomain::Unit) => Ordering::Greater,
        (
            LegalParamDomain::Interval { lo: a0, hi: a1 },
            LegalParamDomain::Interval { lo: b0, hi: b1 },
        ) => a0.cmp(b0).then_with(|| a1.cmp(b1)),
        (LegalParamDomain::Interval { .. }, LegalParamDomain::Explicit(_)) => Ordering::Less,
        (LegalParamDomain::Explicit(_), LegalParamDomain::Interval { .. }) => Ordering::Greater,
        (LegalParamDomain::Explicit(va), LegalParamDomain::Explicit(vb)) => va.as_ref().cmp(vb.as_ref()),
    }
}
