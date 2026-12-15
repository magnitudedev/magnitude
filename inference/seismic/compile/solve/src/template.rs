//! Immutable structural span templates and per-layer span occurrences.
//!
//! [`SpanTemplate`] holds the bijectively-normalized structural decision problem
//! shared across identical layers via `Arc<SpanTemplate>` and identified by a
//! structural SHA-256 digest [`TemplateId`] — NEVER by `Arc::as_ptr`.
//!
//! Per-layer occurrence data (history key, scan visits key, weight/alias
//! provenance hash) lives on [`SpanOccurrence::bindings`] so sharing an
//! immutable template never conflates distinct weights, lifetimes, or
//! occurrence-specific bindings.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

use seismic_loop_ir::compute::SourceOrigin;
use seismic_schedule::identity::{
    BoundaryContract, BoundExecutionKey, CanonicalKey, CodeFamilyKey, GroupExecutionKey,
    GroupStructuralKey, TopologyCanonicalKey,
};
use seismic_schedule::planning::collective::{CollectiveRealization, DirectedHopPlan};
use seismic_schedule::planning::family::{LegalParamDomain, ParamBinding, RealizationFamily};
use seismic_schedule::planning::partition::{
    materialize_span_families, PreparedSpanFamilies, RegionAlternative,
};
use seismic_schedule::planning::region_compose::{RegionValueId, VerticalFusionDecisionKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::space::ChoiceCoord;

/// Deterministic mapping of collective directed hop plans by `(origin, variant)`.
/// Uses `BTreeMap` so structural [`TemplateId`] digests are strictly deterministic.
pub type CollectiveHops = BTreeMap<(SourceOrigin, String), Vec<DirectedHopPlan>>;

/// Structural SHA-256 digest of a [`SpanTemplate`].
///
/// Built exclusively from immutable structural content (group families,
/// topologies, incoming edges, collective hops) — NEVER from pointer addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TemplateId(pub [u8; 32]);

impl TemplateId {
    #[inline]
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// One realization family entry along a [`GroupAxis`].
#[derive(Clone, Debug)]
pub struct AxisFamily {
    pub family: RealizationFamily,
    pub code_family: CodeFamilyKey,
    pub boundary: BoundaryContract,
    pub structural_key: GroupStructuralKey,
}

impl AxisFamily {
    /// Construct an [`AxisFamily`] directly from a [`RealizationFamily`] and
    /// optional collective exchange contract.
    pub fn from_family(
        family: RealizationFamily,
        exchange: Option<CollectiveRealization>,
    ) -> Self {
        let code_family = family.code_family();
        let (boundary, structural_key) = match &family {
            RealizationFamily::Singleton(group) => (
                BoundaryContract::from_frontier(&group.merged, exchange.clone()),
                GroupStructuralKey::from_frontier(&group.merged, exchange),
            ),
            RealizationFamily::Parametric(fam) => (
                fam.boundary.clone(),
                GroupStructuralKey::from_frontier(&fam.base.merged, exchange),
            ),
        };
        Self {
            family,
            code_family,
            boundary,
            structural_key,
        }
    }

    /// Construct an [`AxisFamily`] with explicit pre-derived identity projections.
    pub fn new(
        family: RealizationFamily,
        code_family: CodeFamilyKey,
        boundary: BoundaryContract,
        structural_key: GroupStructuralKey,
    ) -> Self {
        Self {
            family,
            code_family,
            boundary,
            structural_key,
        }
    }

    /// Legal parameter domain of this realization family.
    #[inline]
    pub fn domain(&self) -> LegalParamDomain {
        self.family.domain()
    }

    /// Precompute the base [`GroupExecutionKey`] ONCE for this family so
    /// per-`S` execution keys can be derived in O(1) without re-serializing
    /// the frontier payload inside parametric loops.
    pub fn base_group_execution_key(&self) -> GroupExecutionKey {
        match &self.family {
            RealizationFamily::Singleton(group) => GroupExecutionKey::from_frontier(
                self.code_family,
                ParamBinding::Unit,
                &self.boundary,
                &group.merged,
            ),
            RealizationFamily::Parametric(fam) => GroupExecutionKey::from_frontier(
                self.code_family,
                ParamBinding::Unit,
                &self.boundary,
                &fam.base.merged,
            ),
        }
    }

    /// Derive a concrete [`GroupExecutionKey`] from a precomputed
    /// `base_key = self.base_group_execution_key()` and `param` in O(1) with
    /// ZERO heap allocations, delegating to single-owner
    /// [`GroupExecutionKey::bind_param`].
    #[inline]
    pub fn derive_group_execution_key(
        &self,
        base_key: GroupExecutionKey,
        param: ParamBinding,
    ) -> GroupExecutionKey {
        match &self.family {
            RealizationFamily::Singleton(_) => base_key,
            RealizationFamily::Parametric(_) => GroupExecutionKey::bind_param(base_key, param),
        }
    }

    /// Compute the concrete [`GroupExecutionKey`] for a specific [`ParamBinding`]
    /// in O(1) without materializing diagnostic strings for parametric splits.
    pub fn group_execution_key(&self, param: ParamBinding) -> GroupExecutionKey {
        let base_key = self.base_group_execution_key();
        self.derive_group_execution_key(base_key, param)
    }
}

/// One axis of a [`SpanTemplate`], owning the distinct [`AxisFamily`] entries
/// for one coupled group.
#[derive(Clone, Debug)]
pub struct GroupAxis {
    pub families: Box<[AxisFamily]>,
}

impl GroupAxis {
    pub fn new(families: Vec<AxisFamily>) -> Self {
        Self {
            families: families.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.families.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.families.is_empty()
    }

    #[inline]
    pub fn get(&self, family_idx: u32) -> Option<&AxisFamily> {
        self.families.get(family_idx as usize)
    }
}

/// One legal realization topology inside a [`SpanTemplate`].
///
/// References group families strictly by index (`u32`) into
/// [`SpanTemplate::groups`] — never cloning [`RealizationFamily`] or expanding
/// parametric split counts.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RealizationTopology {
    pub id: u32,
    pub topology_key: TopologyCanonicalKey,
    /// Ordered template group indices participating in this cover (`0..k_topo`).
    /// For a standard non-horizontal cover this is `[0, 1, ..., M - 1]`.
    pub active_groups: Box<[usize]>,
    /// Per-cover-slot incoming predecessor cover-slot indices (matching `active_groups`).
    pub incoming: Box<[Box<[usize]>]>,
    pub group_families: Box<[Box<[u32]>]>,
}

impl RealizationTopology {
    /// Construct a standard cover over groups `0..group_families.len()`.
    /// Incoming edges are inherited from `SpanTemplate::incoming` in [`SpanTemplate::new`].
    pub fn new(
        id: u32,
        topology_key: TopologyCanonicalKey,
        group_families: Vec<Vec<u32>>,
    ) -> Self {
        let active_groups: Box<[usize]> = (0..group_families.len()).collect::<Vec<_>>().into_boxed_slice();
        Self {
            id,
            topology_key,
            active_groups,
            incoming: Box::new([]),
            group_families: group_families
                .into_iter()
                .map(Vec::into_boxed_slice)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }

    /// Construct an explicit horizontal-cover topology with custom
    /// `active_groups` order and contracted `incoming` edges.
    pub fn with_cover(
        id: u32,
        topology_key: TopologyCanonicalKey,
        active_groups: Vec<usize>,
        incoming: Vec<Vec<usize>>,
        group_families: Vec<Vec<u32>>,
    ) -> Self {
        assert_eq!(
            active_groups.len(),
            group_families.len(),
            "RealizationTopology::with_cover active_groups/group_families len mismatch"
        );
        assert_eq!(
            active_groups.len(),
            incoming.len(),
            "RealizationTopology::with_cover active_groups/incoming len mismatch"
        );
        Self {
            id,
            topology_key,
            active_groups: active_groups.into_boxed_slice(),
            incoming: incoming
                .into_iter()
                .map(Vec::into_boxed_slice)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            group_families: group_families
                .into_iter()
                .map(Vec::into_boxed_slice)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }

    #[inline]
    pub fn num_axes(&self) -> usize {
        self.active_groups.len()
    }

    #[inline]
    pub fn template_group(&self, axis: usize) -> usize {
        self.active_groups[axis]
    }
}

/// Immutable structural span template shared across identical layers via `Arc`.
#[derive(Clone, Debug)]
pub struct SpanTemplate {
    pub id: TemplateId,
    pub groups: Box<[GroupAxis]>,
    pub incoming: Box<[Box<[usize]>]>,
    pub hops: Arc<CollectiveHops>,
    pub topologies: Box<[RealizationTopology]>,
}

impl SpanTemplate {
    /// Construct a new `Arc<SpanTemplate>` with its deterministic structural
    /// [`TemplateId`] computed from all structural components.
    ///
    /// # Panics
    /// Panics if any topology references an out-of-range group or family index,
    /// or if duplicate topology IDs are supplied.
    pub fn new(
        groups: Vec<GroupAxis>,
        incoming: Vec<Vec<usize>>,
        hops: Arc<CollectiveHops>,
        mut topologies: Vec<RealizationTopology>,
    ) -> Arc<Self> {
        let num_groups = groups.len();
        let incoming_boxed: Box<[Box<[usize]>]> = incoming
            .into_iter()
            .map(Vec::into_boxed_slice)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let mut seen_topo_ids = std::collections::HashSet::with_capacity(topologies.len());
        for topo in &mut topologies {
            assert!(
                seen_topo_ids.insert(topo.id),
                "duplicate RealizationTopology id {}",
                topo.id
            );
            assert_eq!(
                topo.active_groups.len(),
                topo.group_families.len(),
                "topology {} active_groups len {} != group_families len {}",
                topo.id,
                topo.active_groups.len(),
                topo.group_families.len()
            );
            if topo.incoming.is_empty() && !topo.active_groups.is_empty() {
                assert_eq!(
                    topo.active_groups.len(),
                    incoming_boxed.len(),
                    "topology {} omitted incoming edges with non-matching group count",
                    topo.id
                );
                topo.incoming = incoming_boxed.clone();
            }
            assert_eq!(
                topo.incoming.len(),
                topo.active_groups.len(),
                "topology {} incoming len {} != active_groups len {}",
                topo.id,
                topo.incoming.len(),
                topo.active_groups.len()
            );
            for (slot, (&g, fams)) in topo
                .active_groups
                .iter()
                .zip(topo.group_families.iter())
                .enumerate()
            {
                assert!(
                    g < num_groups,
                    "topology {} slot {} references out-of-range group {} (len {})",
                    topo.id,
                    slot,
                    g,
                    num_groups
                );
                for &fi in fams.iter() {
                    assert!(
                        (fi as usize) < groups[g].families.len(),
                        "topology {} references out-of-range family {} on group {} (len {})",
                        topo.id,
                        fi,
                        g,
                        groups[g].families.len()
                    );
                }
            }
        }

        let groups = groups.into_boxed_slice();
        let topologies = topologies.into_boxed_slice();
        let id = compute_template_id(&groups, &incoming_boxed, &hops, &topologies);

        Arc::new(Self {
            id,
            groups,
            incoming: incoming_boxed,
            hops,
            topologies,
        })
    }

    /// Construct an immutable [`SpanTemplate`] directly from prepared base
    /// [`GroupAxis`]es, incoming group edges, [`CollectiveHops`], and optional
    /// horizontal segmented-launch families (`Range<usize>` -> [`AxisFamily`]).
    ///
    /// Keeps `topologies` compact (one [`RealizationTopology`] per acyclic
    /// horizontal cover, NEVER multiplying out parametric split domains `S`!).
    pub fn from_prepared(
        groups: Vec<GroupAxis>,
        incoming: Vec<Vec<usize>>,
        hops: CollectiveHops,
        horizontal: Vec<(Range<usize>, AxisFamily)>,
    ) -> Arc<Self> {
        let base_len = groups.len();
        if base_len == 0 {
            return Self::new(Vec::new(), Vec::new(), Arc::new(hops), Vec::new());
        }
        assert_eq!(
            incoming.len(),
            base_len,
            "SpanTemplate::from_prepared incoming len {} != groups len {}",
            incoming.len(),
            base_len
        );

        let mut all_groups = groups;
        // Group horizontal families by exact `Range<usize>` in deterministic order.
        let mut horiz_by_range: BTreeMap<(usize, usize), Vec<AxisFamily>> = BTreeMap::new();
        for (range, fam) in horizontal {
            assert!(
                range.len() > 1 && range.end <= base_len,
                "invalid horizontal cover range {:?} for {} base groups",
                range,
                base_len
            );
            horiz_by_range
                .entry((range.start, range.end))
                .or_default()
                .push(fam);
        }

        // Cover DAG edges from start index `0..base_len` -> `(end, group_idx, is_horizontal)`.
        let mut cover_edges: Vec<Vec<(usize, usize, bool)>> = (0..base_len)
            .map(|g| vec![(g + 1, g, false)])
            .collect();
        for ((start, end), fams) in horiz_by_range {
            let group_idx = all_groups.len();
            all_groups.push(GroupAxis::new(fams));
            cover_edges[start].push((end, group_idx, true));
        }

        // Convert `incoming` to directed `(src, dst)` base edges once.
        let mut base_edges: Vec<(usize, usize)> = Vec::new();
        for (dst, preds) in incoming.iter().enumerate() {
            for &src in preds {
                base_edges.push((src, dst));
            }
        }

        // Enumerate every complete acyclic cover from `0` to `base_len`.
        let mut topologies: Vec<RealizationTopology> = Vec::new();
        let mut cursors: Vec<usize> = vec![0];
        let mut path: Vec<(usize, usize, usize, bool)> = Vec::new(); // (start, end, group_idx, is_horiz)
        let mut pos_stack: Vec<usize> = vec![0];

        while let Some(&cur_idx) = cursors.last() {
            let cur_pos = *pos_stack.last().expect("pos_stack aligned");
            if cur_idx >= cover_edges[cur_pos].len() {
                cursors.pop();
                pos_stack.pop();
                path.pop();
                continue;
            }
            *cursors.last_mut().unwrap() = cur_idx + 1;
            let (end, group_idx, is_horiz) = cover_edges[cur_pos][cur_idx];
            path.push((cur_pos, end, group_idx, is_horiz));
            if end < base_len {
                pos_stack.push(end);
                cursors.push(0);
            } else {
                // Contract base edges onto this cover and check acyclicity.
                let c_len = path.len();
                let mut owner = vec![0usize; base_len];
                for (slot, &(s, e, _, _)) in path.iter().enumerate() {
                    owner[s..e].fill(slot);
                }
                let mut cov_in: Vec<Vec<usize>> = vec![Vec::new(); c_len];
                let mut cov_out: Vec<Vec<usize>> = vec![Vec::new(); c_len];
                for &(src, dst) in &base_edges {
                    let (pred, succ) = (owner[src], owner[dst]);
                    if pred != succ || src == dst {
                        cov_in[succ].push(pred);
                        cov_out[pred].push(succ);
                    }
                }
                let mut pending: Vec<usize> = cov_in.iter().map(Vec::len).collect();
                let mut ready: BTreeSet<usize> =
                    (0..c_len).filter(|&i| pending[i] == 0).collect();
                let mut order: Vec<usize> = Vec::with_capacity(c_len);
                let mut position = vec![0usize; c_len];
                while let Some(v) = ready.pop_first() {
                    position[v] = order.len();
                    order.push(v);
                    for &succ in &cov_out[v] {
                        pending[succ] -= 1;
                        if pending[succ] == 0 {
                            ready.insert(succ);
                        }
                    }
                }
                if order.len() == c_len {
                    let active_groups: Vec<usize> =
                        order.iter().map(|&v| path[v].2).collect();
                    let cov_incoming: Vec<Vec<usize>> = order
                        .iter()
                        .map(|&v| {
                            let mut preds: Vec<usize> =
                                cov_in[v].iter().map(|&src| position[src]).collect();
                            preds.sort_unstable();
                            preds.dedup();
                            preds
                        })
                        .collect();
                    let group_families: Vec<Vec<u32>> = active_groups
                        .iter()
                        .map(|&g| (0..all_groups[g].families.len() as u32).collect())
                        .collect();
                    let mut launch_edges: Vec<(usize, usize)> = Vec::new();
                    for (dst, preds) in cov_incoming.iter().enumerate() {
                        for &src in preds {
                            launch_edges.push((src, dst));
                        }
                    }
                    let vertical_fusion_decisions: Vec<VerticalFusionDecisionKey> = order
                        .iter()
                        .filter_map(|&v| {
                            let (s, e, _, is_h) = path[v];
                            is_h.then_some(VerticalFusionDecisionKey {
                                site_index: ((s as u32) << 16) | (e as u32),
                                fused: true,
                                producer_origin: None,
                                consumer_origin: None,
                            })
                        })
                        .collect();
                    let topo_id = topologies.len() as u32;
                    let topology_key = TopologyCanonicalKey {
                        vertical_fusion_decisions,
                        launch_edges,
                    };
                    topologies.push(RealizationTopology::with_cover(
                        topo_id,
                        topology_key,
                        active_groups,
                        cov_incoming,
                        group_families,
                    ));
                }
                path.pop();
            }
        }

        // Pad `incoming` to match `all_groups.len()` for base metadata storage
        // (each topology owns its exact contracted `topo.incoming`).
        let mut padded_incoming = incoming;
        padded_incoming.resize_with(all_groups.len(), Vec::new);

        Self::new(all_groups, padded_incoming, Arc::new(hops), topologies)
    }

    /// Construct an immutable [`SpanTemplate`] directly from
    /// [`PreparedSpanFamilies`] produced by `prepare_bound_plan_graph_families`.
    pub fn from_prepared_families(
        prepared: &PreparedSpanFamilies,
        exchange: Option<CollectiveRealization>,
    ) -> Arc<Self> {
        let groups: Vec<GroupAxis> = prepared
            .groups
            .iter()
            .map(|g| {
                let fams = g
                    .families
                    .iter()
                    .map(|f| AxisFamily::from_family(f.clone(), exchange.clone()))
                    .collect();
                GroupAxis::new(fams)
            })
            .collect();
        let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); groups.len()];
        for &(src, dst) in &prepared.group_edges {
            if src < groups.len() && dst < groups.len() {
                incoming[dst].push(src);
            }
        }
        for preds in &mut incoming {
            preds.sort_unstable();
            preds.dedup();
        }
        let horizontal: Vec<(Range<usize>, AxisFamily)> = prepared
            .horizontal
            .iter()
            .map(|(r, f)| (r.clone(), AxisFamily::from_family(f.clone(), exchange.clone())))
            .collect();
        Self::from_prepared(groups, incoming, prepared.collective_hops.clone(), horizontal)
    }

    /// Materialize one selected [`ChoiceCoord`] into a concrete
    /// [`RegionAlternative`] in O(1), sharing `seismic-schedule`'s single
    /// `materialize_span_families` / `compose_region_shape` implementation.
    pub fn materialize_coord(&self, coord: &ChoiceCoord) -> RegionAlternative {
        let topo = self
            .topology(coord.topology)
            .expect("ChoiceCoord references unknown topology");
        assert_eq!(
            coord.choices.len(),
            topo.active_groups.len(),
            "ChoiceCoord length mismatch"
        );
        let selected: Vec<(&RealizationFamily, ParamBinding)> = coord
            .choices
            .iter()
            .enumerate()
            .map(|(slot, &(fi, param))| {
                let g = topo.active_groups[slot];
                (&self.groups[g].families[fi as usize].family, param)
            })
            .collect();
        let incoming: Vec<Vec<usize>> = topo.incoming.iter().map(|p| p.to_vec()).collect();
        materialize_span_families(&selected, &incoming, &self.hops)
    }

    #[inline]
    pub fn num_groups(&self) -> usize {
        self.groups.len()
    }

    #[inline]
    pub fn topology(&self, id: u32) -> Option<&RealizationTopology> {
        self.topologies.iter().find(|t| t.id == id)
    }

    /// Derive the deterministic [`CanonicalKey`] for a concrete [`ChoiceCoord`].
    pub fn canonical_key_for(&self, coord: &ChoiceCoord) -> CanonicalKey {
        let topo = self
            .topology(coord.topology)
            .expect("ChoiceCoord references unknown topology");
        assert_eq!(
            coord.choices.len(),
            topo.active_groups.len(),
            "ChoiceCoord length mismatch"
        );
        let mut group_keys = Vec::with_capacity(topo.active_groups.len());
        let mut params = Vec::with_capacity(topo.active_groups.len());
        for (slot, &(fi, param)) in coord.choices.iter().enumerate() {
            let g = topo.active_groups[slot];
            let fam = &self.groups[g].families[fi as usize];
            group_keys.push(fam.structural_key.clone());
            params.push(param);
        }
        CanonicalKey::new(topo.topology_key.clone(), group_keys, params)
    }

    /// Derive the per-group boundary class signature for a [`ChoiceCoord`].
    pub fn boundary_class_for(&self, coord: &ChoiceCoord) -> Vec<BoundaryContract> {
        let topo = self
            .topology(coord.topology)
            .expect("ChoiceCoord references unknown topology");
        assert_eq!(
            coord.choices.len(),
            topo.active_groups.len(),
            "ChoiceCoord length mismatch"
        );
        coord
            .choices
            .iter()
            .enumerate()
            .map(|(slot, &(fi, _))| {
                let g = topo.active_groups[slot];
                self.groups[g].families[fi as usize].boundary.clone()
            })
            .collect()
    }

    /// Derive the structural [`BoundExecutionKey`] for `coord` (excluding
    /// occurrence-specific bindings), delegating to single-owner
    /// [`BoundExecutionKey::from_region_alternative`] so template execution
    /// keys match materialized [`RegionAlternative`] execution keys identically.
    pub fn structural_execution_key(&self, coord: &ChoiceCoord) -> BoundExecutionKey {
        let topo = self
            .topology(coord.topology)
            .expect("ChoiceCoord references unknown topology");
        assert_eq!(
            coord.choices.len(),
            topo.active_groups.len(),
            "ChoiceCoord length mismatch"
        );
        let ra = self.materialize_coord(coord);
        BoundExecutionKey::from_region_alternative(
            &ra,
            ParamBinding::Unit,
            &topo.topology_key.vertical_fusion_decisions,
        )
    }

    /// Derive the full [`BoundExecutionKey`] for `coord` bound to a specific
    /// [`OccurrenceBindings`].
    pub fn bound_execution_key(
        &self,
        coord: &ChoiceCoord,
        bindings: &OccurrenceBindings,
    ) -> BoundExecutionKey {
        let base = self.structural_execution_key(coord);
        if *bindings == OccurrenceBindings::default() {
            return base;
        }
        base.with_occurrence_digest(bindings.digest())
    }
}

/// Per-layer occurrence bindings keeping occurrences distinct when actual
/// history, scan visits, or weight/alias provenance differ while sharing
/// `Arc<SpanTemplate>`.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct OccurrenceBindings {
    pub history_key: u64,
    pub scan_visits_key: u64,
    pub alias_weight_hash: [u8; 32],
}

impl OccurrenceBindings {
    /// Deterministic SHA-256 digest of these occurrence bindings.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"seismic.solve.occurrence-bindings.v1\0");
        h.update(self.history_key.to_le_bytes());
        h.update(self.scan_visits_key.to_le_bytes());
        h.update(self.alias_weight_hash);
        h.finalize().into()
    }
}

/// Per-layer occurrence referencing a shared [`SpanTemplate`] alongside
/// occurrence-specific positions, elided values, and [`OccurrenceBindings`].
#[derive(Clone, Debug)]
pub struct SpanOccurrence {
    pub positions: Box<[usize]>,
    pub elided_values: Box<[RegionValueId]>,
    pub template: Arc<SpanTemplate>,
    pub bindings: OccurrenceBindings,
}

impl SpanOccurrence {
    pub fn new(
        positions: Vec<usize>,
        elided_values: Vec<RegionValueId>,
        template: Arc<SpanTemplate>,
        bindings: OccurrenceBindings,
    ) -> Self {
        Self {
            positions: positions.into_boxed_slice(),
            elided_values: elided_values.into_boxed_slice(),
            template,
            bindings,
        }
    }

    /// Derive the occurrence-bound [`BoundExecutionKey`] for `coord`.
    pub fn bound_execution_key(&self, coord: &ChoiceCoord) -> BoundExecutionKey {
        self.template.bound_execution_key(coord, &self.bindings)
    }
}

fn encode_legal_param_domain(h: &mut Sha256, domain: &LegalParamDomain) {
    match domain {
        LegalParamDomain::Unit => h.update([0u8]),
        LegalParamDomain::Interval { lo, hi } => {
            h.update([1u8]);
            h.update(lo.to_le_bytes());
            h.update(hi.to_le_bytes());
        }
        LegalParamDomain::Explicit(vals) => {
            h.update([2u8]);
            h.update((vals.len() as u64).to_le_bytes());
            for &v in vals.iter() {
                h.update(v.to_le_bytes());
            }
        }
    }
}

fn compute_template_id(
    groups: &[GroupAxis],
    incoming: &[Box<[usize]>],
    hops: &CollectiveHops,
    topologies: &[RealizationTopology],
) -> TemplateId {
    let mut h = Sha256::new();
    h.update(b"seismic.solve.span-template.v1\0");

    h.update((groups.len() as u64).to_le_bytes());
    for axis in groups {
        h.update((axis.families.len() as u64).to_le_bytes());
        for fam in axis.families.iter() {
            h.update(fam.code_family.0);
            h.update((fam.structural_key.provider_id as u32).to_le_bytes());
            h.update((fam.structural_key.structural_bytes.len() as u64).to_le_bytes());
            h.update(&fam.structural_key.structural_bytes);
            encode_legal_param_domain(&mut h, &fam.domain());
        }
    }

    h.update((incoming.len() as u64).to_le_bytes());
    for preds in incoming {
        h.update((preds.len() as u64).to_le_bytes());
        for &p in preds.iter() {
            h.update((p as u64).to_le_bytes());
        }
    }

    h.update((hops.len() as u64).to_le_bytes());
    for ((origin, variant), plans) in hops {
        h.update(origin.entry_instance.0.to_le_bytes());
        h.update(origin.stmt_id.0.to_le_bytes());
        h.update((variant.len() as u64).to_le_bytes());
        h.update(variant.as_bytes());
        h.update((plans.len() as u64).to_le_bytes());
        for plan in plans {
            h.update(format!("{:?}", plan.src).as_bytes());
            h.update([0u8]);
            h.update(format!("{:?}", plan.dst).as_bytes());
            h.update([0u8]);
            h.update(format!("{:?}", plan.transport).as_bytes());
            match plan.staging_buffer_bytes {
                Some(b) => {
                    h.update([1u8]);
                    h.update(b.to_le_bytes());
                }
                None => h.update([0u8]),
            }
            h.update((plan.staging_buffer_constraints.len() as u64).to_le_bytes());
            for c in &plan.staging_buffer_constraints {
                h.update(format!("{c:?}").as_bytes());
                h.update([0u8]);
            }
        }
    }

    h.update((topologies.len() as u64).to_le_bytes());
    for topo in topologies {
        h.update(topo.id.to_le_bytes());
        h.update((topo.topology_key.launch_edges.len() as u64).to_le_bytes());
        for &(from, to) in &topo.topology_key.launch_edges {
            h.update((from as u64).to_le_bytes());
            h.update((to as u64).to_le_bytes());
        }
        h.update((topo.topology_key.vertical_fusion_decisions.len() as u64).to_le_bytes());
        for vfd in &topo.topology_key.vertical_fusion_decisions {
            h.update(vfd.site_index.to_le_bytes());
            h.update([u8::from(vfd.fused)]);
            match vfd.producer_origin {
                Some(o) => {
                    h.update([1u8]);
                    h.update(o.entry_instance.0.to_le_bytes());
                    h.update(o.stmt_id.0.to_le_bytes());
                }
                None => h.update([0u8]),
            }
            match vfd.consumer_origin {
                Some(o) => {
                    h.update([1u8]);
                    h.update(o.entry_instance.0.to_le_bytes());
                    h.update(o.stmt_id.0.to_le_bytes());
                }
                None => h.update([0u8]),
            }
        }
        h.update((topo.active_groups.len() as u64).to_le_bytes());
        for &g in topo.active_groups.iter() {
            h.update((g as u64).to_le_bytes());
        }
        h.update((topo.incoming.len() as u64).to_le_bytes());
        for preds in topo.incoming.iter() {
            h.update((preds.len() as u64).to_le_bytes());
            for &p in preds.iter() {
                h.update((p as u64).to_le_bytes());
            }
        }
        h.update((topo.group_families.len() as u64).to_le_bytes());
        for fams in topo.group_families.iter() {
            h.update((fams.len() as u64).to_le_bytes());
            for &fi in fams.iter() {
                h.update(fi.to_le_bytes());
            }
        }
    }

    TemplateId(h.finalize().into())
}
