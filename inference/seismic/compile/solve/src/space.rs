//! Factored decision-space algebra and Residual-Domain Coverage accounting.
//!
//! Enforces Theorem M1f by construction:
//! - ZERO flat Cartesian tuple ordinals, ZERO `cardinality()`, ZERO `usize::BITS` wall.
//! - Every concrete selection is a structured [`ChoiceCoord`].
//! - Excluding a tuple or coupled refusal from a [`ResidualDomain`] refines the
//!   factored box into at most `k` disjoint factored sub-boxes (`O(k)`, NEVER
//!   `∏ |G_g|`), keeping `Interval` subdomains split in `O(1)` memory.
//! - Non-separable constraints stay at their exact coupled scope via
//!   [`CouplingConstraint`], never forcing global Cartesian materialization.

use std::sync::Arc;

use seismic_schedule::planning::family::{LegalParamDomain, ParamBinding};
use seismic_schedule::planning::providers::FrontierCut;
use sha2::{Digest, Sha256};

use crate::template::{RealizationTopology, SpanTemplate, TemplateId};

/// Concrete selection in a [`FactoredSpace`].
///
/// Carries ZERO flat tuple ordinals, ZERO `cardinality()`, ZERO `usize::BITS`
/// limit, and ZERO fixed coordinate-width cap.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChoiceCoord {
    pub topology: u32,
    pub choices: Box<[(u32 /* family_idx */, ParamBinding)]>,
}

impl ChoiceCoord {
    pub fn new(topology: u32, choices: Vec<(u32, ParamBinding)>) -> Self {
        Self {
            topology,
            choices: choices.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.choices.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.choices.is_empty()
    }
}

/// Scoped refusal key forbidding ONLY a demonstrated failing combination on a
/// specific coupled group subset of `(template_id, topology)`.
///
/// Invariant: `coupled_groups` is strictly ascending and has the same non-zero
/// length as `choices`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CoupledRefusalKey {
    pub template_id: TemplateId,
    pub topology: u32,
    pub coupled_groups: Box<[usize]>,
    pub choices: Box<[(u32, ParamBinding)]>,
}

impl CoupledRefusalKey {
    /// Construct a normalized [`CoupledRefusalKey`] (sorting pairs by group index).
    ///
    /// # Panics
    /// Panics if `pairs` is empty or contains duplicate group indices.
    pub fn new(
        template_id: TemplateId,
        topology: u32,
        mut pairs: Vec<(usize, (u32, ParamBinding))>,
    ) -> Self {
        assert!(!pairs.is_empty(), "CoupledRefusalKey requires >= 1 group");
        pairs.sort_by_key(|(g, _)| *g);
        for w in pairs.windows(2) {
            assert!(
                w[0].0 < w[1].0,
                "CoupledRefusalKey contains duplicate group {}",
                w[0].0
            );
        }
        let coupled_groups = pairs.iter().map(|(g, _)| *g).collect::<Vec<_>>().into_boxed_slice();
        let choices = pairs.iter().map(|(_, c)| *c).collect::<Vec<_>>().into_boxed_slice();
        Self {
            template_id,
            topology,
            coupled_groups,
            choices,
        }
    }

    /// True iff this refusal forbids `coord`.
    pub fn matches(&self, template_id: TemplateId, coord: &ChoiceCoord) -> bool {
        if self.template_id != template_id || self.topology != coord.topology {
            return false;
        }
        self.coupled_groups
            .iter()
            .zip(self.choices.iter())
            .all(|(&g, &ch)| coord.choices.get(g) == Some(&ch))
    }

    /// True iff a partial assignment already triggers every group in this refusal.
    pub fn matches_partial(
        &self,
        template_id: TemplateId,
        topology: u32,
        assigned: &[Option<(u32, ParamBinding)>],
    ) -> bool {
        if self.template_id != template_id || self.topology != topology {
            return false;
        }
        self.coupled_groups
            .iter()
            .zip(self.choices.iter())
            .all(|(&g, &ch)| assigned.get(g).copied().flatten() == Some(ch))
    }

    /// True iff this refusal constrains `(group, family_idx, param)`.
    pub fn constrains_choice(
        &self,
        topology: u32,
        group: usize,
        choice: (u32, ParamBinding),
    ) -> bool {
        if self.topology != topology {
            return false;
        }
        self.coupled_groups
            .binary_search(&group)
            .is_ok_and(|pos| self.choices[pos] == choice)
    }

    /// True iff this refusal mentions `group` on `topology`.
    pub fn involves_group(&self, topology: u32, group: usize) -> bool {
        self.topology == topology && self.coupled_groups.binary_search(&group).is_ok()
    }

    pub fn digest_into(&self, h: &mut Sha256) {
        h.update([0u8]);
        h.update(self.template_id.0);
        h.update(self.topology.to_le_bytes());
        h.update((self.coupled_groups.len() as u64).to_le_bytes());
        for (&g, &(fi, param)) in self.coupled_groups.iter().zip(self.choices.iter()) {
            h.update((g as u64).to_le_bytes());
            h.update(fi.to_le_bytes());
            encode_param_binding(h, param);
        }
    }
}

/// Tuple of per-group `(family_idx, ParamBinding)` choices for one coupled scope.
pub type CoupledChoiceTuple = Box<[(u32, ParamBinding)]>;

/// Non-separable constraint over a small coupled group scope.
///
/// Retained at its exact joint scope without forcing global Cartesian
/// materialization of unrelated axes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CouplingConstraint {
    /// Forbids one specific combination on a coupled group subset.
    ForbiddenTuple(CoupledRefusalKey),
    /// Explicit allowed-tuple relation on a small coupled group subset
    /// (e.g. `{(2, 3), (3, 2)}` on groups `[0, 1]`).
    AllowedSubset {
        topology: u32,
        groups: Box<[usize]>,
        allowed: Box<[CoupledChoiceTuple]>,
    },
}

impl CouplingConstraint {
    /// Construct a normalized `AllowedSubset` constraint over `groups`.
    ///
    /// # Panics
    /// Panics if `groups` is empty, has duplicate indices, or any tuple has
    /// length != `groups.len()`.
    pub fn allowed_subset(
        topology: u32,
        groups: Vec<usize>,
        allowed: Vec<Vec<(u32, ParamBinding)>>,
    ) -> Self {
        assert!(!groups.is_empty(), "AllowedSubset requires >= 1 group");
        let mut order: Vec<usize> = (0..groups.len()).collect();
        order.sort_by_key(|&i| groups[i]);
        let sorted_groups: Vec<usize> = order.iter().map(|&i| groups[i]).collect();
        for w in sorted_groups.windows(2) {
            assert!(
                w[0] < w[1],
                "AllowedSubset contains duplicate group {}",
                w[0]
            );
        }
        let mut normalized_allowed: Vec<Box<[(u32, ParamBinding)]>> = allowed
            .into_iter()
            .map(|tuple| {
                assert_eq!(
                    tuple.len(),
                    sorted_groups.len(),
                    "AllowedSubset tuple length mismatch"
                );
                order
                    .iter()
                    .map(|&i| tuple[i])
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            })
            .collect();
        normalized_allowed.sort();
        normalized_allowed.dedup();
        Self::AllowedSubset {
            topology,
            groups: sorted_groups.into_boxed_slice(),
            allowed: normalized_allowed.into_boxed_slice(),
        }
    }

    pub fn topology(&self) -> u32 {
        match self {
            Self::ForbiddenTuple(k) => k.topology,
            Self::AllowedSubset { topology, .. } => *topology,
        }
    }

    pub fn groups(&self) -> &[usize] {
        match self {
            Self::ForbiddenTuple(k) => &k.coupled_groups,
            Self::AllowedSubset { groups, .. } => groups,
        }
    }

    pub fn involves_group(&self, topology: u32, group: usize) -> bool {
        self.topology() == topology && self.groups().binary_search(&group).is_ok()
    }

    /// True iff `coord` satisfies this constraint.
    pub fn is_satisfied(&self, template_id: TemplateId, coord: &ChoiceCoord) -> bool {
        match self {
            Self::ForbiddenTuple(key) => !key.matches(template_id, coord),
            Self::AllowedSubset {
                topology,
                groups,
                allowed,
            } => {
                if *topology != coord.topology {
                    return true;
                }
                allowed.iter().any(|tuple| {
                    groups
                        .iter()
                        .zip(tuple.iter())
                        .all(|(&g, &ch)| coord.choices.get(g) == Some(&ch))
                })
            }
        }
    }

    /// True iff `assigned` (a partial assignment `assigned[g] = Some(choice)`)
    /// has not yet violated this constraint.
    pub fn is_partially_consistent(
        &self,
        template_id: TemplateId,
        topology: u32,
        assigned: &[Option<(u32, ParamBinding)>],
    ) -> bool {
        match self {
            Self::ForbiddenTuple(key) => !key.matches_partial(template_id, topology, assigned),
            Self::AllowedSubset {
                topology: c_topo,
                groups,
                allowed,
            } => {
                if *c_topo != topology {
                    return true;
                }
                allowed.iter().any(|tuple| {
                    groups
                        .iter()
                        .zip(tuple.iter())
                        .all(|(&g, &ch)| match assigned.get(g).copied().flatten() {
                            Some(val) => val == ch,
                            None => true,
                        })
                })
            }
        }
    }

    /// Exact completion-support transfer check (Theorem M1f):
    ///
    /// Returns `true` iff replacing choice `b` with choice `a` on `(topology, group)`
    /// preserves EVERY legal completion admitted for `b` under this constraint.
    pub fn transfers_completion_support(
        &self,
        topology: u32,
        group: usize,
        a: (u32, ParamBinding),
        b: (u32, ParamBinding),
    ) -> bool {
        if self.topology() != topology {
            return true;
        }
        match self {
            Self::ForbiddenTuple(key) => {
                let Ok(pos) = key.coupled_groups.binary_search(&group) else {
                    return true;
                };
                // If `a` triggers this refusal while `b` does not, then there may
                // exist a suffix/sibling completion legal for `b` that `a` forbids.
                !(key.choices[pos] == a && key.choices[pos] != b)
            }
            Self::AllowedSubset {
                groups, allowed, ..
            } => {
                let Ok(pos) = groups.binary_search(&group) else {
                    return true;
                };
                // Every allowed tuple using `b` at `pos` must also be allowed with `a` at `pos`.
                allowed.iter().filter(|t| t[pos] == b).all(|t_b| {
                    allowed.iter().any(|t_a| {
                        t_a[pos] == a
                            && t_a
                                .iter()
                                .enumerate()
                                .all(|(i, v)| i == pos || *v == t_b[i])
                    })
                })
            }
        }
    }

    pub fn digest_into(&self, h: &mut Sha256) {
        match self {
            Self::ForbiddenTuple(k) => {
                h.update([1u8]);
                k.digest_into(h);
            }
            Self::AllowedSubset {
                topology,
                groups,
                allowed,
            } => {
                h.update([2u8]);
                h.update(topology.to_le_bytes());
                h.update((groups.len() as u64).to_le_bytes());
                for &g in groups.iter() {
                    h.update((g as u64).to_le_bytes());
                }
                h.update((allowed.len() as u64).to_le_bytes());
                for tuple in allowed.iter() {
                    for &(fi, param) in tuple.iter() {
                        h.update(fi.to_le_bytes());
                        encode_param_binding(h, param);
                    }
                }
            }
        }
    }
}

/// Live factored domain for a single `(topology, group)` axis.
///
/// Stores disjoint non-empty `(family_idx, LegalParamDomain)` pieces. Allowing
/// multiple disjoint `Interval` pieces for the same `family_idx` guarantees that
/// punching a hole out of `Interval { lo, hi }` splits into at most two
/// `Interval` pieces in `O(1)` memory without ever materializing an `Explicit`
/// array over `[lo, hi]`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ResidualAxisDomain {
    pub entries: Vec<(u32, LegalParamDomain)>,
}

impl ResidualAxisDomain {
    pub fn empty() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn new(entries: Vec<(u32, LegalParamDomain)>) -> Self {
        let mut out: Vec<(u32, LegalParamDomain)> = entries
            .into_iter()
            .filter(|(_, d)| !d.is_empty())
            .collect();
        out.sort_by_key(|(fi, d)| (*fi, d.first_binding()));
        Self { entries: out }
    }

    /// Singleton axis domain containing only `(family_idx, param)`.
    pub fn singleton(family_idx: u32, param: ParamBinding) -> Self {
        let domain = match param {
            ParamBinding::Unit => LegalParamDomain::Unit,
            ParamBinding::Split(s) => LegalParamDomain::Interval { lo: s, hi: s },
        };
        Self {
            entries: vec![(family_idx, domain)],
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// True iff `(family_idx, param)` is currently live in this axis domain.
    pub fn contains(&self, family_idx: u32, param: ParamBinding) -> bool {
        self.entries
            .iter()
            .any(|(fi, dom)| *fi == family_idx && dom.contains_binding(param))
    }

    /// First live `(family_idx, ParamBinding)` in ascending entry order, if any.
    pub fn first_choice(&self) -> Option<(u32, ParamBinding)> {
        self.entries
            .iter()
            .find_map(|(fi, dom)| dom.first_binding().map(|p| (*fi, p)))
    }

    /// Remove a single `(family_idx, param)` from this axis domain in-place.
    ///
    /// Splits `Interval { lo, hi }` around an interior `s` into two `Interval`
    /// pieces (`[lo, s-1]` and `[s+1, hi]`) in `O(1)` memory.
    /// Returns `true` if the choice was present and removed.
    pub fn remove_param(&mut self, family_idx: u32, param: ParamBinding) -> bool {
        let mut removed = false;
        let mut next_entries = Vec::with_capacity(self.entries.len() + 1);
        for (fi, dom) in self.entries.drain(..) {
            if fi != family_idx || !dom.contains_binding(param) {
                next_entries.push((fi, dom));
                continue;
            }
            removed = true;
            match (dom, param) {
                (LegalParamDomain::Unit, ParamBinding::Unit) => {}
                (LegalParamDomain::Interval { lo, hi }, ParamBinding::Split(s)) => {
                    if lo < s {
                        next_entries.push((fi, LegalParamDomain::Interval { lo, hi: s - 1 }));
                    }
                    if s < hi {
                        next_entries.push((fi, LegalParamDomain::Interval { lo: s + 1, hi }));
                    }
                }
                (LegalParamDomain::Explicit(vals), ParamBinding::Split(s)) => {
                    let refined = LegalParamDomain::Explicit(vals).remove(s);
                    if !refined.is_empty() {
                        next_entries.push((fi, refined));
                    }
                }
                (other, _) => next_entries.push((fi, other)),
            }
        }
        self.entries = next_entries;
        removed
    }

    /// Remove an entire `family_idx` (or only the subdomain `to_remove`) from
    /// this axis domain. Returns `true` if anything was removed.
    pub fn remove_family_domain(
        &mut self,
        family_idx: u32,
        to_remove: &LegalParamDomain,
    ) -> bool {
        if to_remove.is_empty() {
            return false;
        }
        let mut removed = false;
        let mut next_entries = Vec::with_capacity(self.entries.len());
        for (fi, dom) in self.entries.drain(..) {
            if fi != family_idx {
                next_entries.push((fi, dom));
                continue;
            }
            let diff = subtract_domain(&dom, to_remove);
            if diff.len() != 1 || diff[0] != dom {
                removed = true;
            }
            for piece in diff {
                if !piece.is_empty() {
                    next_entries.push((fi, piece));
                }
            }
        }
        self.entries = next_entries;
        removed
    }

    /// Return a new axis domain restricted to `(family_idx, param)` if present,
    /// or empty otherwise.
    pub fn restrict_to(&self, family_idx: u32, param: ParamBinding) -> Self {
        if self.contains(family_idx, param) {
            Self::singleton(family_idx, param)
        } else {
            Self::empty()
        }
    }

    /// Return a copy of this axis domain with `(family_idx, param)` removed.
    pub fn without_param(&self, family_idx: u32, param: ParamBinding) -> Self {
        let mut cloned = self.clone();
        cloned.remove_param(family_idx, param);
        cloned
    }

    /// Distinct live `family_idx` values present on this axis (sorted & deduped).
    pub fn live_families(&self) -> Vec<u32> {
        let mut out: Vec<u32> = self.entries.iter().map(|(fi, _)| *fi).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Collect all live `LegalParamDomain` pieces for `family_idx` in ascending order.
    pub fn domains_for_family(&self, family_idx: u32) -> Vec<LegalParamDomain> {
        let mut out: Vec<LegalParamDomain> = self
            .entries
            .iter()
            .filter(|(fi, _)| *fi == family_idx)
            .map(|(_, d)| d.clone())
            .collect();
        out.sort_by_key(|d| d.first_binding());
        out
    }
}

/// Exact set difference `a \ b`, returning disjoint non-empty pieces without
/// expanding large intervals into explicit vectors.
pub(crate) fn subtract_domain(a: &LegalParamDomain, b: &LegalParamDomain) -> Vec<LegalParamDomain> {
    if a.is_empty() || b.is_empty() {
        return if a.is_empty() {
            Vec::new()
        } else {
            vec![a.clone()]
        };
    }
    match (a, b) {
        (LegalParamDomain::Unit, LegalParamDomain::Unit) => Vec::new(),
        (LegalParamDomain::Unit, _) => vec![LegalParamDomain::Unit],
        (_, LegalParamDomain::Unit) => vec![a.clone()],
        (
            LegalParamDomain::Interval { lo: a0, hi: a1 },
            LegalParamDomain::Interval { lo: b0, hi: b1 },
        ) => {
            if *b1 < *a0 || *b0 > *a1 {
                return vec![a.clone()];
            }
            let mut out = Vec::with_capacity(2);
            if *a0 < *b0 {
                out.push(LegalParamDomain::Interval {
                    lo: *a0,
                    hi: *b0 - 1,
                });
            }
            if *b1 < *a1 {
                out.push(LegalParamDomain::Interval {
                    lo: *b1 + 1,
                    hi: *a1,
                });
            }
            out
        }
        (LegalParamDomain::Interval { lo, hi }, LegalParamDomain::Explicit(holes)) => {
            let mut out = Vec::new();
            let mut cur = *lo;
            for &h in holes.iter() {
                if h < cur {
                    continue;
                }
                if h > *hi {
                    break;
                }
                if cur < h {
                    out.push(LegalParamDomain::Interval { lo: cur, hi: h - 1 });
                }
                if h == u32::MAX {
                    return out;
                }
                cur = h + 1;
            }
            if cur <= *hi {
                out.push(LegalParamDomain::Interval { lo: cur, hi: *hi });
            }
            out
        }
        (LegalParamDomain::Explicit(vals), other) => {
            let kept: Vec<u32> = vals.iter().copied().filter(|&v| !other.contains(v)).collect();
            if kept.is_empty() {
                Vec::new()
            } else {
                vec![LegalParamDomain::Explicit(Arc::from(kept))]
            }
        }
    }
}

/// Live factored subdomain `(topology, axes, active_refusals)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ResidualDomain {
    pub topology: u32,
    pub axes: Box<[ResidualAxisDomain]>,
    pub active_refusals: Vec<CoupledRefusalKey>,
}

impl ResidualDomain {
    /// Construct the initial full residual domain for one topology of `template`.
    pub fn from_topology(template: &SpanTemplate, topo: &RealizationTopology) -> Self {
        let axes = topo
            .group_families
            .iter()
            .enumerate()
            .map(|(slot, fams)| {
                let g = topo.template_group(slot);
                let entries = fams
                    .iter()
                    .map(|&fi| (fi, template.groups[g].families[fi as usize].domain()))
                    .collect();
                ResidualAxisDomain::new(entries)
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            topology: topo.id,
            axes,
            active_refusals: Vec::new(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.axes.iter().any(ResidualAxisDomain::is_empty)
    }

    #[inline]
    pub fn num_axes(&self) -> usize {
        self.axes.len()
    }

    /// True iff `coord` lies inside this residual box and violates none of its
    /// `active_refusals`.
    pub fn contains_coord(&self, template_id: TemplateId, coord: &ChoiceCoord) -> bool {
        if coord.topology != self.topology || coord.choices.len() != self.axes.len() {
            return false;
        }
        let in_box = self
            .axes
            .iter()
            .zip(coord.choices.iter())
            .all(|(axis, &(fi, param))| axis.contains(fi, param));
        if !in_box {
            return false;
        }
        !self
            .active_refusals
            .iter()
            .any(|r| r.matches(template_id, coord))
    }

    /// Remove a single `(family_idx, param)` from `self.axes[group]` in-place.
    pub fn refine_remove_param(
        &mut self,
        group: usize,
        family_idx: u32,
        param: ParamBinding,
    ) -> bool {
        self.axes[group].remove_param(family_idx, param)
    }

    /// Remove a proved infeasible subdomain `(family_idx, domain)` from `self.axes[group]`.
    pub fn refine_remove_family_domain(
        &mut self,
        group: usize,
        family_idx: u32,
        domain: &LegalParamDomain,
    ) -> bool {
        self.axes[group].remove_family_domain(family_idx, domain)
    }

    /// Refine `self \ {excluded}` into **at most `k` disjoint factored sub-boxes**
    /// (`k = self.axes.len()`), NEVER materializing `∏ |G_g|`.
    ///
    /// Mathematical invariant:
    /// - Pairwise disjoint: `B_i ∩ B_j = ∅` for `i ≠ j`.
    /// - Exact coverage: `⋃ B_i = self \ {excluded}`.
    /// - If `excluded ∉ self`, returns `vec![self.clone()]` unchanged.
    pub fn split_around_tuple(&self, excluded: &[(u32, ParamBinding)]) -> Vec<Self> {
        assert_eq!(
            excluded.len(),
            self.axes.len(),
            "excluded tuple arity mismatch"
        );
        if self.is_empty() {
            return Vec::new();
        }
        let contained = self
            .axes
            .iter()
            .zip(excluded.iter())
            .all(|(axis, &(fi, param))| axis.contains(fi, param));
        if !contained {
            return vec![self.clone()];
        }

        let k = self.axes.len();
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            let (fi_i, param_i) = excluded[i];
            let reduced_i = self.axes[i].without_param(fi_i, param_i);
            if reduced_i.is_empty() {
                continue;
            }
            let mut sub_axes = Vec::with_capacity(k);
            for &(fi_j, param_j) in excluded.iter().take(i) {
                sub_axes.push(ResidualAxisDomain::singleton(fi_j, param_j));
            }
            sub_axes.push(reduced_i);
            for axis_j in &self.axes[(i + 1)..k] {
                sub_axes.push(axis_j.clone());
            }
            out.push(Self {
                topology: self.topology,
                axes: sub_axes.into_boxed_slice(),
                active_refusals: self.active_refusals.clone(),
            });
        }
        out
    }

    /// Refine `self` around a [`CoupledRefusalKey`] on `r <= k` coupled groups
    /// into **at most `r` disjoint factored sub-boxes**, leaving all unrelated
    /// groups completely untouched.
    pub fn split_around_coupled_refusal(&self, refusal: &CoupledRefusalKey) -> Vec<Self> {
        if self.is_empty() || self.topology != refusal.topology {
            return if self.is_empty() {
                Vec::new()
            } else {
                vec![self.clone()]
            };
        }
        let contained = refusal
            .coupled_groups
            .iter()
            .zip(refusal.choices.iter())
            .all(|(&g, &(fi, param))| {
                self.axes
                    .get(g)
                    .is_some_and(|axis| axis.contains(fi, param))
            });
        if !contained {
            return vec![self.clone()];
        }

        let r = refusal.coupled_groups.len();
        let mut out = Vec::with_capacity(r);
        for idx in 0..r {
            let g_i = refusal.coupled_groups[idx];
            let (fi_i, param_i) = refusal.choices[idx];
            let reduced_i = self.axes[g_i].without_param(fi_i, param_i);
            if reduced_i.is_empty() {
                continue;
            }
            let mut sub_axes = self.axes.to_vec();
            for prev in 0..idx {
                let g_p = refusal.coupled_groups[prev];
                let (fi_p, param_p) = refusal.choices[prev];
                sub_axes[g_p] = ResidualAxisDomain::singleton(fi_p, param_p);
            }
            sub_axes[g_i] = reduced_i;
            out.push(Self {
                topology: self.topology,
                axes: sub_axes.into_boxed_slice(),
                active_refusals: self.active_refusals.clone(),
            });
        }
        out
    }
}

/// Complete factored decision space over an immutable [`SpanTemplate`].
///
/// Exclusive feasible-set representation owned by `seismic-solve`: tracks live
/// [`ResidualDomain`]s, genuine [`CouplingConstraint`]s, and explicit omitted
/// provider scope (`omitted_scope`).
#[derive(Clone, Debug)]
pub struct FactoredSpace {
    pub template: Arc<SpanTemplate>,
    pub residuals: Vec<ResidualDomain>,
    pub constraints: Vec<CouplingConstraint>,
    pub omitted_scope: Vec<FrontierCut>,
}

impl FactoredSpace {
    /// Construct a fresh [`FactoredSpace`] covering every topology and family
    /// in `template`.
    pub fn from_template(
        template: Arc<SpanTemplate>,
        constraints: Vec<CouplingConstraint>,
        omitted_scope: Vec<FrontierCut>,
    ) -> Self {
        let mut residuals: Vec<ResidualDomain> = template
            .topologies
            .iter()
            .map(|topo| ResidualDomain::from_topology(&template, topo))
            .filter(|r| !r.is_empty())
            .collect();
        // Immediately split any initial ForbiddenTuple constraints into clean
        // disjoint residuals while retaining them in `constraints` for
        // completion-support checks.
        let initial_refusals: Vec<CoupledRefusalKey> = constraints
            .iter()
            .filter_map(|c| match c {
                CouplingConstraint::ForbiddenTuple(k) => Some(k.clone()),
                CouplingConstraint::AllowedSubset { .. } => None,
            })
            .collect();
        for refusal in &initial_refusals {
            residuals = split_residuals_around_refusal(residuals, refusal);
        }
        Self {
            template,
            residuals,
            constraints,
            omitted_scope,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.residuals.iter().all(ResidualDomain::is_empty)
    }

    /// True iff `coord` is covered by a live residual and satisfies all
    /// [`Self::constraints`].
    pub fn is_coord_legal(&self, coord: &ChoiceCoord) -> bool {
        let in_live = self
            .residuals
            .iter()
            .any(|r| r.contains_coord(self.template.id, coord));
        if !in_live {
            return false;
        }
        self.constraints
            .iter()
            .all(|c| c.is_satisfied(self.template.id, coord))
    }

    /// True iff `coord` satisfies all [`Self::constraints`] (independent of
    /// residual membership).
    pub fn satisfies_constraints(&self, coord: &ChoiceCoord) -> bool {
        self.constraints
            .iter()
            .all(|c| c.is_satisfied(self.template.id, coord))
    }

    /// Exclude one exact concrete tuple `coord` from all matching live
    /// residuals via [`ResidualDomain::split_around_tuple`] (`O(k)` sub-boxes,
    /// ZERO Cartesian expansion!).
    pub fn exclude_tuple(&mut self, coord: &ChoiceCoord) {
        let mut next = Vec::with_capacity(self.residuals.len() + coord.choices.len());
        for res in self.residuals.drain(..) {
            if res.topology == coord.topology {
                next.extend(res.split_around_tuple(&coord.choices));
            } else {
                next.push(res);
            }
        }
        self.residuals = next;
    }

    /// Record a scoped [`CoupledRefusalKey`] and refine all matching live
    /// residuals around it, keeping every other combination live.
    pub fn apply_coupled_refusal(&mut self, refusal: CoupledRefusalKey) {
        let constraint = CouplingConstraint::ForbiddenTuple(refusal.clone());
        if !self.constraints.contains(&constraint) {
            self.constraints.push(constraint);
        }
        let residuals = std::mem::take(&mut self.residuals);
        self.residuals = split_residuals_around_refusal(residuals, &refusal);
    }

    /// Remove a proved infeasible `(family_idx, domain)` on template `group`
    /// across all live residuals whose topology covers `group`, preserving all
    /// unproved subdomains and skipping horizontal-cover topologies that do not
    /// contain `group`.
    pub fn apply_family_infeasible(
        &mut self,
        group: usize,
        family_idx: u32,
        domain: &LegalParamDomain,
    ) {
        for res in &mut self.residuals {
            let Some(topo) = self.template.topology(res.topology) else {
                continue;
            };
            if let Some(slot) = topo.active_groups.iter().position(|&g| g == group) {
                res.refine_remove_family_domain(slot, family_idx, domain);
            }
        }
        self.residuals.retain(|r| !r.is_empty());
    }

    /// Deterministic SHA-256 digest of all constraints affecting `(topology, group)`
    /// (combined with any extra coupled refusals from [`crate::evidence::EvidenceStore`]).
    pub fn coupled_constraint_digest(
        &self,
        topology: u32,
        group: usize,
        extra_refusals: &[&CoupledRefusalKey],
    ) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"seismic.solve.coupled-constraints.v1\0");
        h.update(topology.to_le_bytes());
        h.update((group as u64).to_le_bytes());
        for c in &self.constraints {
            if c.involves_group(topology, group) {
                c.digest_into(&mut h);
            }
        }
        let mut sorted_extra: Vec<&CoupledRefusalKey> = extra_refusals
            .iter()
            .copied()
            .filter(|r| r.involves_group(topology, group))
            .collect();
        sorted_extra.sort();
        sorted_extra.dedup();
        for r in sorted_extra {
            r.digest_into(&mut h);
        }
        h.finalize().into()
    }

    /// Exact completion-support transfer test across all space constraints and
    /// additional [`CoupledRefusalKey`]s from evidence.
    pub fn transfers_coupling_support(
        &self,
        topology: u32,
        group: usize,
        a: (u32, ParamBinding),
        b: (u32, ParamBinding),
        extra_refusals: &[&CoupledRefusalKey],
    ) -> bool {
        if !self
            .constraints
            .iter()
            .all(|c| c.transfers_completion_support(topology, group, a, b))
        {
            return false;
        }
        extra_refusals.iter().all(|r| {
            !r.constrains_choice(topology, group, a) || r.constrains_choice(topology, group, b)
        })
    }
}

fn split_residuals_around_refusal(
    residuals: Vec<ResidualDomain>,
    refusal: &CoupledRefusalKey,
) -> Vec<ResidualDomain> {
    let mut next = Vec::with_capacity(residuals.len() + refusal.coupled_groups.len());
    for res in residuals {
        if res.topology == refusal.topology {
            next.extend(res.split_around_coupled_refusal(refusal));
        } else {
            next.push(res);
        }
    }
    next
}

fn encode_param_binding(h: &mut Sha256, param: ParamBinding) {
    match param {
        ParamBinding::Unit => h.update([0u8]),
        ParamBinding::Split(s) => {
            h.update([1u8]);
            h.update(s.to_le_bytes());
        }
    }
}
