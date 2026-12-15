//! A rank's reductions are part of the decoder.  A cut names the projection
//! producing the partial and its residual input, if any.  Region formation
//! cannot hoist a consumer (normalization, merge or the next block) through it.
use super::builder::{BlockStageNodes, FfnStageNodes, MixerStageNodes};
use crate::TargetProgramPlan;
use crate::mesh::UnprovenExpertFold;
use magnitude_family_contracts::{ActivationDType, Decoder};
use seismic::group::{
    CollectiveRealization, CollectiveTarget, ExchangeProjection, ReduceRounding, ReduceWriteMode,
};
use seismic::kernel::{StepGraphError, StepNodeId};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReductionBase {
    /// Sum the projection before a nonlinear tail, branch merge or stream join.
    Projection,
    /// Add the sum of partials to one copy of the active hidden state.
    Residual {
        producer: StepNodeId,
        input: &'static str,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RankReduction {
    pub after: StepNodeId,
    pub base: ReductionBase,
    site: ReductionSite,
}

/// Pre-fusion semantic identity, independent of local entry numbering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
enum Contribution {
    Attention,
    Recurrent,
    Dense,
    Routed,
    UnprovenRouted(UnprovenExpertFold),
    ParallelDense,
    ParallelRouted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
struct ReductionSite {
    block: usize,
    contribution: Contribution,
    bytes: u64,
    mode: ReduceWriteMode,
    ranks: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ReductionSequence {
    sites: Vec<ReductionSite>,
    exact: bool,
}

impl ReductionSequence {
    pub(super) fn new(
        reductions: &[RankReduction],
        precision: &seismic::PrecisionContract,
    ) -> Self {
        Self {
            sites: reductions.iter().map(|r| r.site).collect(),
            exact: precision.has_any_exact_observable(),
        }
    }
}

pub(crate) enum RankParticipation {
    Active(Arc<RankExchanges>),
    Required(ReductionSequence),
}

/// All ranks use the same ordered publication decisions, including when a
/// warm peer must supply the choice to a rank whose row class was evicted.
#[derive(Debug, PartialEq)]
pub(crate) struct RankExchanges {
    pub(super) target: CollectiveTarget,
    sequence: ReductionSequence,
    routes: Vec<CollectiveRealization>,
    /// All admitted collective realizations per reduction site (first entry is
    /// the agreed default route), retained for coupled collective placement
    /// search (`CollectivePlacement::Coupled`) without re-reserving slots.
    site_offers: Vec<Vec<CollectiveRealization>>,
}

impl RankExchanges {
    pub(crate) fn agree(
        target: &CollectiveTarget,
        ranks: usize,
        parts: usize,
        participants: Vec<RankParticipation>,
        group: &mut crate::mesh::DeviceGroup,
        capture: bool,
    ) -> Result<Arc<Self>, String> {
        Self::agree_with(
            target, ranks, parts, participants, capture, group,
            |group, sites, exact| group.select_whole_step(target, sites, exact),
            |group, route, offset| group.reserve_exchange(route, offset),
        )
    }

    #[cfg(test)]
    fn agree_stream(
        target: &CollectiveTarget,
        ranks: usize,
        parts: usize,
        participants: Vec<RankParticipation>,
        mut reserve: impl FnMut(&CollectiveRealization, usize) -> Result<(), String>,
    ) -> Result<Arc<Self>, String> {
        Self::agree_with(
            target, ranks, parts, participants, false, &mut (),
            |_, _, _| unreachable!(),
            |_, route, offset| reserve(route, offset),
        )
    }

    fn agree_with<C>(
        target: &CollectiveTarget,
        ranks: usize,
        parts: usize,
        participants: Vec<RankParticipation>,
        capture: bool,
        group: &mut C,
        whole: impl FnOnce(&mut C, &[(u64, ReduceWriteMode, [u8; 32])], bool)
            -> Result<Option<Vec<CollectiveRealization>>, String>,
        mut reserve: impl FnMut(&mut C, &CollectiveRealization, usize) -> Result<(), String>,
    ) -> Result<Arc<Self>, String> {
        if parts == 0 || ranks < 2 || participants.len() != ranks * parts {
            return Err("incomplete collective participation".into());
        }
        // A split prefill has identical row count and reduction sites on
        // both halves, even when their history segments and readout differ.
        let mut cached: Option<Arc<Self>> = None;
        let mut required = None;
        for (index, participant) in participants.into_iter().enumerate() {
            match participant {
                RankParticipation::Active(active) => {
                    if !target.same_opening(&active.target)
                        || cached
                            .as_ref()
                            .is_some_and(|old| !Arc::ptr_eq(old, &active) && **old != *active)
                    {
                        return Err(format!(
                            "rank {} has a different installed collective plan",
                            index / parts
                        ));
                    }
                    cached = Some(active);
                }
                RankParticipation::Required(sequence) => {
                    if required.as_ref().is_some_and(|old| old != &sequence) {
                        return Err(format!(
                            "rank {} disagrees on ordered reduction sites or write modes",
                            index / parts
                        ));
                    }
                    required = Some(sequence);
                }
            }
        }
        let eligible = capture && parts == 1;
        if let Some(active) = cached {
            if required.as_ref().is_some_and(|seq| seq != &active.sequence) {
                return Err("new rank disagrees with the installed collective sequence".into());
            }
            if active.is_whole_step() {
                if !eligible {
                    return Err("installed whole-step exchange requires one captured cohort".into());
                }
                return Ok(active);
            }
            for (ordinal, route) in active.routes.iter().enumerate() {
                for part in 0..parts {
                    reserve(group, route, part * active.routes.len() + ordinal)?;
                }
            }
            return Ok(active);
        }
        let sequence = required.expect("nonempty cohort");
        // An exact transfer preserves rank partials, but grouping the choices
        // by owner changes the F32 fold before the nonlinear gated tail.
        // Check the entire sequence before reserving even an earlier exchange.
        for site in &sequence.sites {
            if let Contribution::UnprovenRouted(fold) = site.contribution {
                let proof = if sequence.exact {
                    "preserve the ordered choice fold before rounding"
                } else {
                    "bound the composed error through the projection and residual tail"
                };
                return Err(format!("block {}: {}: {proof}", site.block, fold.reason()));
            }
        }
        let mut sites = Vec::with_capacity(sequence.sites.len());
        for (ordinal, site) in sequence.sites.iter().enumerate() {
            use sha2::{Digest, Sha256};
            if site.ranks != ranks {
                return Err(format!(
                    "reduction {ordinal} expects {} ranks, opened {ranks}",
                    site.ranks
                ));
            }
            let semantic_id = Sha256::digest(
                serde_json::to_vec(&("decoder.f32.sum", ordinal, site))
                    .expect("fixed reduction schema"),
            )
            .into();
            sites.push((site.bytes, site.mode, semantic_id));
        }
        // A graph is one measured alternative for the entire semantic sequence.
        // Do not reserve stream slots for it or install a partially covered rank.
        if eligible && !sites.is_empty() {
            if let Some(routes) = whole(group, &sites, sequence.exact)? {
                if routes.len() != sites.len()
                    || !routes.iter().all(CollectiveRealization::is_whole_step)
                {
                    return Err("incomplete whole-step collective selection".into());
                }
                let site_offers = routes.iter().map(|r| vec![r.clone()]).collect();
                return Ok(Arc::new(Self {
                    target: target.clone(),
                    sequence,
                    routes,
                    site_offers,
                }));
            }
        }
        let mut routes = Vec::with_capacity(sites.len());
        let mut site_offers = Vec::with_capacity(sites.len());
        for (ordinal, (bytes, _, semantic_id)) in sites.into_iter().enumerate() {
            let route =
                target.select_allreduce_sum(bytes, sequence.exact, semantic_id, |route| {
                    for part in 0..parts {
                        reserve(group, route, part * sequence.sites.len() + ordinal)?;
                    }
                    Ok(())
                })?;
            // Enumerate all admitted realizations for this site read-only
            // (without touching `group` reservations) so coupled search can
            // jointly evaluate protocol alternatives alongside fusion cuts.
            let mut offers = vec![route.clone()];
            let _ = target.select_allreduce_sum(bytes, sequence.exact, semantic_id, |cand| {
                if !offers.contains(cand) {
                    offers.push(cand.clone());
                }
                Err("probe".into())
            });
            routes.push(route);
            site_offers.push(offers);
        }
        Ok(Arc::new(Self {
            target: target.clone(),
            sequence,
            routes,
            site_offers,
        }))
    }

    pub(crate) fn is_whole_step(&self) -> bool {
        self.routes.first().is_some_and(CollectiveRealization::is_whole_step)
    }

    pub(crate) fn commands(&self, parts: usize) -> Vec<(ReduceWriteMode, CollectiveRealization)> {
        (0..parts)
            .flat_map(|_| {
                self.sequence
                    .sites
                    .iter()
                    .zip(&self.routes)
                    .map(|(site, route)| (site.mode, route.clone()))
            })
            .collect()
    }

    pub(super) fn project(
        &self,
        reductions: &[RankReduction],
        precision: &seismic::PrecisionContract,
    ) -> Result<ExchangeProjection, StepGraphError> {
        if self.sequence != ReductionSequence::new(reductions, precision) {
            return Err(StepGraphError::DispatchFailed(
                "formed reduction sites differ from the admitted group".into(),
            ));
        }
        self.target
            .project(
                reductions
                    .iter()
                    .zip(&self.routes)
                    .map(|(site, route)| (site.after.0 as usize, route)),
            )
            .map_err(StepGraphError::DispatchFailed)
    }

    /// Export all admitted collective realization offers per reduction site
    /// (keyed by step-graph node index) for coupled partition/collective search.
    #[allow(dead_code)]
    pub(crate) fn coupled_offers(
        &self,
        reductions: &[RankReduction],
        precision: &seismic::PrecisionContract,
    ) -> Result<std::collections::BTreeMap<usize, Vec<CollectiveRealization>>, StepGraphError> {
        if self.sequence != ReductionSequence::new(reductions, precision) {
            return Err(StepGraphError::DispatchFailed(
                "formed reduction sites differ from the admitted group".into(),
            ));
        }
        let mut out = std::collections::BTreeMap::new();
        for (site, offers) in reductions.iter().zip(&self.site_offers) {
            for offer in offers {
                if !self.target.owns(offer) {
                    return Err(StepGraphError::DispatchFailed(
                        "coupled collective offer is not owned by the active opening".into(),
                    ));
                }
            }
            if out.insert(site.after.0 as usize, offers.clone()).is_some() {
                return Err(StepGraphError::DispatchFailed(
                    "duplicate reduction site in coupled collective offers".into(),
                ));
            }
        }
        Ok(out)
    }
}

impl RankReduction {
    pub(super) fn for_decoder(
        decoder: &Decoder,
        plan: &TargetProgramPlan,
        blocks: &[BlockStageNodes],
        hidden_bytes: u64,
    ) -> Vec<Self> {
        let Some(shard) = plan.shard() else {
            return Vec::new();
        };
        let round = match decoder.activation_dtype {
            ActivationDType::BF16 => ReduceRounding::Bf16,
            ActivationDType::F16 => ReduceRounding::F16,
        };
        let mut reductions = Vec::new();
        for block in blocks {
            let mut push = |contribution, after, base, mode| {
                reductions.push(Self {
                    after,
                    base,
                    site: ReductionSite {
                        block: block.block_index,
                        contribution,
                        bytes: hidden_bytes,
                        ranks: shard.world_size,
                        mode,
                    },
                });
            };
            let output = match block.mixer {
                MixerStageNodes::Attention(n) if shard.attention_sharded => {
                    Some((Contribution::Attention, n.output))
                }
                MixerStageNodes::Recurrent(n) if shard.recurrent_sharded => {
                    Some((Contribution::Recurrent, n.output))
                }
                _ => None,
            };
            if let Some((site, output)) = output {
                let (base, mode) = if block.mixer_tail.is_some() {
                    (ReductionBase::Projection, ReduceWriteMode::OverwriteDst)
                } else if block.mixer_stream_mix.is_some() {
                    (
                        ReductionBase::Projection,
                        ReduceWriteMode::OverwriteDstRounded(round),
                    )
                } else {
                    (
                        ReductionBase::Residual {
                            producer: output,
                            input: "hidden",
                        },
                        ReduceWriteMode::AddResidualRounded(round),
                    )
                };
                push(site, output, base, mode);
            }
            let ffn = match block.ffn {
                Some(FfnStageNodes::Dense(n)) if shard.dense_ffn_sharded => {
                    Some((Contribution::Dense, n.output, None, "residual"))
                }
                Some(FfnStageNodes::Routed(n)) if shard.expert_sharded => {
                    Some((Contribution::Routed, n.output, None, "residual"))
                }
                Some(FfnStageNodes::GeneralRouted(n)) if shard.expert_sharded => {
                    let op = &decoder.blocks[block.block_index].sublayers[1].op;
                    let routed = crate::operators::routed::routed_ffn(op)
                        .expect("general routed graph has a routed decoder sublayer");
                    let contribution = UnprovenExpertFold::of(routed)
                        .map_or(Contribution::Routed, Contribution::UnprovenRouted);
                    let base = if n.latent_up.is_some() { "residual" } else { "base" };
                    Some((contribution, n.tail(), n.shared_output, base))
                }
                Some(FfnStageNodes::Parallel(n)) => {
                    if shard.dense_ffn_sharded {
                        push(
                            Contribution::ParallelDense,
                            n.dense_down,
                            ReductionBase::Projection,
                            ReduceWriteMode::OverwriteDst,
                        );
                    }
                    if shard.expert_sharded {
                        push(
                            Contribution::ParallelRouted,
                            n.routed.combine,
                            ReductionBase::Projection,
                            ReduceWriteMode::OverwriteDst,
                        );
                    }
                    None
                }
                _ => None,
            };
            if let Some((site, output, shared, input)) = ffn {
                if block.ffn_tail.is_some() || block.ffn_stream_join.is_some() {
                    push(
                        site,
                        output,
                        ReductionBase::Projection,
                        ReduceWriteMode::OverwriteDst,
                    );
                } else if let Some(shared) = shared {
                    // The shared projection and routed combine together form the partial.
                    // Keep the original hidden state intact until all ranks arrive.
                    push(
                        site,
                        output,
                        ReductionBase::Residual {
                            producer: shared,
                            input: "residual",
                        },
                        ReduceWriteMode::AddResidual,
                    );
                } else {
                    push(
                        site,
                        output,
                        ReductionBase::Residual {
                            producer: output,
                            input,
                        },
                        ReduceWriteMode::AddResidual,
                    );
                }
            }
        }
        assert_eq!(
            reductions.len(),
            shard.decoder_sum_count(decoder),
            "decoder reduction sites differ from the placement projection"
        );
        reductions
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic::group::{synthetic::group, CollectiveImplementation, CudaExchange};

    fn site(after: u32) -> RankReduction {
        RankReduction {
            after: StepNodeId(after),
            base: ReductionBase::Projection,
            site: ReductionSite {
                block: 4,
                contribution: Contribution::ParallelDense,
                bytes: 4096,
                mode: ReduceWriteMode::OverwriteDst,
                ranks: 2,
            },
        }
    }

    fn required(reductions: &[RankReduction]) -> RankParticipation {
        RankParticipation::Required(ReductionSequence::new(
            reductions,
            &seismic::PrecisionContract::Exact,
        ))
    }

    #[test]
    fn cohort_whole_step_winner_reuses_one_opening_after_rank_eviction() {
        let (target, observe) = seismic::group::synthetic::replay(2.0, [1.0; 3]);
        let mut left = [site(1), site(2)];
        left[1].site.mode = ReduceWriteMode::AddResidual;
        let mut right = left;
        right[0].after = StepNodeId(10);
        right[1].after = StepNodeId(20);
        let shared = RankExchanges::agree_with(
            &target, 2, 1, vec![required(&left), required(&right)], true, &mut (),
            |_, sites, exact| observe(sites, exact),
            |_, _, _| panic!("whole-step replay cannot reserve a stream slot"),
        ).unwrap();
        assert!(shared.is_whole_step());
        let commands = shared.commands(1);
        assert_eq!(commands.len(), 2);
        for (ordinal, (mode, route)) in commands.iter().enumerate() {
            assert_eq!(*mode, left[ordinal].site.mode);
            route.check_whole_step(&commands[0].1, ordinal, 2, mode.ptx_code()).unwrap();
        }
        let replay = |capture| RankExchanges::agree_with(
            &target, 2, 1, vec![RankParticipation::Active(shared.clone()), required(&right)],
            capture, &mut (),
            |_, _, _| panic!("warm peer already owns the measured sequence"),
            |_, _, _| panic!("no stream reservation during replay"),
        );
        let restored = replay(true).unwrap();
        assert!(Arc::ptr_eq(&restored, &shared));
        let projected = restored.project(&right, &seismic::PrecisionContract::Exact).unwrap();
        assert_eq!(projected.exchanges()[&20], commands[1].1);
        assert!(replay(false).is_err());
    }

    #[test]
    fn cohort_whole_step_considers_only_complete_single_part_protocols() {
        let left = [site(1), site(2)];
        let right = [site(10), site(20)];
        let target = group(2.0);
        for (capture, parts) in [(true, 1), (true, 2), (false, 1)] {
            let mut probes = 0;
            let mut reserved = Vec::new();
            let shared = RankExchanges::agree_with(
                &target, 2, parts,
                [&left, &right].into_iter()
                    .flat_map(|sites| (0..parts).map(move |_| required(sites))).collect(),
                capture, &mut (),
                |_, sequence, exact| {
                    probes += 1;
                    assert!(exact);
                    assert_eq!(sequence.len(), 2);
                    assert_ne!(sequence[0].2, sequence[1].2);
                    for &(bytes, mode, _) in sequence {
                        assert_eq!((bytes, mode), (4096, ReduceWriteMode::OverwriteDst));
                    }
                    Ok(None)
                },
                |_, _, slot| { reserved.push(slot); Ok(()) },
            ).unwrap();
            assert_eq!(probes, usize::from(capture && parts == 1));
            reserved.sort_unstable();
            assert_eq!(reserved, (0..parts * 2).collect::<Vec<_>>());
            assert_eq!(shared.commands(parts).len(), parts * 2);
        }
        let incomplete = RankExchanges::agree_with(
            &target, 2, 1, vec![required(&left), required(&right)], true, &mut (),
            |_, _, _| Ok(Some(Vec::new())),
            |_, _, _| panic!("a partial graph cannot acquire a stream route"),
        );
        assert!(incomplete.unwrap_err().contains("incomplete whole-step"));
    }

    #[test]
    fn cohort_rejects_exact_normalized_routing_before_any_exchange() {
        // Choices 0 and 2 are on one rank, choice 1 on its peer.
        let [a, b, c] = [16_777_216.0f32, 1.0, -16_777_216.0];
        assert_eq!((a + b) + c, 0.0);
        assert_eq!((a + c) + b, 1.0);
        let mut normalized = site(10);
        normalized.site.contribution = Contribution::UnprovenRouted(UnprovenExpertFold::Normalized);
        let sites = [site(3), normalized];
        let result = RankExchanges::agree_stream(
            &group(2.0),
            2,
            1,
            vec![required(&sites), required(&sites)],
            |_, _| panic!("must refuse before reserving even the first exchange"),
        );
        assert!(result.unwrap_err().contains("ordered choice fold"));

        let contract = crate::ResolvedNumericalProfile::standard().contract();
        let sequence = || RankParticipation::Required(ReductionSequence::new(&sites, &contract));
        let result = RankExchanges::agree_stream(
            &group(2.0),
            2,
            1,
            vec![sequence(), sequence()],
            |_, _| panic!("no reservations without a composed witness"),
        );
        assert!(result.unwrap_err().contains("composed error"));
    }

    #[test]
    fn cohort_agrees_before_issue_across_different_rank_local_numbering_and_cache_hits() {
        let group = group(2.0);
        let left = site(8);
        let right = site(9);
        let mut reservations = 0;
        let shared = RankExchanges::agree_stream(
            &group,
            2,
            1,
            vec![required(&[left]), required(&[right])],
            |route, offset| {
                assert_eq!(offset, 0);
                assert_eq!(
                    route.algorithm(),
                    CollectiveImplementation::CudaAllReduce(CudaExchange::Staged)
                );
                reservations += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(reservations, 1);
        let precision = seismic::PrecisionContract::Exact;
        let first = shared.project(&[left], &precision).unwrap();
        let second = shared.project(&[right], &precision).unwrap();
        let route = &first.exchanges()[&8];
        assert_eq!(route, &second.exchanges()[&9]);
        // Identical calibration does not grant a second opening permission
        // to publish this cohort's route. Each node gets a single exchange.
        let other = seismic::group::synthetic::group(2.0);
        assert!(other.project([(8, route)]).is_err());
        assert!(group.project([(8, route), (8, route)]).is_err());
        let reused = RankExchanges::agree_stream(
            &group,
            2,
            1,
            vec![
                RankParticipation::Active(shared.clone()),
                required(&[site(10)]),
            ],
            |route, _| {
                assert_eq!(route, &first.exchanges()[&8]);
                Ok(())
            },
        )
        .unwrap();
        assert!(Arc::ptr_eq(&shared, &reused));
    }

    #[test]
    fn cohort_rejects_same_size_different_writes_and_slot_failure_before_issue() {
        let group = group(1.0);
        let left = site(8);
        let mut right = site(9);
        right.site.mode = ReduceWriteMode::OverwriteDstRounded(ReduceRounding::F16);
        assert!(RankExchanges::agree_stream(
            &group,
            2,
            1,
            vec![required(&[left]), required(&[right])],
            |_, _| panic!("no reservation before peer agreement"),
        )
        .is_err());
        right.site.mode = left.site.mode;
        right.site.contribution = Contribution::ParallelRouted;
        assert!(RankExchanges::agree_stream(
            &group,
            2,
            1,
            vec![required(&[left]), required(&[right])],
            |_, _| panic!("no reservation before peer agreement"),
        )
        .is_err());
        let mut attempts = Vec::new();
        let selected = RankExchanges::agree_stream(
            &group,
            2,
            1,
            vec![required(&[left]), required(&[left])],
            |route, _| {
                let algorithm = route.algorithm();
                attempts.push(algorithm);
                if algorithm == CollectiveImplementation::CudaAllReduce(CudaExchange::Bulk) {
                    Err("not enough staging capacity".into())
                } else {
                    Ok(())
                }
            },
        )
        .unwrap();
        assert_eq!(
            attempts,
            [
                CollectiveImplementation::CudaAllReduce(CudaExchange::Bulk),
                CollectiveImplementation::CudaAllReduce(CudaExchange::Staged),
            ]
        );
        assert_eq!(selected.routes[0].algorithm(), attempts[1]);
        assert!(RankExchanges::agree_stream(
            &group,
            2,
            1,
            vec![RankParticipation::Active(selected), required(&[left])],
            |_, _| Err("staging unavailable".into()),
        )
        .is_err());
    }

    #[test]
    fn coupled_offers_exports_all_admitted_protocols_without_extra_reservations() {
        let group = group(1.0);
        let left = site(8);
        let right = site(9);
        let mut reservations = 0usize;
        let shared = RankExchanges::agree_stream(
            &group,
            2,
            1,
            vec![required(&[left]), required(&[right])],
            |_, _| {
                reservations += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(reservations, 1, "probing coupled offers must not reserve slots");

        let precision = seismic::PrecisionContract::Exact;
        let offers = shared.coupled_offers(&[left], &precision).unwrap();
        let site_offers = &offers[&8];
        assert!(
            site_offers.len() >= 2,
            "expected both Bulk and Staged protocol offers, got {site_offers:?}"
        );
        assert_eq!(
            site_offers[0].algorithm(),
            CollectiveImplementation::CudaAllReduce(CudaExchange::Bulk)
        );
        assert!(site_offers
            .iter()
            .any(|o| o.algorithm() == CollectiveImplementation::CudaAllReduce(CudaExchange::Staged)));

        // Mismatched precision/sequence must still be rejected.
        let standard = crate::ResolvedNumericalProfile::standard().contract();
        assert!(shared.coupled_offers(&[left], &standard).is_err());
    }
}
