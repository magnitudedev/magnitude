//! Bounded permanent turnover at an otherwise stalled reserve boundary.
//! This only runs inside LinkMover's existing admission and slot-reuse locks.
//! The transport still owns the transfer, cancellation and publication.

use super::*;
use super::stage_credit::Credit;
use std::sync::atomic::AtomicU64;

const SWAPS_PER_STEP: usize = 4;

pub(super) struct Proposal {
    pub(super) group: usize,
    pub(super) free: usize,
    pub(super) candidate: Staged,
    pub(super) victims: Vec<(Ranked, usize)>,
}

#[derive(Default)]
pub(super) struct Swap {
    bank: u64,
    next: Step,
    used: usize,
    groups: [usize; SWAPS_PER_STEP],
    pause_target: Vec<Step>,
    pub(super) credit: Option<Credit>,
    skipped_hints: AtomicU64,
    last_report: AtomicU64,
    budget: usize,
    boundary_group: usize,
    boundary_floor: usize,
    boundary_free: usize,
    probes: u64,
    throttled: u64,
    busy: u64,
    busy_lease: u64,
    busy_prompt: u64,
    busy_tier: u64,
    busy_staging: u64,
    busy_other: u64,
    below: u64,
    below_staging: u64,
    paused: u64,
    quota_full: u64,
    peak: usize,
    sampled_step: Step,
    sampled: [u64; 5],
    protected: u64,
    unearned: u64,
    released: u64,
    // All background permanent promotions, including normal free-slot fills.
    pub(super) completed: u64,
    pub(super) cancelled: u64,
}

impl Swap {
    fn new(groups: usize) -> Self {
        Self { pause_target: vec![0; groups], ..Self::default() }
    }

    pub(super) fn configured(groups: usize) -> Option<Self> {
        static NEXT_BANK: AtomicU64 = AtomicU64::new(1);
        (crate::experts::mesh_hot_experts_enabled()
            && std::env::var_os("MAGNITUDE_MESH_HOT_SWAP").is_some_and(|v| v == "1"))
            .then(|| Self {
                bank: NEXT_BANK.fetch_add(1, Ordering::Relaxed),
                credit: std::env::var_os("MAGNITUDE_MESH_STAGE_CREDIT")
                    .is_some_and(|v| v == "1")
                    .then(|| Credit::new(groups)),
                ..Self::new(groups)
            })
    }

    pub(super) fn observe(&mut self, next: Step, budget: usize) {
        if next > self.next {
            if let Some(credit) = &mut self.credit {
                credit.advance(next - self.next);
            }
            self.used = 0;
            self.next = next;
        }
        self.budget = budget;
    }

    fn available(&self, next: Step, group: usize) -> bool {
        next != 0 && next == self.next && self.used < SWAPS_PER_STEP
            && !self.groups[..self.used].contains(&group)
    }

    fn charge(&mut self, group: usize) {
        self.groups[self.used] = group;
        self.used += 1;
        self.peak = self.peak.max(self.used);
        self.released += 1;
        if let Some(credit) = &mut self.credit {
            credit.release(group);
        }
    }

    fn pause(&mut self, group: usize, target: Step, strong: bool) {
        let previous = self.pause_target[group];
        let gap = target.saturating_sub(previous);
        let urgent = self.credit.as_mut().is_some_and(|c| c.wait(group, strong));
        // Only one exact future target per group. Even under sustained
        // pressure at least every other target remains available to hints.
        if target >= self.next && (previous == 0 || gap >= 4 || (urgent && gap >= 2)) {
            if previous != 0 && gap < 4 {
                if let Some(credit) = &mut self.credit {
                    credit.accelerated += 1;
                }
            }
            self.pause_target[group] = target;
            self.paused += 1;
        }
    }

    pub(super) fn defer_hint(&self, group: usize, target: Step) -> bool {
        if target > 0 && self.pause_target[group] == target {
            self.skipped_hints.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }

    pub(super) fn report(&self, asked: u64) {
        let last = self.last_report.load(Ordering::Relaxed);
        if self.next == 0 || (last != 0 && self.next.saturating_sub(last) < 128) {
            return;
        }
        self.last_report.store(self.next, Ordering::Relaxed);
        tracing::info!(
            "mesh-hot-swap bank={} next={} budget={} boundary={} boundary_group={} boundary_floor={} boundary_free={} throttled={} busy={} protected={} unearned={} extra_released={} permanent_asked={} permanent_completed={} permanent_cancelled={}",
            self.bank, self.next, self.budget, self.probes, self.boundary_group,
            self.boundary_floor, self.boundary_free, self.throttled, self.busy,
            self.protected, self.unearned, self.released, asked, self.completed, self.cancelled,
        );
        tracing::info!(
            "mesh-hot-swap-detail bank={} next={} peak={} quota_full={} busy_lease={} busy_prompt={} busy_tier={} busy_staging={} busy_other={} below={} below_staging={} pause_targets={} skipped_hints={} sampled_staging={} sampled_promoting={} sampled_demand={} sampled_pending={} sampled_quarantine={}",
            self.bank, self.next, self.peak, self.quota_full, self.busy_lease, self.busy_prompt,
            self.busy_tier, self.busy_staging, self.busy_other, self.below, self.below_staging,
            self.paused, self.skipped_hints.load(Ordering::Relaxed), self.sampled[0],
            self.sampled[1], self.sampled[2], self.sampled[3], self.sampled[4],
        );
        if let Some(credit) = &self.credit {
            credit.report(self.bank, self.next);
        }
    }
}

enum Busy {
    Lease,
    Prompt,
    Tier,
    Other,
}

enum Decision {
    Busy(Busy),
    WaitForStage(Step, bool),
    Protected,
    Unearned,
    Release(Release),
}

impl Directory {
    pub(in crate::experts) fn defer_optional_stage(&self, group: usize, target: Step, check: HintCheck) -> bool {
        let Some(swap) = &self.mesh_swap else { return false };
        let Some(credit) = &swap.credit else { return false };
        if target == 0 || swap.pause_target[group] != target {
            return false;
        }
        credit.skipped(check);
        true
    }

    /// Called only when usable Free == Free + Releasing <= D, D > F,
    /// a copy has budget, and the normal path takes and releases nothing.
    /// D includes promotion headroom. None of it is a zero-cost vacancy.
    pub(super) fn mesh_r12_release(
        &mut self,
        at: &Unbegun,
        proposal: Proposal,
        can_reuse: &mut impl FnMut(usize, usize) -> bool,
    ) -> Option<Release> {
        let group = proposal.group;
        let target = self.demand_replenish_target(group);
        let boundary = proposal.free == target;
        let stats = self.mesh_swap.as_mut()?;
        if boundary {
            stats.probes += 1;
            stats.boundary_group = group;
            stats.boundary_floor = self.reserve[group];
            stats.boundary_free = target;
        } else {
            stats.below += 1;
        }
        if !stats.available(at.next(), group) {
            stats.throttled += u64::from(boundary);
            stats.quota_full += u64::from(boundary && stats.used >= SWAPS_PER_STEP);
            return None;
        }
        let decision = self.mesh_r12_price(at, &proposal, can_reuse);
        let stats = self.mesh_swap.as_mut()?;
        if let Decision::WaitForStage(step, strong) = decision {
            if boundary {
                stats.busy += 1;
                stats.busy_staging += 1;
            } else {
                stats.below_staging += 1;
            }
            stats.pause(group, step, strong);
            return None;
        }
        // Maintain the R11 meaning of boundary, busy and throttled. In
        // particular a sub-target observation can never authorize an exit.
        if !boundary {
            return None;
        }
        match decision {
            Decision::WaitForStage(..) => return None,
            Decision::Busy(reason) => {
                stats.busy += 1;
                match reason {
                    Busy::Lease => stats.busy_lease += 1,
                    Busy::Prompt => stats.busy_prompt += 1,
                    Busy::Tier => stats.busy_tier += 1,
                    Busy::Other => {
                        stats.busy_other += 1;
                        // At most one diagnostic scan per bank step. No slot
                        // is touched by the sampler, including quarantine.
                        if stats.sampled_step != at.next() {
                            stats.sampled_step = at.next();
                            for record in self.bank.records(group) {
                                match record {
                                    Record::Staging { .. } => stats.sampled[0] += 1,
                                    Record::Promoting(..) => stats.sampled[1] += 1,
                                    Record::DemandLanding { .. } => stats.sampled[2] += 1,
                                    Record::Pending { .. } => stats.sampled[3] += 1,
                                    Record::Quarantined => stats.sampled[4] += 1,
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
            Decision::Protected => stats.protected += 1,
            Decision::Unearned => stats.unearned += 1,
            Decision::Release(release) => {
                stats.charge(group);
                let staged = (release.layer, release.expert);
                // A settled tier still holds the victim. This stamped release
                // never writes back or reuses its bytes before drain_with_status.
                self.bank.release(group, release.record, at.into(), Exit { staged, back: None });
                self.left_bank(release.layer, release.expert, None);
                return Some(release);
            }
        }
        None
    }

    fn mesh_r12_price(
        &self,
        at: &Unbegun,
        proposal: &Proposal,
        can_reuse: &mut impl FnMut(usize, usize) -> bool,
    ) -> Decision {
        let Proposal { group, free, candidate, ref victims } = *proposal;
        // leased() means a prompt has all requested slots, including the
        // vacuous zero-slot case. A real lender's first slot becomes unusable
        // as soon as a lease starts, even before its first successful grant.
        let lease_active = self.bank.lent().is_some_and(|(lender, count)| count > 0 && !self.bank.usable(lender, 0));
        if at.lending() || lease_active {
            return Decision::Busy(Busy::Lease);
        }
        if !self.prompt_reads.is_empty() || !self.seeding.is_empty() {
            return Decision::Busy(Busy::Prompt);
        }
        if self.placer != crate::planning::Placer::Tier || !self.group_tier_settled(group) {
            return Decision::Busy(Busy::Tier);
        }
        // Only Held and the fully reusable D free slots may exist. In
        // particular, do not compensate for staging, quarantine, a pending
        // promotion or an in-flight demand landing with a second eviction.
        let held: usize = self.homes[group].iter().map(|&(_, layer)| self.bank.held_count(layer)).sum();
        let capacity = self.capacity(group);
        let target = self.demand_replenish_target(group);
        let wait = if free == target && held + target == capacity {
            None
        } else {
            // A future hint may be deferred only when *every* remaining
            // slot is a verified current/next MAP_STAGE. No role inference
            // from a short free count, no cancellation or early reclaim.
            let running = self.bank.staged_for_step(group, at.next().saturating_sub(1));
            let upcoming = self.bank.staged_for_step(group, at.next());
            if running + upcoming == 0 || held + free + running + upcoming != capacity
                || held + target > capacity || free < self.reserve[group]
            {
                return Decision::Busy(Busy::Other);
            }
            Some(at.next().saturating_add(u64::from(upcoming != 0)))
        };
        let (layer, expert) = candidate;
        if self.tier_record(layer, expert).is_none() || self.bank.held(layer, expert).is_some()
            || self.bank.placing(candidate) || self.is_layer_whole_published(layer)
        {
            return Decision::Protected;
        }
        let Some(cost) = self.copy_hits[layer] else { return Decision::Unearned };
        if !cost.is_finite() || cost < 0.0 {
            return Decision::Unearned;
        }
        let reuse = Reuse::of(&self.ranking);
        if !reuse.in_top(layer, expert) {
            return Decision::Protected;
        }
        let ranker = reuse.ranker(group, Tier::COMPUTE, Reader::Move);
        let surplus = (self.uses(ranker, candidate) - cost) / ranker.footprint(layer) as f64;
        if !surplus.is_finite() || surplus <= 0.0 {
            return Decision::Unearned;
        }
        // Compare against the exact eligible victim, not the sorted floor
        // of a possibly protected record. Keep existing hot-swap hysteresis.
        for &(Ranked { layer, expert, .. }, slot) in victims {
            let victim = (layer, expert);
            if reuse.in_top(layer, expert) || self.token_reads.contains_key(&victim)
                || self.is_layer_whole_published(layer) || self.bank.held_count(layer) <= 1
                || self.bank.held(layer, expert) != Some(slot) || self.bank.lends(group, slot)
                || !self.bank.usable_when(group, slot, at.lending()) || !can_reuse(group, slot)
                || self.tier_record(layer, expert).is_none()
            {
                continue;
            }
            let displaced = self.uses(ranker, victim) / ranker.footprint(layer) as f64;
            if !displaced.is_finite() || surplus <= displaced || reuse.retain_hot(victim, displaced, surplus) {
                return Decision::Unearned;
            }
            if let Some(step) = wait {
                let strong = self.mesh_swap.as_ref().is_some_and(|swap| swap.credit.is_some())
                    && Credit::strong(surplus, displaced, cost / ranker.footprint(candidate.0) as f64);
                return Decision::WaitForStage(step, strong);
            }
            return Decision::Release(Release { group, record: bank_record(slot), layer, expert });
        }
        Decision::Protected
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experts::horizon::{Advance, Tokens};
    use crate::experts::reuse::Evidence;

    fn steps() -> Steps {
        Steps::new(crate::planning::FlightDepth::SERIAL, 1, crate::experts::exchange::Pulse::new())
    }

    fn train(directory: &Directory, sequence: Step, experts: &[usize]) {
        directory.time().lock().register(sequence, Advance::Known(Tokens::new(1.0)));
        let read = RoutedRead { sequence, layer: 0, experts: experts.to_vec(), choices: experts.len() as u64 };
        Reuse::of(&directory.ranking).read(&read, None, Evidence::Decode);
    }

    fn complete(directory: &mut Directory, promotion: &Promotion) {
        let tier = directory.hold_tier(promotion.layer, promotion.expert).unwrap();
        directory.copy(promotion.group, promotion.record, tier, 0);
        directory.promoted(vec![(promotion.group, promotion.record)], Point::START, &steps());
    }

    // Capacity 8, F=2 and D=4. Train 4 residents, then shift all demand
    // outside them. With budget 1, F + budget cannot exceed D.
    fn fixture(full: bool) -> Directory {
        let mut directory = Directory::new(&[8], &[0], &[16], HostTier::replay(vec![16]));
        directory.mesh_swap = None;
        directory.configure_decode_budget(1, 2, 1);
        directory.price_copies(0, Some(0.0));
        let landed = if full { 16 } else { 15 };
        for expert in 0..landed {
            let Claim::Taken(grant) = directory.claim_landing(
                0, expert, 0, Taking::Out, crate::experts::host_records::Refuses,
            ) else { panic!("the host tier has room") };
            directory.landed(0, HostRecord(grant.record()), expert, None);
        }
        for seq in 1..=16 {
            train(&directory, seq, &[0, 1, 2, 3]);
        }
        let fills = directory.promotions(&Unbegun::at(17), 4);
        assert_eq!(fills.promotions.len(), 4);
        for promotion in &fills.promotions {
            complete(&mut directory, promotion);
        }
        assert_eq!(directory.bank_free_count(0), 4);
        assert_eq!(directory.demand_free_floor(0), 2);
        assert_eq!(directory.demand_replenish_target(0), 4);
        assert_eq!(directory.group_tier_settled(0), full);
        for seq in 17..=80 {
            train(&directory, seq, &[4, 5, 6, 7, 8, 9]);
        }
        directory.mesh_swap = Some(Swap::new(1));
        directory
    }

    #[test]
    fn mesh_r17_only_settled_optional_work_can_wait_for_the_front() {
        assert!(!fixture(false).only_optional_promotions(1, None), "incomplete host tier");
        let mut d = fixture(true);
        assert!(!d.only_optional_promotions(0, None));
        assert!(!d.only_optional_promotions(1, Some(&Unbegun::lending_at(81))));
        assert!(d.settle_changes());
        assert!(d.only_optional_promotions(1, None));
        assert!(d.only_optional_promotions(1, Some(&Unbegun::at(81))));
        assert!(d.settle_changes(), "a deferral must not consume the pending pass");
        // A configured decode budget owns the reserve. A direct reserve()
        // call recomputes the old floor in resize_pool. Raise the live
        // width instead: with k=2 and 8 of 16 records present, five rows
        // require five slots, one more than the four currently covered.
        d.set_decode_rows(5);
        assert_eq!(d.reserved(0), 5);
        assert_eq!(d.bank.covering(0), 4);
        assert!(!d.only_optional_promotions(1, None), "free + releasing cannot cover this reserve");
        assert!(!d.only_optional_promotions(1, Some(&Unbegun::at(81))));
        let repair = d.promotions(&Unbegun::at(81), 1);
        assert!(!repair.releases.is_empty(), "the ordinary repair remains runnable");
        assert!(d.bank.covering(0) >= d.reserved(0), "released slots must cover the floor");
    }

    fn representation(d: &mut Directory, indexed: bool) {
        d.indexed = indexed;
        for set in d.wanted.iter_mut().chain(d.unwanted.iter_mut()) {
            let mut other = Membership::new(16, indexed);
            for id in set.iter() { assert!(other.keep(id, true)); }
            *set = other;
        }
    }

    #[test]
    fn mesh_r45_reserve_callback_order_and_release_equivalence() {
        for (full, budget, blocked) in [
            (true, 0, None), (true, 1, None), (true, 4, Some(4)),
            (true, 2, Some(0)), (false, 3, Some(6)),
        ] {
            let run = |indexed| {
                let mut d = fixture(full);
                representation(&mut d, indexed);
                let mut calls = Vec::new();
                let got = d.promotions_with(&Unbegun::at(81), budget, |g,r| {
                    calls.push((g,r));
                    Some(r) != blocked
                });
                assert!(!calls.is_empty());
                (got,calls,d.stirred,d.bank_free_count(0),d.held_count(0))
            };
            assert_eq!(run(false),run(true));
        }
    }

    #[test]
    fn mesh_r45_exact_home_assignment_after_stamped_release() {
        let run = |indexed| {
            let mut d = fixture(true);
            representation(&mut d, indexed);
            let at = Unbegun::at(81);
            let leave = d.promotions(&at, 1);
            assert_eq!(leave.releases.len(), 1);
            let steps = steps();
            steps.begin_through(80);
            assert!(!d.drain(Point::START, &steps));
            assert!(d.drain_with(Point::whole(81,0,81), &steps, |_,_| true));
            let mut calls = Vec::new();
            let refill = d.promotions_with(&at, 1, |g,r| { calls.push((g,r)); true });
            assert_eq!(refill.promotions.len(), 1);
            complete(&mut d, &refill.promotions[0]);
            (leave,refill,calls,d.bank_free_count(0),d.held_count(0))
        };
        assert_eq!(run(false),run(true));
    }

    #[test]
    fn mesh_r45_exact_victim_floor_bits_across_ranks_and_prompt_override() {
        let mut d = fixture(true);
        d.settle_changes();
        assert!(!d.unwanted[0].is_empty());
        for prompt in [false,true] {
            if prompt { d.prompt_reads.insert((0, 0), PromptRead { step: 81, weight: 1.0 }); }
            for most in [0,1,2,4,usize::MAX] {
                let mut run = |indexed| {
                    representation(&mut d, indexed);
                    let reuse = Reuse::of(&d.ranking);
                    let choices = d.victims(&reuse,0,&[0],most,false);
                    (choices.released,choices.floor.into_iter().map(f64::to_bits).collect::<Vec<_>>())
                };
                assert_eq!(run(false),run(true));
            }
        }
    }

    #[test]
    fn mesh_r11_stalled_group_releases_once_and_refills_through_normal_copy() {
        let mut directory = fixture(true);
        let at = Unbegun::at(81);
        let first = directory.promotions(&at, 1);
        assert!(first.promotions.is_empty());
        assert_eq!(first.releases.len(), 1);
        let old = first.releases[0];
        assert!(old.expert < 4 && directory.in_tier(0, old.expert));
        assert!(directory.backs_queued().is_empty());
        assert_eq!(directory.bank_free_count(0), 4);
        let steps = steps();
        steps.begin_through(80);
        assert!(!directory.drain(Point::START, &steps));
        let past = Point::whole(81, 0, 81);
        assert!(!directory.drain_with(past, &steps, |_, _| false));
        assert!(directory.drain_with(past, &steps, |_, _| true));
        assert_eq!(directory.bank_free_count(0), 5);
        let refill = directory.promotions(&at, 1);
        assert_eq!(refill.promotions.len(), 1);
        let hot = &refill.promotions[0];
        assert!((4..10).contains(&hot.expert));
        complete(&mut directory, hot);
        assert!(directory.held(0, hot.expert).is_some());
        assert_eq!(directory.bank_free_count(0), 4);
        assert_eq!(directory.held_count(0), 4);
        assert!(directory.promotions(&at, 1).releases.is_empty());
        let stats = directory.mesh_swap.as_ref().unwrap();
        assert_eq!((stats.released, stats.completed), (1, 1));
        assert!(stats.throttled > 0);
        train(&directory, 81, &[4, 5, 6, 7, 8, 9]);
        assert_eq!(directory.promotions(&Unbegun::at(82), 1).releases.len(), 1);
    }

    #[test]
    fn mesh_r11_disabled_or_unprofitable_keeps_the_incumbents() {
        let at = Unbegun::at(81);
        let mut disabled = fixture(true);
        disabled.mesh_swap = None;
        assert_eq!(disabled.promotions(&at, 1), Wants::default());
        let mut costly = fixture(true);
        costly.price_copies(0, Some(1.0e12));
        assert_eq!(costly.promotions(&at, 1), Wants::default());
        assert_eq!(costly.mesh_swap.as_ref().unwrap().unearned, 1);
        assert_eq!(costly.held_count(0), 4);
    }

    #[test]
    fn mesh_r11_incomplete_lending_and_no_budget_cannot_displace() {
        let at = Unbegun::at(81);
        assert_eq!(fixture(false).promotions(&at, 1), Wants::default());
        assert_eq!(fixture(true).promotions(&Unbegun::lending_at(81), 1), Wants::default());
        assert_eq!(fixture(true).promotions(&at, 0), Wants::default());
    }

    #[test]
    fn mesh_r11_pinned_predicted_and_whole_residents_are_protected() {
        let at = Unbegun::at(81);
        let mut pinned = fixture(true);
        let slots: Vec<_> = (0..4).map(|expert| pinned.held(0, expert).unwrap()).collect();
        assert_eq!(pinned.promotions_with(&at, 1, |_, slot| !slots.contains(&slot)), Wants::default());
        assert_eq!(pinned.mesh_swap.as_ref().unwrap().protected, 1);
        let mut predicted = fixture(true);
        predicted.set_token_reads((0..4).map(|expert| ((0, expert), 81, 1.0)));
        assert_eq!(predicted.promotions(&at, 1), Wants::default());
        let mut whole = fixture(true);
        whole.bind_whole_layers(Arc::from([AtomicBool::new(true)]));
        assert_eq!(whole.promotions(&at, 1), Wants::default());
    }

    #[test]
    fn mesh_r11_does_not_replace_a_transient_gap_or_consume_a_pinned_free_slot() {
        let at = Unbegun::at(81);
        let mut pinned = fixture(true);
        let slot = pinned.bank.free(0).next().unwrap();
        assert_eq!(pinned.promotions_with(&at, 1, |_, s| s != slot), Wants::default());
        let mut busy = fixture(true);
        let tier = busy.tier_record(0, 15).unwrap();
        let _claim = busy.claim_demand_landing(0, tier.0, false, |_| true);
        assert_eq!(busy.bank_free_count(0), 3);
        assert_eq!(busy.promotions(&at, 1), Wants::default());
        assert_eq!(busy.held_count(0), 4);
    }

    #[test]
    fn mesh_r12_bank_limit_survives_repeated_asks_and_resets_only_on_a_new_step() {
        let mut stats = Swap::new(6);
        for group in [2, 3, 4, 5] {
            stats.observe(81, 6);
            assert!(stats.available(81, group));
            stats.charge(group);
            assert!(!stats.available(81, group));
        }
        assert_eq!(stats.peak, 4);
        for next in [81, 80, 81] {
            stats.observe(next, 6);
            assert!(!(0..6).any(|g| stats.available(next, g)));
        }
        stats.observe(82, 1);
        assert!(stats.available(82, 2));
        assert!(!stats.available(81, 0));
    }

    #[test]
    fn mesh_r12_six_groups_share_four_releases_without_spending_the_reserve() {
        const N: usize = 6;
        let mut d = Directory::new(&[16; N], &[0, 1, 2, 3, 4, 5], &[32; N], HostTier::replay(vec![32; N]));
        d.mesh_swap = None;
        d.configure_decode_budget(1, 6, 1);
        for layer in 0..N {
            d.price_copies(layer, Some(0.0));
            for expert in 0..32 {
                let Claim::Taken(grant) = d.claim_landing(
                    layer, expert, 0, Taking::Out, crate::experts::host_records::Refuses,
                ) else { panic!("full host coverage") };
                d.landed(layer, HostRecord(grant.record()), expert, None);
            }
        }
        for sequence in 1..=80 {
            d.time().lock().register(sequence, Advance::Known(Tokens::new(1.0)));
            for layer in 0..N {
                let experts: Vec<_> = if sequence <= 16 { (0..4).collect() } else { (4..14).collect() };
                let read = RoutedRead { sequence, layer, choices: experts.len() as u64, experts };
                Reuse::of(&d.ranking).read(&read, None, Evidence::Decode);
            }
            if sequence == 16 {
                let fills = d.promotions(&Unbegun::at(17), 4 * N);
                assert_eq!(fills.promotions.len(), 4 * N);
                for p in &fills.promotions {
                    complete(&mut d, p);
                }
            }
        }
        d.mesh_swap = Some(Swap::new(N));
        let at = Unbegun::at(81);
        let first = d.promotions(&at, 6);
        assert_eq!(first.releases.len(), 4);
        let groups: BTreeSet<_> = first.releases.iter().map(|release| release.group).collect();
        assert_eq!(groups.len(), 4);
        assert!(groups.contains(&5), "rotation includes late groups");
        assert!(d.promotions(&at, 6).releases.is_empty());
        for group in 0..N {
            assert_eq!(d.bank_free_count(group), 12);
            assert_eq!(d.demand_replenish_target(group), 12);
        }
    }

    fn stage_one(d: &mut Directory, target: Step) -> usize {
        let slot = d.free_stage_slot_with(0, target, |_| true).unwrap();
        let tier = d.hold_tier(0, 15).unwrap();
        d.stage(0, slot, (0, 15), target, tier, 7, (target & 1) as u8);
        slot
    }

    #[test]
    fn mesh_r12_only_a_verified_stage_gap_defers_a_future_hint_and_preserves_its_owner() {
        let mut d = fixture(true);
        let slot = stage_one(&mut d, 80);
        let at = Unbegun::at(81);
        assert_eq!(d.promotions(&at, 1), Wants::default());
        assert_eq!(d.held_count(0), 4);
        assert_eq!(d.bank_free_count(0), 3);
        assert_eq!(d.mesh_swap.as_ref().unwrap().below_staging, 1);
        assert!(d.free_stage_slot_with(0, 81, |_| true).is_none());
        assert!(d.free_stage_slot_or_free_with(0, 81, |_| true).is_some());
        assert_eq!(d.staged_entry(0, (0, 15)), Some((slot, 80, Some(7))));
        assert_eq!(d.staged_landed(0, slot), (0, 15));
        let steps = steps();
        steps.begin_through(80);
        let past = Point::whole(81, 0, 81);
        assert!(!d.drain_staging_with(past, &steps, |_, _| false));
        assert_eq!(d.staged_entry(0, (0, 15)), Some((slot, 80, None)));
        assert!(d.drain_staging_with(past, &steps, |_, _| true));
        assert_eq!(d.bank_free_count(0), 4);
        assert!(d.free_stage_slot_with(0, 82, |_| true).is_some());
        assert_eq!(d.promotions(&at, 1).releases.len(), 1);
    }

    #[test]
    fn mesh_r12_unpriced_unsettled_or_demand_gap_does_not_suppress_hints() {
        let at = Unbegun::at(81);
        for kind in 0..3 {
            let mut d = fixture(kind != 0);
            if kind == 2 {
                let tier = d.tier_record(0, 15).unwrap();
                let _claim = d.claim_demand_landing(0, tier.0, false, |_| true);
            } else {
                // Expert 14 exists even in the incomplete fixture.
                let slot = d.free_stage_slot_with(0, 80, |_| true).unwrap();
                let tier = d.hold_tier(0, 14).unwrap();
                d.stage(0, slot, (0, 14), 80, tier, 8, 0);
                if kind == 1 {
                    d.price_copies(0, Some(1.0e12));
                }
            }
            assert_eq!(d.promotions(&at, 1), Wants::default());
            assert_eq!(d.mesh_swap.as_ref().unwrap().paused, 0);
            assert!(d.free_stage_slot_with(0, 81, |_| true).is_some());
        }
    }

    #[test]
    fn mesh_r12_pause_is_exact_bounded_and_group_local() {
        let mut stats = Swap::new(2);
        stats.observe(81, 6);
        stats.pause(0, 81, false);
        assert!(stats.defer_hint(0, 81));
        assert!(!stats.defer_hint(1, 81));
        for target in 82..85 {
            stats.observe(target, 6);
            stats.pause(0, target, false);
            assert!(!stats.defer_hint(0, target));
        }
        stats.observe(85, 6);
        stats.pause(0, 85, false);
        assert_eq!(stats.paused, 2);
        assert!(stats.defer_hint(0, 85));
    }

    #[test]
    fn mesh_r14_only_strong_blockages_shorten_the_interval_and_only_in_their_group() {
        let mut stats = Swap::new(2);
        stats.credit = Some(Credit::new(2));
        for step in 81..=87 {
            for _ in 0..32 {
                stats.observe(step, 6);
                stats.pause(0, step, true);
                stats.pause(1, step, false);
            }
            assert_eq!(stats.defer_hint(0, step), matches!(step, 81 | 85 | 87));
            assert_eq!(stats.defer_hint(1, step), matches!(step, 81 | 85));
        }
        assert_eq!(stats.credit.as_ref().unwrap().accelerated, 1);
        stats.observe(89, 6);
        stats.pause(0, 89, false);
        assert!(!stats.defer_hint(0, 89), "a marginal wait must retain the four-step interval");
        assert!(stats.defer_hint(1, 85));
    }

    #[test]
    fn mesh_r14_early_rejection_avoids_probing_but_preserves_the_nvme_path_and_live_dma() {
        for enabled in [false, true] {
            let mut d = fixture(true);
            d.mesh_swap.as_mut().unwrap().credit = enabled.then(|| Credit::new(1));
            let slot = stage_one(&mut d, 80);
            let at = Unbegun::at(81);
            assert_eq!(d.promotions(&at, 1), Wants::default());
            assert_eq!(d.defer_optional_stage(0, 81, HintCheck::Expected), enabled);
            assert_eq!(d.defer_optional_stage(0, 81, HintCheck::Carryover), enabled);
            assert!(!d.defer_optional_stage(0, 82, HintCheck::Expected));
            let mut probed = false;
            assert!(d.free_stage_slot_with(0, 81, |_| { probed = true; true }).is_none());
            assert_eq!(probed, !enabled);
            assert!(d.free_stage_slot_or_free_with(0, 81, |_| true).is_some());
            assert_eq!(d.staged_entry(0, (0, 15)), Some((slot, 80, Some(7))));
            assert_eq!(d.held_count(0), 4);
            assert_eq!(d.staged_landed(0, slot), (0, 15));
            let steps = steps();
            steps.begin_through(80);
            let past = Point::whole(81, 0, 81);
            assert!(!d.drain_staging_with(past, &steps, |_, _| false));
            assert!(d.drain_staging_with(past, &steps, |_, _| true));
            assert_eq!(d.promotions(&at, 1).releases.len(), 1);
            assert!(d.promotions(&at, 1).releases.is_empty());
        }
    }

    #[test]
    fn mesh_r14_pressure_cannot_override_pricing_or_token_protection() {
        for protect in [false, true] {
            let mut d = fixture(true);
            let stats = d.mesh_swap.as_mut().unwrap();
            stats.credit = Some(Credit::new(1));
            for step in 77..81 {
                stats.observe(step, 1);
                stats.pause(0, step, true);
            }
            stage_one(&mut d, 80);
            if protect {
                d.set_token_reads((0..4).map(|expert| ((0, expert), 81, 1.0)));
            } else {
                d.price_copies(0, Some(1.0e12));
            }
            assert_eq!(d.promotions(&Unbegun::at(81), 1), Wants::default());
            assert!(!d.defer_optional_stage(0, 81, HintCheck::Expected));
            assert_eq!(d.held_count(0), 4);
        }
    }
}
