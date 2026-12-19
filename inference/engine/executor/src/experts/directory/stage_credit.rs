//! Throttle only *new* optional hints. A missed placement is measured in
//! distinct unbegun steps, never in watcher polls. No ownership lives here.

use super::{Directory, Ordering, Staged, Step};
use std::sync::atomic::AtomicU64;

pub(in crate::experts) enum HintCheck {
    Expected,
    Carryover,
    Slot,
}

#[derive(Default)]
struct Group {
    waited: bool,
    strong: u8,
    released: u8,
    pressure: bool,
}

impl Group {
    fn advance(&mut self, delta: Step) {
        // Bit zero is the open step. Count the last eight *completed*
        // steps, including any missing steps as zeroes. A release later
        // in the same step cancels that step's evidence of a blockage.
        if delta > 8 {
            *self = Self::default();
            return;
        }
        self.strong <<= delta - 1;
        self.released <<= delta - 1;
        let blocked = (self.strong & !self.released).count_ones();
        let successes = self.released.count_ones();
        if blocked >= 4 && successes <= 2 {
            self.pressure = true;
        } else if blocked <= 1 || successes >= 4 {
            self.pressure = false;
        }
        self.strong <<= 1;
        self.released <<= 1;
        self.waited = false;
    }
}

#[derive(Default)]
pub(super) struct Credit {
    groups: Vec<Group>,
    entered: u64,
    exited: u64,
    waits: u64,
    strong_waits: u64,
    pressure_releases: u64,
    pub(super) accelerated: u64,
    expected: AtomicU64,
    carryover: AtomicU64,
    slot: AtomicU64,
    stages: u64,
    stage_bytes: u64,
    permanent_bytes: u64,
    overlap_posts: u64,
    overlap_bytes: u64,
}

impl Credit {
    pub(super) fn new(groups: usize) -> Self {
        Self { groups: (0..groups).map(|_| Group::default()).collect(), ..Self::default() }
    }

    pub(super) fn advance(&mut self, delta: Step) {
        if delta == 0 {
            return;
        }
        for g in &mut self.groups {
            let was = g.pressure;
            g.advance(delta);
            self.entered += u64::from(!was && g.pressure);
            self.exited += u64::from(was && !g.pressure);
        }
    }

    // Both sides use the normal ranker's units per byte. To shorten the
    // pause interval the after-cost gain must cover another copy AND a
    // 12.5% margin over the eligible victim. This never approves a release.
    pub(super) fn strong(surplus: f64, displaced: f64, copy: f64) -> bool {
        surplus.is_finite() && displaced.is_finite() && copy.is_finite()
            && copy >= 0.0 && surplus > displaced + copy.max(displaced * 0.125)
    }

    pub(super) fn wait(&mut self, group: usize, strong: bool) -> bool {
        let g = &mut self.groups[group];
        self.waits += u64::from(!g.waited);
        g.waited = true;
        if strong {
            self.strong_waits += u64::from(g.strong & 1 == 0);
            g.strong |= 1;
        }
        strong && g.pressure
    }

    pub(super) fn release(&mut self, group: usize) {
        let g = &mut self.groups[group];
        g.released |= 1;
        self.pressure_releases += u64::from(g.pressure);
    }

    pub(super) fn skipped(&self, check: HintCheck) {
        let counter = match check {
            HintCheck::Expected => &self.expected,
            HintCheck::Carryover => &self.carryover,
            HintCheck::Slot => &self.slot,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn report(&self, bank: u64, next: Step) {
        tracing::info!(
            "mesh-hot-swap-credit bank={} next={} pressure_groups={} entered={} exited={} wait_steps={} strong_steps={} accelerated_pauses={} pressure_releases={} early_expected={} early_carryover_batches={} early_slot={} stage_completed={} stage_bytes={} permanent_bytes={} overlap_posts={} overlap_bytes={}",
            bank, next, self.groups.iter().filter(|g| g.pressure).count(), self.entered, self.exited,
            self.waits, self.strong_waits, self.accelerated, self.pressure_releases,
            self.expected.load(Ordering::Relaxed), self.carryover.load(Ordering::Relaxed),
            self.slot.load(Ordering::Relaxed), self.stages, self.stage_bytes, self.permanent_bytes,
            self.overlap_posts, self.overlap_bytes,
        );
    }
}

impl Directory {
    // Logical CE payload only. An overlapping post is an observation of a
    // live stage for the same expert, not proof both copies crossed PCIe.
    pub(in crate::experts) fn note_promotion_post(&mut self, group: usize, staged: Staged, bytes: u64) {
        if let Some(c) = self.mesh_swap.as_mut().and_then(|s| s.credit.as_mut()) {
            if self.bank.staged_entry(group, staged).is_some() {
                c.overlap_posts += 1;
                c.overlap_bytes += bytes;
            }
        }
    }

    pub(in crate::experts) fn note_promotion_bytes(&mut self, bytes: u64) {
        if let Some(c) = self.mesh_swap.as_mut().and_then(|s| s.credit.as_mut()) {
            c.permanent_bytes += bytes;
        }
    }

    pub(in crate::experts) fn note_stage_bytes(&mut self, count: usize, bytes: u64) {
        if let Some(c) = self.mesh_swap.as_mut().and_then(|s| s.credit.as_mut()) {
            c.stages += count as u64;
            c.stage_bytes += bytes;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_r14_same_step_probes_and_subsequent_releases_do_not_create_pressure() {
        let mut credit = Credit::new(1);
        for _ in 0..8 {
            for _ in 0..128 {
                assert!(!credit.wait(0, false));
                assert!(!credit.wait(0, true));
                credit.advance(0);
            }
            credit.release(0);
            credit.advance(1);
        }
        assert_eq!((credit.waits, credit.strong_waits), (8, 8));
        assert_eq!(credit.entered, 0);
        assert!(!credit.groups[0].pressure);
    }

    #[test]
    fn mesh_r14_pressure_recovers_after_progress_or_an_idle_gap() {
        let mut credit = Credit::new(2);
        for _ in 0..4 {
            assert!(!credit.wait(0, true));
            assert!(!credit.wait(1, true));
            credit.advance(1);
        }
        assert_eq!(credit.entered, 2);
        for _ in 0..4 {
            assert!(credit.wait(0, true));
            assert!(credit.wait(1, true));
            credit.release(0);
            credit.advance(1);
        }
        assert!(!credit.groups[0].pressure);
        assert!(credit.groups[1].pressure);
        assert_eq!((credit.exited, credit.pressure_releases), (1, 4));
        credit.advance(9);
        assert!(!credit.wait(1, true));
        assert_eq!(credit.exited, 2);
    }

    #[test]
    fn mesh_r14_missing_steps_age_the_window_and_weak_retries_never_accelerate() {
        let mut credit = Credit::new(1);
        for _ in 0..16 {
            assert!(!credit.wait(0, true));
            credit.advance(3);
        }
        credit.advance(8);
        assert_eq!(credit.entered, 0);
        assert_eq!(credit.groups[0].strong, 0);
        for _ in 0..8 {
            assert!(!credit.wait(0, false));
            credit.advance(1);
        }
        assert_eq!(credit.entered, 0);
    }

    #[test]
    fn mesh_r14_requires_after_cost_margin_over_the_actual_victim() {
        assert!(!Credit::strong(9.0, 8.0, 0.0));
        assert!(Credit::strong(9.1, 8.0, 0.0));
        assert!(!Credit::strong(10.0, 8.0, 2.0));
        assert!(Credit::strong(10.1, 8.0, 2.0));
        assert!(!Credit::strong(10.1, 8.0, f64::NAN));
        assert!(!Credit::strong(f64::INFINITY, 8.0, 2.0));
    }
}
