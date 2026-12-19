//! Recent demand for one physical expert stack. A five-lane decode can use
//! the same expert five times but only needs one resident record. One bit per
//! completed target step captures that union, independent of batch width.
//! The state lives inside the existing ranking lock, never in a DMA lease.

#[derive(Clone, Debug)]
pub(crate) struct RecentDemand {
    start: usize,
    steps: Box<[u32]>,
    last: Option<u64>,
    samples: u32,
}

impl RecentDemand {
    pub(crate) fn owned(start: usize, end: usize) -> Self {
        Self { start, steps: vec![0; end - start].into_boxed_slice(), last: None, samples: 0 }
    }

    pub(crate) fn bytes(&self) -> u64 {
        std::mem::size_of_val(self.steps.as_ref()) as u64
    }

    /// Count observed target steps, not sequence-number gaps (which may
    /// include draft or prompt launches). Merge visits to the same stack.
    pub(crate) fn observe(&mut self, step: u64, experts: &[usize]) {
        if self.last != Some(step) {
            for bits in &mut self.steps {
                *bits <<= 1;
            }
            self.samples = (self.samples + 1).min(u32::BITS);
            self.last = Some(step);
        }
        for &expert in experts {
            if let Some(bits) = self.steps.get_mut(expert.wrapping_sub(self.start)) {
                *bits |= 1;
            }
        }
    }

    /// A conservative rate for persistent demand. Require three independent
    /// observations including one in the last eight steps. Discount the
    /// older half of the window by half, drop one hit and add four cold
    /// observations to avoid overreacting during warmup. No pins or quotas.
    pub(crate) fn floor(&self, expert: usize) -> f64 {
        let Some(&bits) = self.steps.get(expert.wrapping_sub(self.start)) else {
            return 0.0;
        };
        if bits & 0xff == 0 || bits.count_ones() < 3 {
            return 0.0;
        }
        let hits = bits.count_ones() + (bits & 0xffff).count_ones();
        let weight = self.samples + self.samples.min(16);
        f64::from(hits - 2) / f64::from(weight + 8)
    }

    /// Adjust only placement probabilities. Callers still apply explicit
    /// overrides and copy costs afterwards. Preserve predicted front rows.
    pub(crate) fn apply(&self, expert: usize, leads: &mut [f64], history: &mut f64) {
        let floor = self.floor(expert);
        if floor > 0.0 {
            *history = history.max(floor);
            for lead in leads {
                *lead = lead.max(floor);
            }
        }
    }

    /// Optional in-place demand swaps can oscillate when consecutive batches
    /// move a warm record across the pool cutoff. Require a modest gain while
    /// the incumbent still has repeated demand. Never gate a required claim.
    pub(crate) fn retain(&self, expert: usize, incumbent: f64, challenger: f64) -> bool {
        self.floor(expert) > 0.0 && incumbent > 0.0 && challenger <= incumbent * 1.125
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_r5_duplicate_rows_and_stack_visits_count_once() {
        let mut demand = RecentDemand::owned(0, 256);
        for step in [1, 7] {
            demand.observe(step, &[8, 8, 8, 8, 8]);
            demand.observe(step, &[8, 17]);
        }
        assert_eq!(demand.floor(8), 0.0);
        demand.observe(10, &[8]);
        assert!(demand.floor(8) > 0.0);
        assert_eq!(demand.floor(17), 0.0);
        assert_eq!(demand.floor(255), 0.0);
        assert_eq!(demand.bytes(), 1024);
    }

    #[test]
    fn mesh_r5_burst_ages_out_and_memory_is_constant() {
        let mut demand = RecentDemand::owned(0, 2);
        for step in 1..=32 {
            demand.observe(step, &[0]);
        }
        assert!(demand.floor(0) > 0.8 && demand.floor(0) < 1.0);
        for step in 33..=40 {
            demand.observe(step, &[1]);
        }
        assert_eq!(demand.floor(0), 0.0);
        assert!(demand.floor(1) > 0.0);
        for step in 41..=10000 {
            demand.observe(step, &[]);
        }
        demand.observe(10001, &[0, 1]);
        assert_eq!(demand.floor(0), 0.0);
        assert_eq!(demand.floor(1), 0.0);
        assert_eq!(demand.bytes(), 8);
    }

    #[test]
    fn mesh_r5_boosts_frequent_owned_routes_only() {
        let mut demand = RecentDemand::owned(256, 512);
        for step in 1..=32 {
            demand.observe(step, &[0, 255, 256, 256 + step as usize]);
        }
        let mut leads = [1.0, 0.01, 0.95];
        let mut history = 0.02;
        for cold in [0, 255, 257, 288, 511] {
            demand.apply(cold, &mut leads, &mut history);
        }
        assert_eq!((leads, history), ([1.0, 0.01, 0.95], 0.02));
        demand.apply(256, &mut leads, &mut history);
        assert_eq!(leads, [1.0, demand.floor(256), 0.95]);
        assert_eq!(history, demand.floor(256));
    }

    #[test]
    fn mesh_r5_marginal_swap_guard_yields_to_stronger_or_changed_demand() {
        let mut demand = RecentDemand::owned(0, 2);
        for step in 1..=3 {
            demand.observe(step, &[0]);
        }
        assert!(demand.retain(0, 1.0, 1.1));
        assert!(!demand.retain(0, 1.0, 1.2));
        assert!(!demand.retain(1, 1.0, 1.1));
        assert!(!demand.retain(0, 0.0, 0.0));
        for step in 4..=11 {
            demand.observe(step, &[1]);
        }
        assert!(!demand.retain(0, 1.0, 1.1));
    }
}
