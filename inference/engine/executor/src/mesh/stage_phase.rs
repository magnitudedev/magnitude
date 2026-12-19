//! Wall time at existing packed stage boundaries. No device queries, extra
//! waits, per-layer clocks or per-request logging. Queue and drain have
//! disjoint subintervals. A host wait can overlap earlier device work.

use std::time::Instant;

#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum Phase {
    Setup,
    InitialBank,
    PleQueue,
    Entry,
    Layers0,
    Flush0,
    Wait0,
    Report,
    Bridge0,
    Bank1,
    Reverse,
    Layers1,
    Flush1,
    Wait1,
    Bridge1,
    Collapse,
    Readout,
    FlushExit,
    LaunchArgmax,
    WaitArgmax,
    Completions,
    PleFinish,
    Reactor0,
    Reactor1,
    Complete0,
    Complete1,
    CompletePair,
    EndDrain,
    Provision,
    Upload,
    HostReadout,
    Finalize,
}

const COUNT: usize = Phase::Finalize as usize + 1;
const BLOCK: usize = 64;

pub(super) fn tracked_rows(rows: usize) -> bool {
    matches!(rows, 14 | 16)
}

pub(super) struct StageClock {
    enabled: bool,
    cursor: Instant,
    ms: [f64; COUNT],
    pair_rank_ms: Option<[f64; 2]>,
    // These arms overlap. Wait1 already includes the entire joined wall.
    pub(super) early_retire: Option<super::early_retire::Times>,
    pub(super) early_skip: Option<super::early_retire::Skip>,
}

impl StageClock {
    pub(super) fn new(enabled: bool, start: Instant) -> Self {
        Self { enabled, cursor: start, ms: [0.0; COUNT], pair_rank_ms: None, early_retire: None, early_skip: None }
    }

    #[inline]
    pub(super) fn mark(&mut self, phase: Phase) {
        if self.enabled {
            self.at(phase, Instant::now());
        }
    }

    #[inline]
    pub(super) fn at(&mut self, phase: Phase, end: Instant) {
        if self.enabled {
            self.ms[phase as usize] += end.saturating_duration_since(self.cursor).as_secs_f64() * 1e3;
            self.cursor = end;
        }
    }

    // Only the joined wall interval belongs to drain. Branch times overlap.
    pub(super) fn finish_pair(&mut self, end: Instant, rank_ms: [f64; 2]) {
        if self.enabled {
            self.at(Phase::CompletePair, end);
            self.pair_rank_ms = Some(rank_ms);
        }
    }
}

#[derive(Default)]
struct Block {
    n: usize,
    // The shape describes actual verification rows. A K3 head can still
    // produce the usual four triples and one pair after prefix selection.
    standard: usize,
    with_four: usize,
    two_fours: usize,
    three_fours: usize,
    full: usize,
    pair_n: usize,
    pair_rank_ms: [f64; 2],
    early_n: usize,
    early_ms: super::early_retire::Times,
    early_skips: [usize; 5],
    verify_ms: f64,
    gap_ms: f64,
    ms: [f64; COUNT],
}

impl Block {
    fn queue(&self) -> f64 {
        self.ms[..Phase::WaitArgmax as usize].iter().sum()
    }

    fn drain(&self) -> f64 {
        self.ms[Phase::WaitArgmax as usize..=Phase::EndDrain as usize].iter().sum()
    }

    fn report(&self, round: u64, rows: usize) {
        use Phase::*;
        let n = self.n;
        if super::early_retire::enabled() {
            let active = self.early_n;
            let fallback = n - active;
            let [shape, wait0, ple, wait1, admission] = self.early_skips;
            let [drain, wait, complete, overlap, wall] = self.early_ms.map(|ms| ms / active.max(1) as f64);
            eprintln!(concat!(
                "mesh-early-retire end={} n={} rows={} active={} fallback={} ",
                "reactor0_ms={:.3} wait1_ms={:.3} complete0_ms={:.3} overlap_ms={:.3} joined_ms={:.3} ",
                "skip_shape={} skip_wait0={} skip_ple={} skip_wait1={} skip_admission={}"
            ), round, n, rows, active, fallback, drain, wait, complete, overlap, wall,
                shape, wait0, ple, wait1, admission);
        }
        let mean = |p: Phase| self.ms[p as usize] / n as f64;
        let [pair0, pair1] = self.pair_rank_ms.map(|ms| ms / self.pair_n.max(1) as f64);
        let verify = self.verify_ms / n as f64;
        let gap = self.gap_ms / n as f64;
        let queue = self.queue() / n as f64;
        let drain = self.drain() / n as f64;
        let rank0 = mean(Layers0) + mean(Flush0) + mean(Wait0);
        let rank1 = mean(Layers1) + mean(Flush1) + mean(Wait1);
        let bridge = mean(Bridge0) + mean(Bridge1);
        let extra = queue - rank0 - rank1 - bridge;
        let cycle = verify + gap;
        eprintln!(concat!(
            "mesh-stage-dual-phase end={} n={} rows={} standard={} with_four={} full={} ",
            "cycle_ms={:.3} verify_ms={:.3} gap_ms={:.3} queue_ms={:.3} drain_ms={:.3} ",
            "rank0_ms={:.3} rank1_ms={:.3} bridge_ms={:.3} extra_ms={:.3} ",
            "setup_ms={:.3} initial_bank_ms={:.3} ple_queue_ms={:.3} entry_ms={:.3} ",
            "layers0_ms={:.3} flush0_ms={:.3} wait0_ms={:.3} report_ms={:.3} bridge0_ms={:.3} ",
            "bank1_ms={:.3} reverse_ms={:.3} layers1_ms={:.3} flush1_ms={:.3} wait1_ms={:.3} bridge1_ms={:.3} ",
            "collapse_ms={:.3} readout_queue_ms={:.3} flush_exit_ms={:.3} launch_argmax_ms={:.3} ",
            "wait_argmax_ms={:.3} completions_ms={:.3} ple_finish_ms={:.3} reactor0_ms={:.3} reactor1_ms={:.3} ",
            "complete0_ms={:.3} complete1_ms={:.3} end_drain_ms={:.3} ",
            "provision_ms={:.3} upload_ms={:.3} readout_ms={:.3} finalize_ms={:.3} ",
            "two_fours={} three_fours={} complete_pair_ms={:.3} pair_n={} pair0_ms={:.3} pair1_ms={:.3}"
        ), round, n, rows, self.standard, self.with_four, self.full,
            cycle, verify, gap, queue, drain, rank0, rank1, bridge, extra,
            mean(Setup), mean(InitialBank), mean(PleQueue), mean(Entry),
            mean(Layers0), mean(Flush0), mean(Wait0), mean(Report), mean(Bridge0),
            mean(Bank1), mean(Reverse), mean(Layers1), mean(Flush1), mean(Wait1), mean(Bridge1),
            mean(Collapse), mean(Readout), mean(FlushExit), mean(LaunchArgmax),
            mean(WaitArgmax), mean(Completions), mean(PleFinish), mean(Reactor0), mean(Reactor1),
            mean(Complete0), mean(Complete1), mean(EndDrain),
            mean(Provision), mean(Upload), mean(HostReadout), mean(Finalize),
            self.two_fours, self.three_fours, mean(CompletePair), self.pair_n, pair0, pair1);
    }
}

#[derive(Default)]
pub(super) struct StagePhases {
    previous: Option<(u64, Instant, usize)>,
    block: Block,
}

impl StagePhases {
    pub(super) fn interrupt(&mut self) {
        self.previous = None;
    }

    /// The first success after a split, failure or change in row count only
    /// establishes a baseline. Count gaps between adjacent successes.
    pub(super) fn record(
        &mut self,
        round: u64,
        start: Instant,
        end: Instant,
        widths: [usize; 5],
        full: bool,
        clock: StageClock,
    ) {
        let rows = widths.iter().sum::<usize>();
        if !clock.enabled || widths.contains(&0) || !tracked_rows(rows) {
            self.interrupt();
            return;
        }
        let previous = self.previous.replace((round, end, rows));
        let Some((_, prior, _)) = previous.filter(|&(r, t, count)| {
            count == rows && r.checked_add(1) == Some(round) && t <= start
        }) else {
            self.block = Block::default();
            return;
        };
        let block = &mut self.block;
        block.n += 1;
        block.standard += usize::from(widths.iter().all(|&w| matches!(w, 2 | 3)));
        let fours = widths.iter().filter(|&&width| width == 4).count();
        block.with_four += usize::from(fours != 0);
        block.two_fours += usize::from(fours == 2);
        block.three_fours += usize::from(fours == 3);
        block.full += usize::from(full);
        if let Some(ranks) = clock.pair_rank_ms {
            block.pair_n += 1;
            for (total, ms) in block.pair_rank_ms.iter_mut().zip(ranks) {
                *total += ms;
            }
        }
        if let Some(times) = clock.early_retire {
            block.early_n += 1;
            for (total, ms) in block.early_ms.iter_mut().zip(times) {
                *total += ms;
            }
        } else if let Some(reason) = clock.early_skip {
            block.early_skips[reason as usize] += 1;
        }
        block.verify_ms += end.duration_since(start).as_secs_f64() * 1e3;
        block.gap_ms += start.duration_since(prior).as_secs_f64() * 1e3;
        for (total, elapsed) in block.ms.iter_mut().zip(clock.ms) {
            *total += elapsed;
        }
        if block.n == BLOCK {
            block.report(round, rows);
            self.block = Block::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn sample(flow: &mut StagePhases, base: Instant, round: u64, widths: [usize; 5]) {
        let start = base + Duration::from_millis(round * 12);
        let mut clock = StageClock::new(true, start + Duration::from_millis(1));
        clock.at(Phase::Entry, start + Duration::from_millis(2));
        clock.at(Phase::Layers0, start + Duration::from_millis(4));
        clock.at(Phase::Layers1, start + Duration::from_millis(7));
        clock.at(Phase::WaitArgmax, start + Duration::from_millis(9));
        flow.record(round, start, start + Duration::from_millis(10), widths, false, clock);
    }

    #[test]
    fn mesh_r18_phase_counts_joined_wall_only_and_one_skip_reason() {
        let mut flow = StagePhases::default();
        let base = Instant::now();
        let widths = [4, 3, 3, 3, 3];
        sample(&mut flow, base, 1, widths);
        let start = base + Duration::from_millis(24);
        let end = start + Duration::from_millis(9);
        let mut clock = StageClock::new(true, start);
        clock.early_retire = Some([0.25, 8.0, 3.5, 3.0, 9.0]);
        clock.at(Phase::Wait1, end);
        flow.record(2, start, end, widths, false, clock);
        let mut next = StageClock::new(true, end);
        next.early_skip = Some(super::super::early_retire::Skip::Ple);
        flow.record(3, end, end, widths, false, next);
        let b = &flow.block;
        assert_eq!((b.n, b.early_n, b.pair_n), (2, 1, 0));
        assert_eq!(b.early_skips, [0, 0, 1, 0, 0]);
        assert_eq!(b.early_ms, [0.25, 8.0, 3.5, 3.0, 9.0]);
        assert_eq!((b.queue(), b.drain(), b.verify_ms), (9.0, 0.0, 9.0));
    }

    #[test]
    fn mesh_r16_phase_charges_only_joined_wall_time_to_drain() {
        let mut flow = StagePhases::default();
        let base = Instant::now();
        let widths = [4, 3, 3, 3, 3];
        sample(&mut flow, base, 1, widths);
        let start = base + Duration::from_millis(24);
        let end = start + Duration::from_millis(4);
        let mut clock = StageClock::new(true, start);
        clock.finish_pair(end, [3.5, 2.0]);
        flow.record(2, start, end, widths, false, clock);
        let b = &flow.block;
        assert_eq!((b.n, b.pair_n, b.pair_rank_ms), (1, 1, [3.5, 2.0]));
        assert_eq!((b.drain(), b.ms[Phase::CompletePair as usize]), (4.0, 4.0));
        assert_eq!((b.ms[Phase::Complete0 as usize], b.ms[Phase::Complete1 as usize]), (0.0, 0.0));
        sample(&mut flow, base, 3, widths);
        assert_eq!((flow.block.n, flow.block.pair_n, flow.block.drain()), (2, 1, 6.0));
    }

    #[test]
    fn mesh_r15_phase_restarts_at_each_change_between_fourteen_and_sixteen() {
        let mut flow = StagePhases::default();
        let base = Instant::now();
        let standard = [3, 3, 3, 3, 2];
        sample(&mut flow, base, 1, standard);
        sample(&mut flow, base, 2, standard);
        assert_eq!(flow.block.n, 1);
        sample(&mut flow, base, 3, [4, 3, 3, 3, 3]);
        assert_eq!(flow.block.n, 0);
        sample(&mut flow, base, 4, [4, 3, 3, 3, 3]);
        sample(&mut flow, base, 5, [4, 4, 3, 3, 2]);
        sample(&mut flow, base, 6, [4, 4, 2, 4, 2]);
        let b = &flow.block;
        assert_eq!((b.n, b.standard, b.with_four), (3, 0, 3));
        assert_eq!((b.two_fours, b.three_fours), (1, 1));
        assert_eq!((b.gap_ms, b.verify_ms), (6.0, 30.0));
        sample(&mut flow, base, 7, standard);
        sample(&mut flow, base, 8, standard);
        let b = &flow.block;
        assert_eq!((b.n, b.standard, b.with_four, b.two_fours, b.three_fours), (1, 1, 0, 0, 0));
        assert_eq!((b.gap_ms, b.verify_ms), (2.0, 10.0));
    }

    #[test]
    fn mesh_r15_phase_reports_after_64_contiguous_sixteen_row_intervals() {
        let mut flow = StagePhases::default();
        let base = Instant::now();
        let widths = [4, 3, 4, 2, 3];
        sample(&mut flow, base, 1, widths);
        sample(&mut flow, base, 2, widths);
        sample(&mut flow, base, 3, [3; 5]);
        for round in 4..68 {
            sample(&mut flow, base, round, widths);
        }
        assert_eq!((flow.block.n, flow.block.two_fours), (63, 63));
        sample(&mut flow, base, 68, widths);
        assert_eq!((flow.block.n, flow.block.two_fours), (0, 0));
        sample(&mut flow, base, 69, widths);
        assert_eq!((flow.block.n, flow.block.gap_ms), (1, 2.0));
    }

    #[test]
    fn mesh_r14_phase_measures_actual_k3_rows_without_requiring_a_pair_split() {
        let mut flow = StagePhases::default();
        let base = Instant::now();
        sample(&mut flow, base, 18, [2, 2, 4, 2, 4]);
        sample(&mut flow, base, 19, [2, 4, 4, 2, 2]);
        sample(&mut flow, base, 20, [3, 2, 2, 4, 3]);
        sample(&mut flow, base, 21, [3, 3, 2, 3, 3]);
        let b = &flow.block;
        assert_eq!((b.n, b.standard, b.with_four), (3, 1, 2));
        assert_eq!((b.gap_ms, b.verify_ms), (6.0, 30.0));
        assert_eq!((b.queue(), b.drain()), (18.0, 6.0));
    }

    #[test]
    fn mesh_r14_phase_restarts_after_refusal_split_or_skipped_round() {
        let mut flow = StagePhases::default();
        let base = Instant::now();
        let widths = [2, 2, 2, 4, 4];
        sample(&mut flow, base, 1, widths);
        sample(&mut flow, base, 2, widths);
        assert_eq!(flow.block.n, 1);
        flow.interrupt();
        sample(&mut flow, base, 3, widths);
        assert_eq!(flow.block.n, 0);
        sample(&mut flow, base, 4, widths);
        sample(&mut flow, base, 6, widths);
        assert_eq!(flow.block.n, 0);
        sample(&mut flow, base, 7, [3; 5]);
        sample(&mut flow, base, 8, widths);
        for round in 9..72 {
            sample(&mut flow, base, round, widths);
        }
        assert_eq!(flow.block.n, 63);
        sample(&mut flow, base, 72, widths);
        assert_eq!(flow.block.n, 0);
        sample(&mut flow, base, 73, widths);
        assert_eq!((flow.block.n, flow.block.gap_ms), (1, 2.0));
    }

    #[test]
    fn mesh_r14_phase_subspans_cover_queue_and_drain_once() {
        use Phase::*;
        let base = Instant::now();
        let mut clock = StageClock::new(true, base);
        let spans = [
            Provision, Upload,
            Setup, InitialBank, Setup, PleQueue, Entry,
            Layers0, Flush0, Wait0, Report, Bridge0, Bank1, Reverse,
            Layers1, Flush1, Wait1, Report, Bridge1, Collapse, Readout, FlushExit, LaunchArgmax,
            WaitArgmax, Completions, PleFinish, Reactor0, Reactor1, Complete0, Complete1, EndDrain,
            Finalize, HostReadout, Finalize,
        ];
        for (i, span) in spans.into_iter().enumerate() {
            clock.at(span, base + Duration::from_millis(1 + i as u64));
        }
        let b = Block { ms: clock.ms, ..Default::default() };
        assert_eq!(b.ms[Setup as usize], 2.0);
        assert_eq!(b.ms[Report as usize], 2.0);
        assert_eq!((b.queue(), b.drain()), (21.0, 8.0));
        assert_eq!(b.ms.iter().sum::<f64>(), 34.0);
    }

    #[test]
    fn mesh_r14_phase_disabled_is_inert() {
        let now = Instant::now();
        let mut clock = StageClock::new(false, now);
        clock.mark(Phase::Setup);
        clock.at(Phase::EndDrain, now + Duration::from_secs(1));
        assert_eq!(clock.ms, [0.0; COUNT]);
        let mut flow = StagePhases::default();
        flow.record(1, now, now, [3, 3, 2, 3, 3], false, clock);
        assert!(flow.previous.is_none());
    }
}
