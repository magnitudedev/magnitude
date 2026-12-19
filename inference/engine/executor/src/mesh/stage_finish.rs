//! Host-only retirement of two independently owned expert steps. The caller
//! has already fenced every GPU reader, finished PLE and drained both reactors.
//! A failed wave retains its original serial refusal path.

use super::{RankLaunchPool, ShardedRank};
use crate::experts::ExpertStep;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("MAGNITUDE_MESH_FINISH_PAIR").as_deref() == Some(std::ffi::OsStr::new("1"))
    })
}

fn eligible(enabled: bool, step_ok: bool, packed: bool, rows: usize) -> bool {
    enabled && step_ok && packed && matches!(rows, 14 | 16)
}

pub(super) struct Finished {
    pub(super) rank_ms: [f64; 2],
    pub(super) end: Instant,
    pub(super) error: Option<String>,
    wall_ms: f64,
}

impl Finished {
    pub(super) fn report(&self, rows: usize) {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if count <= 2 || count % 64 == 0 || self.error.is_some() {
            eprintln!(
                "mesh-finish-pair count={count} rows={rows} wall_ms={:.3} rank0_ms={:.3} rank1_ms={:.3} ok={}",
                self.wall_ms, self.rank_ms[0], self.rank_ms[1], self.error.is_none(),
            );
        }
    }
}

pub(super) fn try_finish(
    step_ok: bool,
    packed: bool,
    rows: usize,
    ranks: &[ShardedRank],
    pool: Option<&RankLaunchPool>,
    steps: &mut [Option<ExpertStep>],
) -> Option<Finished> {
    let [first, second] = ranks else { return None };
    if !eligible(enabled(), step_ok, packed, rows) || first.rank != 0 || second.rank != 1
        || Arc::ptr_eq(first.bank.as_ref()?, second.bank.as_ref()?)
    {
        return None;
    }
    run_pair(pool, steps, |step| step.complete().map_err(|e| e.to_string()))
}

// No step leaves its slot until all gates pass. From that point both are
// consumed once, including on a worker panic. Never retry a failed completion.
fn run_pair<S: Send>(
    pool: Option<&RankLaunchPool>,
    steps: &mut [Option<S>],
    complete: impl Fn(S) -> Result<(), String> + Sync,
) -> Option<Finished> {
    let pool = pool?;
    if pool.workers.len() != 1 || !matches!(steps, [Some(_), Some(_)]) {
        return None;
    }
    let start = Instant::now();
    let tasks = steps.iter_mut().map(|slot| {
        let step = slot.take().expect("checked two active bank steps");
        let complete = &complete;
        move || {
            let begin = Instant::now();
            let result = complete(step);
            (begin.elapsed().as_secs_f64() * 1e3, result)
        }
    }).collect();
    let results = pool.run_scoped(tasks);
    let mut rank_ms = [0.0; 2];
    let mut errors = Vec::new();
    if results.len() != 2 {
        errors.push(format!("expected two expert completions, got {}", results.len()));
    }
    // run_scoped joins both tasks before returning. Inspect every outcome,
    // including both kinds of failure, in deterministic rank order.
    for (rank, outcome) in results.into_iter().enumerate() {
        let failure = match outcome {
            Ok((elapsed, result)) => {
                if let Some(ms) = rank_ms.get_mut(rank) {
                    *ms = elapsed;
                }
                result.err()
            }
            Err(panic) => Some(panic),
        };
        if let Some(reason) = failure {
            errors.push(format!("rank {rank} expert step complete: {reason}"));
        }
    }
    let end = Instant::now();
    Some(Finished {
        rank_ms,
        end,
        error: (!errors.is_empty()).then(|| errors.join("; ")),
        wall_ms: end.duration_since(start).as_secs_f64() * 1e3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn mesh_r16_finish_pair_never_replaces_refusal_or_split_waves() {
        for rows in 1..=20 {
            assert!(!eligible(false, true, true, rows));
            assert!(!eligible(true, false, true, rows));
            assert!(!eligible(true, true, false, rows));
            assert_eq!(eligible(true, true, true, rows), rows == 14 || rows == 16);
        }
    }

    #[test]
    fn mesh_r16_finish_pair_requires_owned_send_steps_and_two_live_slots() {
        fn require_send<T: Send>() {}
        require_send::<ExpertStep>();
        let pool = RankLaunchPool::try_new(2).expect("two ranks");
        let other_pool = RankLaunchPool::try_new(3).expect("three ranks");
        let mut slots = [Some(0), Some(1)];
        for workers in [None, Some(&other_pool)] {
            assert!(run_pair(workers, &mut slots, |_| panic!("ineligible")).is_none());
            assert_eq!(slots, [Some(0), Some(1)]);
        }
        for mut slots in [[Some(0), None], [None, Some(1)], [None, None]] {
            let original = slots;
            assert!(run_pair(Some(&pool), &mut slots, |_| panic!("missing step")).is_none());
            assert_eq!(slots, original);
        }
    }

    #[test]
    fn mesh_r16_finish_pair_joins_both_once_and_reuses_worker() {
        let pool = RankLaunchPool::try_new(2).expect("two ranks");
        let caller = std::thread::current().id();
        for _ in 0..2 {
            let mut slots = [Some(0usize), Some(1)];
            let calls = [AtomicUsize::new(0), AtomicUsize::new(0)];
            let result = run_pair(Some(&pool), &mut slots, |rank| {
                assert_eq!(std::thread::current().id() == caller, rank == 0);
                calls[rank].fetch_add(1, Ordering::Relaxed);
                Ok(())
            }).expect("eligible pair");
            assert_eq!(result.error, None);
            assert_eq!(calls.map(AtomicUsize::into_inner), [1, 1]);
            assert_eq!(slots, [None, None]);
        }
    }

    #[test]
    fn mesh_r16_finish_pair_preserves_errors_and_explicit_unwinds_and_joins_peer() {
        let pool = RankLaunchPool::try_new(2).expect("two ranks");
        for panic_rank in [None, Some(0), Some(1)] {
            let calls = [AtomicUsize::new(0), AtomicUsize::new(0)];
            let mut slots = [Some(0usize), Some(1)];
            let result = run_pair(Some(&pool), &mut slots, |rank| {
                calls[rank].fetch_add(1, Ordering::Relaxed);
                if Some(rank) == panic_rank {
                    // Exercise the scoped pool's unwind result without invoking
                    // the engine-wide worker panic hook. A real worker panic
                    // can abort the process before any unwind is delivered.
                    std::panic::resume_unwind(Box::new("simulated explicit unwind"));
                }
                Err(format!("read failure {rank}"))
            }).expect("eligible pair");
            let error = result.error.expect("both failures reach quarantine");
            assert!(error.starts_with("rank 0 expert step complete:"));
            assert!(error.contains("rank 1 expert step complete:"));
            for rank in 0..2 {
                if Some(rank) == panic_rank {
                    assert!(error.contains(&format!("rank {rank} scoped task panicked")));
                } else {
                    assert!(error.contains(&format!("read failure {rank}")));
                }
            }
            assert_eq!(slots, [None, None]);
            assert_eq!(calls.map(AtomicUsize::into_inner), [1, 1]);
        }
    }
}
