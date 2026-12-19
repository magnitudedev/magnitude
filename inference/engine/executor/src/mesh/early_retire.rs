//! A packed stage has already fenced all rank 0 layer readers. The only
//! remaining rank 0 graphs are collapse and readout, which use activations,
//! never the expert routing record. Retire that record during rank 1's wait.
//! Both decisions rejoin before the reverse handoff or any user-visible work.

use super::{NativeGraphCompletion, QueuedNGramReads, QueuedReadState, RankLaunchPool, ShardedRank};
use crate::experts::ExpertStep;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("MAGNITUDE_MESH_EARLY_RETIRE").as_deref()
            == Some(std::ffi::OsStr::new("1"))
    })
}

fn valid_entry(rank: usize, reserved: bool, state: QueuedReadState, failed: impl FnOnce() -> bool) -> bool {
    match rank {
        0 => !reserved && state == QueuedReadState::Issued && !failed(),
        1 => reserved && state == QueuedReadState::Pending,
        _ => false,
    }
}

// Inspect without retiring any PLE entry. StoredTable::failure clones the
// result. QueuedNGramReads::finish still owns every timeline on all exits.
// Before the rank 1 layers, normal reads all belong to rank 0. With early
// reservations, rank 1's deferred reads are explicitly tagged and skipped.
pub(super) fn ple_ready(reads: &QueuedNGramReads) -> bool {
    if reads.early_ranks == 0 {
        return reads.early.is_empty()
            && reads.entries.iter().all(|entry| {
                valid_entry(0, false, entry.state, || entry.table.failure(entry.value).is_some())
            });
    }
    reads.early_ranks == 2
        && reads.entries.len() == reads.early.len()
        && reads.early.iter().zip(&reads.entries).enumerate().all(|(index, (read, entry))| {
            read.entry == index && valid_entry(read.rank, read.step.is_some(), entry.state,
                || entry.table.failure(entry.value).is_some())
        })
}

// Times in ms: caller drain, GPU wait, worker complete, actual intersection
// of the two branch intervals, joined wall including dispatch and drain.
pub(super) type Times = [f64; 5];

#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum Skip {
    Shape,
    Wait0,
    Ple,
    Wait1,
    Admission,
}

pub(super) struct Joined {
    pub(super) times: Times,
    pub(super) unfenced: bool,
    pub(super) error: Option<String>,
}

// A late validation error with quiescent devices remains a normal abort.
// A failed expert completion, reactor or wait follows the quarantine path.
pub(super) fn merge_errors(
    errors: &mut Vec<String>,
    wait_error: &mut Option<String>,
    step_error: Option<&String>,
    retire_failed: bool,
) {
    if let Some(error) = wait_error.take() {
        errors.push(error);
    }
    if retire_failed || !errors.is_empty() {
        if let Some(error) = step_error {
            errors.push(error.clone());
        }
        *wait_error = Some(errors.join("; "));
    }
}

pub(super) fn try_wait(
    ranks: &[ShardedRank],
    pool: Option<&RankLaunchPool>,
    steps: &mut [Option<ExpertStep>],
    completions: &mut Vec<NativeGraphCompletion>,
) -> Option<Joined> {
    let [first, second] = ranks else { return None };
    let bank = first.bank.as_ref()?;
    if first.rank != 0 || second.rank != 1 || Arc::ptr_eq(bank, second.bank.as_ref()?)
        || completions.is_empty() || completions.iter().any(NativeGraphCompletion::has_issue_failure)
    {
        return None;
    }
    run(
        pool, steps,
        || bank.drain_decode_reactor(),
        || wait_all(completions, NativeGraphCompletion::wait),
        |step| step.complete().map_err(|error| error.to_string()),
    )
}

type Outcome = Result<(), String>;
type Branch = (Instant, Instant, Outcome);

// Every already submitted graph can own a different fence. Keep waiting
// after an error, retaining the failure even when later waits succeed.
pub(super) fn wait_all<T, E: std::fmt::Display>(
    completions: &mut Vec<T>,
    mut wait: impl FnMut(T) -> Result<(), E>,
) -> Outcome {
    let mut errors = Vec::new();
    while let Some(done) = completions.pop() {
        if let Err(error) = wait(done) {
            errors.push(error.to_string());
        }
    }
    if errors.is_empty() { Ok(()) } else { Err(errors.join("; ")) }
}

fn timed(task: impl FnOnce() -> Outcome) -> Branch {
    let start = Instant::now();
    let result = task();
    (start, Instant::now(), result)
}

fn ms(start: Instant, end: Instant) -> f64 {
    end.saturating_duration_since(start).as_secs_f64() * 1e3
}

// Both slots stay untouched on a failed gate or reactor drain. Once the
// worker owns the step, even a failed completion must never be retried.
fn run<S: Send>(
    pool: Option<&RankLaunchPool>,
    steps: &mut [Option<S>],
    drain: impl FnOnce() -> Outcome,
    wait: impl FnOnce() -> Outcome + Send,
    complete: impl FnOnce(S) -> Outcome + Send,
) -> Option<Joined> {
    let pool = pool?;
    if pool.workers.len() != 1 || !matches!(steps, [Some(_), Some(_)]) {
        return None;
    }
    let start = Instant::now();
    if let Err(error) = drain() {
        // A reactor drain may consume the only copy of a failure. The
        // coordinator still owns every rank 1 fence and must settle it.
        let gpu = wait();
        let mut message = format!("rank 0 decode reactor drain: {error}");
        if let Err(failure) = &gpu {
            message.push_str(&format!(", stage 1 completion: {failure}"));
        }
        return Some(Joined { times: [0.0; 5], unfenced: gpu.is_err(), error: Some(message) });
    }
    let drained = Instant::now();
    let first = steps[0].take().expect("checked live rank 0 expert step");
    // run_scoped executes slot 0 on this thread. The persistent worker
    // receives only the owned, host-side rank 0 ExpertStep.
    let tasks: Vec<Box<dyn FnOnce() -> Branch + Send + '_>> = vec![
        Box::new(move || timed(wait)),
        Box::new(move || timed(|| complete(first))),
    ];
    let outcomes = pool.run_scoped(tasks);
    let end = Instant::now();
    let Ok([gpu, expert]) = <[_; 2]>::try_from(outcomes) else {
        return Some(Joined {
            times: [0.0; 5], unfenced: true,
            error: Some("invalid early retirement outcome count".into()),
        });
    };
    let (w0, w1, waited) = gpu.unwrap_or_else(|failure| (end, end, Err(failure)));
    let (c0, c1, completed) = expert.unwrap_or_else(|failure| (end, end, Err(failure)));
    let mut errors = Vec::new();
    if let Err(error) = completed {
        errors.push(format!("rank 0 expert step complete: {error}"));
    }
    if let Err(error) = &waited {
        errors.push(format!("stage 1 completion: {error}"));
    }
    Some(Joined {
        times: [ms(start, drained), ms(w0, w1), ms(c0, c1), ms(w0.max(c0), w1.min(c1)), ms(start, end)],
        unfenced: waited.is_err(),
        error: (!errors.is_empty()).then(|| errors.join(", ")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn mesh_r18_wait_consumes_every_fence_and_keeps_each_failure() {
        let mut pending = vec![0, 1, 2, 3, 4];
        let mut waited = Vec::new();
        let error = wait_all(&mut pending, |id| {
            waited.push(id);
            match id {
                4 => Err("newest failed"),
                1 => Err("older failed"),
                _ => Ok(()),
            }
        }).unwrap_err();
        assert_eq!(waited, [4, 3, 2, 1, 0]);
        assert_eq!(error, "newest failed; older failed");
        assert!(pending.is_empty());
        assert!(wait_all(&mut pending, |_| Err("already consumed")).is_ok());
    }

    #[test]
    fn mesh_r18_ple_requires_fenced_rank0_and_leaves_future_rank1_alone() {
        use QueuedReadState::{Issued, Pending, Uncertain};
        assert!(ple_ready(&QueuedNGramReads::new()));
        assert!(valid_entry(0, false, Issued, || false));
        assert!(!valid_entry(0, false, Issued, || true));
        assert!(!valid_entry(0, true, Issued, || false));
        for state in [Pending, Uncertain] {
            assert!(!valid_entry(0, false, state, || false));
        }
        let reads = AtomicUsize::new(0);
        let check = || { reads.fetch_add(1, Ordering::Relaxed); true };
        assert!(valid_entry(1, true, Pending, check));
        assert!(!valid_entry(1, false, Issued, check));
        assert!(!valid_entry(1, true, Uncertain, check));
        assert!(!valid_entry(2, true, Pending, check));
        assert_eq!(reads.into_inner(), 0);
    }

    #[test]
    fn mesh_r18_ineligible_pool_or_missing_step_keeps_every_slot() {
        let one = RankLaunchPool::try_new(2).unwrap();
        let two = RankLaunchPool::try_new(3).unwrap();
        let drains = AtomicUsize::new(0);
        for (pool, original) in [
            (None, [Some(0), Some(1)]),
            (Some(&two), [Some(0), Some(1)]),
            (Some(&one), [None, Some(1)]),
            (Some(&one), [Some(0), None]),
        ] {
            let mut slots = original;
            let joined = run(pool, &mut slots, || {
                drains.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }, || Ok(()), |_| Ok(()));
            assert!(joined.is_none());
            assert_eq!(slots, original);
        }
        assert_eq!(drains.into_inner(), 0);
    }

    #[test]
    fn mesh_r18_drain_failure_still_waits_and_keeps_both_refusals() {
        let pool = RankLaunchPool::try_new(2).unwrap();
        let mut slots = [Some(0), Some(1)];
        let calls = AtomicUsize::new(0);
        let joined = run(Some(&pool), &mut slots,
            || Err("reactor fault".into()),
            || Err("device fault".into()),
            |_| { calls.fetch_add(1, Ordering::Relaxed); Ok(()) },
        ).unwrap();
        assert!(joined.unfenced);
        let message = joined.error.unwrap();
        assert!(message.contains("reactor fault") && message.contains("device fault"));
        assert_eq!(slots, [Some(0), Some(1)]);
        assert_eq!(calls.into_inner(), 0);
    }

    #[test]
    fn mesh_r18_join_keeps_gpu_wait_on_caller_and_reuses_worker_after_errors() {
        let pool = RankLaunchPool::try_new(2).unwrap();
        let caller = std::thread::current().id();
        for (fail_gpu, fail_expert) in [(true, true), (false, true), (true, false), (false, false)] {
            let mut slots = [Some(0), Some(1)];
            let calls = AtomicUsize::new(0);
            let joined = run(Some(&pool), &mut slots,
                || Ok(()),
                || {
                    if std::thread::current().id() != caller { return Err("wrong coordinator".into()); }
                    calls.fetch_add(1, Ordering::Relaxed);
                    if fail_gpu { Err("device fault".into()) } else { Ok(()) }
                },
                |step| {
                    if std::thread::current().id() == caller || step != 0 { return Err("wrong step".into()); }
                    calls.fetch_add(1, Ordering::Relaxed);
                    if fail_expert { Err("expert fault".into()) } else { Ok(()) }
                },
            ).unwrap();
            assert_eq!(slots, [None, Some(1)]);
            assert_eq!(calls.into_inner(), 2);
            assert_eq!(joined.unfenced, fail_gpu);
            assert_eq!(joined.error.is_some(), fail_gpu || fail_expert);
            let message = joined.error.unwrap_or_default();
            assert_eq!(message.contains("device fault"), fail_gpu);
            assert_eq!(message.contains("expert fault"), fail_expert);
            let [_, wait, complete, overlap, wall] = joined.times;
            assert!(overlap <= wait.min(complete) && wall >= wait.max(complete));
        }
    }

    #[test]
    fn mesh_r18_reactor_wait_and_completion_survive_quarantine_decision() {
        let mut errors = vec!["reactor".into()];
        let mut wait = Some("wait".into());
        let step = "expert".to_string();
        merge_errors(&mut errors, &mut wait, Some(&step), true);
        assert_eq!(wait.as_deref(), Some("reactor; wait; expert"));
        let mut wait = None;
        merge_errors(&mut Vec::new(), &mut wait, Some(&step), false);
        assert_eq!(wait, None);
        merge_errors(&mut Vec::new(), &mut wait, Some(&step), true);
        assert_eq!(wait.as_deref(), Some("expert"));
    }
}
