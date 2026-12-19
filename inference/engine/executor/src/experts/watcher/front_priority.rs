//! Defer only a fresh, optional ranking pass during target decode admission
//! and completion. Never wait for an existing pass or hold a second lock.
//! The low bit and the number of scopes share one atomic so that a deferral
//! either registers before the last exit (which wakes residency), or sees
//! no owner and proceeds in the current turn.

use crate::experts::events::Events;
use std::cell::Cell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::Instant;

const WAKE: usize = 1;
const OWNER: usize = 2;
static NEXT: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    Begin,
    Complete,
    Cleanup,
}

thread_local! {
    // Classify only the caller's Steps::lock waits, never the watcher's.
    static CURRENT: Cell<Option<(u64, Phase)>> = const { Cell::new(None) };
}

#[derive(Default)]
struct Stats {
    calls: AtomicU64,
    elapsed: AtomicU64,
    busy: AtomicU64,
    wait: AtomicU64,
}

#[derive(Default)]
pub(super) struct Priority {
    id: u64,
    state: AtomicUsize,
    begin: Stats,
    complete: Stats,
    cleanup: Stats,
    mirror: AtomicU64,
    skipped_before: AtomicU64,
    skipped_locked: AtomicU64,
    guarded_before: AtomicU64,
    guarded_locked: AtomicU64,
    wakes: AtomicU64,
}

impl Priority {
    pub(super) fn new() -> Self {
        Self { id: NEXT.fetch_add(1, Ordering::Relaxed), ..Self::default() }
    }

    pub(super) fn configured() -> Option<Box<Self>> {
        std::env::var_os("MAGNITUDE_MESH_FRONT_PRIORITY")
            .is_some_and(|value| value == "1")
            .then(|| Box::new(Self::new()))
    }

    fn stats(&self, phase: Phase) -> &Stats {
        match phase {
            Phase::Begin => &self.begin,
            Phase::Complete => &self.complete,
            Phase::Cleanup => &self.cleanup,
        }
    }

    #[cfg(test)]
    pub(super) fn calls(&self, phase: Phase) -> u64 {
        self.stats(phase).calls.load(Ordering::Relaxed)
    }

    pub(super) fn current(&self) -> Option<Phase> {
        CURRENT.try_with(Cell::get).ok().flatten().filter(|(id, _)| *id == self.id).map(|(_, phase)| phase)
    }

    pub(super) fn enter<'a>(&'a self, phase: Phase, events: &'a Events) -> Guard<'a> {
        let start = Instant::now();
        let previous = CURRENT.try_with(|cell| cell.replace(Some((self.id, phase)))).ok().flatten();
        self.state.fetch_add(OWNER, Ordering::AcqRel);
        Guard { priority: self, events, start, phase, previous, local: PhantomData }
    }

    pub(super) fn lock<'a, T>(&self, mutex: &'a Mutex<T>) -> MutexGuard<'a, T> {
        let Some(phase) = self.current() else {
            return mutex.lock().expect("watcher steps");
        };
        match mutex.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(_)) => panic!("watcher steps"),
            Err(TryLockError::WouldBlock) => {
                let start = Instant::now();
                let guard = mutex.lock().expect("watcher steps");
                let stats = self.stats(phase);
                stats.wait.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                stats.busy.fetch_add(1, Ordering::Relaxed);
                guard
            }
        }
    }

    pub(super) fn defer(&self, locked: bool, optional: impl FnOnce() -> bool) -> bool {
        if self.state.load(Ordering::Acquire) < OWNER {
            return false;
        }
        if !optional() {
            let guarded = if locked { &self.guarded_locked } else { &self.guarded_before };
            guarded.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        // The owner may have finished during the reserve check. An idle
        // state must never acquire WAKE on its own.
        let marked = self.state.fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
            (state >= OWNER).then_some(state | WAKE)
        });
        if marked.is_err() {
            return false;
        }
        let skipped = if locked { &self.skipped_locked } else { &self.skipped_before };
        skipped.fetch_add(1, Ordering::Relaxed);
        true
    }

    fn report(&self) {
        let count = |value: &AtomicU64| value.load(Ordering::Relaxed);
        let us = |ns: &AtomicU64| count(ns) / 1_000;
        tracing::info!(
            "mesh-front-priority steps_id={} begins={} begin_us={} begin_busy={} begin_wait_us={} mirror_us={} completes={} complete_us={} complete_busy={} complete_wait_us={} cleanups={} cleanup_us={} cleanup_busy={} cleanup_wait_us={} skipped_before={} skipped_locked={} guarded_before={} guarded_locked={} wakes={}",
            self.id, count(&self.begin.calls), us(&self.begin.elapsed), count(&self.begin.busy),
            us(&self.begin.wait), us(&self.mirror), count(&self.complete.calls), us(&self.complete.elapsed),
            count(&self.complete.busy), us(&self.complete.wait), count(&self.cleanup.calls),
            us(&self.cleanup.elapsed), count(&self.cleanup.busy), us(&self.cleanup.wait),
            count(&self.skipped_before), count(&self.skipped_locked),
            count(&self.guarded_before), count(&self.guarded_locked), count(&self.wakes),
        );
    }
}

/// A stack-only marker. It must restore the calling thread's classification
/// even on refusal, failure, or unwinding. It owns no mutex guard.
pub(in crate::experts) struct Guard<'a> {
    priority: &'a Priority,
    events: &'a Events,
    phase: Phase,
    start: Instant,
    previous: Option<(u64, Phase)>,
    local: PhantomData<Rc<()>>,
}

impl Guard<'_> {
    pub(in crate::experts) fn timed_mirror<T>(&self, sync: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let result = sync();
        self.priority.mirror.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        result
    }
}

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        let _ = CURRENT.try_with(|cell| cell.set(self.previous));
        let priority = self.priority;
        let previous = priority.state.fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
            Some(if state < OWNER * 2 { 0 } else { state - OWNER })
        }).expect("release always succeeds");
        if previous == (OWNER | WAKE) {
            priority.wakes.fetch_add(1, Ordering::Relaxed);
            self.events.notify();
        }
        let stats = priority.stats(self.phase);
        stats.elapsed.fetch_add(self.start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let calls = stats.calls.fetch_add(1, Ordering::Relaxed) + 1;
        if self.phase != Phase::Begin && (calls == 1 || calls % 128 == 0) && !std::thread::panicking() {
            priority.report();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_r17_only_last_exit_wakes_once_for_multiple_skips() {
        let p = Priority::new();
        let events = Events::default();
        let seen = events.seen();
        let outer = p.enter(Phase::Begin, &events);
        assert!(p.defer(false, || true));
        assert!(!p.defer(false, || false), "mandatory work must still run");
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert_eq!(p.current(), None);
                let _inner = p.enter(Phase::Complete, &events);
                assert!(p.defer(true, || true));
                assert!(p.defer(true, || true));
            });
        });
        assert_eq!(events.seen(), seen);
        assert_eq!(p.current(), Some(Phase::Begin));
        drop(outer);
        assert_eq!(events.seen(), seen + 1);
        assert_eq!(p.state.load(Ordering::Acquire), 0);
        assert_eq!(p.skipped_before.load(Ordering::Relaxed), 1);
        assert_eq!(p.skipped_locked.load(Ordering::Relaxed), 2);
        assert_eq!(p.guarded_before.load(Ordering::Relaxed), 1);
        assert_eq!(p.wakes.load(Ordering::Relaxed), 1);
        assert_eq!(p.current(), None);
    }

    #[test]
    fn mesh_r17_last_exit_during_reserve_check_runs_the_pass_now() {
        let p = Priority::new();
        let events = Events::default();
        let seen = events.seen();
        let guard = p.enter(Phase::Begin, &events);
        assert!(!p.defer(false, || {
            drop(guard);
            true
        }));
        assert_eq!(p.state.load(Ordering::Acquire), 0);
        assert!(!p.defer(true, || panic!("idle skips no work and needs no check")));
        assert_eq!(events.seen(), seen);
    }

    #[test]
    fn mesh_r17_unwind_restores_nested_bank_and_wakes_only_its_waiter() {
        let p = Priority::new();
        let other = Priority::new();
        let events = Events::default();
        let other_events = Events::default();
        let seen = other_events.seen();
        let outer = p.enter(Phase::Begin, &events);
        let failed = std::panic::catch_unwind(|| {
            let _inner = other.enter(Phase::Cleanup, &other_events);
            assert_eq!(p.current(), None);
            assert!(other.defer(false, || true));
            panic!("submission refused");
        });
        assert!(failed.is_err());
        assert_eq!(p.current(), Some(Phase::Begin));
        assert_eq!(other.current(), None);
        assert_eq!(other.state.load(Ordering::Acquire), 0);
        assert_eq!(other_events.seen(), seen + 1);
        drop(outer);
        assert_eq!(p.wakes.load(Ordering::Relaxed), 0);
    }
}
