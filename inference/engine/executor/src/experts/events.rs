//! The load's events: what every host job of expert streaming waits on
//! instead of a time. Each event that may let a job progress counts one and
//! wakes every waiter: a step begun or ended (`Steps`), a landing's end
//! (`landing::Ended`), a read's end (`source::Ticket::on_end`), a batch of
//! the transfer queue queued or complete (`copies`), the device reaching a
//! park where parks are submission boundaries (`watcher::parks`), a growth
//! joined, a resize asked, serving ended and the load stopping. A waiter
//! takes the count ([`Events::seen`]) before it looks at what it waits for,
//! so no event after it looks is missed; it then re-reads its own state, so
//! an event that changed nothing of it costs one look.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;
#[cfg(any(target_os = "windows", test))]
use std::time::Instant;

/// The count of the load's events and their waiters.
#[derive(Default)]
pub(in crate::experts) struct Events {
    count: Mutex<u64>,
    /// Lock-free mirror of `count`, always updated under `count`'s lock before
    /// `changed.notify_all()`, so [`Self::seen`] and short yielding waits need
    /// not contend on `count`.
    seq: AtomicU64,
    changed: Condvar,
}

impl Events {
    fn count(&self) -> std::sync::MutexGuard<'_, u64> {
        self.count.lock().expect("the load's events")
    }

    /// The events so far, what a wait ([`Self::wait`]) waits past: taken
    /// before the waiter looks at its state.
    pub fn seen(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    /// An event: every waiter wakes.
    pub fn notify(&self) {
        let mut count = self.count();
        *count += 1;
        self.seq.store(*count, Ordering::Release);
        self.changed.notify_all();
    }

    /// Wait until an event after `seen` of them.
    pub fn wait(&self, seen: u64) {
        drop(self.changed.wait_while(self.count(), |count| *count == seen).expect("the load's events"));
    }

    /// [`Self::wait`], at most `bound`: for the one waiter that must also
    /// look at what no event announces (the device's words, `watcher`'s
    /// request service).
    pub fn wait_at_most(&self, seen: u64, bound: Duration) {
        drop(self.changed.wait_timeout_while(self.count(), bound, |count| *count == seen).expect("the load's events"));
    }

    /// [`Self::wait_at_most`] without parking in the OS condvar: yields until
    /// an event arrives or `bound` elapses.
    ///
    /// On Windows, `SleepConditionVariableSRW` takes integer milliseconds and
    /// rounds sub-millisecond timeouts up to 1 ms (~1.5–2 ms actual sleep);
    /// active decode pollers use this within a bounded yield window so
    /// sub-millisecond polls keep their requested cadence before falling back
    /// to [`Self::wait_at_most`].
    #[cfg(any(target_os = "windows", test))]
    pub fn wait_at_most_yielding(&self, seen: u64, bound: Duration) {
        let deadline = Instant::now() + bound;
        while self.seq.load(Ordering::Acquire) == seen {
            if Instant::now() >= deadline {
                return;
            }
            std::thread::yield_now();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn wait_at_most_yielding_wakes_immediately_on_notify() {
        let events = Arc::new(Events::default());
        let seen = events.seen();
        let notifier = events.clone();
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1));
            notifier.notify();
        });
        let started = Instant::now();
        events.wait_at_most_yielding(seen, Duration::from_secs(5));
        assert!(started.elapsed() < Duration::from_secs(1), "yielding wait did not wake on notify");
        assert!(events.seen() > seen);
        handle.join().unwrap();
    }

    #[test]
    fn wait_at_most_yielding_returns_after_bound() {
        let events = Events::default();
        let seen = events.seen();
        let started = Instant::now();
        events.wait_at_most_yielding(seen, Duration::from_micros(50));
        assert!(started.elapsed() >= Duration::from_micros(50));
        assert_eq!(events.seen(), seen);
    }
}
