//! A lock its background holder gives way on: the one shape of a value one
//! thread works on at length in the background (the ranking's feed,
//! residency's keeper) while others hold it for what a device waits on (a
//! parked request's claims, the request service's passes).
//!
//! A plain mutex lets a background holder that releases it and takes it
//! again at once take it before a waiter the release woke can, so the
//! waiter waits out the next hold too, and the one after. Here a holder
//! the device waits on ([`Yielding::hold`]) is counted while it waits; the
//! background takes the lock only once none is counted
//! ([`Yielding::background`]), and between its jobs gives it to any that
//! came meanwhile ([`Yielding::give_way`]): a waiter waits out at most the
//! one background job it found running, never a run of them.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockResult};

/// `T` behind a lock its background holder gives way on (module
/// documentation).
pub(crate) struct Yielding<T> {
    value: Mutex<T>,
    /// The holders waiting for it, besides the background.
    waiting: AtomicUsize,
}

impl<T> Yielding<T> {
    pub(crate) fn new(value: T) -> Self {
        Self { value: Mutex::new(value), waiting: AtomicUsize::new(0) }
    }

    /// The value, for a holder the background gives way to. `poisoned`
    /// says why a panic can never have left it.
    pub(crate) fn hold(&self, poisoned: &str) -> MutexGuard<'_, T> {
        self.hold_counted(poisoned, || ())
    }

    /// [`Self::hold`], `counted` run once this holder is counted waiting
    /// and before it waits: the background gives way to it from its next
    /// job's end, so `counted` runs beside a job the background holds,
    /// never before one it starts.
    pub(crate) fn hold_counted(&self, poisoned: &str, counted: impl FnOnce()) -> MutexGuard<'_, T> {
        struct WaiterGuard<'a>(&'a AtomicUsize);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.waiting.fetch_add(1, Ordering::AcqRel);
        let _waiter = WaiterGuard(&self.waiting);
        counted();
        self.value.lock().expect(poisoned)
    }

    /// The value, for the background: once no other holder waits for it.
    pub(crate) fn background(&self, poisoned: &str) -> MutexGuard<'_, T> {
        while self.waiting.load(Ordering::Acquire) > 0 {
            std::thread::yield_now();
        }
        self.value.lock().expect(poisoned)
    }

    /// The background's `held` (its guard, or what wraps it, which
    /// `again` wraps it in once more), given first to every holder that
    /// came to wait for it since: the value is theirs between two of the
    /// background's jobs. Released by dropping `held`, so a wrapper's
    /// release runs as at any other.
    pub(crate) fn give_way<'a, H>(&'a self, held: H, poisoned: &str, again: impl FnOnce(MutexGuard<'a, T>) -> H) -> H {
        if self.waiting.load(Ordering::Acquire) == 0 {
            return held;
        }
        drop(held);
        again(self.background(poisoned))
    }

    /// Yield a foreground holder's `held` guard once when another foreground
    /// holder is waiting, then re-acquire as a foreground holder ([`Self::hold`])
    /// so a tight-looping background holder can never starve this caller.
    pub(crate) fn yield_to_waiters<'a, H>(&'a self, held: H, poisoned: &str, again: impl FnOnce(MutexGuard<'a, T>) -> H) -> H {
        if self.waiting.load(Ordering::Acquire) == 0 {
            return held;
        }
        drop(held);
        std::thread::yield_now();
        again(self.hold(poisoned))
    }

    /// Whether any foreground holder is currently waiting for this lock.
    pub(crate) fn has_waiters(&self) -> bool {
        self.waiting.load(Ordering::Acquire) > 0
    }

    /// The holders waiting for it now, besides the background: a test's
    /// sign that one waits.
    #[cfg(test)]
    pub(crate) fn waiting(&self) -> usize {
        self.waiting.load(Ordering::Acquire)
    }

    /// The value if no one holds it now, for a report that must not wait.
    pub(crate) fn try_hold(&self) -> TryLockResult<MutexGuard<'_, T>> {
        self.value.try_lock()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// A foreground holder calling `yield_to_waiters` must re-acquire via
    /// `hold` (`waiting += 1`) rather than `background`, so a tight-looping
    /// background thread can never starve it on a non-fair mutex.
    #[test]
    fn yield_to_waiters_reacquires_as_foreground_without_background_starvation() {
        let lock = Arc::new(Yielding::new(0u64));
        let stop = Arc::new(AtomicBool::new(false));
        let bg_lock = Arc::clone(&lock);
        let bg_stop = Arc::clone(&stop);
        let bg = std::thread::spawn(move || {
            while !bg_stop.load(Ordering::Relaxed) {
                let mut guard = bg_lock.background("bg");
                *guard += 1;
            }
        });

        let waiter_lock = Arc::clone(&lock);
        let waiter_stop = Arc::clone(&stop);
        let waiter = std::thread::spawn(move || {
            while !waiter_stop.load(Ordering::Relaxed) {
                let mut guard = waiter_lock.hold("waiter");
                *guard += 1;
                drop(guard);
                std::thread::yield_now();
            }
        });

        let started = Instant::now();
        for _ in 0..200 {
            let guard = lock.hold("fg");
            let guard = lock.yield_to_waiters(guard, "fg", |g| g);
            drop(guard);
        }
        let elapsed = started.elapsed();
        stop.store(true, Ordering::Relaxed);
        bg.join().unwrap();
        waiter.join().unwrap();
        assert!(
            elapsed < Duration::from_secs(2),
            "yield_to_waiters starved behind tight background loop: {elapsed:?}"
        );
    }
}
