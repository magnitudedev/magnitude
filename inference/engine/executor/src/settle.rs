//! What a load owes before it ends: the durable effects its owners make
//! once serving stops (the rows a streamed table keeps for the next load,
//! the expert bank's account of its landings). They are settled in one step
//! ([`settle`]), which the execution owner runs as it stops, so a worker
//! process can then end without tearing its device down: what remains is
//! release, which the process's end does.
//!
//! Each execution owns strictly its own owed effects on its execution thread:
//! owners constructed on parallel rank-loading worker threads are captured via
//! [`capture`] and explicitly carried back with the rank load result, then
//! adopted onto the owning execution thread via [`OwedEffects::adopt`].

use std::cell::RefCell;

type OwedCallback = Box<dyn Fn() -> bool + Send>;

thread_local! {
    /// Each owed effect on this execution thread, run by [`settle`]: false once its owner is gone.
    static OWED: RefCell<Vec<OwedCallback>> = RefCell::new(Vec::new());
}

/// An owner that settles its durable effects ([`settle`]).
pub(crate) trait Owed {
    fn settle(&self);
}

/// Captured settlement callbacks registered during a scoped worker load
/// ([`capture`]), carried with the load result and adopted onto the owning
/// execution thread via [`Self::adopt`].
#[derive(Default)]
pub struct OwedEffects(Vec<OwedCallback>);

impl OwedEffects {
    /// Attach these captured settlement callbacks to the current execution
    /// thread so [`settle`] on this thread (and no other) runs them.
    pub fn adopt(self) {
        if self.0.is_empty() {
            return;
        }
        OWED.with_borrow_mut(|owed| owed.extend(self.0));
    }
}

/// Run `f`, capturing every [`owe_shared`] callback registered on this thread
/// during `f` into [`OwedEffects`] without disturbing any prior callbacks on
/// the current thread.
pub fn capture<R>(f: impl FnOnce() -> R) -> (R, OwedEffects) {
    let prior = OWED.take();
    struct Restore(Option<Vec<OwedCallback>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            if let Some(prior) = self.0.take() {
                OWED.with_borrow_mut(|owed| {
                    let made = std::mem::take(owed);
                    *owed = prior;
                    owed.extend(made);
                });
            }
        }
    }
    let mut restore = Restore(Some(prior));
    let out = f();
    let captured = OWED.take();
    if let Some(prior) = restore.0.take() {
        OWED.with_borrow_mut(|owed| *owed = prior);
    }
    (out, OwedEffects(captured))
}

/// Owe `owner`'s effects on the current thread for as long as it lives.
pub(crate) fn owe_shared<O: Owed + Send + Sync + ?Sized + 'static>(owner: std::sync::Weak<O>) {
    OWED.with_borrow_mut(|owed| {
        owed.push(Box::new(move || {
            owner.upgrade().map(|owner| owner.settle()).is_some()
        }));
    });
}

/// Settle every durable effect this execution thread's live owners owe, in the
/// order they were made; those of owners gone are forgotten.
pub fn settle() {
    let owed = OWED.take();
    let live = owed.into_iter().filter(|settle| settle()).collect::<Vec<_>>();
    OWED.with_borrow_mut(|owed| {
        let made_since = std::mem::take(owed);
        *owed = live;
        owed.extend(made_since);
    });
}

/// Whether an owner's effects are made: by the settle, or else as it drops,
/// once either way.
#[derive(Default)]
pub(crate) struct Once(std::sync::atomic::AtomicBool);

impl Once {
    /// True the first time only.
    pub(crate) fn first(&self) -> bool {
        !self.0.swap(true, std::sync::atomic::Ordering::AcqRel)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};

    use super::*;

    struct FakeOwner {
        once: Once,
        settled: AtomicUsize,
    }

    impl FakeOwner {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                once: Once::default(),
                settled: AtomicUsize::new(0),
            })
        }
    }

    impl Owed for FakeOwner {
        fn settle(&self) {
            if self.once.first() {
                self.settled.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    #[test]
    fn settle_is_isolated_per_execution_and_adopts_worker_captured_effects() {
        let ready = Arc::new(Barrier::new(2));
        let a_done = Arc::new(Barrier::new(2));

        let owner_a = FakeOwner::new();
        let owner_b_direct = FakeOwner::new();
        let owner_b_worker = FakeOwner::new();

        let ready_b = Arc::clone(&ready);
        let a_done_b = Arc::clone(&a_done);
        let b_direct = Arc::clone(&owner_b_direct);
        let b_worker = Arc::clone(&owner_b_worker);

        let thread_b = std::thread::spawn(move || {
            owe_shared(Arc::downgrade(&b_direct));
            // Simulate rank > 0 loaded on a worker thread and carried back.
            let ((), captured) = std::thread::scope(|s| {
                s.spawn(|| {
                    capture(|| {
                        owe_shared(Arc::downgrade(&b_worker));
                    })
                })
                .join()
                .expect("worker thread")
            });
            captured.adopt();

            ready_b.wait();
            // Wait until execution A has stopped and called `settle()`.
            a_done_b.wait();
            assert_eq!(
                b_direct.settled.load(Ordering::Acquire),
                0,
                "stopping execution A must not consume execution B's direct settlement"
            );
            assert_eq!(
                b_worker.settled.load(Ordering::Acquire),
                0,
                "stopping execution A must not consume execution B's worker-adopted settlement"
            );
            settle();
            assert_eq!(b_direct.settled.load(Ordering::Acquire), 1);
            assert_eq!(b_worker.settled.load(Ordering::Acquire), 1);
        });

        owe_shared(Arc::downgrade(&owner_a));
        ready.wait();
        settle();
        assert_eq!(owner_a.settled.load(Ordering::Acquire), 1);
        a_done.wait();

        thread_b.join().expect("thread B");
    }
}
