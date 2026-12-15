//! Host-written device resources reused across work in flight: a ring with
//! one entry for each use the submitter can have in flight at once.
//!
//! An entry's turn comes again only after the ring's capacity of later uses,
//! and the capacity is what the submitter can have in flight, so the work
//! that last used it has completed by then. Reuse is guarded by that work's
//! completion alone: an entry whose work has not completed when its turn
//! comes is an invariant violation, and the ring panics rather than wait.

use std::collections::VecDeque;

/// Device work whose completion releases a ring entry it used.
pub trait FlightCompletion {
    type Error;
    /// Whether the work has completed, without waiting.
    fn is_complete(&self) -> Result<bool, Self::Error>;
    /// The completed work's outcome. Called only once it is complete, so it
    /// does not wait.
    fn finish(self) -> Result<(), Self::Error>;
}

impl FlightCompletion for crate::FillCompletion {
    type Error = crate::CallError;

    fn is_complete(&self) -> Result<bool, Self::Error> {
        crate::FillCompletion::is_complete(self)
    }

    fn finish(self) -> Result<(), Self::Error> {
        self.wait()
    }
}

impl FlightCompletion for crate::kernel::PendingDispatch {
    type Error = crate::kernel::DispatchError;

    fn is_complete(&self) -> Result<bool, Self::Error> {
        self.is_completed()
    }

    fn finish(self) -> Result<(), Self::Error> {
        self.wait()
    }
}

struct Entry<T, C> {
    value: T,
    /// The work that last used it, until its next use observes it.
    last: Option<C>,
}

impl<T, C: FlightCompletion> Entry<T, C> {
    fn complete(&self) -> Result<bool, C::Error> {
        self.last
            .as_ref()
            .map_or(Ok(true), FlightCompletion::is_complete)
    }

    /// Shrinking has no error return. Keep storage pinned on a failed poll
    /// and let the next fallible operation report it.
    fn releasable(&self, pending_error: &mut Option<C::Error>) -> bool {
        self.complete().unwrap_or_else(|error| {
            pending_error.get_or_insert(error);
            false
        })
    }
}

/// A ring of `T` reused in turn, each entry only once the work that last
/// used it has completed.
pub struct FlightRing<T, C: FlightCompletion> {
    /// In turn: the front is the least recently used.
    entries: VecDeque<Entry<T, C>>,
    /// Entries a shrink released while their work was in flight, kept until
    /// it completes so nothing the device reads is freed.
    retiring: Vec<Entry<T, C>>,
    /// First completion error observed while shrinking or retiring entries,
    /// surfaced on the next [`Self::retire`] or [`Self::next`].
    pending_error: Option<C::Error>,
}

impl<T, C: FlightCompletion> Default for FlightRing<T, C> {
    fn default() -> Self {
        Self {
            entries: VecDeque::new(),
            retiring: Vec::new(),
            pending_error: None,
        }
    }
}

impl<T, C: FlightCompletion> FlightRing<T, C> {
    /// Entries in turn.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Hold `entries` entries, each new one made by `make`. A shrink releases
    /// the least recently used; one whose work is in flight retires once it
    /// completes. Completed entries dropped during the shrink observe their
    /// completion via [`FlightCompletion::finish`], recording any error to be
    /// surfaced by [`Self::retire`] or [`Self::next`]. On a `make` failure the
    /// entries made before it are held.
    pub fn resize<E>(
        &mut self,
        entries: usize,
        mut make: impl FnMut() -> Result<T, E>,
    ) -> Result<(), E> {
        self.shrink_where(entries, |_| true);
        while self.entries.len() < entries {
            self.entries.push_back(Entry {
                value: make()?,
                last: None,
            });
        }
        Ok(())
    }

    /// Shrink the ring to at most `target` entries, preferring to detach
    /// entries for which `release_first` returns `true` (least recently used
    /// first) before falling back to the front of the ring. Completed
    /// retiring and detached entries are observed and returned without
    /// dropping them (so a caller can free pinned host/device backing
    /// off-thread); entries whose work is still in flight move to `retiring`
    /// and retire once their work completes.
    pub fn shrink_take_where(
        &mut self,
        target: usize,
        mut release_first: impl FnMut(&T) -> bool,
    ) -> Vec<T> {
        let mut taken = Vec::new();
        let mut i = 0;
        while i < self.retiring.len() {
            if self.retiring[i].releasable(&mut self.pending_error) {
                let completed = self.retiring.swap_remove(i);
                taken.push(self.finish_and_take(completed));
            } else {
                i += 1;
            }
        }
        while self.entries.len() > target {
            let index = self
                .entries
                .iter()
                .position(|entry| release_first(&entry.value))
                .unwrap_or(0);
            let released = self
                .entries
                .remove(index)
                .expect("a ring longer than its target has an entry");
            if released.releasable(&mut self.pending_error) {
                taken.push(self.finish_and_take(released));
            } else {
                self.retiring.push(released);
            }
        }
        taken
    }

    /// Shrink the ring to at most `target` entries, preferring to release
    /// entries for which `release_first` returns `true` (least recently used
    /// first) before falling back to the front of the ring. Entries whose work
    /// is still in flight retire once it completes.
    pub fn shrink_where(&mut self, target: usize, release_first: impl FnMut(&T) -> bool) {
        drop(self.shrink_take_where(target, release_first));
    }

    /// The next entry in turn, the work that last used it observed: its
    /// outcome is returned before the entry is.
    ///
    /// # Panics
    /// The ring is empty, or the entry's work has not completed: more uses
    /// are in flight than the capacity the ring was sized for.
    pub fn next(&mut self) -> Result<FlightUse<'_, T, C>, C::Error> {
        self.retire()?;
        let entry = self
            .entries
            .front()
            .expect("FlightRing::next precondition: the ring holds an entry");
        assert!(
            entry.complete()?,
            "a flight ring's entry is reused while the work that last used it is in flight: \
             more uses are in flight than the {} its capacity holds",
            self.entries.len() + 1
        );
        let mut entry = self
            .entries
            .pop_front()
            .expect("the completed entry is at the front");
        let observed = entry.last.take().map_or(Ok(()), FlightCompletion::finish);
        // The entry stays in turn whatever its last work's outcome.
        let entry = FlightUse {
            ring: self,
            entry: Some(entry),
        };
        observed.map(|()| entry)
    }

    /// Every entry held, in turn and retiring.
    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.entries
            .iter()
            .chain(&self.retiring)
            .map(|entry| &entry.value)
    }

    /// Observe and drop retiring entries whose work has completed, returning
    /// the first completion error recorded by retiring or shrinking entries.
    pub fn retire(&mut self) -> Result<(), C::Error> {
        self.retire_completed();
        match self.pending_error.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn finish_and_take(&mut self, mut entry: Entry<T, C>) -> T {
        if let Some(last) = entry.last.take() {
            if let Err(error) = last.finish() {
                self.pending_error.get_or_insert(error);
            }
        }
        entry.value
    }

    fn record_completion(&mut self, entry: Entry<T, C>) {
        drop(self.finish_and_take(entry));
    }

    fn retire_completed(&mut self) {
        let mut i = 0;
        while i < self.retiring.len() {
            if self.retiring[i].releasable(&mut self.pending_error) {
                let completed = self.retiring.swap_remove(i);
                self.record_completion(completed);
            } else {
                i += 1;
            }
        }
    }
}

/// One use of a ring entry. Its work's completion, once submitted, guards
/// the entry's next use ([`Self::submitted`]); a use dropped unsubmitted
/// returns the entry with nothing in flight.
pub struct FlightUse<'a, T, C: FlightCompletion> {
    ring: &'a mut FlightRing<T, C>,
    entry: Option<Entry<T, C>>,
}

impl<T, C: FlightCompletion> FlightUse<'_, T, C> {
    pub fn value(&mut self) -> &mut T {
        &mut self
            .entry
            .as_mut()
            .expect("a live use holds its entry")
            .value
    }

    /// The work that uses the entry was submitted: its completion guards
    /// the entry's next use.
    pub fn submitted(mut self, completion: C) {
        self.entry
            .as_mut()
            .expect("a live use holds its entry")
            .last = Some(completion);
    }
}

impl<T, C: FlightCompletion> Drop for FlightUse<'_, T, C> {
    fn drop(&mut self) {
        if let Some(entry) = self.entry.take() {
            self.ring.entries.push_back(entry);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    /// Work that completes when its flag is set.
    struct Work(Rc<Cell<bool>>);

    impl FlightCompletion for Work {
        type Error = ();
        fn is_complete(&self) -> Result<bool, Self::Error> {
            Ok(self.0.get())
        }
        fn finish(self) -> Result<(), ()> {
            Ok(())
        }
    }

    fn ring(entries: usize) -> FlightRing<usize, Work> {
        let mut ring = FlightRing::default();
        let mut made = 0;
        ring.resize::<()>(entries, || {
            made += 1;
            Ok(made - 1)
        })
        .unwrap();
        ring
    }

    /// At depths 1, 2 and 3, with that many uses in flight, every entry is
    /// used once before any is used again, and each is reused only after
    /// its work completed.
    #[test]
    fn an_entry_is_reused_only_after_its_work_completed() {
        for depth in 1..=3 {
            let mut ring = ring(depth);
            let mut flying: VecDeque<(usize, Rc<Cell<bool>>)> = VecDeque::new();
            for step in 0..4 * depth {
                if flying.len() == depth {
                    let (_, done) = flying.pop_front().unwrap();
                    done.set(true);
                }
                let mut entry = ring.next().unwrap();
                let value = *entry.value();
                assert_eq!(
                    value,
                    step % depth,
                    "depth {depth}: entries are used in turn"
                );
                assert!(
                    flying.iter().all(|(used, _)| *used != value),
                    "depth {depth}: an entry in flight is never reused"
                );
                let done = Rc::new(Cell::new(false));
                entry.submitted(Work(done.clone()));
                flying.push_back((value, done));
            }
        }
    }

    /// One use beyond the capacity in flight is refused.
    #[test]
    #[should_panic(expected = "reused while the work that last used it is in flight")]
    fn a_use_beyond_the_capacity_panics() {
        let mut ring = ring(2);
        for _ in 0..3 {
            ring.next()
                .unwrap()
                .submitted(Work(Rc::new(Cell::new(false))));
        }
    }

    /// A shrink keeps an entry in flight until its work completes; a use
    /// dropped unsubmitted returns its entry with nothing in flight.
    #[test]
    fn a_shrink_retires_entries_in_flight() {
        let mut ring = ring(2);
        let done = Rc::new(Cell::new(false));
        ring.next().unwrap().submitted(Work(done.clone()));
        drop(ring.next().unwrap());
        ring.resize::<()>(1, || unreachable!()).unwrap();
        assert_eq!((ring.len(), ring.retiring.len()), (1, 1));
        done.set(true);
        ring.resize::<()>(1, || unreachable!()).unwrap();
        assert!(ring.retiring.is_empty());
        assert_eq!(*ring.next().unwrap().value(), 1);
    }

    #[test]
    fn failed_poll_retains_the_entry_until_completion_is_known() {
        struct Poll(Rc<Cell<Result<bool, &'static str>>>);
        impl FlightCompletion for Poll {
            type Error = &'static str;
            fn is_complete(&self) -> Result<bool, Self::Error> {
                self.0.get()
            }
            fn finish(self) -> Result<(), Self::Error> {
                assert_eq!(self.0.get(), Ok(true));
                Ok(())
            }
        }
        let state = Rc::new(Cell::new(Err("device poll")));
        let mut ring = FlightRing::<u32, Poll>::default();
        ring.resize::<()>(1, || Ok(17)).unwrap();
        ring.next().unwrap().submitted(Poll(state.clone()));
        assert!(matches!(ring.next(), Err("device poll")));
        assert_eq!(ring.len(), 1);
        assert!(ring.shrink_take_where(0, |_| true).is_empty());
        assert_eq!(ring.retire(), Err("device poll"));
        state.set(Ok(true));
        assert_eq!(ring.shrink_take_where(0, |_| true), vec![17]);
    }

    struct FailingWork {
        done: Rc<Cell<bool>>,
        error: &'static str,
    }

    impl FlightCompletion for FailingWork {
        type Error = &'static str;
        fn is_complete(&self) -> Result<bool, Self::Error> {
            Ok(self.done.get())
        }
        fn finish(self) -> Result<(), &'static str> {
            Err(self.error)
        }
    }

    #[test]
    fn shrink_and_retire_surface_completion_errors() {
        let mut ring = FlightRing::<usize, FailingWork>::default();
        let mut made = 0;
        ring.resize::<()>(2, || {
            made += 1;
            Ok(made - 1)
        })
        .unwrap();

        // Already-completed failing entry dropped during shrink surfaces its error.
        let done_now = Rc::new(Cell::new(true));
        ring.next().unwrap().submitted(FailingWork {
            done: done_now,
            error: "shrunk fault",
        });
        drop(ring.next().unwrap());
        ring.resize::<()>(1, || unreachable!()).unwrap();
        assert_eq!(ring.retire(), Err("shrunk fault"));

        // In-flight failing entry retired later surfaces its error on next()/retire().
        ring.resize::<()>(2, || Ok(2)).unwrap();
        let done_later = Rc::new(Cell::new(false));
        ring.next().unwrap().submitted(FailingWork {
            done: done_later.clone(),
            error: "retired fault",
        });
        drop(ring.next().unwrap());
        ring.resize::<()>(1, || unreachable!()).unwrap();
        assert_eq!(ring.retiring.len(), 1);
        done_later.set(true);
        assert_eq!(ring.next().err(), Some("retired fault"));
        assert!(ring.retiring.is_empty());
    }

    #[test]
    fn shrink_where_releases_matching_entries_first_after_rotation() {
        let mut ring = FlightRing::<(usize, bool), Work>::default();
        // Two floor entries (true), then two class entries (false).
        ring.resize::<()>(2, || Ok((0, true))).unwrap();
        let mut id = 1;
        ring.resize::<()>(4, || {
            let cur = id;
            id += 1;
            Ok((cur, false))
        })
        .unwrap();
        // Rotate the ring so a class entry is at the back and floor entries
        // are at the front (the exact order `resize()` would have dropped!).
        for _ in 0..3 {
            let _ = ring.next().unwrap();
        }
        ring.shrink_where(2, |(_, floor)| !floor);
        assert_eq!(ring.len(), 2);
        assert!(
            ring.values().all(|(_, floor)| *floor),
            "only floor entries remain"
        );
    }

    #[test]
    fn shrink_take_where_preserves_floor_across_8_to_smaller_to_1_to_8_with_inflight_class() {
        let mut ring = FlightRing::<(usize, bool), Work>::default();
        // Start at 1 permanent floor entry (id=0, floor=true), then grow to 8.
        ring.resize::<()>(1, || Ok((0, true))).unwrap();
        let mut next_id = 1usize;
        ring.resize::<()>(8, || {
            let id = next_id;
            next_id += 1;
            Ok((id, false))
        })
        .unwrap();
        assert_eq!(ring.len(), 8);

        // Rotate so floor entry (0) sits near the front and mark one class entry in flight.
        let _ = ring.next().unwrap(); // pops 0 (floor), pushes to back
        let inflight_done = Rc::new(Cell::new(false));
        let inflight_id = {
            let mut slot = ring.next().unwrap(); // class entry 1
            let id = slot.value().0;
            assert!(!slot.value().1, "must be a class entry");
            slot.submitted(Work(inflight_done.clone()));
            id
        };
        // Rotate remaining class entries so floor (0) is right at the front of the ring.
        for _ in 0..6 {
            let _ = ring.next().unwrap();
        }
        assert_eq!(
            ring.values().next().copied(),
            Some((0, true)),
            "floor sits at front before shrink"
        );

        // 8 -> 4 (smaller class): the in-flight class entry (1) moves to `retiring`
        // (never returned early, never displaces floor), while 3 completed class
        // entries are detached and floor (0) stays intact.
        let detached_4 = ring.shrink_take_where(4, |(_, floor)| !floor);
        assert_eq!(
            detached_4.len(),
            3,
            "3 completed class entries detached; 1 still in flight"
        );
        assert!(
            detached_4.iter().all(|(_, floor)| !floor),
            "only class entries detached"
        );
        assert_eq!(ring.len(), 4);
        assert_eq!(
            ring.retiring.len(),
            1,
            "in-flight class entry waits in retiring"
        );
        assert_eq!(ring.retiring[0].value, (inflight_id, false));
        assert!(
            ring.values().any(|&(id, floor)| id == 0 && floor),
            "floor survived 8->4"
        );

        // 4 -> 1 (floor release): detaches the remaining 3 completed class entries;
        // floor (0) remains the sole active entry while the in-flight class entry
        // continues waiting in `retiring`.
        let detached_1 = ring.shrink_take_where(1, |(_, floor)| !floor);
        assert_eq!(detached_1.len(), 3);
        assert!(detached_1.iter().all(|(_, floor)| !floor));
        assert_eq!(ring.len(), 1, "active ring holds only floor entry");
        assert_eq!(
            ring.entries[0].value,
            (0, true),
            "floor identity preserved at 1"
        );
        assert_eq!(
            ring.retiring.len(),
            1,
            "in-flight class entry still waits in retiring"
        );
        assert_eq!(ring.retiring[0].value, (inflight_id, false));

        // 1 -> 8 (regrow while retiring class entry is still in flight, then complete it).
        ring.resize::<()>(8, || {
            let id = next_id;
            next_id += 1;
            Ok((id, false))
        })
        .unwrap();
        assert_eq!(ring.len(), 8);
        assert_eq!(ring.values().filter(|(_, floor)| *floor).count(), 1);
        assert_eq!(ring.retiring.len(), 1);

        // Once the in-flight class entry finishes, the next shrink/retire drains it cleanly.
        inflight_done.set(true);
        let drained = ring.shrink_take_where(8, |(_, floor)| !floor);
        assert_eq!(drained, vec![(inflight_id, false)]);
        assert!(ring.retiring.is_empty());
        assert!(ring.values().any(|&(id, floor)| id == 0 && floor));
    }
}
