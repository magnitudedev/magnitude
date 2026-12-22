//! A request's state as it is written: reserved as it opens for the rows it
//! is about to write, and extended ahead of its steps at their boundaries,
//! so no row of it ever waits on memory mid-launch.

use super::admission::Short;
use super::changes::Claiming;
use super::claims::Claim;
use super::view::Ledger;
use super::vocabulary::{CommittedKind, Need, Value, size};
use crate::operation::RequestId;

/// A request's state, `rows` rows of it ([`Need::Request`]): reserved as it
/// opens ([`Ledger::reserve`]) and extended ahead of its steps
/// ([`Ledger::extend`]). Its rows draw within it and cannot fail. Dropped,
/// what it drew of the load's request slot goes back to the slot and the
/// rest is free.
#[must_use]
pub struct Reservation {
    claim: Claim,
    rows: u64,
    through: u64,
}

impl Ledger {
    /// Reserve `rows` rows of `sequence`'s state as it opens, in
    /// `claiming`, a change's claim phase: what the slot
    /// holds first, then free room beside the guarantee, within the
    /// boundary, the cache worth nothing yielding to it (`State::draw`).
    /// The bank and retained prefixes give it room only through a relief
    /// plan. Short, nothing is held, and the open waits for the next
    /// reading.
    ///
    /// # Panics
    /// Where `slot` is not this store's request slot.
    pub fn reserve(&self, claiming: &Claiming, slot: &Claim, sequence: RequestId, rows: u64) -> Result<Reservation, Short> {
        self.reserve_resuming(claiming, slot, sequence, rows, (0, 0))
    }

    /// Like [`Self::reserve`], crediting `prefix_transfer` (`(history, recurrent)`
    /// bytes of already-resident `CacheKind::Prefix` slabs in the request's
    /// state pools that transfer in place to this reservation within the same
    /// open change) so resuming a cached prefix never double-counts `0..position`
    /// slabs against free room.
    pub fn reserve_resuming(
        &self,
        claiming: &Claiming,
        slot: &Claim,
        sequence: RequestId,
        rows: u64,
        prefix_transfer: (u64, u64),
    ) -> Result<Reservation, Short> {
        claiming.of_scope(&self.store.changes);
        self.check_slot(slot);
        let kind = CommittedKind::Request(sequence);
        let bytes = size(&self.shape, &Need::Request { sequence, rows });
        let recurrent = self.shape.separate_recurrent_state_bytes(rows).min(bytes);
        let id = self.reclaim_and_draw(slot.id(), None, kind, bytes, recurrent, prefix_transfer)?;
        Ok(Reservation { claim: Claim::held(self.clone(), id, kind), rows, through: 0 })
    }

    /// Net device-ledger bytes beyond `slot` that [`Self::extend`] will need
    /// to reach `rows` from `reservation` (`0` when `rows <= reservation.rows`
    /// or `slot` already covers the delta).
    pub(crate) fn extend_demand_bytes(&self, slot: &Claim, reservation: &Reservation, rows: u64) -> u64 {
        if rows <= reservation.rows {
            return 0;
        }
        let CommittedKind::Request(sequence) = reservation.claim.kind() else {
            unreachable!("a reservation holds a request's state")
        };
        let bytes = size(&self.shape, &Need::Request { sequence, rows });
        let more = bytes.saturating_sub(reservation.bytes());
        more.saturating_sub(slot.bytes())
    }

    /// Extend `reservation` to `rows` rows, ahead of the rows its next step
    /// writes, in `claiming`, as [`Self::reserve`] takes room. Short, it holds what it
    /// held, and the step is relieved or waits.
    ///
    /// # Panics
    /// Where `slot` is not this store's request slot, or `rows` holds no
    /// more than the reservation does.
    pub fn extend(&self, claiming: &Claiming, slot: &Claim, reservation: &mut Reservation, rows: u64) -> Result<(), Short> {
        claiming.of_scope(&self.store.changes);
        self.check_slot(slot);
        assert!(rows > reservation.rows, "invariant violated: a reservation of {} rows extends to {rows}", reservation.rows);
        let CommittedKind::Request(sequence) = reservation.claim.kind() else {
            unreachable!("a reservation holds a request's state")
        };
        let bytes = size(&self.shape, &Need::Request { sequence, rows });
        let recurrent = self.shape.separate_recurrent_state_bytes(rows).min(bytes);
        let more = bytes.checked_sub(reservation.bytes()).expect("invariant violated: a request's state shrinks as its rows grow");
        let more_rec = recurrent
            .checked_sub(reservation.recurrent_bytes())
            .expect("invariant violated: a request's recurrent state shrinks as its rows grow");
        self.reclaim_and_draw(slot.id(), Some(reservation.claim.id()), reservation.claim.kind(), more, more_rec, (0, 0))?;
        reservation.rows = rows;
        Ok(())
    }

    fn check_slot(&self, slot: &Claim) {
        assert!(
            slot.kind() == CommittedKind::RequestSlot && std::sync::Arc::ptr_eq(&slot.ledger().store, &self.store),
            "invariant violated: a reservation draws on a {:?} claim of another store",
            slot.kind()
        );
    }
}

impl Reservation {
    /// The rows it holds.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// The rows its request has written through.
    pub fn through(&self) -> u64 {
        self.through
    }

    pub fn bytes(&self) -> u64 {
        self.claim.bytes()
    }

    /// Bytes of this reservation accounted to [`PoolClass::HistoryState`].
    pub fn history_bytes(&self) -> u64 {
        self.claim.history_bytes()
    }

    /// Bytes of this reservation accounted to [`PoolClass::RecurrentState`].
    pub fn recurrent_bytes(&self) -> u64 {
        self.claim.recurrent_bytes()
    }

    /// Its request writes rows through `through`, all within the rows it
    /// holds. A row past them is an invariant violation: each step's rows
    /// are reserved before it is admitted ([`Ledger::extend`]).
    pub fn grow(&mut self, through: u64) {
        assert!(
            through <= self.rows,
            "invariant violated: a request writes through row {through}, past the {} rows it reserved",
            self.rows
        );
        self.through = self.through.max(through);
    }

    /// What the request's state is worth per byte, as its holder measures
    /// it (the seconds its replay costs per byte held): a shortage's relief
    /// preempts the lowest first.
    pub fn value(&self, value: Value) {
        let mut state = self.claim.ledger().state();
        let entry = state.entry(self.claim.id());
        if entry.value != value {
            entry.value = value;
            state.holdings += 1;
        }
    }
}
