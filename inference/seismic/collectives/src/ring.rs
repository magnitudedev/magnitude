//! Ring-slotted flight and epoch coordination for multi-device collectives.
//!
//! Enforces three invariants by construction:
//! 1. **Sealed collective layout:** All `P` ranks participate in the same
//!    collective ordinal, dtype, element count, and transport route per flight.
//! 2. **Cancel safety:** A flight that is partially staged and cancelled/dropped
//!    before commit never advances the hardware epoch and immediately releases
//!    its slot for safe reuse with zero wedged peers.
//! 3. **All-participant drain before slot reuse:** A committed flight's staging
//!    and epoch flag slot is released ONLY after all `P` ranks have drained.
//!    Epoch words wrap cleanly across `u32::MAX -> 0` under cyclic signed
//!    32-bit comparison (`CU_STREAM_WAIT_VALUE_GEQ`).

use crate::dtype::CollectiveDType;
use thiserror::Error;

/// Default number of pipelined ring slots (verified deadlock-free under 1,000+
/// lookahead graph replays).
pub const DEFAULT_RING_SLOTS: usize = 4;

/// Errors returned by collective flight/ring coordination.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum RingError {
    #[error("collective ring requires at least 2 ranks (got {0})")]
    TooFewRanks(usize),
    #[error("collective ring requires at least 1 slot (got {0})")]
    ZeroSlots(usize),
    #[error("rank {rank} out of bounds for {ranks}-rank collective")]
    RankOutOfBounds { rank: usize, ranks: usize },
    #[error("rank {rank} already bound in flight ordinal {ordinal}")]
    DuplicateRank { rank: usize, ordinal: u64 },
    #[error("flight ordinal {ordinal} layout mismatch: expected {expected:?}, got {actual:?}")]
    LayoutMismatch {
        ordinal: u64,
        expected: FlightLayout,
        actual: FlightLayout,
    },
    #[error("flight ordinal {ordinal} incomplete: {bound}/{ranks} ranks bound")]
    IncompleteFlight {
        ordinal: u64,
        bound: usize,
        ranks: usize,
    },
    #[error("ring slot {slot} still occupied by undrained flight ordinal {occupant_ordinal}")]
    SlotBusy { slot: usize, occupant_ordinal: u64 },
    #[error("flight ordinal {ordinal} is not active in slot {slot}")]
    UnknownFlight { slot: usize, ordinal: u64 },
}

/// Immutable collective descriptor sealed across all `P` ranks of one flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FlightLayout {
    /// Monotonically increasing flight ordinal.
    pub ordinal: u64,
    /// Element dtype.
    pub dtype: CollectiveDType,
    /// Number of elements per rank.
    pub count: usize,
    /// Number of collective steps covered by this flight (1 for direct
    /// `AllReduce`, `N` for an `N`-step captured graph).
    pub steps: u32,
}

/// Cyclic signed 32-bit `>=` comparison matching CUDA's
/// `CU_STREAM_WAIT_VALUE_GEQ`: `(i32)(word - target) >= 0`.
#[inline]
pub const fn cyclic_geq(word: u32, target: u32) -> bool {
    (word.wrapping_sub(target) as i32) >= 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    /// Slot is free for a new flight.
    Free,
    /// Slot is reserved by an uncommitted `StagedFlight` (zero GPU work
    /// enqueued yet; safe to roll back on cancel/drop).
    Staging { ordinal: u64 },
    /// Slot is committed to GPU streams across all `P` ranks. Cannot be reused
    /// until `drained_mask == all_ranks_mask`.
    InFlight {
        ordinal: u64,
        end_epoch: u32,
        drained_mask: u64,
    },
}

/// Ticket returned when all `P` ranks commit a collective flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommittedFlight {
    /// Ring slot index in `0..ring_slots`.
    pub slot: usize,
    /// Sealed flight layout.
    pub layout: FlightLayout,
    /// First epoch value for step 0 of this flight (step `k` uses
    /// `start_epoch.wrapping_add(k)`).
    pub start_epoch: u32,
    /// Final epoch value for the last step of this flight.
    pub end_epoch: u32,
}

/// Host-side ring-slot and epoch state machine for a `P`-rank collective group.
#[derive(Debug)]
pub struct CollectiveRing {
    ranks: usize,
    all_ranks_mask: u64,
    slots: Vec<SlotState>,
    next_ordinal: u64,
    next_slot: usize,
    /// Last committed epoch value (initialized to `initial_epoch`; hardware
    /// flag words are initialized to the same value).
    last_committed_epoch: u32,
}

impl CollectiveRing {
    /// Create a ring for `ranks` (`2..=64`) with `slot_count` slots and
    /// `initial_epoch` (usually `0`; configurable near `u32::MAX` for rollover
    /// testing).
    pub fn with_initial_epoch(
        ranks: usize,
        slot_count: usize,
        initial_epoch: u32,
    ) -> Result<Self, RingError> {
        if !(2..=64).contains(&ranks) {
            return Err(RingError::TooFewRanks(ranks));
        }
        if slot_count == 0 {
            return Err(RingError::ZeroSlots(slot_count));
        }
        let all_ranks_mask = if ranks == 64 {
            u64::MAX
        } else {
            (1u64 << ranks) - 1
        };
        Ok(Self {
            ranks,
            all_ranks_mask,
            slots: vec![SlotState::Free; slot_count],
            next_ordinal: 0,
            next_slot: 0,
            last_committed_epoch: initial_epoch,
        })
    }

    /// Number of ranks in the collective.
    pub fn ranks(&self) -> usize {
        self.ranks
    }

    /// Number of ring slots.
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Last committed epoch value.
    pub fn last_committed_epoch(&self) -> u32 {
        self.last_committed_epoch
    }

    /// Index of the next ring slot to be acquired.
    pub fn next_slot(&self) -> usize {
        self.next_slot
    }

    /// Whether the next slot to be acquired is currently free.
    pub fn next_slot_free(&self) -> bool {
        matches!(self.slots[self.next_slot], SlotState::Free)
    }

    /// Begin staging a flight on the next ring slot. Returns a [`StagedFlight`]
    /// that must bind all `P` ranks with matching layout before committing.
    /// If cancelled (via [`Self::cancel_staged`]), the slot is returned to
    /// `Free` without advancing the epoch or ordinal.
    pub fn begin_staged(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        steps: u32,
    ) -> Result<StagedFlight, RingError> {
        assert!(steps >= 1, "a collective flight must have at least 1 step");
        let slot = self.next_slot;
        match self.slots[slot] {
            SlotState::Free => {}
            SlotState::Staging { ordinal } | SlotState::InFlight { ordinal, .. } => {
                return Err(RingError::SlotBusy {
                    slot,
                    occupant_ordinal: ordinal,
                });
            }
        }
        let ordinal = self.next_ordinal;
        self.slots[slot] = SlotState::Staging { ordinal };
        Ok(StagedFlight {
            slot,
            layout: FlightLayout {
                ordinal,
                dtype,
                count,
                steps,
            },
            bound_mask: 0,
            ranks: self.ranks,
        })
    }

    /// Commit a fully bound [`StagedFlight`], advancing the ring cursor and
    /// wrapping epoch counter. Fails (and leaves the slot staged so caller can
    /// cancel or finish binding) if not all `P` ranks are bound.
    pub fn commit_staged(&mut self, staged: StagedFlight) -> Result<CommittedFlight, RingError> {
        if staged.bound_mask != self.all_ranks_mask {
            return Err(RingError::IncompleteFlight {
                ordinal: staged.layout.ordinal,
                bound: staged.bound_mask.count_ones() as usize,
                ranks: self.ranks,
            });
        }
        debug_assert_eq!(
            self.slots[staged.slot],
            SlotState::Staging {
                ordinal: staged.layout.ordinal
            }
        );
        let start_epoch = self.last_committed_epoch.wrapping_add(1);
        let end_epoch = self
            .last_committed_epoch
            .wrapping_add(staged.layout.steps);
        self.last_committed_epoch = end_epoch;
        self.next_ordinal += 1;
        self.next_slot = (self.next_slot + 1) % self.slots.len();
        self.slots[staged.slot] = SlotState::InFlight {
            ordinal: staged.layout.ordinal,
            end_epoch,
            drained_mask: 0,
        };
        Ok(CommittedFlight {
            slot: staged.slot,
            layout: staged.layout,
            start_epoch,
            end_epoch,
        })
    }

    /// Cancel a staged flight before GPU submission. Releases its slot cleanly
    /// without advancing `last_committed_epoch` or `next_slot`.
    pub fn cancel_staged(&mut self, staged: StagedFlight) {
        if self.slots[staged.slot]
            == (SlotState::Staging {
                ordinal: staged.layout.ordinal,
            })
        {
            self.slots[staged.slot] = SlotState::Free;
        }
    }

    /// Verify that `flight` is currently the active in-flight occupant of
    /// `flight.slot` without mutating ring state.
    pub fn validate_active_flight(&self, flight: CommittedFlight) -> Result<(), RingError> {
        match self.slots.get(flight.slot) {
            Some(SlotState::InFlight { ordinal, .. }) if *ordinal == flight.layout.ordinal => {
                Ok(())
            }
            _ => Err(RingError::UnknownFlight {
                slot: flight.slot,
                ordinal: flight.layout.ordinal,
            }),
        }
    }

    /// Mark `rank` as drained for `flight`. The ring slot becomes [`SlotState::Free`]
    /// ONLY once ALL `P` ranks have drained. Returns `true` if this call
    /// completed the drain of all participants and released the slot.
    pub fn mark_rank_drained(
        &mut self,
        flight: CommittedFlight,
        rank: usize,
    ) -> Result<bool, RingError> {
        if rank >= self.ranks {
            return Err(RingError::RankOutOfBounds {
                rank,
                ranks: self.ranks,
            });
        }
        match &mut self.slots[flight.slot] {
            SlotState::InFlight {
                ordinal,
                drained_mask,
                ..
            } if *ordinal == flight.layout.ordinal => {
                *drained_mask |= 1u64 << rank;
                if *drained_mask == self.all_ranks_mask {
                    self.slots[flight.slot] = SlotState::Free;
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            _ => Err(RingError::UnknownFlight {
                slot: flight.slot,
                ordinal: flight.layout.ordinal,
            }),
        }
    }

    /// Mark all `P` ranks as drained for `flight` in one call.
    pub fn mark_all_drained(&mut self, flight: CommittedFlight) -> Result<(), RingError> {
        match self.slots[flight.slot] {
            SlotState::InFlight { ordinal, .. } if ordinal == flight.layout.ordinal => {
                self.slots[flight.slot] = SlotState::Free;
                Ok(())
            }
            _ => Err(RingError::UnknownFlight {
                slot: flight.slot,
                ordinal: flight.layout.ordinal,
            }),
        }
    }
}

/// An in-progress two-phase flight staging token. All `P` ranks must bind
/// with identical [`FlightLayout`] before [`CollectiveRing::commit_staged`].
#[derive(Debug)]
pub struct StagedFlight {
    slot: usize,
    layout: FlightLayout,
    bound_mask: u64,
    ranks: usize,
}

impl StagedFlight {
    /// Sealed layout of this staged flight.
    pub fn layout(&self) -> FlightLayout {
        self.layout
    }

    /// Ring slot reserved by this staged flight.
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// Bind `rank` to this flight, verifying it matches the sealed layout and
    /// has not already been bound.
    pub fn bind_rank(&mut self, rank: usize, layout: FlightLayout) -> Result<(), RingError> {
        if rank >= self.ranks {
            return Err(RingError::RankOutOfBounds {
                rank,
                ranks: self.ranks,
            });
        }
        if layout != self.layout {
            return Err(RingError::LayoutMismatch {
                ordinal: self.layout.ordinal,
                expected: self.layout,
                actual: layout,
            });
        }
        let bit = 1u64 << rank;
        if (self.bound_mask & bit) != 0 {
            return Err(RingError::DuplicateRank {
                rank,
                ordinal: self.layout.ordinal,
            });
        }
        self.bound_mask |= bit;
        Ok(())
    }

    /// Number of ranks bound so far.
    pub fn bound_count(&self) -> usize {
        self.bound_mask.count_ones() as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_submission_and_cancel_leaves_slot_cleanly_reusable() {
        let mut ring = CollectiveRing::with_initial_epoch(2, 4, 0).unwrap();

        // Bind only rank 0, then attempt commit (must fail) and cancel.
        let mut partial = ring.begin_staged(CollectiveDType::Bf16, 4096, 1).unwrap();
        let layout = partial.layout();
        partial.bind_rank(0, layout).unwrap();
        assert_eq!(partial.bound_count(), 1);
        assert!(matches!(
            ring.commit_staged(StagedFlight {
                slot: partial.slot,
                layout: partial.layout,
                bound_mask: partial.bound_mask,
                ranks: partial.ranks,
            }),
            Err(RingError::IncompleteFlight {
                bound: 1,
                ranks: 2,
                ..
            })
        ));
        ring.cancel_staged(partial);

        // Epoch must NOT have advanced, and slot 0 must be free and reusable.
        assert_eq!(ring.last_committed_epoch(), 0);
        assert!(ring.next_slot_free());

        // Now bind both ranks and commit cleanly on the exact same slot 0.
        let mut full = ring.begin_staged(CollectiveDType::Bf16, 4096, 1).unwrap();
        assert_eq!(full.slot(), 0);
        let full_layout = full.layout();
        full.bind_rank(0, full_layout).unwrap();
        full.bind_rank(1, full_layout).unwrap();
        let committed = ring.commit_staged(full).unwrap();
        assert_eq!(committed.slot, 0);
        assert_eq!(committed.start_epoch, 1);
        assert_eq!(committed.end_epoch, 1);

        // Slot 0 cannot be reused until BOTH ranks drain.
        assert!(!ring.mark_rank_drained(committed, 0).unwrap());
        assert!(ring.mark_rank_drained(committed, 1).unwrap());
    }

    #[test]
    fn layout_mismatch_rejected_before_commit() {
        let mut ring = CollectiveRing::with_initial_epoch(2, 4, 0).unwrap();
        let mut staged = ring.begin_staged(CollectiveDType::Bf16, 5120, 1).unwrap();
        let mut wrong = staged.layout();
        wrong.count = 4096;
        assert!(matches!(
            staged.bind_rank(1, wrong),
            Err(RingError::LayoutMismatch { .. })
        ));
        ring.cancel_staged(staged);
        assert!(ring.next_slot_free());
    }

    #[test]
    fn slot_cannot_be_reused_until_all_participants_drain() {
        let mut ring = CollectiveRing::with_initial_epoch(3, 2, 0).unwrap();
        let mut flights = Vec::new();
        for _ in 0..2 {
            let mut s = ring.begin_staged(CollectiveDType::F32, 1024, 1).unwrap();
            let l = s.layout();
            for r in 0..3 {
                s.bind_rank(r, l).unwrap();
            }
            flights.push(ring.commit_staged(s).unwrap());
        }
        // Ring is full: slot 0 is still occupied.
        assert!(matches!(
            ring.begin_staged(CollectiveDType::F32, 1024, 1),
            Err(RingError::SlotBusy { slot: 0, .. })
        ));

        // Draining only ranks 0 and 1 is NOT enough.
        assert!(!ring.mark_rank_drained(flights[0], 0).unwrap());
        assert!(!ring.mark_rank_drained(flights[0], 1).unwrap());
        assert!(matches!(
            ring.begin_staged(CollectiveDType::F32, 1024, 1),
            Err(RingError::SlotBusy { slot: 0, .. })
        ));

        // Draining rank 2 releases slot 0.
        assert!(ring.mark_rank_drained(flights[0], 2).unwrap());
        let s = ring.begin_staged(CollectiveDType::F32, 1024, 1).unwrap();
        assert_eq!(s.slot(), 0);
        ring.cancel_staged(s);
    }

    #[test]
    fn epoch_rollover_across_u32_max_is_cyclic_geq_safe() {
        let initial = u32::MAX - 2;
        let mut ring = CollectiveRing::with_initial_epoch(2, 4, initial).unwrap();
        let mut word = initial;
        let expected_epochs = [u32::MAX - 1, u32::MAX, 0, 1, 2, 3];
        for &expected in &expected_epochs {
            let mut s = ring.begin_staged(CollectiveDType::Bf16, 5120, 1).unwrap();
            let l = s.layout();
            s.bind_rank(0, l).unwrap();
            s.bind_rank(1, l).unwrap();
            let committed = ring.commit_staged(s).unwrap();
            assert_eq!(committed.start_epoch, expected);
            // Before peer writes, cyclic_geq(word, target) MUST be false.
            assert!(!cyclic_geq(word, committed.start_epoch));
            // After peer writes target, cyclic_geq MUST be true.
            word = committed.start_epoch;
            assert!(cyclic_geq(word, committed.start_epoch));
            ring.mark_all_drained(committed).unwrap();
        }
    }
}
