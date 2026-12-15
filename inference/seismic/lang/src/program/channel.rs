//! Seismic checked 64-bit atomic channel ABI and reincarnation-safe keys.
//!
//! Owned once in `seismic_lang::program::channel` and re-exported by `seismic-runtime`
//! and `seismic` so PTX, MSL, SPIR-V, CPU, and Host Rust share one bit-exact layout.

use serde::{Deserialize, Serialize};

pub const CHANNEL_ABI_VERSION: u32 = 3;

/// Byte size of one atomic record header word (`u64`).
pub const CHANNEL_HEADER_BYTES: u32 = 8;

/// Minimum stride and origin alignment of record headers (64 B cacheline) so independent
/// `(ring_instance_id, physical_record, epoch)` lanes never false-share on a shared `&Ring`.
pub const CHANNEL_HEADER_ALIGN_BYTES: u32 = 64;

/// 3-bit record state stored in bits `48..=50` of the atomic 64-bit header word.
/// Explicitly separates `TimedOut` / `Cancelled` from `ProducerRetired`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChannelRecordState {
    Free = 0,
    InFlight = 1,
    Ready = 2,
    ProducerRetired = 3,
    TimedOut = 4,
    Cancelled = 5,
    Faulted = 6,
}

/// Nonblocking status returned by `RingPeek(slot, lane, epoch)`.
/// Matches `routed_scratch_grids` cleanly and grants ZERO payload read/write rights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PeekStatus {
    /// Record has not yet been answered for the requested `(record, epoch)`.
    Pending,
    /// Producer has answered: `staged` prefix items are monotonically visible (`0..=2047`),
    /// and `followed` is read from the independent `FOLLOWED_BIT` (bit 62) — NEVER derived from
    /// `COMPLETE_BIT` (bit 63), so a completed final window has `complete = true, followed = false`
    /// while a non-final window has `followed = true` under the same epoch.
    Answered { staged: u16, followed: bool },
    /// Record timed out, was cancelled, or faulted.
    Failed,
}

/// Scalar representation used by a checked match on a nonblocking peek.
/// Payload bits are present only for an answered record.
impl PeekStatus {
    pub const TAG_MASK: u64 = 0b11;
    pub const PENDING: u64 = 0;
    pub const ANSWERED: u64 = 1;
    pub const FAILED: u64 = 2;
    pub const FOLLOWED_SHIFT: u32 = 2;
    pub const STAGED_SHIFT: u32 = 16;

    pub const fn encode(self) -> u64 {
        match self {
            Self::Pending => Self::PENDING,
            Self::Failed => Self::FAILED,
            Self::Answered { staged, followed } => Self::ANSWERED
                | ((followed as u64) << Self::FOLLOWED_SHIFT)
                | ((staged as u64) << Self::STAGED_SHIFT),
        }
    }

    pub fn decode(word: u64) -> Self {
        match word & Self::TAG_MASK {
            Self::PENDING => Self::Pending,
            Self::ANSWERED => Self::Answered {
                followed: (word >> Self::FOLLOWED_SHIFT) & 1 != 0,
                staged: (word >> Self::STAGED_SHIFT) as u16,
            },
            Self::FAILED => Self::Failed,
            other => panic!("invalid encoded PeekStatus tag {other}"),
        }
    }
}

/// Reincarnation-safe multi-lane record address: qualifies `(physical_record, epoch)` with
/// `ring_instance_id` so epochs can NEVER alias across ring drain/reincarnation or distinct rings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ChannelRecordKey {
    pub ring_instance_id: u64,
    pub physical_record: u32,
    /// Checked: `1 ..= ChannelHeaderWord::MAX_EPOCH` (`0` reserved for `Free`).
    pub epoch: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChannelPackError {
    /// `epoch == 0` for a non-`Free` state, or `epoch > MAX_EPOCH` (must drain & reincarnate ring).
    EpochOutOfRange { epoch: u64 },
    /// `ready_items > MAX_READY_ITEMS` (2047); never silently truncated or aliased.
    ReadyItemsOutOfRange { ready_items: u16 },
    /// `Free` state must have `epoch == 0`, `ready_items == 0`, `followed == false`, `complete == false`.
    InvalidFreeHeader,
}

/// Checked, bit-exact 64-bit atomic header word layout (shared by PTX, MSL, SPIR-V, CPU, Host Rust):
///
/// ```text
///  63   62   61         51 50    48 47                                           0
/// +----+----+-------------+--------+----------------------------------------------+
/// | C  | F  | ready_items | state  |                   epoch                      |
/// |(1b)|(1b)|  (11 bits)  | (3 b)  |                 (48 bits)                    |
/// +----+----+-------------+--------+----------------------------------------------+
/// ```
///
/// **Zero-aliasing invariants:**
/// - `epoch` (48 bits, `0..=47`): `0` is reserved EXCLUSIVELY for `Free`; live epochs are `1 ..= (1 << 48) - 1`.
///   `try_pack` rejects `epoch == 0` (on non-`Free`) and `epoch > MAX_EPOCH` (no wrap-around aliasing
///   of `0` with `2^48`). On exhaustion, the ring drains all active leases and reincarnates with a
///   fresh `ring_instance_id` starting at `epoch = 1`.
/// - `state` (3 bits, `48..=50`): `ChannelRecordState` (`0..=6`).
/// - `ready_items` (11 bits, `51..=61`): exact monotonically non-decreasing prefix count `0 ..= 2047`
///   (`MAX_READY_ITEMS = 0x07FF`). Separate from both `followed` and `complete` so counts never alias flags.
/// - `followed` (`F`, bit 62): independent continuation bit (`true` for non-final windows, `false` for
///   a completed final window under the same epoch). Never derived from `complete`.
/// - `complete` (`C`, bit 63): published with `Release` ordering only after all staged items are visible;
///   consumers observe prefix via `Acquire` load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChannelHeaderWord(pub u64);

impl ChannelHeaderWord {
    pub const MAX_EPOCH: u64 = (1u64 << 48) - 1;
    pub const STATE_SHIFT: u32 = 48;
    pub const STATE_MASK: u64 = 0x7;
    pub const READY_ITEMS_SHIFT: u32 = 51;
    pub const READY_ITEMS_MASK: u64 = 0x07FF;
    pub const MAX_READY_ITEMS: u16 = 0x07FF; // 2047
    pub const FOLLOWED_BIT: u64 = 1u64 << 62;
    pub const COMPLETE_BIT: u64 = 1u64 << 63;

    /// Classify one acquire observation. Never mask an invalid requested epoch
    /// into a live one. A continuation alone can answer an empty window.
    pub const fn peek(self, expected_epoch: u64) -> PeekStatus {
        if self.epoch() != expected_epoch {
            return PeekStatus::Pending;
        }
        match self.state() {
            Some(ChannelRecordState::InFlight) => {
                let staged = self.ready_items();
                let followed = self.is_followed();
                if staged > 0 || followed {
                    PeekStatus::Answered { staged, followed }
                } else {
                    PeekStatus::Pending
                }
            }
            Some(ChannelRecordState::Ready | ChannelRecordState::ProducerRetired) => {
                PeekStatus::Answered {
                    staged: self.ready_items(),
                    followed: self.is_followed(),
                }
            }
            Some(
                ChannelRecordState::TimedOut
                | ChannelRecordState::Cancelled
                | ChannelRecordState::Faulted,
            ) => PeekStatus::Failed,
            Some(ChannelRecordState::Free) | None => PeekStatus::Pending,
        }
    }

    /// Two-bit match tags, indexed by state. Generating the device selection
    /// table here keeps the host and every emitter on the same state machine.
    pub const fn peek_tags(has_prefix_or_continuation: bool) -> u64 {
        let mut tags = 0;
        let mut state = 0;
        while state <= Self::STATE_MASK {
            let word = Self(1 | (state << Self::STATE_SHIFT)
                | ((has_prefix_or_continuation as u64) << Self::READY_ITEMS_SHIFT));
            tags |= (word.peek(1).encode() & PeekStatus::TAG_MASK) << (state * 2);
            state += 1;
        }
        tags
    }

    /// Checked header encoder — never silently masks or aliases out-of-range epochs or item counts.
    #[inline]
    pub const fn try_pack(
        epoch: u64,
        state: ChannelRecordState,
        ready_items: u16,
        followed: bool,
        complete: bool,
    ) -> Result<Self, ChannelPackError> {
        if matches!(state, ChannelRecordState::Free) {
            if epoch != 0 || ready_items != 0 || followed || complete {
                return Err(ChannelPackError::InvalidFreeHeader);
            }
            return Ok(Self(0));
        }
        if epoch == 0 || epoch > Self::MAX_EPOCH {
            return Err(ChannelPackError::EpochOutOfRange { epoch });
        }
        if ready_items > Self::MAX_READY_ITEMS {
            return Err(ChannelPackError::ReadyItemsOutOfRange { ready_items });
        }
        let s = (state as u64) & Self::STATE_MASK;
        let r = (ready_items as u64) & Self::READY_ITEMS_MASK;
        let f = if followed { Self::FOLLOWED_BIT } else { 0 };
        let c = if complete { Self::COMPLETE_BIT } else { 0 };
        Ok(Self(
            epoch | (s << Self::STATE_SHIFT) | (r << Self::READY_ITEMS_SHIFT) | f | c,
        ))
    }

    #[inline]
    pub const fn epoch(self) -> u64 {
        self.0 & Self::MAX_EPOCH
    }

    #[inline]
    pub const fn state(self) -> Option<ChannelRecordState> {
        match ((self.0 >> Self::STATE_SHIFT) & Self::STATE_MASK) as u8 {
            0 => Some(ChannelRecordState::Free),
            1 => Some(ChannelRecordState::InFlight),
            2 => Some(ChannelRecordState::Ready),
            3 => Some(ChannelRecordState::ProducerRetired),
            4 => Some(ChannelRecordState::TimedOut),
            5 => Some(ChannelRecordState::Cancelled),
            6 => Some(ChannelRecordState::Faulted),
            _ => None,
        }
    }

    #[inline]
    pub const fn ready_items(self) -> u16 {
        ((self.0 >> Self::READY_ITEMS_SHIFT) & Self::READY_ITEMS_MASK) as u16
    }

    #[inline]
    pub const fn is_followed(self) -> bool {
        (self.0 & Self::FOLLOWED_BIT) != 0
    }

    #[inline]
    pub const fn is_complete(self) -> bool {
        (self.0 & Self::COMPLETE_BIT) != 0
    }
}

/// Single versioned ABI descriptor for a `Ring`, shared across `seismic-lang`,
/// `seismic-codegen`, `seismic-runtime`, and `seismic`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChannelAbi {
    /// Must equal `CHANNEL_ABI_VERSION`.
    pub version: u32,
    /// Must be `>= CHANNEL_HEADER_ALIGN_BYTES` (64).
    pub header_stride_bytes: u32,
    /// Must be `>= CHANNEL_HEADER_ALIGN_BYTES` (64).
    pub origin_align_bytes: u32,
    /// Whether incremental `RingStream` item readiness is active on this ring.
    pub streaming_items: bool,
    /// Per-payload-plane alignment and stride metadata for the projected bundle.
    pub payload_planes: Vec<ChannelPlaneAbi>,
}

impl ChannelAbi {
    /// Word zero holds the response, including any terminal status. A signal
    /// releases only its epoch in this separate word, so an arbitrarily late
    /// signal can never undo a terminal response. Both fit one record.
    pub const REQUEST_WORD: u32 = 1;

    pub fn header_words_per_record(&self) -> u32 {
        self.header_stride_bytes / CHANNEL_HEADER_BYTES
    }
}

const _: () = assert!(
    (ChannelAbi::REQUEST_WORD + 1) * CHANNEL_HEADER_BYTES <= CHANNEL_HEADER_ALIGN_BYTES
);

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChannelPlaneAbi {
    pub name: String,
    pub record_align_bytes: u32,
    pub host_written: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_fields_cover_all_64_bits_without_overlap() {
        let epoch_mask = ChannelHeaderWord::MAX_EPOCH;
        let state_mask = ChannelHeaderWord::STATE_MASK << ChannelHeaderWord::STATE_SHIFT;
        let ready_mask = ChannelHeaderWord::READY_ITEMS_MASK << ChannelHeaderWord::READY_ITEMS_SHIFT;
        let followed_mask = ChannelHeaderWord::FOLLOWED_BIT;
        let complete_mask = ChannelHeaderWord::COMPLETE_BIT;

        assert_eq!(epoch_mask & state_mask, 0);
        assert_eq!(epoch_mask & ready_mask, 0);
        assert_eq!(epoch_mask & followed_mask, 0);
        assert_eq!(epoch_mask & complete_mask, 0);
        assert_eq!(state_mask & ready_mask, 0);
        assert_eq!(state_mask & followed_mask, 0);
        assert_eq!(state_mask & complete_mask, 0);
        assert_eq!(ready_mask & followed_mask, 0);
        assert_eq!(ready_mask & complete_mask, 0);
        assert_eq!(followed_mask & complete_mask, 0);
        assert_eq!(
            epoch_mask | state_mask | ready_mask | followed_mask | complete_mask,
            u64::MAX
        );
    }

    #[test]
    fn try_pack_roundtrips_all_states_and_independent_flags() {
        let states = [
            ChannelRecordState::InFlight,
            ChannelRecordState::Ready,
            ChannelRecordState::ProducerRetired,
            ChannelRecordState::TimedOut,
            ChannelRecordState::Cancelled,
            ChannelRecordState::Faulted,
        ];
        for state in states {
            for epoch in [1u64, 42, ChannelHeaderWord::MAX_EPOCH] {
                for ready_items in [0u16, 1, 1024, ChannelHeaderWord::MAX_READY_ITEMS] {
                    for followed in [false, true] {
                        for complete in [false, true] {
                            let w = ChannelHeaderWord::try_pack(
                                epoch,
                                state,
                                ready_items,
                                followed,
                                complete,
                            )
                            .expect("valid header packs cleanly");
                            assert_eq!(w.epoch(), epoch);
                            assert_eq!(w.state(), Some(state));
                            assert_eq!(w.ready_items(), ready_items);
                            assert_eq!(w.is_followed(), followed);
                            assert_eq!(w.is_complete(), complete);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn free_header_rejects_nonzero_fields() {
        let free = ChannelHeaderWord::try_pack(0, ChannelRecordState::Free, 0, false, false)
            .expect("canonical free header");
        assert_eq!(free.0, 0);
        assert_eq!(free.epoch(), 0);
        assert_eq!(free.state(), Some(ChannelRecordState::Free));
        assert_eq!(free.ready_items(), 0);
        assert!(!free.is_followed());
        assert!(!free.is_complete());

        assert_eq!(
            ChannelHeaderWord::try_pack(1, ChannelRecordState::Free, 0, false, false),
            Err(ChannelPackError::InvalidFreeHeader)
        );
        assert_eq!(
            ChannelHeaderWord::try_pack(0, ChannelRecordState::Free, 1, false, false),
            Err(ChannelPackError::InvalidFreeHeader)
        );
        assert_eq!(
            ChannelHeaderWord::try_pack(0, ChannelRecordState::Free, 0, true, false),
            Err(ChannelPackError::InvalidFreeHeader)
        );
        assert_eq!(
            ChannelHeaderWord::try_pack(0, ChannelRecordState::Free, 0, false, true),
            Err(ChannelPackError::InvalidFreeHeader)
        );
    }

    #[test]
    fn epoch_and_ready_items_never_wrap_or_alias() {
        // Epoch 0 is reserved exclusively for Free.
        assert_eq!(
            ChannelHeaderWord::try_pack(0, ChannelRecordState::InFlight, 0, false, false),
            Err(ChannelPackError::EpochOutOfRange { epoch: 0 })
        );
        // Epoch 2^48 must NEVER wrap around to 0 or bleed into state bits.
        let overflow_epoch = 1u64 << 48;
        assert_eq!(
            ChannelHeaderWord::try_pack(
                overflow_epoch,
                ChannelRecordState::Ready,
                0,
                false,
                false
            ),
            Err(ChannelPackError::EpochOutOfRange {
                epoch: overflow_epoch
            })
        );
        assert_eq!(
            ChannelHeaderWord::try_pack(u64::MAX, ChannelRecordState::Ready, 0, false, false),
            Err(ChannelPackError::EpochOutOfRange { epoch: u64::MAX })
        );

        // Ready items > 2047 must NEVER truncate or bleed into FOLLOWED_BIT / COMPLETE_BIT.
        assert_eq!(
            ChannelHeaderWord::try_pack(
                1,
                ChannelRecordState::Ready,
                ChannelHeaderWord::MAX_READY_ITEMS + 1,
                false,
                false
            ),
            Err(ChannelPackError::ReadyItemsOutOfRange {
                ready_items: ChannelHeaderWord::MAX_READY_ITEMS + 1
            })
        );
        assert_eq!(
            ChannelHeaderWord::try_pack(1, ChannelRecordState::Ready, u16::MAX, false, false),
            Err(ChannelPackError::ReadyItemsOutOfRange {
                ready_items: u16::MAX
            })
        );

        // Unassigned 3-bit state value 7 decodes to None.
        let invalid_state = ChannelHeaderWord(7u64 << ChannelHeaderWord::STATE_SHIFT);
        assert_eq!(invalid_state.state(), None);
    }
}
