//! Physical records in the bank's host allocations. A record sets both the
//! allocation size and the offsets used by concurrent readers, writers and
//! DMA. These are never used as device channel headers. Device requests use
//! the runtime's RingInstance and the computation's typed payload.

use magnitude_kernels::entries::constants::{LIST_GROUPS, LIST_ROWS, STEP_GUESS_BITS, VERIFY_ROWS};
use std::mem::{offset_of, size_of};

const fn words<T>() -> u64 {
    assert!(size_of::<T>() % size_of::<u32>() == 0);
    (size_of::<T>() / size_of::<u32>()) as u64
}

// Records are addressed by 32-bit word offsets through shared atomic views.
// The type is only a layout witness. There is no cast or unaligned access.
macro_rules! record {
    ($name:ident { $($field:ident: $ty:ty => $key:ident),+ $(,)? }) => {
        #[repr(C)]
        pub(crate) struct $name { $($field: $ty),+ }

        impl $name {
            pub(crate) const WORDS: u64 = words::<Self>();
            $(pub(crate) const $key: u64 = (offset_of!(Self, $field) / size_of::<u32>()) as u64;)+
        }
    };
}

record!(PlacementRow {
    from: u64 => FROM, until: u64 => UNTIL, record: i32 => RECORD, stage: u32 => STAGE,
});

record!(StepRecord {
    low: u32 => LOW, high: u32 => HIGH, front: u32 => FRONT,
    guesses: u32 => GUESSES, rows: u32 => ROWS,
});

impl StepRecord {
    pub(crate) fn guess(word: i32, row: usize) -> i32 {
        assert!(row < VERIFY_ROWS as usize);
        (word >> (row * STEP_GUESS_BITS as usize)) & ((1 << STEP_GUESS_BITS) - 1)
    }

    pub(crate) fn guesses(rows: impl IntoIterator<Item = (usize, i32)>) -> i32 {
        rows.into_iter().fold(0, |word, (row, kind)| {
            assert!(row > 0 && Self::guess(word, row) == 0);
            assert!(crate::operation::GuessKind::of_word(kind).is_some());
            word | kind << (row * STEP_GUESS_BITS as usize)
        })
    }
}

const _: () = assert!(STEP_GUESS_BITS * VERIFY_ROWS <= u32::BITS as u64);

record!(Mailbox {
    request: u64 => REQUEST, answer: u64 => ANSWER, pulse: u32 => PULSE,
    violated: u32 => VIOLATED, expired: u32 => EXPIRED,
});
impl Mailbox {
    pub(crate) const FAILED: u64 = 1 << 31;
    pub(crate) const VIOLATED_STAMP: u64 = 1 << 31;
}

record!(FileRequest { choice: u32 => CHOICE, record: u32 => RECORD });

impl FileRequest {
    pub(crate) const COUNT: u64 = Mailbox::WORDS;
    pub(crate) const fn entry(index: u64) -> u64 {
        Self::COUNT + 1 + index * Self::WORDS
    }
}

record!(LandingEntry {
    from: u32 => FROM, to: u32 => TO, done: u32 => DONE, lead_gate: u32 => LEAD_GATE,
    lead_up: u32 => LEAD_UP, lead_down: u32 => LEAD_DOWN,
});

impl LandingEntry {
    pub(crate) const HEAD: u64 = 0;
    pub(crate) const fn entry(index: u64) -> u64 {
        words::<u64>() + index * Self::WORDS
    }
}

record!(ScratchRequest { header: Mailbox => HEADER, staged: u32 => STAGED, followed: u32 => FOLLOWED });
impl ScratchRequest {
    pub(crate) const ASK: u64 = 0;
    pub(crate) const fn round(index: u64) -> u64 {
        Self::ASK + 1 + index
    }
}

record!(RouteHeader { sequence: u32 => SEQUENCE, count: u32 => COUNT, guesses: u32 => GUESSES });
impl RouteHeader {
    pub(crate) const fn expert(index: u64) -> u64 {
        Self::WORDS + index
    }
    pub(crate) const fn source(count: u64, index: u64) -> u64 {
        Self::expert(count) + index
    }
    pub(crate) const fn words(count: u64) -> u64 {
        Self::source(count, count)
    }
}

record!(HintRecord { expert: u32 => EXPERT, rank: u32 => RANK, row: u32 => ROW, weight: u32 => WEIGHT });
impl HintRecord {
    pub(crate) const fn entry(index: u64) -> u64 {
        RouteHeader::WORDS + index * Self::WORDS
    }
}

record!(TransferList { sequence: u32 => SEQUENCE, count: u32 => COUNT });
record!(TransferPair { from: u32 => FROM, to: u32 => TO });
impl TransferList {
    pub(crate) const BLOCKS: u32 = {
        let blocks = LIST_GROUPS * LIST_ROWS;
        assert!(blocks <= i32::MAX as u64);
        blocks as u32
    };
    pub(crate) const fn entry(index: u64) -> u64 {
        Self::WORDS + index * TransferPair::WORDS
    }
}

/// Every lane starts on a u64 boundary for its two atomic counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MailboxTable {
    slots: u64,
    lanes: u64,
    width: u64,
}

impl MailboxTable {
    fn new(slots: u64, lanes: u64, width: u64) -> Self {
        assert!(slots > 0 && lanes > 0);
        Self {
            slots,
            lanes,
            width: width.next_multiple_of(words::<u64>()),
        }
    }

    pub fn file(slots: u64, choices: u64) -> Self {
        Self::new(slots, 1, FileRequest::entry(choices))
    }

    pub fn scratch(slots: u64, rounds: u64) -> Self {
        Self::new(slots, ScratchRequest::round(rounds), ScratchRequest::WORDS)
    }

    pub fn slots(self) -> u64 {
        self.slots
    }
    pub fn lanes(self) -> u64 {
        self.lanes
    }
    pub fn width(self) -> u64 {
        self.width
    }
    pub fn extents(self) -> [u64; 2] {
        [self.slots, self.lanes * self.width]
    }
    pub fn words(self) -> u64 {
        self.slots * self.lanes * self.width
    }

    pub fn lane(self, step: u64, lane: u64) -> u64 {
        assert!(lane < self.lanes);
        ((step % self.slots) * self.lanes + lane) * self.width
    }
}
