//! Optional, process-wide coverage of one cached PLE shard. Counts describe
//! scheduled 4 KiB pages, including work later cancelled or failed. They
//! cannot distinguish Linux page-cache hits from physical device reads.
//! No filenames, offsets, row identifiers or payloads are emitted.

use crate::disk::CachePolicy;
use crate::scheduler::Piece;
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

const SIZE: u64 = 28_800_138_432;
const PAGE: u64 = 4096;
const PAGES: u64 = SIZE.div_ceil(PAGE);
const WORDS: usize = PAGES.div_ceil(64) as usize;
const EVERY: u64 = 128;

// One zero-initialized bitmap for the process. No per-reader or per-request
// allocation, no per-page allocation, no bitmap on a worker's stack.
static SEEN: [AtomicU64; WORDS] = [const { AtomicU64::new(0) }; WORDS];
static REQUESTS: AtomicU64 = AtomicU64::new(0);
static DUE: Totals = Totals::new();
static BACKGROUND: Totals = Totals::new();

#[derive(Default)]
struct Owner {
    claimed: AtomicBool,
    file: OnceLock<(u64, u64)>,
}

impl Owner {
    // A simultaneous opener that cannot yet see the selected inode skips
    // instrumentation. It never waits for the initializing reader.
    fn accepts(&self, key: (u64, u64)) -> bool {
        if self.file.get().is_none() && !self.claimed.swap(true, Relaxed) {
            let _ = self.file.set(key);
        }
        self.file.get() == Some(&key)
    }
}

#[cfg(unix)]
pub(crate) fn select(file: &File, size: u64, policy: CachePolicy, urgent: bool) -> bool {
    use std::os::unix::fs::MetadataExt;
    static OWNER: Owner = Owner { claimed: AtomicBool::new(false), file: OnceLock::new() };
    if !eligible(size, policy, urgent)
        || std::env::var_os("MAGNITUDE_MESH_PLE_PAGES").as_deref() != Some(std::ffi::OsStr::new("1"))
    {
        return false;
    }
    // The private mirror can have been unlinked already. Inspect only the
    // live handle. A metadata failure has no effect on opening the reader.
    file.metadata().is_ok_and(|m| m.is_file() && m.len() == SIZE && OWNER.accepts((m.dev(), m.ino())))
}

#[cfg(not(unix))]
pub(crate) fn select(_: &File, _: u64, _: CachePolicy, _: bool) -> bool {
    false
}

fn eligible(size: u64, policy: CachePolicy, urgent: bool) -> bool {
    size == SIZE && policy == CachePolicy::Cached && urgent
}

#[derive(Default, Debug, PartialEq, Eq)]
struct Delta {
    first: u64,
    repeated: u64,
    gap: u64,
    first_gap: u64,
}

impl Delta {
    // [start, end) is in pages. Claim a run of up to 64 bits with one
    // atomic operation. Concurrent requests can claim each bit only once.
    fn add(&mut self, seen: &[AtomicU64], mut start: u64, end: u64, gap: bool) {
        while start < end {
            let Some(word) = seen.get((start / 64) as usize) else { break };
            let shift = start % 64;
            let width = (end - start).min(64 - shift);
            let mask = (u64::MAX >> (64 - width)) << shift;
            let old = word.fetch_or(mask, Relaxed);
            let first = u64::from((mask & !old).count_ones());
            self.first += first;
            self.repeated += width - first;
            if gap {
                self.gap += width;
                self.first_gap += first;
            }
            start += width;
        }
    }

    fn count(seen: &[AtomicU64], pieces: &[Piece]) -> Self {
        let mut delta = Self::default();
        for piece in pieces {
            let mut cursor = piece.start / PAGE;
            let end = piece.end.min(SIZE).div_ceil(PAGE);
            // queue::pieces emits sorted parts. Union their page spans so
            // two rows sharing one page count once. Only whole pages with
            // no requested bytes are extra, not alignment within a page.
            for part in &piece.parts {
                if cursor >= end {
                    break;
                }
                let offset = piece.start.saturating_add(part.from as u64);
                let from = (offset / PAGE).min(end);
                let to = offset.saturating_add(part.length as u64).div_ceil(PAGE).min(end);
                if part.length == 0 || to <= cursor {
                    continue;
                }
                delta.add(seen, cursor, from, true);
                delta.add(seen, cursor.max(from), to, false);
                cursor = to;
            }
            delta.add(seen, cursor, end, true);
        }
        delta
    }
}

struct Totals {
    first: AtomicU64,
    repeated: AtomicU64,
    gap: AtomicU64,
    first_gap: AtomicU64,
}

impl Totals {
    const fn new() -> Self {
        Self {
            first: AtomicU64::new(0),
            repeated: AtomicU64::new(0),
            gap: AtomicU64::new(0),
            first_gap: AtomicU64::new(0),
        }
    }

    fn record(&self, delta: Delta) {
        self.first.fetch_add(delta.first, Relaxed);
        self.repeated.fetch_add(delta.repeated, Relaxed);
        self.gap.fetch_add(delta.gap, Relaxed);
        self.first_gap.fetch_add(delta.first_gap, Relaxed);
    }

    fn snapshot(&self) -> Delta {
        Delta {
            first: self.first.load(Relaxed),
            repeated: self.repeated.load(Relaxed),
            gap: self.gap.load(Relaxed),
            first_gap: self.first_gap.load(Relaxed),
        }
    }
}

pub(crate) fn observe(pieces: &[Piece], due: bool) {
    let totals = if due { &DUE } else { &BACKGROUND };
    totals.record(Delta::count(&SEEN, pieces));
    let n = REQUESTS.fetch_add(1, Relaxed).wrapping_add(1);
    if n % EVERY != 0 {
        return;
    }
    // Snapshots can straddle concurrent submissions. Each counter is
    // cumulative, so consumers can difference consecutive samples.
    let d = DUE.snapshot();
    let b = BACKGROUND.snapshot();
    tracing::info!(
        "mesh-ple-pages requests={} page_bytes=4096 unique={} repeat={} gap={} first_gap={} due_unique={} due_repeat={} due_gap={} due_first_gap={}",
        n, d.first + b.first, d.repeated.wrapping_add(b.repeated),
        d.gap.wrapping_add(b.gap), d.first_gap + b.first_gap,
        d.first, d.repeated, d.gap, d.first_gap,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::{pieces, Span};
    use std::ptr::NonNull;

    #[test]
    fn mesh_r18_ple_accepts_only_one_identity_and_exact_cached_urgent_size() {
        assert!(eligible(SIZE, CachePolicy::Cached, true));
        assert!(!eligible(SIZE, CachePolicy::Uncached, true));
        assert!(!eligible(SIZE, CachePolicy::Cached, false));
        assert!(!eligible(SIZE - 1, CachePolicy::Cached, true));
        assert!(!eligible(SIZE + 1, CachePolicy::Cached, true));
        let owner = Owner::default();
        assert!(owner.accepts((3, 17)));
        assert!(owner.accepts((3, 17)));
        assert!(!owner.accepts((3, 18)));
        assert!(!owner.accepts((4, 17)));
        assert!(owner.accepts((3, 17)));
        assert_eq!(PAGES, 7_031_284);
        assert_eq!(std::mem::size_of_val(&SEEN), 878_912);
    }

    #[test]
    fn mesh_r18_ple_counts_combined_gap_and_shared_pages_once() {
        if crate::ALIGNMENT != PAGE {
            return;
        }
        let mut bytes = [0u8; 64];
        let sink = NonNull::new(bytes.as_mut_ptr()).unwrap();
        let spans = [
            (0, Span { offset: 4, length: 8, sink }),
            (1, Span { offset: PAGE - 1, length: 2, sink }),
            (2, Span { offset: 3 * PAGE + 4, length: 8, sink }),
        ];
        let combined = pieces(&spans, SIZE, 4 * PAGE, PAGE);
        assert_eq!(combined.len(), 1);
        let seen = [AtomicU64::new(0)];
        assert_eq!(Delta::count(&seen, &combined), Delta { first: 4, repeated: 0, gap: 1, first_gap: 1 });
        assert_eq!(Delta::count(&seen, &combined), Delta { first: 0, repeated: 4, gap: 1, first_gap: 0 });
        let split = pieces(&spans, SIZE, PAGE, 0);
        assert_eq!(Delta::count(&seen, &split), Delta { first: 0, repeated: 3, gap: 0, first_gap: 0 });
        assert_eq!(Delta::count(&seen, &[]), Delta::default());
    }

    #[test]
    fn mesh_r18_ple_claims_word_boundaries_and_final_partial_page() {
        let seen = [const { AtomicU64::new(0) }; 3];
        let mut counts = Delta::default();
        counts.add(&seen, 63, 129, false);
        counts.add(&seen, 64, 128, true);
        assert_eq!(counts, Delta { first: 66, repeated: 64, gap: 64, first_gap: 0 });
        let bitmap = (0..WORDS).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();
        let mut byte = 0u8;
        let order = [(0, Span { offset: SIZE - 1, length: 1, sink: NonNull::from(&mut byte) })];
        let tail = pieces(&order, SIZE, crate::ALIGNMENT, 0);
        let delta = Delta::count(&bitmap, &tail);
        assert_eq!(delta.first, PAGES - tail[0].start / PAGE);
        assert_eq!(delta.first - delta.gap, 1);
        assert_eq!(delta.repeated, 0);
    }

    #[test]
    fn mesh_r18_ple_concurrent_readers_share_first_touch() {
        let seen = [const { AtomicU64::new(0) }; 4];
        let totals = Totals::new();
        std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for _ in 0..4 {
                workers.push(scope.spawn(|| {
                    let mut delta = Delta::default();
                    delta.add(&seen, 3, 254, false);
                    totals.record(delta);
                }));
            }
            for worker in workers {
                worker.join().unwrap();
            }
        });
        assert_eq!(totals.snapshot(), Delta { first: 251, repeated: 753, gap: 0, first_gap: 0 });
    }
}
