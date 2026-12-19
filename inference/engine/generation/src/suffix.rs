//! Zero-cost prompt-lookup / suffix n-gram drafter (`PLD`).
//!
//! Indexes committed prompt and output tokens in a bounded sliding window and
//! proposes the continuation following the most recent earlier occurrence of
//! the longest matching n-gram suffix (`n = 4, 3, 2`). Lookup runs in a few
//! hundred nanoseconds on CPU with zero GPU launches and zero allocations on
//! miss; proposals compete head-to-head against neural drafters inside
//! [`crate::DraftController`] under the exact same `E[tokens] / step_ms`
//! objective.

use magnitude_executor::TokenId;
use std::collections::HashMap;

/// Maximum committed token history retained for suffix lookup (32k tokens = 128 KiB).
const MAX_HISTORY: usize = 32_768;

/// N-gram widths tried in descending order (longest match first for highest
/// precision; minimum 3 tokens avoids high-false-positive 2-token punctuation
/// matches like `:\n` or `self.` on code workloads).
const NGRAM_WIDTHS: [usize; 2] = [4, 3];

/// Most recent two global end positions (exclusive) for an n-gram hash:
/// `(prev, last)` with `prev < last`, where `0` denotes empty. Storing two
/// positions guarantees O(1) lookup of the most recent *strictly earlier*
/// occurrence even immediately after the current tail n-gram was inserted.
#[derive(Clone, Copy, Debug, Default)]
struct RecentEnds {
    prev: usize,
    last: usize,
}

impl RecentEnds {
    fn push(&mut self, end_global: usize) {
        self.prev = self.last;
        self.last = end_global;
    }

    fn latest_before(self, cur_end_global: usize, min_end: usize) -> Option<usize> {
        if self.last >= min_end && self.last < cur_end_global {
            Some(self.last)
        } else if self.prev >= min_end && self.prev < cur_end_global {
            Some(self.prev)
        } else {
            None
        }
    }
}

/// A matched suffix continuation and its global starting coordinate in the
/// committed token stream (`[source_start .. source_start + tokens.len()]`),
/// enabling downstream prefill route replay / expert prefetch hints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SuffixMatch<'a> {
    pub(crate) tokens: &'a [TokenId],
    pub(crate) source_start: usize,
}

/// Bounded prompt + output suffix index for zero-GPU-cost speculative lookup.
#[derive(Clone, Debug, Default)]
pub(crate) struct SuffixTable {
    /// Committed tokens in chronological order; trimmed in half when exceeding `MAX_HISTORY`.
    tokens: Vec<TokenId>,
    /// Monotonic base offset of `tokens[0]` in the full token stream.
    base: usize,
    /// For each n-gram width in [`NGRAM_WIDTHS`], maps n-gram hash -> most recent
    /// two global end positions (exclusive) of that n-gram in `tokens`.
    index: [HashMap<u64, RecentEnds>; 2],
}

impl SuffixTable {
    /// Clear all indexed history (on request eviction/reset).
    pub(crate) fn clear(&mut self) {
        self.tokens.clear();
        self.base = 0;
        for table in &mut self.index {
            table.clear();
        }
    }

    /// Append one committed token and update the suffix n-gram indices.
    pub(crate) fn push_token(&mut self, token: TokenId) {
        self.tokens.push(token);
        let end_global = self.base + self.tokens.len();
        for (slot, &n) in NGRAM_WIDTHS.iter().enumerate() {
            if self.tokens.len() >= n {
                let start = self.tokens.len() - n;
                let key = hash_ngram(&self.tokens[start..]);
                self.index[slot].entry(key).or_default().push(end_global);
            }
        }
        if self.tokens.len() > MAX_HISTORY {
            self.compact();
        }
    }

    /// Append a slice of committed tokens.
    pub(crate) fn push_tokens(&mut self, tokens: &[TokenId]) {
        self.tokens.reserve(tokens.len().min(MAX_HISTORY));
        for &token in tokens {
            self.push_token(token);
        }
    }

    /// Look up the longest matching n-gram suffix ending at the latest committed
    /// token, returning up to `max_len` continuation tokens and the matched
    /// global starting coordinate from the most recent strictly earlier
    /// occurrence. Returns `None` when no earlier match has at least one
    /// continuation token.
    pub(crate) fn lookup(&self, max_len: usize) -> Option<SuffixMatch<'_>> {
        self.lookup_after(&[], max_len)
    }

    /// Look up the longest matching n-gram suffix ending at the tail of the
    /// virtual sequence `self.tokens ++ draft` (committed history followed by
    /// newly drafted neural tokens), returning up to `max_len` continuation
    /// tokens from committed history and the matched global starting
    /// coordinate. Runs in O(1) on CPU with zero heap allocations.
    pub(crate) fn lookup_after(&self, draft: &[TokenId], max_len: usize) -> Option<SuffixMatch<'_>> {
        let cur_len = self.tokens.len();
        let total_len = cur_len + draft.len();
        if max_len == 0 || cur_len == 0 || total_len < 3 {
            return None;
        }
        let cur_end_global = self.base + cur_len;
        let mut needle = [TokenId(0); 4];
        for (slot, &n) in NGRAM_WIDTHS.iter().enumerate() {
            debug_assert!(n <= needle.len());
            if total_len < n || cur_len <= n {
                continue;
            }
            let from_draft = draft.len().min(n);
            let from_committed = n - from_draft;
            if from_committed > cur_len {
                continue;
            }
            needle[..from_committed]
                .copy_from_slice(&self.tokens[cur_len - from_committed..cur_len]);
            needle[from_committed..n]
                .copy_from_slice(&draft[draft.len() - from_draft..]);
            let suffix = &needle[..n];
            let key = hash_ngram(suffix);
            let Some(&ends) = self.index[slot].get(&key) else {
                continue;
            };
            let min_end = self.base + n;
            let Some(match_end_global) = ends.latest_before(cur_end_global, min_end) else {
                continue;
            };
            let match_end = match_end_global - self.base;
            if &self.tokens[match_end - n..match_end] != suffix {
                continue;
            }
            let avail = cur_len - match_end;
            let take = avail.min(max_len);
            if take > 0 {
                return Some(SuffixMatch {
                    tokens: &self.tokens[match_end..match_end + take],
                    source_start: match_end_global,
                });
            }
        }
        None
    }

    fn compact(&mut self) {
        let drop_count = self.tokens.len() / 2;
        self.tokens.drain(..drop_count);
        self.base += drop_count;
        let min_base = self.base;
        for (slot, &n) in NGRAM_WIDTHS.iter().enumerate() {
            let min_end = min_base + n;
            self.index[slot].retain(|_, ends| {
                if ends.prev < min_end {
                    ends.prev = 0;
                }
                ends.last >= min_end
            });
        }
    }
}

#[inline]
fn hash_ngram(tokens: &[TokenId]) -> u64 {
    // Fast FNV-1a + splitmix64 finalizer over 2..=4 u32 token IDs.
    let mut h: u64 = 0xcbf29ce484222325;
    for &TokenId(id) in tokens {
        h ^= u64::from(id);
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(xs: &[u32]) -> Vec<TokenId> {
        xs.iter().copied().map(TokenId).collect()
    }

    #[test]
    fn finds_prompt_echo_and_prefers_longest_ngram() {
        let mut table = SuffixTable::default();
        // Prompt: [1, 2, 3, 4, 10, 11, 12, 99, 3, 4, 20, 21]
        // Output starts repeating [1, 2, 3, 4] -> should match 4-gram -> [10, 11, 12]
        // at global source_start = 4 rather than the more recent 2-gram [3, 4] -> [20, 21].
        table.push_tokens(&ids(&[1, 2, 3, 4, 10, 11, 12, 99, 3, 4, 20, 21, 1, 2, 3, 4]));
        assert_eq!(
            table.lookup(3),
            Some(SuffixMatch {
                tokens: ids(&[10, 11, 12]).as_slice(),
                source_start: 4,
            })
        );
    }

    #[test]
    fn prefers_most_recent_occurrence_of_same_ngram() {
        let mut table = SuffixTable::default();
        table.push_tokens(&ids(&[1, 2, 3, 10, 11, 99, 1, 2, 3, 20, 21, 88, 1, 2, 3]));
        assert_eq!(
            table.lookup(2),
            Some(SuffixMatch {
                tokens: ids(&[20, 21]).as_slice(),
                source_start: 9,
            })
        );
    }

    #[test]
    fn no_match_returns_none() {
        let mut table = SuffixTable::default();
        table.push_tokens(&ids(&[1, 2, 3, 4, 5, 6]));
        assert_eq!(table.lookup(4), None);
    }

    #[test]
    fn clear_resets_history() {
        let mut table = SuffixTable::default();
        table.push_tokens(&ids(&[1, 2, 3, 4, 10, 11, 1, 2, 3, 4]));
        assert!(table.lookup(2).is_some());
        table.clear();
        assert_eq!(table.lookup(2), None);
    }

    #[test]
    fn lookup_after_grafts_from_draft_tail_and_spans_committed_boundary() {
        let mut table = SuffixTable::default();
        // Committed prompt contains [1, 2, 3, 4, 10, 11, 12, 13, 14] followed by unrelated tail [50, 51, 1, 2].
        table.push_tokens(&ids(&[1, 2, 3, 4, 10, 11, 12, 13, 14, 50, 51, 1, 2]));
        // 1. Draft tail [3, 4] spans committed [1, 2] + draft [3, 4] -> 4-gram match!
        assert_eq!(
            table.lookup_after(&ids(&[3, 4]), 4),
            Some(SuffixMatch {
                tokens: ids(&[10, 11, 12, 13]).as_slice(),
                source_start: 4,
            })
        );
        // 2. Full 4-gram purely inside neural draft [99, 1, 2, 3, 4] -> matches [10, 11, 12, 13, 14].
        assert_eq!(
            table.lookup_after(&ids(&[99, 1, 2, 3, 4]), 5),
            Some(SuffixMatch {
                tokens: ids(&[10, 11, 12, 13, 14]).as_slice(),
                source_start: 4,
            })
        );
        // 3. 3-gram fallback inside draft [99, 2, 3, 4] -> matches [10, 11].
        assert_eq!(
            table.lookup_after(&ids(&[99, 2, 3, 4]), 2),
            Some(SuffixMatch {
                tokens: ids(&[10, 11]).as_slice(),
                source_start: 4,
            })
        );
        // 4. No match in draft tail returns None.
        assert_eq!(table.lookup_after(&ids(&[70, 71, 72, 73]), 4), None);
    }
}
