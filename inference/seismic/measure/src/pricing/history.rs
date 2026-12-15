//! Visible work per row of one bound attention entry. A prefix is a
//! stronger observation than equal or increasing counts: it also proves
//! which rows a later query can reuse.
use super::{Layout, PriceError, Rates, Storage};
use sha2::{Digest, Sha256};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HistoryTraversal {
    /// Independent queries of equal length.
    Uniform(u32),
    /// Nested prefixes, one additional visible token per query.
    Causal { last_row: u32 },
    /// Counts in execution order, with no implied overlap.
    PerRow(Arc<[u32]>),
    /// Each cached row lists ordered traversal lengths, preserving physical
    /// span boundaries. Nested asserts shared contiguous cached prefixes and
    /// monotone fresh prefixes from the same backing, without holes.
    Segmented {
        cached: Arc<[Arc<[u32]>]>,
        fresh: Arc<[u32]>,
        nested: bool,
    },
}

impl HistoryTraversal {
    pub fn at(&self, row: usize, rows: usize) -> Option<u32> {
        if row >= rows {
            return None;
        }
        match self {
            Self::Uniform(count) => Some(*count),
            Self::Causal { last_row } => last_row.checked_sub(u32::try_from(rows - 1 - row).ok()?),
            Self::PerRow(values) if values.len() == rows => Some(values[row]),
            Self::PerRow(_) => None,
            Self::Segmented { cached, fresh, .. } => {
                if cached.len() != rows || fresh.len() != rows {
                    return None;
                }
                cached[row]
                    .iter()
                    .copied()
                    .try_fold(fresh[row], u32::checked_add)
            }
        }
    }

    /// Validate the entire row domain before accepting a quote. The
    /// binding site owns the address proof for the nested assertion.
    pub fn covers(&self, rows: usize) -> bool {
        if self.at(0, rows).is_none() {
            return false;
        }
        let Self::Segmented {
            cached,
            fresh,
            nested,
        } = self
        else {
            return true;
        };
        let all_fresh_empty = fresh.iter().all(|&f| f == 0);
        (1..rows).all(|row| {
            cached[row].len() == cached[0].len()
                && self.at(row, rows).is_some()
                && (!nested
                    || (cached[row] == cached[0]
                        && (all_fresh_empty
                            || fresh[row - 1].checked_add(1) == Some(fresh[row]))))
        })
    }

    fn hash_into(&self, digest: &mut Sha256) {
        match self {
            Self::Uniform(count) => {
                digest.update([0]);
                digest.update(count.to_le_bytes());
            }
            Self::Causal { last_row } => {
                digest.update([1]);
                digest.update(last_row.to_le_bytes());
            }
            Self::Segmented {
                cached,
                fresh,
                nested,
            } => {
                digest.update([3, u8::from(*nested)]);
                digest.update((cached.len() as u64).to_le_bytes());
                for spans in cached.iter() {
                    digest.update((spans.len() as u64).to_le_bytes());
                    for count in spans.iter() {
                        digest.update(count.to_le_bytes());
                    }
                }
                digest.update((fresh.len() as u64).to_le_bytes());
                for count in fresh.iter() {
                    digest.update(count.to_le_bytes());
                }
            }
            Self::PerRow(values) => {
                digest.update([2]);
                digest.update((values.len() as u64).to_le_bytes());
                for count in values.iter() {
                    digest.update(count.to_le_bytes());
                }
            }
        }
    }
}

/// The two folds have separate bounds and identities. A missing picked
/// fold means this entry has no second source. Unknown traversal leaves
/// the whole observation absent.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObservedHistory {
    pub primary: HistoryTraversal,
    pub picked: Option<HistoryTraversal>,
}

impl ObservedHistory {
    pub fn digest(&self) -> [u8; 32] {
        let mut digest = Sha256::new();
        digest.update(b"seismic.history.v1");
        self.primary.hash_into(&mut digest);
        digest.update([u8::from(self.picked.is_some())]);
        if let Some(picked) = &self.picked {
            picked.hash_into(&mut digest);
        }
        digest.finalize().into()
    }
}

impl From<u32> for ObservedHistory {
    fn from(tokens: u32) -> Self {
        Self {
            primary: HistoryTraversal::Uniform(tokens),
            picked: None,
        }
    }
}

/// Ordered per-segment step counts for a recurrent scan origin,
/// distinct by type from attention KV depths (`ObservedHistory`).
/// Retains zero-length rows and skew in segment order.
///
/// Multi-scan entries (`gated_delta`, `kimi_delta`, `state_space`) carry
/// exact per-scan-ordinal visit slices (lexical scan `0` = replay,
/// `1` = prefix, `2` = suffix) alongside the primary full-segment lengths
/// used by ragged convolution/map loops and single-scan entries.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecurrentScanVisits {
    primary: Arc<[u64]>,
    per_scan: Option<Arc<[Arc<[u64]>]>>,
}

/// Backward-compatible single-slice constructor preserving tuple-call syntax
/// for single-scan and legacy callers.
#[allow(non_snake_case)]
pub fn RecurrentScanVisits(visits: Arc<[u64]>) -> RecurrentScanVisits {
    RecurrentScanVisits {
        primary: visits,
        per_scan: None,
    }
}

impl RecurrentScanVisits {
    pub fn as_slice(&self) -> &[u64] {
        &self.primary
    }

    /// Return ordered per-segment step counts for lexical `Statement::Scan`
    /// ordinal `scan_ordinal` (`0 = replay`, `1 = prefix`, `2 = suffix` for
    /// 3-scan recurrent entries), falling back to the primary slice for
    /// single-scan or legacy entries without explicit per-scan splits.
    pub fn visits_for_scan(&self, scan_ordinal: usize) -> &[u64] {
        self.per_scan
            .as_deref()
            .and_then(|scans| scans.get(scan_ordinal))
            .map_or(&self.primary, |s| s.as_ref())
    }

    /// Explicit per-scan-ordinal visit slices, when populated for a multi-scan entry.
    pub fn per_scan(&self) -> Option<&[Arc<[u64]>]> {
        self.per_scan.as_deref()
    }

    /// Construct a multi-scan visit observation pairing primary full-segment
    /// lengths with explicit per-scan-ordinal slices. Rejects empty `per_scan`
    /// or any scan slice whose slot count disagrees with `primary.len()`.
    pub fn with_per_scan(primary: Arc<[u64]>, per_scan: Vec<Arc<[u64]>>) -> Result<Self, String> {
        if per_scan.is_empty() {
            return Err("per-scan recurrent visits must be non-empty".into());
        }
        for (scan_idx, slice) in per_scan.iter().enumerate() {
            if slice.len() != primary.len() {
                return Err(format!(
                    "recurrent per-scan slice {scan_idx} length {} disagrees with primary slot count {}",
                    slice.len(),
                    primary.len()
                ));
            }
        }
        Ok(Self {
            primary,
            per_scan: Some(per_scan.into()),
        })
    }

    /// Domain-separated SHA-256 digest preserving exact segment order,
    /// zero-length rows, skew, and per-scan splits when present.
    pub fn digest(&self) -> [u8; 32] {
        let mut digest = Sha256::new();
        digest.update(b"seismic.scan_visits.v1");
        digest.update((self.primary.len() as u64).to_le_bytes());
        for &steps in self.primary.iter() {
            digest.update(steps.to_le_bytes());
        }
        if let Some(per_scan) = &self.per_scan {
            digest.update([1u8]);
            digest.update((per_scan.len() as u64).to_le_bytes());
            for scan in per_scan.iter() {
                digest.update((scan.len() as u64).to_le_bytes());
                for &steps in scan.iter() {
                    digest.update(steps.to_le_bytes());
                }
            }
        }
        digest.finalize().into()
    }

    /// Derive ordered per-segment step counts from monotone non-decreasing
    /// prefix offsets (e.g. `cu_seqlens` / `segment_offsets`).
    ///
    /// Rejects empty, singleton (`offsets.len() < 2`), or decreasing offset
    /// slices with `Err` (never silently falls back) and retains ordered
    /// zero-length (`offsets[i + 1] - offsets[i] == 0`) rows and skew.
    pub fn from_offsets(offsets: &[u64]) -> Result<Self, String> {
        if offsets.len() < 2 {
            return Err(format!(
                "recurrent scan offsets require at least 2 entries, got {}",
                offsets.len()
            ));
        }
        let mut visits = Vec::with_capacity(offsets.len() - 1);
        for (idx, pair) in offsets.windows(2).enumerate() {
            let (start, end) = (pair[0], pair[1]);
            if end < start {
                return Err(format!(
                    "non-monotone recurrent scan offsets at segment {idx}: {start} > {end}"
                ));
            }
            visits.push(end - start);
        }
        Ok(Self {
            primary: visits.into(),
            per_scan: None,
        })
    }

    /// Derive ordered per-segment step counts from `u32` prefix offsets
    /// (e.g. `cu_seqlens`).
    pub fn from_u32_offsets(offsets: &[u32]) -> Result<Self, String> {
        let widened: Vec<u64> = offsets.iter().map(|&v| u64::from(v)).collect();
        Self::from_offsets(&widened)
    }

    /// Derive ordered per-segment step counts from `[start, end]` half-open
    /// segment ranges (e.g. `short_conv_rows` / `gated_delta` `segments`).
    ///
    /// Rejects empty slice, negative bounds, or `end < start` with `Err` while
    /// retaining ordered zero-length (`start == end`) rows and skew.
    pub fn from_segment_ranges(segments: &[[i32; 2]]) -> Result<Self, String> {
        if segments.is_empty() {
            return Err("recurrent scan segments must be non-empty".into());
        }
        let mut visits = Vec::with_capacity(segments.len());
        for (idx, &[start, end]) in segments.iter().enumerate() {
            if start < 0 || end < start {
                return Err(format!(
                    "invalid recurrent scan segment range at index {idx}: [{start}, {end})"
                ));
            }
            visits.push((end - start) as u64);
        }
        Ok(Self {
            primary: visits.into(),
            per_scan: None,
        })
    }

    /// Derive primary segment lengths AND exact 3-scan `(replay, prefix, suffix)`
    /// per-slot step counts for `gated_delta`, `kimi_delta`, and `state_space`:
    /// - `primary[slot] = seg.end - seg.start` (used by ragged conv/map loops)
    /// - scan `0` (`replay`): `previous_tape[slot]`
    /// - scan `1` (`prefix`): `min(stop[slot], primary[slot])`
    /// - scan `2` (`suffix`): `primary[slot] - prefix[slot]`
    ///
    /// Rejects empty slices, length mismatches, negative `previous_tape` / `stop`,
    /// or negative/inverted segment ranges with `Err`.
    pub fn from_split_segments(
        segments: &[[i32; 2]],
        previous_tape: &[i32],
        stop: &[i32],
    ) -> Result<Self, String> {
        if segments.is_empty() {
            return Err("recurrent scan segments must be non-empty".into());
        }
        if previous_tape.len() != segments.len() {
            return Err(format!(
                "recurrent previous_tape length {} disagrees with segments length {}",
                previous_tape.len(),
                segments.len()
            ));
        }
        if stop.len() != segments.len() {
            return Err(format!(
                "recurrent stop length {} disagrees with segments length {}",
                stop.len(),
                segments.len()
            ));
        }
        let n = segments.len();
        let mut primary = Vec::with_capacity(n);
        let mut replay = Vec::with_capacity(n);
        let mut prefix = Vec::with_capacity(n);
        let mut suffix = Vec::with_capacity(n);
        for idx in 0..n {
            let [start, end] = segments[idx];
            if start < 0 || end < start {
                return Err(format!(
                    "invalid recurrent scan segment range at index {idx}: [{start}, {end})"
                ));
            }
            let tape = previous_tape[idx];
            if tape < 0 {
                return Err(format!(
                    "invalid negative recurrent previous_tape at index {idx}: {tape}"
                ));
            }
            let st = stop[idx];
            if st < 0 {
                return Err(format!(
                    "invalid negative recurrent stop at index {idx}: {st}"
                ));
            }
            let seg_len = (end - start) as u64;
            let prefix_len = (st as u64).min(seg_len);
            let suffix_len = seg_len - prefix_len;
            primary.push(seg_len);
            replay.push(tape as u64);
            prefix.push(prefix_len);
            suffix.push(suffix_len);
        }
        Ok(Self {
            primary: primary.into(),
            per_scan: Some(Arc::from([
                Arc::<[u64]>::from(replay),
                Arc::<[u64]>::from(prefix),
                Arc::<[u64]>::from(suffix),
            ])),
        })
    }
}

/// Dense history and the independent keys a selector scores have
/// different units. Block quantities are charged per complete unit,
/// never rounded to a fractional or whole byte per original token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Domain {
    Tokens,
    Selected { block: u64, top: u64 },
    Units { rate: u64, limit: Option<u64> },
    CandidateBlocks { rate: u64, units: u64 },
}

impl Domain {
    fn units(self, depth: u64) -> u64 {
        match self {
            Self::Tokens => depth,
            Self::CandidateBlocks { rate, units } => (depth / rate).div_ceil(units),
            Self::Selected { block, top } => (depth / block).min(top) * block + depth % block,
            Self::Units { rate, limit } => (depth / rate).min(limit.unwrap_or(u64::MAX)),
        }
    }

    /// Sum the visits at depths 1..=depth in constant time. A complete
    /// unit contributes from its completion position through the terminal
    /// depth. A candidate block contributes from its first complete unit.
    fn prefix(self, depth: u64, window: Option<u64>) -> u128 {
        let stop = depth.min(window.unwrap_or(u64::MAX));
        let d = u128::from(stop);
        let triangular = d * (d + 1) / 2;
        let staircase = |first: u128, stride: u128, count: u64| {
            let n = u128::from(count);
            if n == 0 {
                return 0;
            }
            n * (d + 1 - first) - (n * (n - 1) / 2) * stride
        };
        let total = match self {
            Self::Tokens => triangular,
            Self::Selected { block, top } => {
                let missed = (stop / block).saturating_sub(top);
                let b = u128::from(block);
                triangular - b * staircase((u128::from(top) + 1) * b, b, missed)
            }
            Self::Units { rate, .. } => staircase(rate.into(), rate.into(), self.units(stop)),
            Self::CandidateBlocks { rate, units } => staircase(
                rate.into(),
                u128::from(rate) * u128::from(units),
                self.units(stop),
            ),
        };
        total + u128::from(depth - stop) * u128::from(self.units(stop))
    }

    fn visits(self, rows: u64, depth: u32, window: Option<u64>) -> u128 {
        let depth = u64::from(depth);
        self.prefix(depth, window) - self.prefix(depth.saturating_sub(rows), window)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Picks {
    rows: Domain,
    bytes: u64,
}

/// Logical demand at a terminal visible depth. The primary source and
/// optional selected source share the same attention arithmetic. The
/// latter is a separate activation plane, independent of the KV codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistoryRead {
    pub layout: Option<Layout>,
    pub bytes_per_token: u64,
    pub flops_per_token: u64,
    pub window: Option<u64>,
    primary: Domain,
    picked: Option<Picks>,
    relative: Option<(u64, u64, u64)>,
}

impl HistoryRead {
    pub fn dense(
        layout: Layout,
        bytes_per_token: u64,
        flops_per_token: u64,
        window: Option<u64>,
    ) -> Self {
        Self {
            layout: Some(layout),
            bytes_per_token,
            flops_per_token,
            window,
            primary: Domain::Tokens,
            picked: None,
            relative: None,
        }
    }

    pub fn units(bytes: u64, flops: u64, rate: u64, limit: Option<u64>) -> Self {
        assert!(rate > 0);
        Self {
            layout: None,
            bytes_per_token: bytes,
            flops_per_token: flops,
            window: None,
            primary: Domain::Units { rate, limit },
            picked: None,
            relative: None,
        }
    }

    /// One F32 score for each nonempty candidate block.
    pub fn candidate_blocks(rate: u64, units: u64) -> Self {
        assert!(rate > 0 && units > 0);
        Self {
            primary: Domain::CandidateBlocks { rate, units },
            ..Self::units(4, 0, rate, None)
        }
    }

    pub fn selected(mut self, block: u64, top: u64) -> Self {
        assert!(block > 0);
        self.primary = Domain::Selected { block, top };
        self
    }

    pub fn with_relative(mut self, extent: u64, bytes: u64, flops: u64) -> Self {
        self.relative = Some((extent, bytes, flops));
        self
    }

    pub fn with_picks(mut self, rate: u64, top: u64, bytes: u64) -> Self {
        assert!(rate > 0);
        self.picked = Some(Picks {
            rows: Domain::Units {
                rate,
                limit: Some(top),
            },
            bytes,
        });
        self
    }

    pub fn tokens_at(&self, depth: u32) -> u64 {
        self.primary
            .units(u64::from(depth).min(self.window.unwrap_or(u64::MAX)))
    }

    /// Only a dense prefix is determined by its terminal depth alone.
    /// A budget for a sparse traversal is not an observation of its list.
    pub fn observation(&self, rows: u32, depth: u32, prefill: bool) -> Option<ObservedHistory> {
        if self.primary != Domain::Tokens || self.picked.is_some() {
            return None;
        }
        let visible = |d| u32::try_from(self.tokens_at(d)).expect("bounded by depth");
        let primary = if !prefill || rows == 1 {
            HistoryTraversal::Uniform(visible(depth))
        } else if depth < rows {
            return None;
        } else if visible(depth) == depth {
            HistoryTraversal::Causal { last_row: depth }
        } else {
            HistoryTraversal::PerRow((1..=rows).map(|r| visible(depth - rows + r)).collect())
        };
        Some(ObservedHistory {
            primary,
            picked: None,
        })
    }

    pub fn saturation(&self, class_rows: u64) -> u32 {
        if self.primary == Domain::Tokens && self.picked.is_none() {
            self.window
                .and_then(|w| w.checked_add(class_rows.saturating_sub(1)))
                .and_then(|n| u32::try_from(n).ok())
                .unwrap_or(u32::MAX)
        } else {
            u32::MAX
        }
    }

    /// Count each dense token once across overlapping rows of the same
    /// sequence. Selections can differ by row, so their forecast assumes
    /// no inter-row reuse. Arithmetic always follows every query.
    fn sequence(&self, rows: u64, depth: u32) -> (u64, u128, u128) {
        let primary = self.primary.visits(rows, depth, self.window);
        let picks = self
            .picked
            .map_or(0, |picked| picked.rows.visits(rows, depth, None));
        let distinct = if self.primary == Domain::Tokens && self.window != Some(0) {
            self.tokens_at(depth)
                .saturating_add(rows.saturating_sub(1))
                .min(u64::from(depth))
        } else {
            u64::try_from(primary).expect("at most u32 rows by u32 tokens")
        };
        (distinct, primary, picks)
    }

    pub(super) fn price(
        &self,
        rates: &Rates,
        rows: u64,
        sequences: u64,
        depth: u32,
    ) -> Result<super::CallSeconds, PriceError> {
        if sequences == 0 || rows == 0 || rows % sequences != 0 {
            return Err(PriceError::History(
                "history pricing requires a row count per sequence".into(),
            ));
        }
        let (tokens, primary, picks) = self.sequence(rows / sequences, depth);
        let mut fixed = 0.0;
        let bytes_read = sequences as f64 * self.bytes_per_token as f64 * tokens as f64;
        let mut bytes = match self.layout {
            Some(layout) => {
                let line = rates.history(layout)?.line(tokens as f64);
                fixed = line.fixed_seconds;
                bytes_read * line.seconds_per_byte
            }
            None => bytes_read / rates.require_weight_rate(Storage::Device, rates.activation)?,
        };
        if let Some(picked) = self.picked.filter(|_| picks != 0) {
            bytes += sequences as f64 * picks as f64 * picked.bytes as f64
                / rates.require_weight_rate(Storage::Device, rates.activation)?;
        }
        let mut compute = if self.flops_per_token != 0 && primary + picks != 0 {
            sequences as f64 * self.flops_per_token as f64 * (primary + picks) as f64
                / rates.require_matrix_rate(rates.activation)?
        } else {
            0.
        };
        if let Some((extent, width, ops)) = self.relative {
            let visible = self.tokens_at(depth).min(extent);
            let terms = Domain::Tokens.visits(rows / sequences, depth, Some(visible));
            bytes += sequences as f64 * visible as f64 * width as f64
                / rates.require_weight_rate(Storage::Device, rates.activation)?;
            compute += sequences as f64 * terms as f64 * ops as f64
                / rates.require_matrix_rate(rates.activation)?;
        }
        Ok(super::CallSeconds {
            bytes,
            compute,
            fixed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_causal_totals_match_explicit_queries() {
        let dense = HistoryRead::dense(Layout("dense"), 256, 512, Some(4));
        assert_eq!(dense.sequence(3, 7), (6, 12, 0));
        assert_eq!(dense.sequence(4, 4), (4, 10, 0));
        assert_eq!(dense.sequence(u64::MAX, 4), (4, 10, 0));
        let pooled = dense.with_picks(3, 2, 128);
        assert_eq!(pooled.sequence(4, 7), (7, 16, 6));
        assert!(pooled.observation(1, 7, false).is_none());
        assert_eq!(
            dense.observation(3, 5, true).unwrap().primary,
            HistoryTraversal::PerRow(Arc::from([3, 4, 4]))
        );
        assert_eq!(
            dense.observation(3, 3, true).unwrap().primary,
            HistoryTraversal::Causal { last_row: 3 }
        );
        assert_eq!(
            dense.observation(3, 3, false).unwrap().primary,
            HistoryTraversal::Uniform(3)
        );
        for domain in [
            Domain::Tokens,
            Domain::Units {
                rate: 3,
                limit: Some(4),
            },
            Domain::Selected { block: 3, top: 2 },
            Domain::CandidateBlocks { rate: 2, units: 3 },
        ] {
            for depth in 0..24u32 {
                for rows in 1..=10 {
                    for window in [None, Some(0), Some(7)] {
                        let expected: u128 = (0..rows)
                            .map(|back| {
                                let d = u64::from(depth)
                                    .saturating_sub(back)
                                    .min(window.unwrap_or(u64::MAX));
                                u128::from(domain.units(d))
                            })
                            .sum();
                        assert_eq!(domain.visits(rows, depth, window), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn segmented_history_keys_retain_boundaries_and_sources() {
        let observed = |a, b| ObservedHistory {
            primary: HistoryTraversal::Segmented {
                cached: vec![Arc::from([a, b])].into(),
                fresh: Arc::from([2]),
                nested: true,
            },
            picked: None,
        };
        let nested = |b, n| HistoryTraversal::Segmented {
            cached: vec![Arc::from([1, 0]), Arc::from([b, 0])].into(),
            fresh: Arc::from([0, n]),
            nested: true,
        };
        assert!(nested(1, 1).covers(2));
        assert!(!nested(1, 2).covers(2));
        assert!(!nested(2, 1).covers(2));
        assert!(!nested(1, 1).covers(1));
        assert!(HistoryTraversal::Causal { last_row: 1 }.covers(2));
        assert!(!HistoryTraversal::Causal { last_row: 1 }.covers(3));
        let a = observed(2, 4);
        let b = observed(3, 3);
        assert_eq!(a.primary.at(0, 1), Some(8));
        assert_eq!(b.primary.at(0, 1), Some(8));
        assert_ne!(a.digest(), b.digest());
        assert_eq!(a.primary.at(0, 2), None);
        assert_eq!(observed(u32::MAX, 1).primary.at(0, 1), None);
        let dual = ObservedHistory {
            picked: Some(HistoryTraversal::Uniform(0)),
            ..a.clone()
        };
        assert_ne!(a.digest(), dual.digest());
    }

    #[test]
    fn recurrent_scan_visits_preserve_zero_rows_order_skew_and_reject_invalid_offsets() {
        let skewed = RecurrentScanVisits::from_offsets(&[0, 64, 64, 80]).unwrap();
        assert_eq!(skewed.as_slice(), &[64, 0, 16]);

        let reversed = RecurrentScanVisits::from_offsets(&[0, 16, 16, 80]).unwrap();
        assert_eq!(reversed.as_slice(), &[16, 0, 64]);

        let balanced = RecurrentScanVisits::from_offsets(&[0, 40, 80]).unwrap();
        assert_eq!(balanced.as_slice(), &[40, 40]);

        let nonzero_base = RecurrentScanVisits::from_offsets(&[10, 74, 74, 90]).unwrap();
        assert_eq!(nonzero_base, skewed);
        assert_eq!(nonzero_base.digest(), skewed.digest());

        // Order, zero-length rows, and skew must all produce distinct values & digests.
        assert_ne!(skewed, reversed);
        assert_ne!(skewed.digest(), reversed.digest());
        assert_ne!(skewed, balanced);
        assert_ne!(skewed.digest(), balanced.digest());

        let without_zero = RecurrentScanVisits::from_offsets(&[0, 64, 80]).unwrap();
        assert_ne!(skewed, without_zero);
        assert_ne!(skewed.digest(), without_zero.digest());

        // Invalid lengths and non-monotone offsets must fail closed with Err.
        assert!(RecurrentScanVisits::from_offsets(&[]).is_err());
        assert!(RecurrentScanVisits::from_offsets(&[0]).is_err());
        assert!(RecurrentScanVisits::from_offsets(&[0, 10, 5]).is_err());

        // Segment-range extraction preserves zero-length rows and rejects negative/inverted bounds.
        let from_ranges =
            RecurrentScanVisits::from_segment_ranges(&[[0, 64], [64, 64], [64, 80]]).unwrap();
        assert_eq!(from_ranges, skewed);
        assert!(RecurrentScanVisits::from_segment_ranges(&[]).is_err());
        assert!(RecurrentScanVisits::from_segment_ranges(&[[-1, 4]]).is_err());
        assert!(RecurrentScanVisits::from_segment_ranges(&[[10, 5]]).is_err());

        // Domain separation from ObservedHistory even for matching numeric counts.
        let kv_per_row = ObservedHistory {
            primary: HistoryTraversal::PerRow(Arc::from([64, 0, 16])),
            picked: None,
        };
        assert_ne!(skewed.digest(), kv_per_row.digest());

        // Backward-compatible tuple-call constructor falls back to primary for all scan ordinals.
        let legacy = RecurrentScanVisits(Arc::from([64u64, 0, 16]));
        assert_eq!(legacy, skewed);
        assert_eq!(legacy.digest(), skewed.digest());
        assert_eq!(legacy.per_scan(), None);
        assert_eq!(legacy.visits_for_scan(0), &[64, 0, 16]);
        assert_eq!(legacy.visits_for_scan(1), &[64, 0, 16]);
        assert_eq!(legacy.visits_for_scan(2), &[64, 0, 16]);
    }

    #[test]
    fn recurrent_scan_visits_per_scan_split_segments_and_digests() {
        let segs = [[0, 64], [64, 64], [64, 80]];
        let plain = RecurrentScanVisits::from_split_segments(&segs, &[0, 0, 0], &[64, 0, 16])
            .unwrap();
        assert_eq!(plain.as_slice(), &[64, 0, 16]);
        assert_eq!(plain.visits_for_scan(0), &[0, 0, 0]);
        assert_eq!(plain.visits_for_scan(1), &[64, 0, 16]);
        assert_eq!(plain.visits_for_scan(2), &[0, 0, 0]);
        assert_eq!(plain.visits_for_scan(3), &[64, 0, 16]);

        // Partial stop + non-empty tape replay produces distinct per-scan slices & digest
        // even with identical primary segment lengths.
        let taped = RecurrentScanVisits::from_split_segments(&segs, &[2, 0, 1], &[48, 0, 10])
            .unwrap();
        assert_eq!(taped.as_slice(), &[64, 0, 16]);
        assert_eq!(taped.visits_for_scan(0), &[2, 0, 1]);
        assert_eq!(taped.visits_for_scan(1), &[48, 0, 10]);
        assert_eq!(taped.visits_for_scan(2), &[16, 0, 6]);
        assert_ne!(plain, taped);
        assert_ne!(plain.digest(), taped.digest());

        let primary_only = RecurrentScanVisits::from_segment_ranges(&segs).unwrap();
        assert_ne!(plain, primary_only);
        assert_ne!(plain.digest(), primary_only.digest());

        // Stop > seg_len clamps cleanly to seg_len with zero suffix.
        let clamped = RecurrentScanVisits::from_split_segments(&[[0, 10]], &[0], &[99]).unwrap();
        assert_eq!(clamped.visits_for_scan(1), &[10]);
        assert_eq!(clamped.visits_for_scan(2), &[0]);

        // Reject invalid inputs fail-closed.
        assert!(RecurrentScanVisits::from_split_segments(&[], &[], &[]).is_err());
        assert!(RecurrentScanVisits::from_split_segments(&segs, &[0, 0], &[64, 0, 16]).is_err());
        assert!(RecurrentScanVisits::from_split_segments(&segs, &[0, 0, 0], &[64, 0]).is_err());
        assert!(RecurrentScanVisits::from_split_segments(&segs, &[-1, 0, 0], &[64, 0, 16]).is_err());
        assert!(RecurrentScanVisits::from_split_segments(&segs, &[0, 0, 0], &[64, -1, 16]).is_err());
        assert!(RecurrentScanVisits::with_per_scan(Arc::from([1u64]), vec![]).is_err());
        assert!(
            RecurrentScanVisits::with_per_scan(Arc::from([1u64, 2]), vec![Arc::from([1u64])])
                .is_err()
        );
    }
}
