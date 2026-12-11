//! Row range helpers for specialization partitioning.

use std::ops::Range;

/// Every row count: the rows of an entry whose launches take any.
pub(crate) const EVERY_ROW: Range<u64> = 1..u64::MAX;

/// The smallest contiguous range covering both `left` and `right`.
pub(crate) fn union_range(left: Range<u64>, right: Range<u64>) -> Range<u64> {
    left.start.min(right.start)..left.end.max(right.end)
}

/// The intersection of `left` and `right`, or `None` when they are disjoint.
pub(crate) fn intersect_range(left: Range<u64>, right: Range<u64>) -> Option<Range<u64>> {
    let start = left.start.max(right.start);
    let end = left.end.min(right.end);
    (start < end).then_some(start..end)
}

/// Narrow `entry_served` to `caller_served` when their intersection is
/// non-empty; otherwise retain `entry_served`.
pub(crate) fn narrow_served(entry_served: Range<u64>, caller_served: Range<u64>) -> Range<u64> {
    intersect_range(entry_served.clone(), caller_served).unwrap_or(entry_served)
}
