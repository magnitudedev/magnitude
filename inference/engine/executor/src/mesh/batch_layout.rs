//! Pure boundaries for lane-major speculative verification. No padded tokens
//! are emitted: slots are logical sequences, rows are anchors plus proposals.
use super::{MESH_VERIFY_ROWS, MESH_WIDTH};

pub(super) fn valid_mesh_widths(widths: &[usize], tokens: usize, budget: usize, cap: usize) -> bool {
    (2..=MESH_WIDTH).contains(&widths.len())
        && tokens <= budget.min(MESH_VERIFY_ROWS)
        && widths.iter().all(|&w| (1..=cap.min(MESH_VERIFY_ROWS)).contains(&w))
        && widths.iter().sum::<usize>() == tokens
}

pub(super) struct LaneRows {
    // Packed row -> (logical sequence index, offset inside that sequence).
    owner: [(usize, usize); MESH_VERIFY_ROWS],
    ends: [usize; MESH_WIDTH],
}

impl LaneRows {
    pub(super) fn checked(widths: impl Iterator<Item = usize>, total: usize) -> Option<Self> {
        let mut result = Self {
            owner: [(0, 0); MESH_VERIFY_ROWS],
            ends: [0; MESH_WIDTH],
        };
        let mut begin = 0usize;
        for (i, width) in widths.enumerate() {
            if width == 0 { return None; }
            let end = begin.checked_add(width)?;
            *result.ends.get_mut(i)? = end;
            for (j, row) in result.owner.get_mut(begin..end)?.iter_mut().enumerate() {
                *row = (i, j);
            }
            begin = end;
        }
        (begin == total && total != 0).then_some(result)
    }

    pub(super) fn owner(&self, idx: usize) -> (usize, usize) {
        self.owner[idx]
    }

    pub(super) fn range(&self, lane: usize) -> std::ops::Range<usize> {
        let from = if lane == 0 { 0 } else { self.ends[lane - 1] };
        from..self.ends[lane]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_r3_variable_rows_and_rejections() {
        let widths = [1, 4, 2, 6, 3];
        assert!(valid_mesh_widths(&widths, 16, 16, 6));
        let plan = LaneRows::checked(widths.iter().copied(), 16).unwrap();
        let accepted = [1, 2, 1, 6, 2];
        let mut ids = Vec::new();
        for (i, w) in widths.iter().copied().enumerate() {
            let span = plan.range(i);
            assert_eq!(span.len(), w);
            for (j, row) in span.clone().enumerate() {
                assert_eq!(plan.owner(row), (i, j));
            }
            ids.extend(span.take(accepted[i]));
        }
        assert_eq!(ids, [0, 1, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14]);
        assert!(!valid_mesh_widths(&widths, 16, 16, 5));
        assert!(!valid_mesh_widths(&widths, 16, 15, 6));
        assert!(!valid_mesh_widths(&[1, 0, 1], 2, 16, 2));
        assert!(!valid_mesh_widths(&[1; 6], 6, 16, 1));
        assert!(!valid_mesh_widths(&[8, 9], 17, 99, 16));
        assert!(valid_mesh_widths(&[1; 5], 5, 5, 1));
        assert!(LaneRows::checked([1, usize::MAX].into_iter(), 1).is_none());
        assert!(LaneRows::checked([3, 3].into_iter(), 5).is_none());
        assert!(LaneRows::checked([3, 0].into_iter(), 3).is_none());
        assert!(LaneRows::checked([1; 6].into_iter(), 6).is_none());
    }
}
