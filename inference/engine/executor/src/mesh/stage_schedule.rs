//! A packed request's anchor and proposals must stay on the same side of a
//! microbatch boundary. A split inside a request would read stale KV and
//! recurrent state on the second microbatch.

use super::super::{MESH_VERIFY_ROWS, MESH_WIDTH};
use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageGroup {
    pub lanes: Range<usize>,
    pub rows: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageSchedule {
    groups: Vec<StageGroup>,
}

impl StageSchedule {
    /// Decode / MTP widths in request order. Minimize the longest stage at
    /// a contiguous lane boundary. Resolve ties in favor of a larger first
    /// group, e.g. five single-token requests split as 3 + 2.
    pub fn plan(widths: &[usize]) -> Result<Self, String> {
        let n = widths.len();
        if !(1..=MESH_WIDTH).contains(&n) || widths.contains(&0) {
            return Err("stage schedule requires nonempty independent lanes".into());
        }
        let total = widths.iter().try_fold(0usize, |a, &b| a.checked_add(b))
            .filter(|&total| total <= MESH_VERIFY_ROWS)
            .ok_or("stage schedule exceeds verification capacity")?;
        if n == 1 {
            return Ok(Self { groups: vec![StageGroup { lanes: 0..1, rows: 0..total }] });
        }
        let (mut lane, mut row, mut prefix) = (0, 0, 0);
        for (i, &width) in widths[..n - 1].iter().enumerate() {
            prefix += width;
            if prefix.max(total - prefix) <= row.max(total - row) {
                lane = i + 1;
                row = prefix;
            }
        }
        Ok(Self {
            groups: vec![
                StageGroup { lanes: 0..lane, rows: 0..row },
                StageGroup { lanes: lane..n, rows: row..total },
            ],
        })
    }

    pub fn groups(&self) -> &[StageGroup] {
        &self.groups
    }

    /// Each pair is indexed by rank and contains the group to run. A group
    /// can enter rank 1 only after its rank-0 output transfer has completed
    /// or an equivalent stream wait has been enqueued.
    pub fn waves(&self) -> impl Iterator<Item = [Option<usize>; 2]> {
        let count = self.groups.len();
        (0..=count).map(move |i| [(i < count).then_some(i), i.checked_sub(1)])
    }

    /// Carry each actual activation or completion ticket across the dependency
    /// edge. Submit the next first stage before waiting on the previous
    /// transfer. Keep each pending readout alive through the final submission.
    /// Both submission callbacks must return owned, drop-safe tickets whose
    /// lifetime covers any outstanding device work, including on failure.
    pub fn submit<T, U, E, Context>(
        &self,
        context: &mut Context,
        mut first: impl FnMut(&mut Context, &StageGroup) -> Result<T, E>,
        mut second: impl FnMut(&mut Context, &StageGroup, T) -> Result<U, E>,
    ) -> Result<Vec<U>, E> {
        let mut outputs = Vec::with_capacity(self.groups.len());
        let mut pending = None;
        for [producer, consumer] in self.waves() {
            let next = producer.map(|i| first(context, &self.groups[i])).transpose()?;
            if let Some(i) = consumer {
                let ticket = pending.take().expect("producer in preceding wave");
                outputs.push(second(context, &self.groups[i], ticket)?);
            }
            pending = next;
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_r5_five_lanes_keep_tokens_and_tickets_in_order() {
        let s = StageSchedule::plan(&[1; 5]).unwrap();
        assert_eq!(s.groups(), &[
            StageGroup { lanes: 0..3, rows: 0..3 },
            StageGroup { lanes: 3..5, rows: 3..5 },
        ]);
        assert_eq!(s.waves().collect::<Vec<_>>(), [
            [Some(0), None], [Some(1), Some(0)], [None, Some(1)],
        ]);
        let mut log = Vec::new();
        let outputs = s.submit(
            &mut log,
            |log, group| {
                log.push((0, group.rows.start));
                Ok::<_, ()>(group.rows.clone())
            },
            |log, group, input| {
                log.push((1, group.rows.start));
                assert_eq!(group.rows, input);
                Ok(input)
            },
        ).unwrap();
        assert_eq!(log, [(0, 0), (0, 3), (1, 0), (1, 3)]);
        assert_eq!(outputs.into_iter().flatten().collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn mesh_r5_stage_widths_and_invalid_inputs() {
        for widths in [&[1][..], &[1, 11, 1], &[4, 4, 4, 2, 2], &[2, 5, 1, 3, 2]] {
            let s = StageSchedule::plan(widths).unwrap();
            let mut next_lane = 0;
            let mut next_row = 0;
            for g in s.groups() {
                assert_eq!((g.lanes.start, g.rows.start), (next_lane, next_row));
                assert_eq!(g.rows.len(), widths[g.lanes.clone()].iter().sum::<usize>());
                next_lane = g.lanes.end;
                next_row = g.rows.end;
            }
            assert_eq!((next_lane, next_row), (widths.len(), widths.iter().sum()));
        }
        for bad in [&[][..], &[0], &[1, 0], &[usize::MAX, 1], &[1; 6], &[MESH_VERIFY_ROWS, 1]] {
            assert!(StageSchedule::plan(bad).is_err());
        }
    }

    #[test]
    fn mesh_r5_stage_failure_drops_submitted_tickets_and_stops_consumers() {
        use std::cell::Cell;
        struct Ticket<'a>(&'a Cell<usize>);
        impl Drop for Ticket<'_> {
            fn drop(&mut self) { self.0.set(self.0.get() + 1); }
        }
        let dropped = Cell::new(0);
        let mut consumers = 0;
        let result = StageSchedule::plan(&[2, 2]).unwrap().submit(
            &mut consumers,
            |_, _| Ok(Ticket(&dropped)),
            |count, _, _| {
                *count += 1;
                Err::<(), _>("transfer failed")
            },
        );
        assert_eq!(result, Err("transfer failed"));
        assert_eq!((dropped.get(), consumers), (2, 1));
    }
}
