//! Two CUDA ranks, two independent spans of a packed target pass.
//! Both ranks own parts of each layer. Keep the GEMMs and expert grouping
//! intact and pipeline transfer + reduction at their dependency boundaries.
use seismic_collectives::{CollectiveGroup, ReduceWriteMode};
use std::ffi::c_void;

pub(super) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("MAGNITUDE_MESH_PIPELINE").as_deref() == Ok("1"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    first: usize,
    rows: usize,
}

#[derive(Debug)]
pub(super) struct DecodePipe {
    spans: [Span; 2],
    rows: usize,
    pub(super) started: bool,
    pub(super) barriers: usize,
    pub(super) elements: usize,
}

impl DecodePipe {
    /// Minimize the longest transfer without splitting a request's verification
    /// rows. In particular, five equal lanes run as 3+2, without a dummy KV.
    pub(super) fn plan(widths: &[usize]) -> Option<Self> {
        let rows: usize = widths.iter().try_fold(0usize, |acc, &w| acc.checked_add(w))?;
        if !(2..=5).contains(&widths.len()) || widths.contains(&0) || rows > 16 {
            return None;
        }
        let mut end = 0;
        let mut best = 0;
        for &w in &widths[..widths.len() - 1] {
            end += w;
            if (rows - end).abs_diff(end) <= (rows - best).abs_diff(best) {
                best = end;
            }
        }
        let mut spans = [Span { first: 0, rows: best }, Span { first: best, rows: rows - best }];
        // Reserve the larger stride first. The second start must never grow
        // the shared copy-engine backing under an in-flight DMA.
        if spans[0].rows < spans[1].rows { spans.swap(0, 1); }
        Some(Self { spans, rows, started: false, barriers: 0, elements: 0 })
    }

    pub(super) fn group_rows(&self) -> [usize; 2] {
        self.spans.map(|span| span.rows)
    }

    /// # Safety
    /// Two live CUDA contexts, each holding contiguous F32 partial and
    /// destination allocations for the full pass. Keep the graph class
    /// and compute streams alive until drain, including on partial errors.
    pub(super) unsafe fn enqueue(
        &mut self, group: &mut CollectiveGroup, count: usize, src: &[u64], dst: &[u64],
        streams: &[*mut c_void], mode: ReduceWriteMode,
    ) -> Result<(), String> {
        if streams.len() != 2 || src.len() != 2 || dst.len() != 2 ||
            count == 0 || count % self.rows != 0 || count > u32::MAX as usize {
            return Err("invalid dual CUDA reduction geometry".into());
        }
        let cols = count / self.rows;
        let mut inputs = [[0u64; 2]; 2];
        let mut outputs = [[0u64; 2]; 2];
        let mut counts = [0usize; 2];
        for (i, span) in self.spans.iter().enumerate() {
            let offset = (span.first * cols) as u64 * 4;
            counts[i] = span.rows * cols;
            for rank in 0..2 {
                inputs[i][rank] = src[rank].checked_add(offset).ok_or("partial offset overflow")?;
                outputs[i][rank] = dst[rank].checked_add(offset).ok_or("residual offset overflow")?;
            }
        }
        self.started = true;
        // A and B both begin before waiting on either. Dedicated TX/RX
        // streams can transfer B while A is received and reduced. No host
        // fence between groups, or between successive layers.
        for i in 0..2 {
            unsafe {
                group.pipelined_all_reduce_start(i, counts[i], &inputs[i], streams, false)
            }.map_err(|e| format!("group {i} transfer: {e}"))?;
        }
        for i in 0..2 {
            unsafe {
                group.pipelined_all_reduce_finish_with_mode(
                    i, counts[i], &inputs[i], &outputs[i], streams, mode,
                )
            }.map_err(|e| format!("group {i} reduce: {e}"))?;
        }
        self.barriers += 1;
        self.elements += count;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_r4_pipeline_uneven_five_and_offsets() {
        assert_eq!(DecodePipe::plan(&[1; 5]).unwrap().group_rows(), [3, 2]);
        assert_eq!(DecodePipe::plan(&[4, 4, 4, 2, 2]).unwrap().group_rows(), [8, 8]);
        for widths in [&[1, 11, 1][..], &[3, 1, 5, 2, 4], &[1, 2], &[8, 2, 2, 2, 2]] {
            let p = DecodePipe::plan(widths).unwrap();
            assert!(p.spans[0].rows >= p.spans[1].rows);
            let mut seen = [0u8; 16];
            for span in p.spans {
                for row in &mut seen[span.first..span.first + span.rows] { *row += 1; }
            }
            assert!(seen[..p.rows].iter().all(|v| *v == 1));
            assert!(seen[p.rows..].iter().all(|v| *v == 0));
        }
        assert!(DecodePipe::plan(&[0, 3]).is_none());
        assert!(DecodePipe::plan(&[9, 8]).is_none());
        assert!(DecodePipe::plan(&[1; 6]).is_none());
        assert!(DecodePipe::plan(&[usize::MAX, 2]).is_none());
    }
}
