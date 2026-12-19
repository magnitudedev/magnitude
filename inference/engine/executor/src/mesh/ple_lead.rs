//! Reserve known rank-zero PLE rows before the two control uploads.
//! This guard owns only unbound reads. The regular step guard takes over
//! exactly once, after rank setup and before any reader graph can be issued.
use super::{QueuedNGramReads, QueuedReadState};
use std::sync::OnceLock;
use std::time::Instant;

pub(super) fn enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("MAGNITUDE_MESH_PLE_LEAD").is_some_and(|v| v == "1"))
}

#[derive(Default)]
pub(super) struct Pending {
    queued: Option<QueuedNGramReads>,
    sampled: Option<(Instant, u128, u64)>,
}

impl Pending {
    pub(super) fn reserve(
        &mut self, round: u64, sample: bool,
        prepare: impl FnOnce(&mut QueuedNGramReads) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.queued.is_some() {
            return Err("rank 0 PLE already staged".into());
        }
        let started = sample.then(Instant::now);
        let q = self.queued.insert(QueuedNGramReads::new());
        prepare(q)?;
        if q.early.is_empty() {
            self.queued = None;
            return Ok(());
        }
        q.early_ranks = 1;
        if let Some(t) = started {
            self.sampled = Some((t, t.elapsed().as_micros(), round));
        }
        Ok(())
    }

    pub(super) fn deliver(mut self) -> QueuedNGramReads {
        let reads = self.queued.take().unwrap_or_else(QueuedNGramReads::new);
        if let Some((start, queue_us, round)) = self.sampled {
            let lead = start.elapsed().as_micros().saturating_sub(queue_us);
            eprintln!("mesh-ple-lead round={round} rank=0 entries={} queue_us={queue_us} ahead_us={lead}",
                reads.early.len());
        }
        reads
    }

    fn cancel(&mut self) -> Result<(), String> {
        let Some(q) = self.queued.take() else { return Ok(()) };
        // Only pending reads can be abandoned without a device fence. Any
        // future violation must take the existing uncertain/quarantine path.
        if q.entries.iter().any(|e| e.state != QueuedReadState::Pending) {
            q.finish(false, "unexpected issued PLE while uploading controls")?;
            return Err("PLE issued before handover".into());
        }
        q.finish(true, "rank 0 PLE refused before submission")
    }

    pub(super) fn refuse(mut self, cause: String) -> String {
        match self.cancel() {
            Ok(()) => cause,
            Err(e) => format!("{cause}; rank 0 PLE cancellation: {e}"),
        }
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if let Err(e) = self.cancel() {
            eprintln!("mesh-ple-lead unexpected early exit: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mesh_r21_empty_first_rank_does_not_skip_later_tables() {
        let mut lead = Pending::default();
        lead.reserve(1, true, |_| Ok(())).unwrap();
        let reads = lead.deliver();
        assert_eq!(reads.early_ranks, 0);
        assert!(reads.entries.is_empty());
    }

    #[test]
    fn mesh_r21_partial_queue_error_owned_until_refusal() {
        let mut lead = Pending::default();
        let error = lead.reserve(1, true, |_| Err("prepare failure".into())).unwrap_err();
        assert!(lead.reserve(1, false, |_| panic!("duplicate")).is_err());
        assert_eq!(lead.refuse(error), "prepare failure");
    }

    #[test]
    fn mesh_r21_untaken_reservations_cancel_once() {
        let mut lead = Pending::default();
        let _ = lead.reserve(1, false, |_| Err("upload cancelled".into()));
        assert!(lead.queued.is_some());
        lead.cancel().unwrap();
        assert!(lead.queued.is_none());
        assert!(lead.cancel().is_ok());
    }
}
