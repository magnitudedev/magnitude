//! On packed layer-split verification only, write independent control payloads
//! to the two devices concurrently. All native uploads keep their synchronous
//! fences. The worker re-joins before the first graph can be attached.
use super::{ControlSlab, NativeGraphSlot, NativePort, RankLaunchPool};
use std::sync::OnceLock;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MAGNITUDE_MESH_UPLOAD_PAIR").is_some_and(|v| v == "1"))
}

pub(super) struct Entry {
    pub tokens: Vec<u8>,
    pub kept: Option<Vec<u8>>,
}

struct Job<'a> {
    slot: &'a mut NativeGraphSlot,
    tokens: &'a NativePort,
    kept: Option<&'a NativePort>,
    entry: &'a Entry,
    slab: &'a mut ControlSlab,
}

impl Job<'_> {
    fn write(self) -> Result<(), String> {
        self.slot.write_input(self.tokens, &self.entry.tokens)
            .map_err(|e| format!("write entry tokens: {e}"))?;
        match (self.kept, &self.entry.kept) {
            (Some(port), Some(bytes)) => self.slot.write_input(port, bytes)
                .map_err(|e| format!("write entry kept_tokens: {e}"))?,
            (None, None) => (),
            _ => return Err("mesh paired kept tokens port mismatch".into()),
        }
        self.slab.flush()
    }
}

fn finish(outcomes: Vec<Result<Result<(), String>, String>>) -> Result<(), String> {
    if outcomes.len() != 2 {
        return Err("invalid paired upload result count".into());
    }
    let mut failures = Vec::new();
    for (index, outcome) in outcomes.into_iter().enumerate() {
        if let Err(e) = outcome.and_then(|value| value) {
            failures.push(format!("control upload rank {index}: {e}"));
        }
    }
    if failures.is_empty() { Ok(()) } else { Err(failures.join(", ")) }
}

pub(super) fn upload(
    pool: &RankLaunchPool,
    ranks: &mut [super::ShardedRank],
    key: super::ShardedClassKey,
    payloads: &[Entry],
) -> Result<(), String> {
    if ranks.len() != 2 || pool.workers.len() != 1 || payloads.len() != 2 {
        return Err("paired control upload shape changed".into());
    }
    let mut jobs = Vec::with_capacity(2);
    for (rank, entry) in ranks.iter_mut().zip(payloads) {
        let graph = rank.graphs.get_mut(&key).ok_or("missing control graph")?;
        let job = Job {
            slot: &mut graph.entry.slot,
            tokens: &graph.entry.tokens_port,
            kept: graph.entry.kept_tokens_port.as_ref(),
            entry,
            slab: &mut graph.control_slab,
        };
        jobs.push(move || job.write());
    }
    finish(pool.run_scoped(jobs))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mesh_r16_paired_upload_checks_both_ranks() {
        assert!(finish(vec![Ok(Ok(())), Ok(Ok(()))]).is_ok());
        assert!(finish(vec![Ok(Ok(()))]).is_err());
        let message = finish(vec![Err("worker".into()), Ok(Err("DMA".into()))]).unwrap_err();
        assert!(message.contains("rank 0: worker") && message.contains("rank 1: DMA"));
    }

    #[test]
    fn mesh_r16_paired_upload_waits_for_peer_after_failure() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let pool = RankLaunchPool::<seismic::CompiledWholeStep>::try_new(2).unwrap();
        let complete = AtomicUsize::new(0);
        let tasks = [false, true].map(|success| {
            let count = &complete;
            move || {
                count.fetch_add(1, Ordering::Relaxed);
                if success { Ok(()) } else { Err("first".to_owned()) }
            }
        });
        assert!(finish(pool.run_scoped(Vec::from(tasks))).is_err());
        assert_eq!(complete.load(Ordering::Relaxed), 2);
    }
}
