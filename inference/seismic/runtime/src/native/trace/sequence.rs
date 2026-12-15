//! Dispatch identity is recorded without hashing in the submission path.
//! Graph traces share the immutable capture across replays. Only a caller
//! comparing completed observations computes a digest.
use super::TracedSubmission;
use sha2::{Digest, Sha256};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Dispatch {
    pub artifact: [u8; 64],
    pub manifest: [u8; 32],
    pub index: usize,
    pub grid: [u64; 3],
    pub block: [u32; 3],
    pub base: [u32; 3],
    pub shared: u32,
    pub indirect: bool,
}

#[derive(Debug, Clone, Default)]
pub struct TraceSequence {
    items: Option<Arc<Vec<Dispatch>>>,
    start: usize,
    end: usize,
}

impl TraceSequence {
    pub(crate) fn push(&mut self, item: Dispatch) {
        let items = self.items.get_or_insert_with(Default::default);
        Arc::get_mut(items).expect("unpublished sequence").push(item);
        self.end += 1;
    }

    pub(crate) fn len(&self) -> usize {
        self.end - self.start
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn split(&mut self, count: usize) -> Self {
        let start = self.start;
        self.start += count.min(self.len());
        Self { items: self.items.clone(), start, end: self.start }
    }

    fn items(&self) -> &[Dispatch] {
        self.items.as_ref().map_or(&[], |items| &items[self.start..self.end])
    }
}

impl TracedSubmission {
    pub fn indirect_dispatches(&self) -> usize {
        self.sequence.items().iter().filter(|d| d.indirect).count()
    }

    /// One unit's ordered executable and dispatch envelope, ignoring batch
    /// boundaries, only when the window repeats exactly. No claims about
    /// input values, device-resolved indirect work or scheduling edges.
    pub fn launch_digest(submissions: &[Self], units: usize) -> Option<String> {
        let total = submissions.iter().try_fold(0usize, |n, s| {
            (s.dispatches == s.sequence.len()).then(|| n.checked_add(s.dispatches))?
        })?;
        if units == 0 || total == 0 || total % units != 0 {
            return None;
        }
        let mut launches = submissions.iter().flat_map(|s| s.sequence.items());
        let first = launches.by_ref().take(total / units).collect::<Vec<_>>();
        if !launches.zip(first.iter().cycle()).all(|(a, &b)| a == b) {
            return None;
        }
        let mut digest = Sha256::new();
        digest.update(b"seismic.ordered_launch_envelopes.v1");
        for launch in first {
            digest.update(launch.artifact);
            digest.update(launch.manifest);
            digest.update((launch.index as u64).to_le_bytes());
            for n in launch.grid { digest.update(n.to_le_bytes()); }
            for n in launch.block.into_iter().chain(launch.base) { digest.update(n.to_le_bytes()); }
            digest.update(launch.shared.to_le_bytes());
            digest.update([u8::from(launch.indirect)]);
        }
        Some(digest.finalize().iter().map(|byte| format!("{byte:02x}")).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batch(ids: &[usize]) -> TracedSubmission {
        let mut sequence = TraceSequence::default();
        for &index in ids {
            sequence.push(Dispatch {
                artifact: [42; 64], manifest: [7; 32], index, grid: [1; 3], block: [32, 1, 1],
                base: [0; 3], shared: 0, indirect: index == 3,
            });
        }
        TracedSubmission {
            sequence, dispatches: ids.len(), graph_replays: 0, launches: vec![], queue: vec![],
            encode_start: 0., committed: 0., device: (0., 0.),
        }
    }

    #[test]
    fn repeated_launch_digest_ignores_packing_and_rejects_mixed_steps() {
        let digest = TracedSubmission::launch_digest;
        let unit = batch(&[1, 2, 3]);
        assert_eq!(unit.indirect_dispatches(), 1);
        let one = digest(&[unit], 1);
        assert!(one.is_some());
        assert_eq!(one, digest(&[batch(&[1, 2]), batch(&[3, 1, 2, 3])], 2));
        assert_ne!(one, digest(&[batch(&[1, 3, 2])], 1));
        assert_eq!(digest(&[batch(&[1, 2, 3, 1, 3, 2])], 2), None);
        assert_eq!(digest(&[batch(&[1, 2, 3])], 2), None);
        let mut changed = batch(&[1, 2, 3]);
        let items = Arc::get_mut(changed.sequence.items.as_mut().unwrap()).unwrap();
        items[2].indirect = false;
        assert_ne!(one, digest(&[changed], 1));
    }
}
