use super::{Holding, WeightPlan, WeightStorageIdentity};
use std::collections::HashSet;

/// Maximum number of largest whole-device weights imported ahead of the
/// sequential file-order pass to eliminate outlier load-time upload peaks
/// (such as large-vocabulary `output.weight` or `token_embd.weight` coexisting
/// with every transformer block during import).
const MAX_FRONT_WEIGHTS: usize = 4;

/// The source-storage schedule and admission share this bound.
///
/// A small prefix of the largest whole-device weights (`front`, at most
/// [`MAX_FRONT_WEIGHTS`] unique tensors, ordered descending by `source_bytes`)
/// may be imported one-by-one *before* the rest of the component's weights are
/// claimed or allocated, dropping each front upload buffer immediately after
/// its tensor lands. All remaining weights then stream in sequential file
/// order under the tighter `tail_source_bytes` batch bound.
///
/// For whole-device weights totaling `T` resident bytes:
/// - Front peak: `P_front = max_{i in front} (sum_{j <= i} r_j + s_i)`
/// - Tail peak:  `P_tail  = T + tail_source_bytes`
/// - Device peak above `T`: `device_overhead_bytes = max(P_front, P_tail) - T`
/// - Peak host staging & single upload allocation: `max_source_bytes = max(s_i)`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportPlan {
    front: Vec<WeightStorageIdentity>,
    tail_source_bytes: u64,
    device_overhead_bytes: u64,
    max_source_bytes: u64,
}

impl ImportPlan {
    /// Whether `weight` is eligible for whole-device front-loading
    /// (`!placed_on_host` and `Holding::Whole`). Single owner shared by
    /// [`ImportPlan::staged`] and target front-weight lookup.
    pub fn is_front_candidate(weight: &WeightPlan) -> bool {
        !weight.placed_on_host() && weight.holding == Holding::Whole
    }

    pub(crate) fn new<'a>(weights: impl IntoIterator<Item = &'a WeightPlan>) -> Self {
        Self::staged(weights, |weight| weight.resident_bytes)
    }

    /// Derive the optimal front/tail import schedule over `weights`, using
    /// `resident_bytes` for each unique whole-device weight's physical device
    /// storage demand.
    pub(crate) fn staged<'a>(
        weights: impl IntoIterator<Item = &'a WeightPlan>,
        resident_bytes: impl Fn(&WeightPlan) -> u64,
    ) -> Self {
        let mut seen = HashSet::new();
        let mut max_source_bytes = 0u64;
        let mut non_whole_max_source = 0u64;
        let mut whole: Vec<(WeightStorageIdentity, u64, u64)> = Vec::new();
        for weight in weights {
            max_source_bytes = max_source_bytes.max(weight.source_bytes);
            if Self::is_front_candidate(weight) {
                let id = weight.storage_identity();
                if seen.insert(id.clone()) {
                    whole.push((id, resident_bytes(weight), weight.source_bytes));
                }
            } else {
                non_whole_max_source = non_whole_max_source.max(weight.source_bytes);
            }
        }
        // Descending by `source_bytes` (tie-break: smaller resident first,
        // preserving input order via stable sort) is provably peak-optimal
        // for whole-tensor import ordering.
        whole.sort_by(|a, b| b.2.cmp(&a.2).then(a.1.cmp(&b.1)));

        let total_whole_resident: u64 = whole
            .iter()
            .fold(0u64, |acc, &(_, resident, _)| acc.saturating_add(resident));
        let max_k = MAX_FRONT_WEIGHTS.min(whole.len());

        // Precompute suffix maximum of `source_bytes` over `whole[k..]`.
        let mut suffix_max = vec![non_whole_max_source; whole.len() + 1];
        for i in (0..whole.len()).rev() {
            suffix_max[i] = suffix_max[i + 1].max(whole[i].2);
        }

        let mut best_k = 0usize;
        let mut best_tail = suffix_max[0];
        let mut best_peak = total_whole_resident.saturating_add(best_tail);

        let mut prefix_resident = 0u64;
        let mut front_peak = 0u64;
        for k in 1..=max_k {
            let (_, resident, source) = whole[k - 1];
            prefix_resident = prefix_resident.saturating_add(resident);
            front_peak = front_peak.max(prefix_resident.saturating_add(source));
            let tail = suffix_max[k];
            let peak = front_peak.max(total_whole_resident.saturating_add(tail));
            if peak < best_peak {
                best_k = k;
                best_tail = tail;
                best_peak = peak;
            }
        }

        let front = whole
            .into_iter()
            .take(best_k)
            .map(|(id, _, _)| id)
            .collect();
        let device_overhead_bytes = best_peak.saturating_sub(total_whole_resident);
        Self {
            front,
            tail_source_bytes: best_tail,
            device_overhead_bytes,
            max_source_bytes,
        }
    }

    /// Unique whole-device weights to import one-by-one before the sequential
    /// file-order pass (at most [`MAX_FRONT_WEIGHTS`], descending by
    /// `source_bytes`).
    pub fn front(&self) -> &[WeightStorageIdentity] {
        &self.front
    }

    /// Upload window bound for the sequential tail pass after [`Self::front`]
    /// weights are resident (`<= device_overhead_bytes <= peak_bytes`).
    pub fn tail_bytes(&self) -> u64 {
        self.tail_source_bytes
    }

    /// Peak device memory above total resident weight bytes across the full
    /// staged import (`max(P_front, T + tail_bytes) - T`).
    pub fn device_overhead_bytes(&self) -> u64 {
        self.device_overhead_bytes
    }

    /// Largest single source upload across all weights (host staging peak and
    /// single-allocation bound).
    pub fn peak_bytes(&self) -> u64 {
        self.max_source_bytes
    }

    /// How many of `sources` (each a source's file and staged bytes), a
    /// prefix from one file, one batch imports: each source fits by its
    /// WeightPlan, and further sources join while all of the batch's uploads
    /// fit `max_source_bytes`. None for no sources.
    pub(crate) fn batch<K: PartialEq>(&self, sources: impl IntoIterator<Item = (K, u64)>) -> Option<usize> {
        let mut sources = sources.into_iter();
        let (file, mut staged) = sources.next()?;
        let mut len = 1;
        for (next_file, bytes) in sources {
            match staged.checked_add(bytes) {
                Some(next) if next_file == file && next <= self.max_source_bytes => staged = next,
                _ => break,
            }
            len += 1;
        }
        Some(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::{ArtifactComponent, ArtifactComponentKind};
    use magnitude_family_contracts::{
        ArtifactIdentity, SublayerIndex, WeightDescriptor, WeightKind, WeightRole, WeightScope,
    };
    use seismic::Element;

    fn whole_weight(name: &str, layer: u32, source_bytes: u64, resident_bytes: u64) -> WeightPlan {
        let descriptor = WeightDescriptor::stored(name, [1, 1]);
        WeightPlan {
            role: WeightRole {
                scope: WeightScope::TargetSublayer(SublayerIndex { block: layer, sublayer: 1 }),
                kind: WeightKind::ExpertUp,
            },
            component: ArtifactComponent {
                kind: ArtifactComponentKind::Target,
                identity: ArtifactIdentity([1; 32]),
            },
            source: Element::f32(),
            upload: Element::f32(),
            resident: Element::f32(),
            shape: vec![1, 1],
            descriptor,
            source_bytes,
            resident_bytes,
            scale: None,
            bound: 0,
            holding: Holding::Whole,
            slice: crate::mesh::AxisSlice::Full,
        }
    }

    #[test]
    fn batches_share_the_bound_and_stop_at_files() {
        let plan = ImportPlan {
            front: Vec::new(),
            tail_source_bytes: 100,
            device_overhead_bytes: 100,
            max_source_bytes: 100,
        };
        assert_eq!(plan.batch([(0, 40), (0, 40), (0, 20), (0, 1)]), Some(3));
        assert_eq!(plan.batch([(0, 60), (0, 41)]), Some(1));
        assert_eq!(plan.batch([(0, 40), (1, 40)]), Some(1));
        assert_eq!(plan.batch(std::iter::empty::<(u8, u64)>()), None);
    }

    /// Issue #828 (Muse Glimmer 1.5 30B IQ3_XXS on 12 GB GPU): front-loading
    /// the single 756.5 MB `output.weight` before the 52 transformer blocks
    /// (max 50.9 MB) reduces peak device upload overhead from 756.5 MB down to
    /// 50.9 MB (-705.6 MB) while preserving `peak_bytes()` (756.5 MB) for host
    /// staging and single-allocation bounds.
    #[test]
    fn front_loading_large_output_weight_eliminates_load_time_vram_spike() {
        let output = whole_weight("output.weight", 0, 756_467_712, 756_467_712);
        let mut weights = vec![output.clone()];
        for layer in 1..=156 {
            weights.push(whole_weight(
                &format!("blk.{layer}.ffn_down.weight"),
                layer,
                50_878_464,
                53_993_472,
            ));
        }
        let plan = ImportPlan::new(weights.iter());
        assert_eq!(plan.front(), &[output.storage_identity()]);
        assert_eq!(plan.tail_bytes(), 50_878_464);
        assert_eq!(plan.device_overhead_bytes(), 50_878_464);
        assert_eq!(plan.peak_bytes(), 756_467_712);
    }

    /// When both `token_embd.weight` and `output.weight` are whole-resident
    /// (e.g. Metal `Rows32`), both are placed in `front()` (k = 2) so device
    /// overhead still drops to the block weight ceiling.
    #[test]
    fn front_loading_picks_two_large_weights_when_both_are_whole_resident() {
        let embd = whole_weight("token_embd.weight", 0, 756_467_712, 756_467_712);
        let output = whole_weight("output.weight", 1, 756_467_712, 756_467_712);
        let mut weights = vec![embd.clone(), output.clone()];
        for layer in 2..=60 {
            weights.push(whole_weight(
                &format!("blk.{layer}.ffn_down.weight"),
                layer,
                50_878_464,
                53_993_472,
            ));
        }
        let plan = ImportPlan::new(weights.iter());
        assert_eq!(plan.front().len(), 2);
        assert!(plan.front().contains(&embd.storage_identity()));
        assert!(plan.front().contains(&output.storage_identity()));
        assert_eq!(plan.tail_bytes(), 50_878_464);
        assert_eq!(plan.device_overhead_bytes(), 50_878_464);
        assert_eq!(plan.peak_bytes(), 756_467_712);
    }

    /// When a single large weight's own `resident + source` dominates total
    /// resident weights, `device_overhead_bytes()` equals `front_peak - T`
    /// (`>= tail_bytes()`), never under-counting the front stage's peak.
    #[test]
    fn front_peak_bounds_device_overhead_on_small_models() {
        let output = whole_weight("output.weight", 0, 500, 500);
        let layer = whole_weight("blk.0.ffn.weight", 1, 100, 200);
        let plan = ImportPlan::new([&output, &layer]);
        // T = 700; k=0 peak = 700 + 500 = 1200; k=1 front_peak = 500 + 500 = 1000,
        // tail_peak = 700 + 100 = 800 -> peak = 1000 -> overhead = 300.
        assert_eq!(plan.front(), &[output.storage_identity()]);
        assert_eq!(plan.tail_bytes(), 100);
        assert_eq!(plan.device_overhead_bytes(), 300);
        assert_eq!(plan.peak_bytes(), 500);
    }

    /// Single-weight or uniform-weight components keep `front()` empty.
    #[test]
    fn uniform_or_single_weight_components_keep_front_empty() {
        let single = whole_weight("only.weight", 0, 500, 500);
        let plan = ImportPlan::new([&single]);
        assert!(plan.front().is_empty());
        assert_eq!(plan.tail_bytes(), 500);
        assert_eq!(plan.device_overhead_bytes(), 500);
        assert_eq!(plan.peak_bytes(), 500);
    }

    #[test]
    fn front_candidate_excludes_streamed_and_host_placed_weights() {
        let mut streamed = whole_weight("token_embd.weight", 0, 0, 4096);
        streamed.holding = Holding::Streamed(crate::planning::StreamedRows {
            table_rows: 1024,
            staging_rows: 0,
            landing_rows: 0,
            directory: crate::planning::DirectoryForm::Dense,
            fill: crate::planning::TableFill::Stored,
        });
        let whole_device = whole_weight("token_embd.weight", 0, 756_467_712, 756_467_712);
        assert_eq!(streamed.storage_identity(), whole_device.storage_identity());
        assert!(!ImportPlan::is_front_candidate(&streamed));
        assert!(ImportPlan::is_front_candidate(&whole_device));

        let layer = whole_weight("blk.0.ffn_down.weight", 1, 50_878_464, 53_993_472);
        let weights = [streamed, whole_device.clone(), layer];
        let plan = ImportPlan::new(weights.iter());
        assert_eq!(plan.front(), &[whole_device.storage_identity()]);
        let picked = weights
            .iter()
            .find(|w| ImportPlan::is_front_candidate(w) && w.storage_identity() == plan.front()[0])
            .unwrap();
        assert_eq!(picked.holding, Holding::Whole);
        assert!(!picked.placed_on_host());
    }
}
