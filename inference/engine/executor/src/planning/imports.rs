use super::WeightPlan;

/// The source-storage schedule and admission share this bound. A batch holds
/// its weights' staged uploads; their sum cannot exceed the largest planned
/// source. Streamed tables contribute upload slots, never their complete
/// stored extent.
pub(crate) struct ImportPlan {
    source_bytes: u64,
}

impl ImportPlan {
    pub(crate) fn new<'a>(weights: impl IntoIterator<Item = &'a WeightPlan>) -> Self {
        Self {
            source_bytes: weights
                .into_iter()
                .map(|weight| weight.source_bytes)
                .max()
                .unwrap_or(0),
        }
    }

    /// The most source storage a batch holds at once.
    pub(crate) fn peak_bytes(&self) -> u64 {
        self.source_bytes
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(source_bytes: u64) -> Self {
        Self { source_bytes }
    }

    /// How many of `sources` (each a source's file and staged bytes), a
    /// prefix from one file, one batch imports: each source fits by its
    /// WeightPlan, and further sources join while all of the batch's uploads
    /// fit the same bound. None for no sources.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn batch<K: PartialEq>(&self, sources: impl IntoIterator<Item = (K, u64)>) -> Option<usize> {
        self.batch_within(
            sources.into_iter().map(|(file, bytes)| (file, bytes, bytes)),
            self.source_bytes,
            self.source_bytes,
        )
    }

    /// Pipelined batching variant of [`Self::batch`]: takes `(file, staged_bytes, source_bytes)`
    /// for each remaining weight and packs a prefix from one file whose sum of
    /// `staged_bytes` stays within `staged_cap` and whose sum of `source_bytes`
    /// stays within `total_cap`. Always admits at least the first item when
    /// `sources` is nonempty so a single weight larger than `staged_cap` (but
    /// within [`Self::peak_bytes`]) forms a solo batch after any in-flight
    /// batch drains.
    pub(crate) fn batch_within<K: PartialEq>(
        &self,
        sources: impl IntoIterator<Item = (K, u64, u64)>,
        staged_cap: u64,
        total_cap: u64,
    ) -> Option<usize> {
        let mut sources = sources.into_iter();
        let (file, mut staged, mut total) = sources.next()?;
        let mut len = 1;
        for (next_file, next_staged, next_total) in sources {
            let Some(sum_staged) = staged.checked_add(next_staged) else {
                break;
            };
            let Some(sum_total) = total.checked_add(next_total) else {
                break;
            };
            if next_file == file && sum_staged <= staged_cap && sum_total <= total_cap {
                staged = sum_staged;
                total = sum_total;
                len += 1;
            } else {
                break;
            }
        }
        Some(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_share_the_bound_and_stop_at_files() {
        let plan = ImportPlan { source_bytes: 100 };
        assert_eq!(plan.batch([(0, 40), (0, 40), (0, 20), (0, 1)]), Some(3));
        assert_eq!(plan.batch([(0, 60), (0, 41)]), Some(1));
        assert_eq!(plan.batch([(0, 40), (1, 40)]), Some(1));
        assert_eq!(plan.batch(std::iter::empty::<(u8, u64)>()), None);
    }

    #[test]
    fn batch_within_enforces_double_buffered_staged_and_total_caps() {
        let plan = ImportPlan { source_bytes: 100 };
        let pipeline_target = plan.peak_bytes() / 2;
        // Normal staged weights pack into `pipeline_target = 50` so two
        // concurrent batches never exceed `peak_bytes() = 100`.
        assert_eq!(
            plan.batch_within(
                [(0, 30, 30), (0, 20, 20), (0, 25, 25), (0, 25, 25)],
                pipeline_target,
                plan.peak_bytes(),
            ),
            Some(2),
        );
        // A single giant weight (> pipeline_target, <= peak_bytes) forms a solo
        // batch after the in-flight batch drains.
        assert_eq!(
            plan.batch_within([(0, 80, 80), (0, 10, 10)], pipeline_target, plan.peak_bytes()),
            Some(1),
        );
        // Zero-copy mapped weights (`staged = 0`) still bound batch size by
        // `total_cap` and stop at file boundaries so GPU batches overlap cleanly.
        assert_eq!(
            plan.batch_within(
                [(0, 0, 40), (0, 0, 40), (0, 0, 40)],
                pipeline_target,
                plan.peak_bytes(),
            ),
            Some(2),
        );
        assert_eq!(
            plan.batch_within(
                [(0, 0, 30), (1, 0, 30)],
                pipeline_target,
                plan.peak_bytes(),
            ),
            Some(1),
        );
        assert_eq!(
            plan.batch_within(
                std::iter::empty::<(u8, u64, u64)>(),
                pipeline_target,
                plan.peak_bytes(),
            ),
            None,
        );
    }
}
