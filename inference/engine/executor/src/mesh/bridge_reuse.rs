//! Reuse the final rank-1 residual download for the embedded MTP head.
//! Only counters survive a verification. The bytes and their destination
//! witness stay in the stack frame that performed the handoff.

use super::{Element, ShardedRank, Tensor};
use crate::FeatureRows;

pub(super) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("MAGNITUDE_MESH_BRIDGE_REUSE").is_some_and(|v| v == "1"))
}

/// Width of the actual streams port, before the HC collapse. In particular
/// the decoder hidden width alone would truncate a low-rank HC residual.
pub(super) fn width(first: &ShardedRank, last: &ShardedRank) -> Option<u64> {
    let geometry = first.streams?;
    if first.rank != 0 || last.rank != 1 || last.streams != Some(geometry)
        || first.device.backend() != seismic::BackendName::Cuda
        || last.device.backend() != seismic::BackendName::Cuda
        || geometry.low_rank().is_none() || first.definition.draft.is_some()
        || !first.definition.head.as_ref()?.residual_conditioning()
    {
        return None;
    }
    geometry.hidden.checked_mul(geometry.streams)
}

/// The destination is the fresh full tensor constructed by Tensor::from_host
/// for rank 0. Keeping its handle guards against an unrelated tensor having
/// the same address after storage recycling. This is never a writable cache.
pub(super) struct Residual {
    destination: Tensor,
    bytes: Vec<u8>,
}

impl Residual {
    pub(super) fn capture(
        source: &Tensor,
        destination: &Tensor,
        rows: u64,
        width: u64,
        bytes: Vec<u8>,
    ) -> Option<Self> {
        let size = rows.checked_mul(width)?.checked_mul(4)?;
        if size == 0 || bytes.len() as u64 != size
            || source.element() != Element::f32() || destination.element() != Element::f32()
            || source.extents() != [rows, width] || destination.extents() != source.extents()
            || source.byte_len() != size || destination.byte_len() != size
            || destination.storage_bytes() != size || source.shares_allocation(destination)
        {
            return None;
        }
        Some(Self { destination: destination.clone(), bytes })
    }

    /// The original read_to_host already canonicalized the F32 bytes. The
    /// whole destination subsequently serves only as a read-only HC input.
    /// Require the exact full view here, even when two tensors have the
    /// same shape and happen to contain identical values.
    fn into_features(self, actual: &Tensor, rows: usize) -> Option<FeatureRows> {
        let dst = &self.destination;
        if !dst.shares_allocation(actual) || dst.element() != actual.element()
            || dst.extents() != actual.extents() || dst.strides() != actual.strides()
            || dst.byte_len() != actual.byte_len() || actual.extents()[0] != rows as u64
        {
            return None;
        }
        FeatureRows::new(self.bytes.into(), rows).ok()
    }
}

#[derive(Default)]
pub(super) struct Totals {
    checked: u64,
    hits: u64,
    avoided: u64,
}

impl Totals {
    /// Only successful substitutions avoid a rank-0 feature read. The
    /// original cross-rank download and upload remain in transfer_bytes.
    pub(super) fn features(&mut self, saved: Residual, actual: &Tensor, rows: usize) -> Option<FeatureRows> {
        let features = saved.into_features(actual, rows);
        self.checked += 1;
        if let Some(value) = &features {
            self.hits += 1;
            self.avoided += value.bytes().len() as u64;
        }
        if self.checked <= 3 || self.checked.is_multiple_of(128) {
            eprintln!(
                "mesh-bridge-reuse path=rank0_residual_features checked={} hits={} avoided_d2h_bytes={} rows={rows}",
                self.checked, self.hits, self.avoided,
            );
        }
        features
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic::Charges;

    fn cpu() -> Charges {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        Charges::tally(&device)
    }

    fn handoff(charges: &Charges, rows: u64, width: u64, seed: u32) -> (Tensor, Residual) {
        let bits = [seed, 0x8000_0000, 0x7fc0_1234, 0xff80_0000, 0x3f80_0000, 1];
        let raw: Vec<u8> = bits.into_iter().cycle().take((rows * width) as usize)
            .flat_map(u32::to_le_bytes).collect();
        let source = Tensor::from_host(charges, Element::f32(), &[rows, width], &raw).unwrap();
        let bytes = source.read_to_host().unwrap();
        let destination = Tensor::from_host(charges, Element::f32(), source.extents(), &bytes).unwrap();
        let saved = Residual::capture(&source, &destination, rows, width, bytes).unwrap();
        (destination, saved)
    }

    #[test]
    fn mesh_r16_hc_residual_matches_original_readout_bytes_and_width() {
        let charges = cpu();
        let mut stats = Totals::default();
        for rows in [2, 14, 16] {
            let (dest, saved) = handoff(&charges, rows, 40, 17);
            let original = dest.read_to_host().unwrap();
            let features = stats.features(saved, &dest.clone(), rows as usize).unwrap();
            assert_eq!(features.rows(), rows as usize);
            assert_eq!(features.row_bytes(), 40 * 4);
            assert_eq!(features.bytes(), original.as_slice());
        }
        assert_eq!((stats.checked, stats.hits, stats.avoided), (3, 3, (2 + 14 + 16) * 40 * 4));
    }

    #[test]
    fn mesh_r16_equal_bytes_in_another_tensor_or_changed_view_require_regular_readout() {
        let charges = cpu();
        let mut stats = Totals::default();
        let (a, first) = handoff(&charges, 14, 16, 1);
        let (b, second) = handoff(&charges, 14, 16, 1);
        assert_eq!(a.read_to_host().unwrap(), b.read_to_host().unwrap());
        assert!(stats.features(first, &b, 14).is_none());
        assert!(stats.features(second, &b.reshape(&[7, 32]).unwrap(), 7).is_none());
        let (c, third) = handoff(&charges, 14, 16, 2);
        assert!(stats.features(third, &c, 13).is_none());
        assert_eq!((stats.checked, stats.hits, stats.avoided), (3, 0, 0));
    }

    #[test]
    fn mesh_r16_only_whole_f32_reverse_bridge_payloads_can_be_retained() {
        let charges = cpu();
        let (src, _) = handoff(&charges, 4, 8, 2);
        let (dst, _) = handoff(&charges, 4, 8, 2);
        let raw = src.read_to_host().unwrap();
        let int = Tensor::from_host(&charges, Element::i32(), &[4, 8], &raw).unwrap();
        assert!(Residual::capture(&src, &src, 4, 8, raw.clone()).is_none());
        assert!(Residual::capture(&src, &int, 4, 8, raw.clone()).is_none());
        assert!(Residual::capture(&int, &dst, 4, 8, raw.clone()).is_none());
        assert!(Residual::capture(&src, &dst, 8, 4, raw.clone()).is_none());
        assert!(Residual::capture(&src, &dst, u64::MAX, 8, raw.clone()).is_none());
        assert!(Residual::capture(&src, &dst, 4, 8, raw[4..].to_vec()).is_none());
        let (larger, _) = handoff(&charges, 5, 8, 2);
        let shifted = larger.slice_leading(1, 5).unwrap();
        assert!(Residual::capture(&src, &shifted, 4, 8, raw).is_none());
    }

    #[test]
    fn mesh_r16_nested_steps_keep_separate_residuals_and_consume_each_once() {
        let charges = cpu();
        let (outer, a) = handoff(&charges, 7, 12, 0x3f80_0000);
        let (inner, b) = handoff(&charges, 7, 12, 0x4000_0000);
        let mut stats = Totals::default();
        let mut saved = Some(a);
        let inner_features = stats.features(b, &inner, 7).unwrap();
        let outer_features = stats.features(saved.take().unwrap(), &outer, 7).unwrap();
        assert!(saved.is_none());
        assert_ne!(inner_features, outer_features);
        assert_eq!(inner_features.bytes(), inner.read_to_host().unwrap().as_slice());
        assert_eq!(outer_features.bytes(), outer.read_to_host().unwrap().as_slice());
        assert_eq!((stats.hits, stats.avoided), (2, 2 * 7 * 12 * 4));
    }
}
