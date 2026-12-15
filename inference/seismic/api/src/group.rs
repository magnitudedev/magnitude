//! Ordered open device groups and calibrated collective exchanges.
use crate::{Charges, Device};
#[cfg(feature = "fixtures")]
pub use seismic_runtime::group::synthetic;
pub use seismic_runtime::group::{
    store_link_curve, stored_link_curve, topology_interconnect, CollectiveDType, CollectiveError,
    CollectiveImplementation, CollectiveRealization, CollectiveTarget, CollectiveWirePrecision,
    CudaExchange, ExchangeProjection, GroupLinkCurveBound, GroupLinkResolveError, LinkCache,
    LinkCalibrationSource, LinkCurve, LinkTransportKind, PairwiseLinks, ReduceRounding,
    ReduceWriteMode, ResolvedGroupLinkCurve, TransportCurve,
};
use std::sync::Arc;

/// Opened handles are retained inline for a single rank and ordered otherwise.
pub type DeviceGroup = seismic_runtime::group::DeviceGroup<Device>;

impl seismic_runtime::group::GroupDevice for Device {
    type Grant = Charges;
    fn inner(&self) -> &Arc<seismic_runtime::api::device::DeviceInner> {
        &self.inner
    }
    fn charges(grant: &Self::Grant) -> &seismic_runtime::memory::Charges {
        grant.inner()
    }
}

/// Resolve the calibration-aware [`GroupLinkCurveBound`]
/// for an opened [`DeviceGroup`] strictly from measured authorized
/// [`PairwiseLinks`].
///
/// - For `P <= 1`: returns [`GroupLinkCurveBound::LocalSingleRank`].
/// - For `P >= 2`: resolves rank identities `0..P-1` from `group` and delegates
///   directly to [`PairwiseLinks::resolve_group_link_curve_bound`] without ever
///   fabricating hardcoded backend latency/bandwidth constants.
pub fn resolve_group_link_curve_bound(
    group: &DeviceGroup,
    links: &PairwiseLinks,
) -> GroupLinkCurveBound {
    let world_size = u32::try_from(group.rank_count()).unwrap_or(u32::MAX);
    if world_size <= 1 {
        return GroupLinkCurveBound::LocalSingleRank;
    }
    let ordered_ranks = match group.rank_identities() {
        Ok(ids) => ids,
        Err(rank) => {
            return GroupLinkCurveBound::Uncalibrated {
                world_size,
                missing_directed_edges: Vec::new(),
                reason: format!("rank {rank} is missing a topology executor identity"),
            };
        }
    };
    links.resolve_group_link_curve_bound(&ordered_ranks)
}

/// Fail-closed [`ResolvedGroupLinkCurve`] resolver
/// for an opened [`DeviceGroup`] backed strictly by measured authorized
/// [`PairwiseLinks`].
///
/// - For `P <= 1`: returns `Ok(None)`.
/// - For `P >= 2`: delegates to [`PairwiseLinks::resolve_group_link_curve`]
///   over `group`'s ordered rank identities, failing closed when uncalibrated
///   or duplicate-ranked.
pub fn resolve_group_link_curve(
    group: &DeviceGroup,
    links: &PairwiseLinks,
) -> Result<Option<ResolvedGroupLinkCurve>, GroupLinkResolveError> {
    let world_size = u32::try_from(group.rank_count()).unwrap_or(u32::MAX);
    if world_size <= 1 {
        return Ok(None);
    }
    let ordered_ranks = match group.rank_identities() {
        Ok(ids) => ids,
        Err(rank) => {
            return Err(GroupLinkResolveError::Uncalibrated {
                world_size,
                missing_directed_edges: Vec::new(),
                reason: format!("rank {rank} is missing a topology executor identity"),
            });
        }
    };
    links.resolve_group_link_curve(&ordered_ranks)
}

#[cfg(test)]
mod dispatch_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_staged_probe_rejects_another_ranks_charges() {
        let catalog = crate::Devices::discover(&[]).unwrap();
        // Each rank has its own allocation ledger even when the physical
        // executor identity is shared. Swapping the charges must be refused.
        let opened = (0..2)
            .map(|_| {
                crate::testing::open_backend_tallied(
                    &catalog,
                    crate::BackendName::Cpu,
                    Default::default(),
                )
                .unwrap()
                .0
            })
            .collect();
        let mut group = DeviceGroup::from_devices(opened).unwrap();
        let mut charges = group
            .devices()
            .iter()
            .map(crate::Charges::tally)
            .collect::<Vec<_>>();
        charges.swap(0, 1);
        assert!(group.measure_host_staged_curve(&charges).is_err());
        charges.swap(0, 1);
        let measured = group
            .measure_host_staged_curve(&charges)
            .unwrap()
            .expect("CPU pair supports host-staged probe");
        assert_eq!(measured.source, LinkCalibrationSource::MeasuredGroup);
        assert_eq!(measured.curve.max_world_size, 2);
        assert!(measured.curve.decode_regime.latency_seconds.is_finite());
        assert!(!measured.curve.transports.is_empty());
        assert!(measured.curve.transports.iter().all(|transport| {
            transport.mechanism == LinkTransportKind::HostStaged && transport.deterministic_order
        }));
    }
}
