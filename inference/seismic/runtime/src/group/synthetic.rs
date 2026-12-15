//! Controlled latency and opening identity for reservation and fallback tests.
use super::CollectiveTarget;
use seismic_measure::links::{LinkCalibrationSource, ResolvedGroupLinkCurve};
use seismic_schedule::planning::collective::{
    CollectiveBackend, CollectiveTransport, LinkCurve, TransportCurve,
};
use seismic_topology::{BackendName, Identity, PhysicalIdentity};

pub fn group(bulk_latency: f64) -> CollectiveTarget {
    let rank = |tag| Identity {
        physical: PhysicalIdentity::Uuid([tag; 16]),
        backend: BackendName::Cuda,
        driver: "test".into(),
    };
    let line = |latency_us| TransportCurve {
        mechanism: CollectiveTransport::HostStaged,
        latency_us,
        bandwidth_gb_s: 10.0,
        deterministic_order: true,
    };
    CollectiveTarget(
        super::OpenedTarget::new(
            vec![rank(0), rank(1)],
            CollectiveBackend::Cuda {
                transport: CollectiveTransport::HostStaged,
                staged_capacity: 4096,
                lossy_wire: false,
            },
            ResolvedGroupLinkCurve {
                source: LinkCalibrationSource::MeasuredGroup,
                curve: LinkCurve::from_transports(vec![line(2.0), line(bulk_latency)], 2),
                shared_contention_domains: Vec::new(),
            },
        )
        .unwrap(),
    )
}

/// One controlled graph observation, sealed to a fresh synthetic opening.
/// A real communicator cannot acquire routes from a caller-supplied timer.
pub fn replay(
    bulk_latency: f64,
    samples_us: [f64; 3],
) -> (
    CollectiveTarget,
    impl FnOnce(&[(u64, super::ReduceWriteMode, [u8; 32])], bool)
        -> Result<Option<Vec<super::CollectiveRealization>>, String>,
) {
    let target = group(bulk_latency);
    (target.clone(), move |sites, exact| {
        let commands = sites.iter().map(|&(bytes, mode, id)| (bytes, mode.ptx_code(), id))
            .collect::<Vec<_>>();
        target.0.select_whole_step(
            &commands, exact, [0; 32], CollectiveTransport::HostStaged, samples_us,
        )
    })
}
