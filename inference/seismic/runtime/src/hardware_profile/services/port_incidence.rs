//! Port-incidence contention calibration probes (F1 / F4).
//!
//! Builds validated [`PortServiceModel`] records from topology-discovered
//! physical ports, directed [`RoutePortIncidence`] legs, and multi-participant
//! [`JointProgressObservation`] timing records — completely eliminating
//! pairwise threshold clustering (`INTERFERENCE_THRESHOLD = 0.10`).

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

use seismic_measure::floor::ResidencyScope;
use seismic_measure::{
    AccessDirection, GigaBytesPerSec, InterconnectContentionProbe, JointProgressObservation,
    Measured, Microseconds, ParticipantProgress, PhysicalPortId, PortLeg, PortServiceModel,
    ProbeError, RoutePortIncidence, StoreKey, TransferRouteKey,
};
use seismic_operand::DevicePhysics;

/// Calibrated single-port memory controller specification derived from an
/// opened device's observed external bandwidth.
pub fn single_device_memory_port_model(
    port_id: impl Into<PhysicalPortId>,
    physics: &DevicePhysics,
    store_key: impl Into<StoreKey>,
    unit_bytes: NonZeroU32,
) -> Result<PortServiceModel, ProbeError> {
    let peak_gb_s = physics
        .memory()
        .curve()
        .observations()
        .iter()
        .flat_map(|o| o.samples_bytes_per_ns())
        .reduce(f64::max)
        .ok_or(ProbeError::InsufficientSamples(
            "port_incidence external memory curve",
        ))?;
    if !peak_gb_s.is_finite() || peak_gb_s <= 0.0 {
        return Err(ProbeError::InvalidTiming {
            context: "port_incidence.peak_gb_s",
            value: peak_gb_s,
        });
    }
    let port = port_id.into();
    let store = store_key.into();
    let fp = seismic_measure::probes::probe_fingerprint(
        "port_incidence_device_mem",
        port.as_str(),
        1,
    );
    let mut capacities = BTreeMap::new();
    capacities.insert(
        port.clone(),
        Measured::from_probe(GigaBytesPerSec(peak_gb_s), None, fp),
    );
    let self_route = TransferRouteKey::new(store.clone(), store);
    let incidences = vec![RoutePortIncidence {
        route: self_route,
        legs: vec![PortLeg {
            port,
            direction: AccessDirection::Bidirectional,
            unit_bytes,
            multiplier: 1,
        }],
    }];
    InterconnectContentionProbe::build_port_service_model(capacities, incidences, Vec::new())
}

/// Record a multi-participant concurrent transfer observation (`|participants| >= 2`)
/// into `model`, deriving `active_ports` directly from `model.incidences` so
/// port sets and per-participant visibility release / drain timings stay exact.
pub fn record_concurrent_port_probe(
    model: &mut PortServiceModel,
    samples: &[(TransferRouteKey, u64, f64, f64, f64)],
    initial_residency: ResidencyScope,
    descriptor: &str,
) -> Result<(), ProbeError> {
    if samples.len() < 2 {
        return Err(ProbeError::InvalidPortModel(format!(
            "concurrent port probe requires >= 2 participants, got {}",
            samples.len()
        )));
    }
    let active_ports: BTreeSet<PhysicalPortId> =
        model.active_ports_for_routes(samples.iter().map(|(route, _, _, _, _)| route))?;
    let fp = seismic_measure::probes::probe_fingerprint(
        "port_incidence_joint_progress",
        descriptor,
        samples.len() as u32,
    );
    let participants = samples
        .iter()
        .map(|(route, bytes, start_us, release_us, drain_us)| ParticipantProgress {
            route: route.clone(),
            bytes: *bytes,
            start_us: Measured::from_probe(Microseconds(*start_us), None, fp),
            visibility_release_us: Measured::from_probe(Microseconds(*release_us), None, fp),
            drain_complete_us: Measured::from_probe(Microseconds(*drain_us), None, fp),
        })
        .collect();
    model.record_joint_observation(JointProgressObservation {
        participants,
        active_ports,
        initial_residency,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_concurrent_port_probe_preserves_non_transitive_ports_and_release_order() {
        let port_x = PhysicalPortId::from("pcie-root:0");
        let port_y = PhysicalPortId::from("nvlink:0-1");
        let route_a = TransferRouteKey::new(StoreKey::from("host"), StoreKey::from("gpu:0"));
        let route_b = TransferRouteKey::new(StoreKey::from("host"), StoreKey::from("gpu:1"));
        let route_c = TransferRouteKey::new(StoreKey::from("gpu:0"), StoreKey::from("gpu:1"));
        let unit = NonZeroU32::new(64).unwrap();

        let mut caps = BTreeMap::new();
        caps.insert(
            port_x.clone(),
            Measured::from_probe(GigaBytesPerSec(64.0), None, [0u8; 32]),
        );
        caps.insert(
            port_y.clone(),
            Measured::from_probe(GigaBytesPerSec(200.0), None, [0u8; 32]),
        );

        let incidences = vec![
            RoutePortIncidence {
                route: route_a.clone(),
                legs: vec![PortLeg {
                    port: port_x.clone(),
                    direction: AccessDirection::Write,
                    unit_bytes: unit,
                    multiplier: 1,
                }],
            },
            RoutePortIncidence {
                route: route_b.clone(),
                legs: vec![
                    PortLeg {
                        port: port_x.clone(),
                        direction: AccessDirection::Read,
                        unit_bytes: unit,
                        multiplier: 1,
                    },
                    PortLeg {
                        port: port_y.clone(),
                        direction: AccessDirection::Write,
                        unit_bytes: unit,
                        multiplier: 1,
                    },
                ],
            },
            RoutePortIncidence {
                route: route_c.clone(),
                legs: vec![PortLeg {
                    port: port_y.clone(),
                    direction: AccessDirection::Bidirectional,
                    unit_bytes: unit,
                    multiplier: 1,
                }],
            },
        ];

        let mut model =
            InterconnectContentionProbe::build_port_service_model(caps, incidences, Vec::new())
                .unwrap();

        record_concurrent_port_probe(
            &mut model,
            &[
                (route_a.clone(), 640_000, 0.0, 11.0, 11.0),
                (route_b.clone(), 640_000, 0.0, 21.0, 21.0),
            ],
            ResidencyScope::ColdDram,
            "ab_asym",
        )
        .unwrap();

        let eval_ab = model
            .evaluate_concurrent_set(&[(route_a.clone(), 640_000), (route_b, 640_000)])
            .unwrap();
        assert_eq!(eval_ab.matched_observation_count, 1);
        assert!((eval_ab.participant_intervals[0].release_min_us - 11.0).abs() < 1e-6);
        assert!((eval_ab.participant_intervals[1].release_min_us - 21.0).abs() < 1e-6);

        let eval_ac = model
            .evaluate_concurrent_set(&[(route_a, 640_000), (route_c, 640_000)])
            .unwrap();
        assert!((eval_ac.aggregate_service_floor_us - 10.0).abs() < 1e-6);
        assert!((eval_ac.participant_intervals[1].release_max_us - 3.2).abs() < 1e-6);
    }
}
