//! Adversarial negative controls for Track 1 Cost-Model Optionality Elimination (`H3`).
//!
//! Proves that eliminated knowable/uncalibrated/invalid states across `magnitude-cost-model`
//! are either unrepresentable by construction or fail cleanly with typed errors / obligations,
//! never silently substituting `0.0` / `1.0` / `Unknown` / `Unavailable`.

use magnitude_cost_model::expert_lines::{ZERO_FILE_LINE, ZERO_RECORD_LINE};
use magnitude_cost_model::*;
use std::collections::BTreeMap;
use std::num::NonZeroU64;

// ---------------------------------------------------------------------------
// 1. Refined scalar domain invariants (construction + serde)
// ---------------------------------------------------------------------------

#[test]
fn refined_scalars_reject_invalid_values_and_deserialization() {
    for bad in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(PositiveF64::try_new(bad).is_err(), "PositiveF64 accepted {bad}");
    }
    assert!(PositiveF64::try_new(1e-12).is_ok());
    assert!(serde_json::from_str::<PositiveF64>("0.0").is_err());
    assert!(serde_json::from_str::<PositiveF64>("-5.0").is_err());

    for bad in [-1e-12, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(NonNegativeF64::try_new(bad).is_err(), "NonNegativeF64 accepted {bad}");
    }
    assert!(NonNegativeF64::try_new(0.0).is_ok());
    assert!(serde_json::from_str::<NonNegativeF64>("-0.1").is_err());

    for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(UnitRate::try_new(bad).is_err(), "UnitRate accepted {bad}");
    }
    assert!(UnitRate::try_new(0.0).is_ok());
    assert!(UnitRate::try_new(1.0).is_ok());
    assert!(serde_json::from_str::<UnitRate>("1.5").is_err());
    assert!(serde_json::from_str::<UnitRate>("-0.1").is_err());
}

// ---------------------------------------------------------------------------
// 2. wall_model: CeLatency & TierServicePrices reject uncalibrated/invalid rates
// ---------------------------------------------------------------------------

#[test]
fn wall_model_rejects_invalid_ce_latency_and_service_prices() {
    for bad in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
        assert!(CeLatency::measured(bad).is_err());
        assert!(CeLatency::derived_from_link_and_launch(bad).is_err());
    }
    let rec = NonZeroU64::new(4_000_000).unwrap();
    let ce = CeLatency::measured(200e-6).unwrap();

    // Zero / negative / NaN rates are rejected cleanly at construction.
    assert!(TierServicePrices::from_measured(0.0, 1.0 / 100e9, ce, rec, 8).is_err());
    assert!(TierServicePrices::from_measured(1.0 / 12e9, -1.0, ce, rec, 8).is_err());
    assert!(TierServicePrices::from_measured(1.0 / 12e9, f64::NAN, ce, rec, 8).is_err());

    let prices = TierServicePrices::from_measured(1.0 / 12e9, 1.0 / 100e9, ce, rec, 8).unwrap();
    // Negative or NaN promotion saved reads rejected cleanly.
    assert!(prices.with_promotion_saved_reads(-1.0).is_err());
    assert!(prices.with_promotion_saved_reads(f64::NAN).is_err());

    // Unobserved promotion_saved_reads carries an explicit zero prior (never panics, never fabricates benefit).
    assert!(!prices.promotion_saved_reads.is_observed());
    assert_eq!(prices.promotion_saved_reads.copied().get(), 0.0);
    // WallModel defers background promotion when link binds and blocking work is active.
    let line = ReadLine::new(100e-6, 1.0 / 5e9).unwrap();
    let terms = Terms { compute: 0.01, link: 0.05, ..Terms::default() };
    let admission = PathAdmission::link(terms, line, DemandStall::Unobserved, HostMemoryDomain::Unified);
    assert!(!WallModel::admits_background_promote(admission, true, 0));
}

// ---------------------------------------------------------------------------
// 3. expert_lines: HostTopology & TierTransfer enforce unified/discrete coherence
// ---------------------------------------------------------------------------

#[test]
fn discrete_host_rejects_joint_faster_than_uncontended() {
    let isolated = Nanoseconds::try_from(100_000u32).unwrap();
    let faster_joint = Nanoseconds::try_from(90_000u32).unwrap();
    assert_eq!(
        DiscreteHost::new(
            CpuOffload::Disabled,
            isolated,
            faster_joint,
            isolated,
            ZERO_FILE_LINE,
        ),
        Err(HostTopologyError::JointFasterThanUncontended {
            memory_ns: 100_000,
            joint_ns: 90_000,
        })
    );
}

#[test]
#[should_panic(expected = "discrete link/DMA transfer")]
fn tier_transfer_rejects_discrete_dma_on_unified_host() {
    let dma = ReadLine::new(1e-5, 1.0 / 25e9).unwrap();
    let unified = HostLines::unified(ZERO_RECORD_LINE, NonZeroU64::new(1_000_000).unwrap());
    TierTransfer::DiscreteDma(dma).assert_matches_tier(&unified.tier);
}

#[test]
#[should_panic(expected = "UnifiedInPlace transfer on discrete HostTier")]
fn tier_transfer_rejects_unified_in_place_on_discrete_host() {
    let mem = Nanoseconds::try_from(50_000u32).unwrap();
    let discrete = HostLines::discrete(
        DiscreteHost::uncontended(CpuOffload::Disabled, mem, mem, ZERO_FILE_LINE),
        NonZeroU64::new(1_000_000).unwrap(),
    );
    TierTransfer::UnifiedInPlace.assert_matches_tier(&discrete.tier);
}

#[test]
#[should_panic(expected = "incompatible with Discrete")]
fn expert_lines_landed_by_panics_on_discrete_device_mismatch() {
    let link = PassLine::of(1e-4, 0.0).unwrap();
    let res = PassLine::of(1e-5, 0.0).unwrap();
    let mem = Nanoseconds::try_from(50_000u32).unwrap();
    let lines = ExpertLines {
        gpu: GpuLines::new(link, res),
        host: HostLines::discrete(
            DiscreteHost::uncontended(CpuOffload::Disabled, mem, link.weights, ZERO_FILE_LINE),
            NonZeroU64::new(2_000_000).unwrap(),
        ),
    };
    let _ = lines.landed_by(LandingLine::Device(RecordLine::new(1e-6, 1e-10).unwrap()));
}

// ---------------------------------------------------------------------------
// 4. launch: FrontRoutes rejects invalid held fraction
// ---------------------------------------------------------------------------

#[test]
fn front_routes_rejects_out_of_range_held_fraction() {
    assert!(FrontRoutes::observed(vec![4.0, 3.0], -0.01).is_err());
    assert!(FrontRoutes::observed(vec![4.0, 3.0], 1.01).is_err());
    assert!(FrontRoutes::observed(vec![4.0, 3.0], f64::NAN).is_err());
    assert!(FrontRoutes::observed(vec![4.0, 3.0], 0.5).is_ok());
}

// ---------------------------------------------------------------------------
// 5. regime: explicit unobserved stall policies & RegimeObligation checks
// ---------------------------------------------------------------------------

#[test]
fn path_admission_never_returns_silent_zero_on_unobserved_stall() {
    let line = ReadLine::new(100e-6, 1.0 / 5e9).unwrap();
    let terms = Terms { compute: 0.01, drive: 0.05, ..Terms::default() };
    let path = PathAdmission::drive(terms, line, DemandStall::Unobserved, HostMemoryDomain::Unified);
    let record = Bytes(4_000_000);
    // Explicit WireTime policy prices exact wire time instead of silent 0.0.
    let stall = path.layer_stall(1.0, UnobservedStallPolicy::WireTime(record));
    assert!(
        (stall.as_f64() - line.seconds(record.0)).abs() < 1e-12,
        "expected wire time {}, got {}",
        line.seconds(record.0),
        stall.as_f64()
    );
    // Expected saving uses rejects unobserved demand stall with ReadObligation::Demand.
    let err = path
        .expected_saving_uses(0.5, record, Seconds::ZERO)
        .unwrap_err();
    assert_eq!(err, ReadObligation::Demand);
}

#[test]
fn regime_selection_reports_obligations_for_unobserved_exogenous_inputs() {
    let regime = Regime {
        resident: vec![0.020, 0.025],
        verify_resident: vec![0.020, 0.025],
        needed: NeededByForm::both(vec![Needed::Executed(5.0), Needed::Shadow(3.0)]),
        stand: LiveObservation::unobserved(UnitRate::ONE),
        accepts: vec![StandObservation::UnobservedCarryPrior],
        stall: StallObservation::Unobserved,
        front_stall: vec![StallObservation::Unobserved],
        verify_stall: vec![StallObservation::Unobserved],
        overhead: LiveObservation::unobserved(VerifyOverhead::ZERO),
        paths: vec![PathTerm {
            seconds: 1e-3,
            wasted: Waste {
                front: vec![
                    LiveObservation::Observed(NonNegativeF64::ZERO),
                    LiveObservation::unobserved(NonNegativeF64::ZERO),
                ],
                verify: vec![
                    LiveObservation::Observed(NonNegativeF64::ZERO),
                    LiveObservation::unobserved(NonNegativeF64::ZERO),
                ],
            },
        }],
        routes: VerifyRoutes::default(),
    };
    let err = regime.selection().unwrap_err();
    assert!(err.contains(&RegimeObligation {
        form: Form::Front(0),
        missing: RegimeEvidence::ExposedStall,
    }));
    assert!(err.contains(&RegimeObligation {
        form: Form::Front(1),
        missing: RegimeEvidence::ExecutedMisses,
    }));
    assert!(err.contains(&RegimeObligation {
        form: Form::Front(1),
        missing: RegimeEvidence::PathWaste(0),
    }));
    assert!(err.contains(&RegimeObligation {
        form: Form::Verify(1),
        missing: RegimeEvidence::Acceptance,
    }));
    assert!(err.contains(&RegimeObligation {
        form: Form::Verify(1),
        missing: RegimeEvidence::HostTurn,
    }));
}

#[test]
#[should_panic(expected = "a regime prices depth 0")]
fn regime_time_panics_on_empty_resident() {
    let regime = Regime {
        resident: Vec::new(),
        verify_resident: Vec::new(),
        needed: NeededByForm::both(Vec::new()),
        stand: LiveObservation::unobserved(UnitRate::ONE),
        accepts: Vec::new(),
        stall: StallObservation::Unobserved,
        front_stall: Vec::new(),
        verify_stall: Vec::new(),
        overhead: LiveObservation::unobserved(VerifyOverhead::ZERO),
        paths: Vec::new(),
        routes: VerifyRoutes::default(),
    };
    let _ = regime.time(0);
}

#[test]
#[should_panic(expected = "a regime prices depth 0")]
fn regime_time_panics_on_mismatched_verify_resident() {
    let regime = Regime {
        resident: vec![0.02, 0.03],
        verify_resident: vec![0.02],
        needed: NeededByForm::both(vec![Needed::Executed(1.0), Needed::Executed(1.0)]),
        stand: LiveObservation::unobserved(UnitRate::ONE),
        accepts: vec![StandObservation::UnobservedCarryPrior],
        stall: StallObservation::Unobserved,
        front_stall: vec![StallObservation::Unobserved],
        verify_stall: vec![StallObservation::Unobserved],
        overhead: LiveObservation::unobserved(VerifyOverhead::ZERO),
        paths: Vec::new(),
        routes: VerifyRoutes::default(),
    };
    let _ = regime.time(0);
}

// ---------------------------------------------------------------------------
// 6. placement: uncalibrated/invalid states unrepresentable or emit obligations
// ---------------------------------------------------------------------------

#[test]
fn placement_rejects_invalid_rates_empty_attention_and_zero_sum_mix() {
    // DeviceRates / CalibratedDevice / DeviceCapability reject 0, negative, NaN, Inf.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(DeviceRates::try_new(bad, 100e12, 0.0).is_err());
        assert!(DeviceRates::try_new(100e9, bad, 0.0).is_err());
        assert!(CalibratedDevice::try_new(bad, 100e12, 1 << 30, 0.0).is_err());
        assert!(DeviceCapability::try_measured(100e9, bad, 1 << 30, 0.0).is_err());
        assert!(StreamedTransferRate::try_measured(bad).is_err());
    }
    assert!(DeviceRates::try_new(100e9, 100e12, -1e-6).is_err());
    assert!(DeviceRates::try_new(100e9, 100e12, f64::NAN).is_err());

    // Serde cannot smuggle 0.0 rates into CalibratedDevice or empty AttentionLayers.
    let zero_rate_json = serde_json::json!({
        "Calibrated": {
            "rates": {
                "bandwidth_bytes_per_sec": 0.0,
                "compute_flops_per_sec": 1e12,
                "launch_overhead_seconds": 0.0
            },
            "vram_available_bytes": 1u64 << 30
        }
    });
    assert!(serde_json::from_value::<DeviceCapability>(zero_rate_json).is_err());
    assert_eq!(AttentionLayers::try_new(Vec::new()), Err(EmptyAttentionLayers));
    assert!(serde_json::from_str::<AttentionLayers>("[]").is_err());

    // WorkloadMix rejects zero-sum, negative, and NaN weights.
    assert!(WorkloadMix::try_weighted(0.0, 0.0).is_err());
    assert!(WorkloadMix::try_weighted(-1.0, 1.0).is_err());
    assert!(WorkloadMix::try_weighted(f64::NAN, 1.0).is_err());

    // Multi-GPU candidate with an uncalibrated DiscoveryDevice emits DeviceRates obligation
    // instead of pricing with 0.0 or guessed rates.
    const GIB: u64 = 1 << 30;
    let model = ModelGeometry::dense(4096, 14336, 8, 32, 32, 128_256, 0.5625, 256);
    let link = LinkCurve::single_regime(
        magnitude_cost_model::terms::InterconnectKind::HostStaged,
        10e-6,
        14e9,
        15e-6,
    );
    let mut group_links = BTreeMap::new();
    group_links.insert(vec![0, 1], link);
    let input = PlacementInput {
        devices: vec![
            DeviceCapability::measured(1792e9, 419e12, 24 * GIB, 10e-6),
            DeviceCapability::discovery(24 * GIB),
        ],
        group_links,
        model,
        target_kv_budget_bytes: 2 * GIB,
        workload: WorkloadPrior::request(512, 4).uniform_scenario(),
    };
    let err = solve_placement(&input).unwrap_err();
    match err {
        PlacementError::Unresolved { obligations } => {
            assert!(
                obligations.contains(&PlacementObligation::DeviceRates { device: 1 }),
                "expected DeviceRates obligation for discovery device 1, got {obligations:?}"
            );
        }
        other => panic!("expected Unresolved with DeviceRates obligation, got {other:?}"),
    }
}
