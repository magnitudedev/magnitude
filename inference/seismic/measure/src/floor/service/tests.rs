use super::*;

const READY: ServiceWindow<'static> = ServiceWindow {
    initial_state: "port ready, no prior work",
    completion: "last byte delivered",
};

fn stream(bytes: u64, window: ServiceWindow<'_>) -> ProblemIdentity {
    ProblemIdentity::for_streaming(
        &[PhysicalTensorSlice::from_elements(1, 0, bytes, 1).unwrap()],
        &[],
        false,
        "port",
        "exact",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        window,
    )
    .unwrap()
}

fn port(problem: &ProblemIdentity, first: u64) -> ServiceEnvelope {
    ServiceEnvelope::bursts(
        problem,
        Service::ColdDramBytes,
        "read",
        8,
        first,
        4,
        "One 8-byte slot at the first completion and every fourth tick thereafter",
    )
    .unwrap()
}

#[test]
fn service_bound_accounts_for_first_burst_and_partial_last_quantum() {
    // The asymptotic ceiling is two bytes per tick. It says nothing
    // about the first slot. A ready eight-byte read completes at t=1.
    for (bytes, ticks) in [(1, 1), (8, 1), (9, 5), (16, 5), (17, 9), (32, 13)] {
        let problem = stream(bytes, READY);
        let demand = ServiceDemand::cold_dram(&problem, "read").unwrap();
        let bound = ServiceTimeBound::try_new(demand, &port(&problem, 1)).unwrap();
        assert_eq!(bound.exact_ns(), (ticks, 1));
        let observed =
            MeasuredExecutionTime::try_new(ticks as f64, 0.0, problem.scope().clone()).unwrap();
        let comparison = ServiceRatio::compute(&bound, &observed);
        let ratio = comparison.conditional().unwrap();
        assert!(ratio.within_service_margin(0.01));
        assert!(!ratio.within_service_margin(0.0));
        assert_eq!(
            ratio.bound().envelope().assumption(),
            port(&problem, 1).assumption()
        );
    }
    let problem = stream(8, READY);
    let demand = ServiceDemand::cold_dram(&problem, "read").unwrap();
    assert_eq!(
        ServiceTimeBound::try_new(demand, &port(&problem, 0)),
        Err(UnknownGapReason::NoPositiveBound)
    );
}

#[test]
fn service_bound_rejects_mismatched_initial_and_terminal_states() {
    let ready = stream(8, READY);
    let demand = ServiceDemand::cold_dram(&ready, "read").unwrap();
    let sample = MeasuredExecutionTime::try_new(4.0, 0.0, ready.scope().clone()).unwrap();
    for alternate in [
        ServiceWindow {
            initial_state: "port blocked until tick 4",
            ..READY
        },
        ServiceWindow {
            completion: "issued, delivery pending",
            ..READY
        },
    ] {
        let other = stream(8, alternate);
        let envelope = port(&other, 4);
        assert!(matches!(
            ServiceTimeBound::try_new(demand.clone(), &envelope),
            Err(UnknownGapReason::ProblemFingerprintMismatch { .. })
        ));
        let matched =
            ServiceTimeBound::try_new(ServiceDemand::cold_dram(&other, "read").unwrap(), &envelope)
                .unwrap();
        assert!(matches!(
            ServiceRatio::compute(&matched, &sample),
            FloorComparison::UnknownGap {
                reason: UnknownGapReason::ProblemFingerprintMismatch { .. },
                ..
            }
        ));
    }
}

fn compute(m: u64, n: u64, k: u64, capacity: u64) -> ServiceTimeBound {
    let view = |id, words| PhysicalTensorSlice::from_elements(id, 0, words, 1).unwrap();
    let problem = ProblemIdentity::for_contraction(
        m,
        n,
        k,
        view(1, m * k),
        view(2, n * k),
        view(3, m * n),
        true,
        "mac",
        "exact",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        ServiceWindow {
            initial_state: "idle",
            completion: "all products accumulated",
        },
    )
    .unwrap();
    let demand = ServiceDemand::from_contraction_compute_ops(
        &problem,
        "mac",
        ComputeOpConvention::Macs,
        ComputeServiceAxis::VectorCompute,
    )
    .unwrap();
    let envelope = ServiceEnvelope::every_prefix(
        &problem,
        demand.service(),
        "mac",
        capacity,
        1,
        "No product credits at time zero",
    )
    .unwrap();
    ServiceTimeBound::try_new(demand, &envelope).unwrap()
}

#[test]
fn service_bound_preserves_the_last_mac_above_binary64_precision() {
    let dim = (1 << 18) - 1;
    let bound = compute(dim, dim, dim, 1);
    let exact = 18_014_192_351_838_207_u128;
    assert_eq!(bound.work().amount(), exact);
    assert_eq!(bound.exact_ns(), (exact, 1));
    let wasted = (exact + 1) as f64;
    assert_eq!(exact as f64, wasted);
    assert!(bound.lower_bound_ns() < wasted);
    let sample = MeasuredExecutionTime::try_new(wasted, 0.0, bound.scope().clone()).unwrap();
    let result = ServiceRatio::compute(&bound, &sample);
    let ratio = result.conditional().unwrap();
    assert!(ratio.ratio_hi() > 1.0);
    assert!(!ratio.within_service_margin(0.0));
}

#[test]
fn service_bound_rejects_apparent_overlap_created_by_rounding() {
    let n = 1_u64 << 53;
    for (bound, observed, delta) in [
        (compute(1, 1, n + 1, 1), n as f64, 0.0),
        (compute(1, 1, n, 1), (n - 1) as f64, 0.5),
        (compute(1, 1, 1, 3), 1.0 / 3.0, 0.0),
    ] {
        let sample =
            MeasuredExecutionTime::try_new(observed, delta, bound.scope().clone()).unwrap();
        assert!(matches!(
            ServiceRatio::compute(&bound, &sample),
            FloorComparison::UnknownGap {
                reason: UnknownGapReason::UnresolvedRounding
                    | UnknownGapReason::MeasurementBelowBound,
                ..
            }
        ));
    }
    let half = compute(1, 1, 1, 2);
    let sample = MeasuredExecutionTime::try_new(0.5, 0.0, half.scope().clone()).unwrap();
    assert!(ServiceRatio::compute(&half, &sample).conditional().is_some());

    let bound = compute(100, 100, 100, 1);
    let sample =
        MeasuredExecutionTime::try_new(1_200_000.0, 50_000.0, bound.scope().clone()).unwrap();
    let result = ServiceRatio::compute(&bound, &sample);
    let ratio = result.conditional().unwrap();
    assert!(ratio.within_service_margin(0.25));
    assert!(!ratio.within_service_margin(0.25_f64.next_down()));
}

#[test]
fn service_bound_rejects_invalid_or_unsourced_envelopes() {
    let problem = stream(8, READY);
    for (capacity, period, operation, provenance) in [
        (0, 1, "read", "port"),
        (1, 0, "read", "port"),
        (1, 1, "  ", "port"),
        (1, 1, "read", "  "),
    ] {
        assert_eq!(
            ServiceEnvelope::every_prefix(
                &problem,
                Service::ColdDramBytes,
                operation,
                capacity,
                period,
                provenance,
            ),
            Err(UnknownGapReason::InvalidEnvelope)
        );
        assert_eq!(
            ServiceEnvelope::bursts(
                &problem,
                Service::ColdDramBytes,
                operation,
                capacity,
                1,
                period,
                provenance,
            ),
            Err(UnknownGapReason::InvalidEnvelope)
        );
    }
    let impossible = ServiceEnvelope::every_prefix(
        &problem,
        Service::ColdDramBytes,
        "read",
        1,
        u64::MAX,
        "one after a long interval",
    )
    .unwrap();
    assert_eq!(
        impossible.earliest(u128::MAX),
        Err(UnknownGapReason::ArithmeticOverflow)
    );
}

#[test]
fn comparison_scope_mutators_recompute_problem_fingerprint() {
    let base = ComparisonScope::try_new(
        "dev-0",
        "fp16",
        ResidencyScope::ColdDram,
        TimingBoundary::DeviceBusy,
        1,
        READY,
        b"problem-facts-v1".to_vec(),
    )
    .expect("valid base scope");
    let fp_base = base.problem_fingerprint();

    let with_prec = base.clone().with_precision_tag("fp8").expect("precision");
    assert_ne!(with_prec.problem_fingerprint(), fp_base);

    let with_res = base.clone().with_residency(ResidencyScope::WarmCache);
    assert_ne!(with_res.problem_fingerprint(), fp_base);

    let with_tb = base
        .clone()
        .with_timing_boundary(TimingBoundary::WallClock);
    assert_ne!(with_tb.problem_fingerprint(), fp_base);

    let with_conc = base.clone().with_concurrency(4).expect("concurrency");
    assert_ne!(with_conc.problem_fingerprint(), fp_base);

    let roundtrip = with_conc.with_concurrency(1).expect("restore concurrency");
    assert_eq!(roundtrip.problem_fingerprint(), fp_base);
}
