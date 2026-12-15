//! End-to-end pure-host runtime integration tests for Claim `S5` (Factored Joint
//! Search) wired through `seismic_runtime::execution::step_graph::builder`.
//!
//! Zero `Devices::discover` calls — all hardware profiles are synthetic calibrated
//! `DevicePhysics` fixtures compiled and searched on pure host.

use std::collections::BTreeMap;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::types::StagedBindings;
use seismic_lang::program::{CollectiveOp, RankId, ReduceOp};
use seismic_lang::types::DType;
use seismic_measure::links::{LinkCalibrationSource, ResolvedGroupLinkCurve};
use seismic_operand::DevicePhysics;
use seismic_runtime::compile_bridge::cuda_device_spec_from_props;
use seismic_runtime::execution::step_graph::builder::{
    plan_coupled_region_entries, RegionCompileCache, RegionEntrySourceSpec, RegionPortWire,
};
use seismic_runtime::execution::RowRegime;
use seismic_schedule::physics::ResourceGraph;
use seismic_schedule::planner::{CandidateEligibility, EventDemand, PhysicalCandidateSpec};
use seismic_schedule::planning::collective::{
    CollectiveBackend, CollectiveImplementation, CollectiveRealization, CollectiveTarget,
    CollectiveTransport, CudaExchange, DirectedHopPlan, LinkCurve, TransportCurve,
};
use seismic_schedule::planning::joint_search::{
    JointCouplingConfig, JointOpeningPolicy, PicosecondObjectiveQualification,
    QuantizationMarginStatus, MAX_ARC_ROUNDING_ERROR_PS, PS_PER_US,
};
use seismic_schedule::planning::partition::{
    search_optimal_joint_partition_plan_with_resources, GlobalSearchConfig, PartitionError,
    RegionAlternative, RegionProposals, StepOpPortDesc, StepOperatorNode, WireGeometry,
};
use seismic_schedule::planning::providers::{
    BoundaryTensorLayout, ContinuationSignature, ContractMapPayload, EffectBarrierContract,
    ExecutableAlternative, ExecutionPhaseSpec, FrontierAlternative, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{EntryResourceEstimate, RegionValueId};
use seismic_schedule::planning::{
    OpBarrierFlags, ParallelDomainSummary, RegionDispatchRegime,
};
use seismic_schedule::scratch::LaunchLocalSmemLayout;
use seismic_topology::{BackendName, Identity, PhysicalIdentity};

fn calibrated_cuda_physics() -> DevicePhysics {
    let device = cuda_device_spec_from_props(None, Some((8, 6)));
    device
        .calibrate_fixture(|_| Ok(1.0))
        .expect("pure-host calibrated CUDA fixture")
}

fn test_members(tag_a: u8, tag_b: u8) -> Vec<Identity> {
    [tag_a, tag_b]
        .into_iter()
        .map(|tag| Identity {
            physical: PhysicalIdentity::Uuid([tag; 16]),
            backend: BackendName::Cuda,
            driver: "pure-host-test".into(),
        })
        .collect()
}

/// Build an opened `CollectiveTarget` supporting BOTH `CudaExchange::Staged`
/// (`0` bulk staging backing bytes) and `CudaExchange::Bulk` (`payload_bytes`
/// host-staging / bulk backing bytes) with controlled calibrated curves.
fn open_two_route_target(
    tag_offset: u8,
    staged_latency_us: f64,
    bulk_latency_us: f64,
    bandwidth_gb_s: f64,
    staged_capacity: u64,
) -> CollectiveTarget {
    let staged_curve = TransportCurve {
        mechanism: CollectiveTransport::HostStaged,
        latency_us: staged_latency_us,
        bandwidth_gb_s,
        deterministic_order: true,
    };
    let bulk_curve = TransportCurve {
        mechanism: CollectiveTransport::DirectP2p,
        latency_us: bulk_latency_us,
        bandwidth_gb_s,
        deterministic_order: true,
    };
    CollectiveTarget::new(
        test_members(1 + tag_offset, 2 + tag_offset),
        CollectiveBackend::Cuda {
            transport: CollectiveTransport::DirectP2p,
            staged_capacity,
            lossy_wire: false,
        },
        ResolvedGroupLinkCurve {
            curve: LinkCurve::from_transports(vec![staged_curve, bulk_curve], 2),
            source: LinkCalibrationSource::MeasuredGroup,
            shared_contention_domains: Vec::new(),
        },
    )
    .expect("valid two-route CollectiveTarget")
}

fn select_route(
    target: &CollectiveTarget,
    payload_bytes: u64,
    semantic_id: [u8; 32],
    want: CudaExchange,
) -> CollectiveRealization {
    target
        .alternatives(
            CollectiveOp::AllReduce(ReduceOp::Sum),
            &[RankId(0), RankId(1)],
            payload_bytes,
            true,
        )
        .expect("collective alternatives")
        .select_for_group(semantic_id, |route| {
            if route.algorithm() == CollectiveImplementation::CudaAllReduce(want) {
                Ok(())
            } else {
                Err("selecting specific route for coupled offer set".into())
            }
        })
        .expect("selected requested route")
}

fn two_stage_collective_entries() -> Vec<RegionEntrySourceSpec<&'static str>> {
    let stage0_src = r#"
fn stage0(x: &[64] f32, mid: &mut [64] f32) {
    par for i in 0..64 {
        mid[i] = x[i] + 1.0;
    }
}
"#;
    let stage1_src = r#"
fn stage1(mid: &[64] f32, out: &mut [64] f32) {
    par for i in 0..64 {
        out[i] = mid[i] * 2.0;
    }
}
"#;
    let wire_id = RegionValueId(1);
    let wire_bytes = 64 * 4;

    let mut e0_flags = OpBarrierFlags::default();
    e0_flags.has_collective = true;
    let mut e1_flags = OpBarrierFlags::default();
    e1_flags.has_collective = true;

    vec![
        RegionEntrySourceSpec {
            source: stage0_src,
            entry_name: "stage0".into(),
            bindings: StagedBindings::default(),
            precision: PrecisionContract::Exact,
            port_wires: vec![
                (
                    "x".into(),
                    RegionPortWire::External {
                        name: "x".into(),
                        is_mut: false,
                        escaped_external: false,
                        has_external_state_effect: false,
                    },
                ),
                (
                    "mid".into(),
                    RegionPortWire::Intermediate {
                        value_id: wire_id,
                        is_producer: true,
                        byte_size: wire_bytes,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                ),
            ],
            barrier_flags: e0_flags,
            shared_input_key: None,
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        },
        RegionEntrySourceSpec {
            source: stage1_src,
            entry_name: "stage1".into(),
            bindings: StagedBindings::default(),
            precision: PrecisionContract::Exact,
            port_wires: vec![
                (
                    "mid".into(),
                    RegionPortWire::Intermediate {
                        value_id: wire_id,
                        is_producer: false,
                        byte_size: wire_bytes,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                ),
                (
                    "out".into(),
                    RegionPortWire::External {
                        name: "out".into(),
                        is_mut: true,
                        escaped_external: true,
                        has_external_state_effect: false,
                    },
                ),
            ],
            barrier_flags: e1_flags,
            shared_input_key: None,
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        },
    ]
}

fn single_collective_entry() -> Vec<RegionEntrySourceSpec<&'static str>> {
    let src = r#"
fn single_stage(x: &[64] f32, out: &mut [64] f32) {
    par for i in 0..64 {
        out[i] = x[i] + 3.0;
    }
}
"#;
    let mut flags = OpBarrierFlags::default();
    flags.has_collective = true;
    vec![RegionEntrySourceSpec {
        source: src,
        entry_name: "single_stage".into(),
        bindings: StagedBindings::default(),
        precision: PrecisionContract::Exact,
        port_wires: vec![
            (
                "x".into(),
                RegionPortWire::External {
                    name: "x".into(),
                    is_mut: false,
                    escaped_external: false,
                    has_external_state_effect: false,
                },
            ),
            (
                "out".into(),
                RegionPortWire::External {
                    name: "out".into(),
                    is_mut: true,
                    escaped_external: true,
                    has_external_state_effect: false,
                },
            ),
        ],
        barrier_flags: flags,
        shared_input_key: None,
        parallel_domain: ParallelDomainSummary::default(),
        resource_estimate: EntryResourceEstimate::default(),
    }]
}

/// 1. End-to-end runtime boundary test: drives real Seismic DSL entries with
///    coupled multi-opening (`opening_a` vs `opening_b`), multi-route (`Staged`
///    vs `Bulk`), and shared host-staging limits through `builder.rs`'s
///    production `plan_coupled_region_entries` path.
///
///    Verifies:
///    - Non-empty `JointFactoredProof` + 100% verified `RayCoverCertificate`s
///    - Compiled winning executable AND compiled `#2` runner-up witness
///    - Exact agreement of BOTH `#1` and `#2` against independent brute-force
///      full-product enumeration over every `(opening, route_0, route_1)` tuple
///    - Negative controls: tightened staging cap shifts optimum, pinned opening
///      forces opening, and infeasible staging cap fails closed with `Err`.
#[test]
fn runtime_coupled_collective_openings_and_staging_matches_bruteforce_oracle() {
    let physics = calibrated_cuda_physics();
    let entries = two_stage_collective_entries();
    let payload_bytes = 256u64;

    // Opening A: high setup latency (25 us), very fast Bulk (3 us), moderate Staged (14 us).
    // Opening B: low setup latency (2 us), slower Bulk (9 us), slower Staged (18 us).
    // Across 2 collective entries:
    //   Opening B + Bulk + Bulk: setup 2 + 256*0.005 (= 1.28) + 9 + 9 = 21.28 us + compute
    //   Opening B + Bulk + Staged: setup 2 + 1.28 + 9 + 18 = 30.28 us + compute
    //   Opening A + Bulk + Bulk: setup 25 + 256*0.01 (= 2.56) + 3 + 3 = 33.56 us + compute
    //   Opening B + Staged + Staged: setup 2 + 0 + 18 + 18 = 38.0 us + compute
    let opening_a = open_two_route_target(0, 14.0, 3.0, 100.0, 4096);
    let opening_b = open_two_route_target(10, 18.0, 9.0, 100.0, 4096);

    let a_staged_0 = select_route(&opening_a, payload_bytes, [1; 32], CudaExchange::Staged);
    let a_bulk_0 = select_route(&opening_a, payload_bytes, [1; 32], CudaExchange::Bulk);
    let b_staged_0 = select_route(&opening_b, payload_bytes, [1; 32], CudaExchange::Staged);
    let b_bulk_0 = select_route(&opening_b, payload_bytes, [1; 32], CudaExchange::Bulk);

    let a_staged_1 = select_route(&opening_a, payload_bytes, [2; 32], CudaExchange::Staged);
    let a_bulk_1 = select_route(&opening_a, payload_bytes, [2; 32], CudaExchange::Bulk);
    let b_staged_1 = select_route(&opening_b, payload_bytes, [2; 32], CudaExchange::Staged);
    let b_bulk_1 = select_route(&opening_b, payload_bytes, [2; 32], CudaExchange::Bulk);

    let offers = BTreeMap::from([
        (
            0usize,
            vec![
                a_staged_0.clone(),
                a_bulk_0.clone(),
                b_staged_0.clone(),
                b_bulk_0.clone(),
            ],
        ),
        (
            1usize,
            vec![
                a_staged_1.clone(),
                a_bulk_1.clone(),
                b_staged_1.clone(),
                b_bulk_1.clone(),
            ],
        ),
    ]);

    let coupling = JointCouplingConfig {
        max_host_staging_bytes: Some(512),
        opening_policies: vec![
            JointOpeningPolicy {
                target: opening_a.clone(),
                max_staging_bytes: Some(512),
                opening_setup_us: 25.0,
                staging_setup_us_per_byte: 0.01,
            },
            JointOpeningPolicy {
                target: opening_b.clone(),
                max_staging_bytes: Some(512),
                opening_setup_us: 2.0,
                staging_setup_us_per_byte: 0.005,
            },
        ],
        pinned_opening: None,
        keep_k: 2,
        record_discards: true,
    };

    let empty_hist = BTreeMap::new();
    let empty_scans = BTreeMap::new();
    let mut cache = RegionCompileCache::default();
    let plan = plan_coupled_region_entries(
        &entries,
        RowRegime::General,
        1,
        &physics,
        &PrecisionContract::Exact,
        &offers,
        &coupling,
        &empty_hist,
        &empty_scans,
        None,
        &mut cache,
    )
    .expect("coupled runtime search must succeed");

    // 1. Assert non-empty JointFactoredProof & verified RayCoverCertificates at runtime boundary.
    let proof = plan.joint_proof();
    assert!(proof.verify_all_certificates());
    assert!(
        !proof.certificates.is_empty(),
        "factored runtime search must emit state ray certificates"
    );
    assert!(
        proof.runner_up_makespan_ps.is_some(),
        "coupled search with multiple routes must certify a runner-up makespan"
    );

    // 2. Assert compiled winning executable AND compiled #2 runner-up witness.
    assert_eq!(plan.compiled.regions.len(), 2);
    for region in &plan.compiled.regions {
        assert!(!region.payload.composed.program.params.is_empty());
    }
    let runner_up = plan
        .runner_up
        .as_ref()
        .expect("distinct #2 runner-up must be returned at the runtime boundary");
    assert_eq!(runner_up.regions.len(), 2);
    assert_eq!(runner_up.executions.len(), 2);

    let win_ex0 = plan
        .compiled
        .search_result
        .winning_execution(0)
        .exchange
        .clone()
        .unwrap();
    let win_ex1 = plan
        .compiled
        .search_result
        .winning_execution(1)
        .exchange
        .clone()
        .unwrap();
    let run_ex0 = runner_up.executions[0].exchange.clone().unwrap();
    let run_ex1 = runner_up.executions[1].exchange.clone().unwrap();
    assert!(
        (win_ex0 != run_ex0) || (win_ex1 != run_ex1),
        "runner-up must represent a distinct collective assignment from winner"
    );

    // 3. Independent brute-force full-product enumeration across all 8 valid
    //    same-opening route pairs (4 on opening A + 4 on opening B).
    let combos = vec![
        (&a_staged_0, &a_staged_1),
        (&a_staged_0, &a_bulk_1),
        (&a_bulk_0, &a_staged_1),
        (&a_bulk_0, &a_bulk_1),
        (&b_staged_0, &b_staged_1),
        (&b_staged_0, &b_bulk_1),
        (&b_bulk_0, &b_staged_1),
        (&b_bulk_0, &b_bulk_1),
    ];
    let mut brute_results: Vec<(i64, f64, CollectiveRealization, CollectiveRealization)> =
        Vec::new();
    for (r0, r1) in combos {
        let single_offers = BTreeMap::from([(0usize, vec![r0.clone()]), (1usize, vec![r1.clone()])]);
        let single_coupling = JointCouplingConfig {
            keep_k: 1,
            record_discards: false,
            ..coupling.clone()
        };
        let mut local_cache = RegionCompileCache::default();
        let single = plan_coupled_region_entries(
            &entries,
            RowRegime::General,
            1,
            &physics,
            &PrecisionContract::Exact,
            &single_offers,
            &single_coupling,
            &empty_hist,
            &empty_scans,
            None,
            &mut local_cache,
        )
        .expect("single combo must succeed");
        let p = single.joint_proof();
        brute_results.push((
            p.certified_makespan_ps,
            p.objective_qualification.exact_winner_us,
            r0.clone(),
            r1.clone(),
        ));
    }
    brute_results.sort_by_key(|(ps, _, _, _)| *ps);

    // Exact agreement on BOTH #1 optimal AND #2 runner-up!
    assert_eq!(proof.certified_makespan_ps, brute_results[0].0);
    assert_eq!(proof.runner_up_makespan_ps, Some(brute_results[1].0));
    assert_eq!(win_ex0, brute_results[0].2);
    assert_eq!(win_ex1, brute_results[0].3);
    assert!((proof.objective_qualification.exact_winner_us - brute_results[0].1).abs() < 1e-12);
    assert!(
        (proof.objective_qualification.exact_runner_up_us.unwrap() - brute_results[1].1).abs()
            < 1e-9
    );
    assert!(run_ex0.target().same_opening(&opening_b));
    assert!(run_ex1.target().same_opening(&opening_b));
    assert_eq!(
        proof.objective_qualification.status,
        QuantizationMarginStatus::CertifiedStrict
    );

    // 4. Negative control A: tightening max_host_staging_bytes to 0 excludes Bulk
    //    and strictly shifts the winning plan to Staged + Staged.
    let zero_staging_coupling = JointCouplingConfig {
        max_host_staging_bytes: Some(0),
        ..coupling.clone()
    };
    let staged_plan = plan_coupled_region_entries(
        &entries,
        RowRegime::General,
        1,
        &physics,
        &PrecisionContract::Exact,
        &offers,
        &zero_staging_coupling,
        &empty_hist,
        &empty_scans,
        None,
        &mut cache,
    )
    .expect("zero-staging cap must admit Staged routes");
    assert_eq!(staged_plan.joint_proof().peak_staging_bytes, 0);
    assert_eq!(
        staged_plan
            .compiled
            .search_result
            .winning_execution(0)
            .exchange
            .as_ref()
            .unwrap()
            .algorithm(),
        CollectiveImplementation::CudaAllReduce(CudaExchange::Staged)
    );
    assert_eq!(
        staged_plan
            .compiled
            .search_result
            .winning_execution(1)
            .exchange
            .as_ref()
            .unwrap()
            .algorithm(),
        CollectiveImplementation::CudaAllReduce(CudaExchange::Staged)
    );
    assert!(
        staged_plan.joint_proof().certified_makespan_ps > proof.certified_makespan_ps,
        "excluding Bulk via staging cap must strictly worsen certified makespan"
    );

    // 5. Negative control B: pinning opening_a strictly forces opening_a.
    let pinned_coupling = JointCouplingConfig {
        pinned_opening: Some(opening_a.clone()),
        ..coupling.clone()
    };
    let pinned_plan = plan_coupled_region_entries(
        &entries,
        RowRegime::General,
        1,
        &physics,
        &PrecisionContract::Exact,
        &offers,
        &pinned_coupling,
        &empty_hist,
        &empty_scans,
        None,
        &mut cache,
    )
    .expect("pinned opening A must succeed");
    assert!(pinned_plan
        .compiled
        .search_result
        .winning_execution(0)
        .exchange
        .as_ref()
        .unwrap()
        .target()
        .same_opening(&opening_a));
    assert!(pinned_plan.joint_proof().certified_makespan_ps > proof.certified_makespan_ps);

    // 6. Negative control C: Bulk-only offers under cap 128 (< 256) fail closed (zero silent fallback).
    let bulk_only = BTreeMap::from([
        (0usize, vec![a_bulk_0, b_bulk_0]),
        (1usize, vec![a_bulk_1, b_bulk_1]),
    ]);
    let impossible_coupling = JointCouplingConfig {
        max_host_staging_bytes: Some(128),
        ..coupling
    };
    let err = plan_coupled_region_entries(
        &entries,
        RowRegime::General,
        1,
        &physics,
        &PrecisionContract::Exact,
        &bulk_only,
        &impossible_coupling,
        &empty_hist,
        &empty_scans,
        None,
        &mut cache,
    );
    assert!(
        err.is_err(),
        "staging budget excluding all offered routes must fail closed without fallback"
    );
}

/// 2. Picosecond-rounding objective qualification test:
///    - Case A: well-separated margin -> `CertifiedStrict`, verifies exact per-arc
///      `<= 0.5 ps` rounding bound and zero inversion.
///    - Case B: sub-picosecond margin (`0.2 ps = 2e-7 us`) -> explicitly surfaces
///      `QuantizationMarginStatus::WithinQuantizationMargin` with exact unrounded
///      `f64` replay witnesses so picosecond rounding can never silently invert
///      or hide a sub-picosecond margin.
#[test]
fn runtime_picosecond_objective_qualification_surfaces_strict_and_sub_ps_margin() {
    let physics = calibrated_cuda_physics();
    let entries = single_collective_entry();
    let payload_bytes = 256u64;
    let empty_hist = BTreeMap::new();
    let empty_scans = BTreeMap::new();
    let mut cache = RegionCompileCache::default();

    // Case A: well-separated margin (10 us gap = 10_000_000 ps >> required_strict_gap_ps).
    let open_fast = open_two_route_target(20, 15.0, 5.0, 100.0, 4096);
    let open_slow = open_two_route_target(30, 15.0, 15.0, 100.0, 4096);
    let offers_strict = BTreeMap::from([(
        0usize,
        vec![
            select_route(&open_fast, payload_bytes, [3; 32], CudaExchange::Bulk),
            select_route(&open_slow, payload_bytes, [3; 32], CudaExchange::Bulk),
        ],
    )]);
    let coupling_strict = JointCouplingConfig {
        max_host_staging_bytes: Some(512),
        opening_policies: vec![
            JointOpeningPolicy {
                target: open_fast,
                max_staging_bytes: Some(512),
                opening_setup_us: 1.0,
                staging_setup_us_per_byte: 0.0,
            },
            JointOpeningPolicy {
                target: open_slow,
                max_staging_bytes: Some(512),
                opening_setup_us: 1.0,
                staging_setup_us_per_byte: 0.0,
            },
        ],
        pinned_opening: None,
        keep_k: 2,
        record_discards: false,
    };
    let strict_plan = plan_coupled_region_entries(
        &entries,
        RowRegime::General,
        1,
        &physics,
        &PrecisionContract::Exact,
        &offers_strict,
        &coupling_strict,
        &empty_hist,
        &empty_scans,
        None,
        &mut cache,
    )
    .expect("strict margin plan must succeed");
    let proof_a = strict_plan.joint_proof();
    let qual_a: &PicosecondObjectiveQualification = &proof_a.objective_qualification;
    assert_eq!(qual_a.max_arc_error_ps, MAX_ARC_ROUNDING_ERROR_PS);
    assert_eq!(qual_a.status, QuantizationMarginStatus::CertifiedStrict);
    assert!(!qual_a.inverted_under_exact_f64);
    assert!(qual_a.certified_gap_ps.unwrap() >= qual_a.required_strict_gap_ps);
    assert!(
        (proof_a.certified_makespan_ps as f64 - qual_a.exact_winner_us * PS_PER_US).abs()
            <= MAX_ARC_ROUNDING_ERROR_PS * (qual_a.winner_error_bound_half_ps as f64) + 1e-3
    );

    // Case B: sub-picosecond margin (0.2 ps = 2e-7 us between two openings).
    let open_sub_1 = open_two_route_target(40, 15.0, 5.0, 100.0, 4096);
    let open_sub_2 = open_two_route_target(50, 15.0, 5.0, 100.0, 4096);
    let offers_sub = BTreeMap::from([(
        0usize,
        vec![
            select_route(&open_sub_1, payload_bytes, [4; 32], CudaExchange::Bulk),
            select_route(&open_sub_2, payload_bytes, [4; 32], CudaExchange::Bulk),
        ],
    )]);
    let coupling_sub = JointCouplingConfig {
        max_host_staging_bytes: Some(512),
        opening_policies: vec![
            JointOpeningPolicy {
                target: open_sub_1,
                max_staging_bytes: Some(512),
                opening_setup_us: 1.0,
                staging_setup_us_per_byte: 0.0,
            },
            JointOpeningPolicy {
                target: open_sub_2,
                max_staging_bytes: Some(512),
                opening_setup_us: 1.0 + 2e-7, // 0.2 picoseconds slower
                staging_setup_us_per_byte: 0.0,
            },
        ],
        pinned_opening: None,
        keep_k: 2,
        record_discards: false,
    };
    let sub_plan = plan_coupled_region_entries(
        &entries,
        RowRegime::General,
        1,
        &physics,
        &PrecisionContract::Exact,
        &offers_sub,
        &coupling_sub,
        &empty_hist,
        &empty_scans,
        None,
        &mut cache,
    )
    .expect("sub-ps margin plan must succeed and explicitly qualify margin");
    let proof_b = sub_plan.joint_proof();
    let qual_b = &proof_b.objective_qualification;
    assert_eq!(
        qual_b.status,
        QuantizationMarginStatus::WithinQuantizationMargin,
        "sub-picosecond margin MUST surface WithinQuantizationMargin instead of CertifiedStrict"
    );
    assert!(qual_b.certified_gap_ps.unwrap() < qual_b.required_strict_gap_ps);
    let exact_margin_ps = qual_b.exact_margin_us.unwrap().abs() * PS_PER_US;
    assert!(
        (exact_margin_ps - 0.2).abs() < 0.05,
        "exact f64 margin should reflect the 0.2 ps separation, got {exact_margin_ps} ps"
    );
}

// ============================================================================
// Certificate Soundness Tests (`mc8yx8`)
// ============================================================================

fn dummy_port(name: &str, value_id: Option<RegionValueId>, byte_size: u64) -> StepOpPortDesc {
    StepOpPortDesc {
        port_name: name.into(),
        value_id,
        dtype: DType::F16,
        repr: seismic_lang::registry::representation("f16").expect("builtin f16"),
        geometry: WireGeometry::dense_row(1024, DType::F16),
        byte_size,
        escaped_external: false,
        has_implicit_or_inverse_consumer: false,
        has_external_state_effect: false,
    }
}

fn synthetic_node(
    idx: usize,
    name: &str,
    has_collective: bool,
    inputs: Vec<StepOpPortDesc>,
    outputs: Vec<StepOpPortDesc>,
) -> StepOperatorNode {
    let mut barrier_flags = OpBarrierFlags::default();
    barrier_flags.has_collective = has_collective;
    StepOperatorNode {
        node_idx: idx,
        entry_name: name.into(),
        bindings_signature: format!("sig_{name}"),
        regime: RegionDispatchRegime::Decode { batch_m: 1 },
        parallel_domain: ParallelDomainSummary {
            row_extent: Some("1".into()),
            col_extent: Some("1024".into()),
            row_owned_cta: true,
        },
        barrier_flags,
        resource_estimate: EntryResourceEstimate {
            smem_bytes: 0,
            regs_per_thread: 32,
        },
        shared_input_key: None,
        inputs,
        outputs,
    }
}

fn synthetic_alt(
    id: &str,
    flops: f64,
    global_bytes: u64,
    exchange: Option<CollectiveRealization>,
    hop_staging_bytes: Option<u64>,
    out_ports: &[&str],
) -> RegionAlternative {
    let spec = PhysicalCandidateSpec {
        id: id.into(),
        block_threads: 256,
        subgroup_width: 32,
        estimated_grid: [1, 1, 1],
        smem_bytes: 0,
        regs_per_thread: 32,
        union_tax_extra_regs: 0,
        compute: seismic_schedule::planner::ComputeDemand::vector_fp32(flops),
        link_us: 0.0,
        global_bytes,
        l2_bytes: 0,
        repeated_read_bytes: 0,
        instruction_demand: Default::default(),
        workgroup_traffic: None,
        dynamic_barriers_per_cta: EventDemand::Exact(0),
        launch_count: 1,
    };
    let alt = ExecutableAlternative {
        payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
            vectorized: true,
            elems_per_thread: 4,
            block_threads: 256,
            grid_strided: false,
        }),
        diagnostic_label: "s5_runtime_synth",
        physical_spec: spec.clone(),
        phases: vec![ExecutionPhaseSpec::launch(0, "s5_runtime_synth", spec)],
        local_temps: Vec::new(),
        selected_planes: Vec::new(),
        proof_obligations: Vec::new(),
        bind_requirements: Vec::new(),
        eligibility: CandidateEligibility::generic(),
    };
    let mut continuation =
        ContinuationSignature::global_row_major(None, 16, &CandidateEligibility::generic());
    if !out_ports.is_empty() {
        let repr = seismic_lang::registry::representation("f16").expect("builtin f16");
        continuation = continuation.with_escaping_outputs(
            out_ports
                .iter()
                .map(|name| {
                    BoundaryTensorLayout::global_row_major((*name).to_string(), Some(repr), 16)
                })
                .collect(),
        );
    }
    let record = FrontierAlternative::new(
        alt,
        LaunchLocalSmemLayout::default(),
        Vec::new(),
        continuation,
        EffectBarrierContract::from_fences(&[], false, false),
        10.0,
    );
    let mut region = RegionAlternative::from_frontier_alternative(record);
    region.exchange = exchange;
    if let Some(bytes) = hop_staging_bytes {
        region.launch_units[0].collective_hop_plans = vec![DirectedHopPlan {
            src: Identity {
                physical: PhysicalIdentity::Uuid([1; 16]),
                backend: BackendName::Cuda,
                driver: "test".into(),
            },
            dst: Identity {
                physical: PhysicalIdentity::Uuid([2; 16]),
                backend: BackendName::Cuda,
                driver: "test".into(),
            },
            transport: CollectiveTransport::HostStaged,
            staging_buffer_bytes: Some(bytes),
            staging_buffer_constraints: Vec::new(),
        }];
    }
    region
}

fn synthetic_calibrated_physics() -> (DevicePhysics, ResourceGraph) {
    let device = cuda_device_spec_from_props(None, Some((8, 6)));
    let physics = device
        .calibrate_fixture(|_| Ok(1.0))
        .expect("calibrated synthetic physics");
    let resources = ResourceGraph::from_physics(&physics);
    (physics, resources)
}

/// 3. Negative control (`mc8yx8` #1): one priceable fused alternative `[0, 1]`
///    PLUS an unpriceable grouped cross-region edge `[0] -> [1]` (two wires each
///    individually priceable, whose combined grouped publish traffic overflows `u64`).
///
///    MUST fail closed with `Err(PartitionError::InvalidProposal { .. })` — NEVER
///    silently skip the unpriceable grouped edge and certify `[0, 1]`!
#[test]
fn s5_unpriceable_grouped_edge_fails_closed_even_when_fused_alternative_exists() {
    let (physics, resources) = synthetic_calibrated_physics();
    let huge_wire = u64::MAX / 3; // 2 * huge_wire < u64::MAX, but 4 * huge_wire overflows u64!
    let w1 = RegionValueId(10);
    let w2 = RegionValueId(11);

    let nodes = vec![
        synthetic_node(
            0,
            "prod",
            false,
            vec![],
            vec![
                dummy_port("o1", Some(w1), huge_wire),
                dummy_port("o2", Some(w2), huge_wire),
            ],
        ),
        synthetic_node(
            1,
            "cons",
            false,
            vec![
                dummy_port("i1", Some(w1), huge_wire),
                dummy_port("i2", Some(w2), huge_wire),
            ],
            vec![],
        ),
    ];

    let coupling = JointCouplingConfig::default();
    let config = GlobalSearchConfig {
        max_region_nodes: 2,
        joint_coupling: Some(&coupling),
        ..Default::default()
    };

    let result = search_optimal_joint_partition_plan_with_resources(
        &nodes,
        &physics,
        &resources,
        &config,
        &coupling,
        |ctx| match ctx.node_positions {
            [0] => Ok(RegionProposals::from(vec![(
                synthetic_alt("p0", 1e6, 4096, None, None, &["o1", "o2"]),
                (),
            )])),
            [1] => Ok(RegionProposals::from(vec![(
                synthetic_alt("c1", 1e6, 4096, None, None, &[]),
                (),
            )])),
            [0, 1] => Ok(RegionProposals::from(vec![(
                synthetic_alt("fused_01", 2e6, 4096, None, None, &[]),
                (),
            )])),
            _ => Ok(RegionProposals::from(Vec::new())),
        },
    );

    assert!(
        matches!(result, Err(PartitionError::InvalidProposal { .. })),
        "unpriceable grouped cross-region edge MUST fail closed with InvalidProposal, got: {result:?}"
    );
}

/// 4. Negative control (`mc8yx8` #2): `terminal_setup_ps` product overflow returns
///    a clean `Err(PartitionError::InvalidProposal)` instead of panicking or wrapping.
#[test]
fn s5_terminal_setup_overflow_returns_err_instead_of_panicking() {
    let (physics, resources) = synthetic_calibrated_physics();
    let opening = open_two_route_target(60, 10.0, 5.0, 100.0, 4096);
    let bulk = select_route(&opening, 1024, [9; 32], CudaExchange::Bulk);

    let nodes = vec![synthetic_node(0, "c0", true, vec![], vec![])];
    let coupling = JointCouplingConfig {
        max_host_staging_bytes: Some(4096),
        opening_policies: vec![JointOpeningPolicy {
            target: opening,
            max_staging_bytes: Some(4096),
            opening_setup_us: 1.0,
            staging_setup_us_per_byte: 1e18, // 1024 * 1e18 us overflows i64 picoseconds!
        }],
        pinned_opening: None,
        keep_k: 2,
        record_discards: false,
    };
    let config = GlobalSearchConfig {
        max_region_nodes: 1,
        joint_coupling: Some(&coupling),
        ..Default::default()
    };

    let result = search_optimal_joint_partition_plan_with_resources(
        &nodes,
        &physics,
        &resources,
        &config,
        &coupling,
        |ctx| match ctx.node_positions {
            [0] => Ok(RegionProposals::from(vec![(
                synthetic_alt("c0_bulk", 1e5, 1024, Some(bulk.clone()), None, &[]),
                (),
            )])),
            _ => Ok(RegionProposals::from(Vec::new())),
        },
    );

    assert!(
        matches!(result, Err(PartitionError::InvalidProposal { .. })),
        "terminal_setup_ps overflow MUST return Err(InvalidProposal) without panicking, got: {result:?}"
    );
}

/// 5. Concurrent staging lease soundness (`mc8yx8` #3):
///    Two INDEPENDENT 6-byte staging operations under `max_host_staging_bytes = Some(8)`
///    (`6 <= 8`, `6 + 6 = 12 > 8`) MUST serialize on the priced `comm_row` clock so
///    peak staging `max(6, 6) = 6 <= 8` is sound AND the certified makespan strictly
///    reflects serialization (tested for BOTH `Bulk` exchange staging AND
///    `DirectedHopPlan::staging_buffer_bytes` without `price.exchange`).
#[test]
fn s5_two_independent_6_byte_staging_leases_under_cap_8_serialize_with_exact_makespan() {
    let (physics, resources) = synthetic_calibrated_physics();
    let preds: Vec<Vec<usize>> = vec![vec![], vec![]]; // Completely independent nodes!

    // Subcase A: two independent 6-byte Bulk exchanges under cap 8.
    let opening = open_two_route_target(70, 50.0, 20.0, 100.0, 64);
    let bulk_0 = select_route(&opening, 6, [11; 32], CudaExchange::Bulk);
    let bulk_1 = select_route(&opening, 6, [12; 32], CudaExchange::Bulk);
    let ex_us = bulk_0.estimated_us();
    assert!(ex_us >= 20.0);

    let nodes_ex = vec![
        synthetic_node(0, "indep_ex0", true, vec![], vec![]),
        synthetic_node(1, "indep_ex1", true, vec![], vec![]),
    ];
    let coupling_ex = JointCouplingConfig {
        max_host_staging_bytes: Some(8),
        opening_policies: vec![],
        pinned_opening: None,
        keep_k: 2,
        record_discards: false,
    };
    let config_ex = GlobalSearchConfig {
        max_region_nodes: 1,
        predecessors: Some(&preds),
        joint_coupling: Some(&coupling_ex),
        ..Default::default()
    };

    let single_node = vec![synthetic_node(0, "single", false, vec![], vec![])];
    let single_cfg = GlobalSearchConfig {
        max_region_nodes: 1,
        joint_coupling: Some(&coupling_ex),
        ..Default::default()
    };
    let single_res = search_optimal_joint_partition_plan_with_resources(
        &single_node,
        &physics,
        &resources,
        &single_cfg,
        &coupling_ex,
        |_| {
            Ok(RegionProposals::from(vec![(
                synthetic_alt("compute_only", 1e4, 256, None, None, &[]),
                (),
            )]))
        },
    )
    .expect("single baseline compute");
    let single_compute_us = single_res.objective_qualification.exact_winner_us;
    assert!(single_compute_us > 0.0);

    let res_ex = search_optimal_joint_partition_plan_with_resources(
        &nodes_ex,
        &physics,
        &resources,
        &config_ex,
        &coupling_ex,
        |ctx| match ctx.node_positions {
            [0] => Ok(RegionProposals::from(vec![(
                synthetic_alt("e0", 1e4, 256, Some(bulk_0.clone()), None, &[]),
                (),
            )])),
            [1] => Ok(RegionProposals::from(vec![(
                synthetic_alt("e1", 1e4, 256, Some(bulk_1.clone()), None, &[]),
                (),
            )])),
            _ => Ok(RegionProposals::from(Vec::new())),
        },
    )
    .expect("serialized independent 6-byte Bulk exchanges under cap 8 must succeed");

    assert_eq!(res_ex.winner.peak_staging_bytes, 6);
    let expected_serialized_ex_us = single_compute_us + 2.0 * ex_us;
    assert!(
        res_ex.objective_qualification.exact_winner_us + 1e-6 >= expected_serialized_ex_us,
        "independent 6-byte Bulk exchanges MUST serialize on communicator clock: got {} us < serialized floor {} us",
        res_ex.objective_qualification.exact_winner_us,
        expected_serialized_ex_us
    );
    assert!(
        res_ex.winner.cost.effective_wall_us + 1e-6 >= expected_serialized_ex_us,
        "reconstructed DAG cost must also reflect communicator serialization: got {} us < {} us",
        res_ex.winner.cost.effective_wall_us,
        expected_serialized_ex_us
    );

    // Subcase B: two independent 6-byte hop_staging_bytes launches (NO price.exchange,
    // NO has_collective) under cap 8 MUST serialize on the staging lease clock!
    let nodes_hop = vec![
        synthetic_node(0, "indep_hop0", false, vec![], vec![]),
        synthetic_node(1, "indep_hop1", false, vec![], vec![]),
    ];
    let single_hop_baseline = search_optimal_joint_partition_plan_with_resources(
        &single_node,
        &physics,
        &resources,
        &single_cfg,
        &coupling_ex,
        |_| {
            Ok(RegionProposals::from(vec![(
                synthetic_alt("big_compute", 1e8, 0, None, None, &[]),
                (),
            )]))
        },
    )
    .expect("single big compute");
    let big_compute_us = single_hop_baseline.objective_qualification.exact_winner_us;
    assert!(big_compute_us > 1.0);

    let res_hop = search_optimal_joint_partition_plan_with_resources(
        &nodes_hop,
        &physics,
        &resources,
        &config_ex,
        &coupling_ex,
        |ctx| match ctx.node_positions {
            [0] => Ok(RegionProposals::from(vec![(
                synthetic_alt("h0", 1e8, 0, None, Some(6), &[]),
                (),
            )])),
            [1] => Ok(RegionProposals::from(vec![(
                synthetic_alt("h1", 1e8, 0, None, Some(6), &[]),
                (),
            )])),
            _ => Ok(RegionProposals::from(Vec::new())),
        },
    )
    .expect("serialized independent 6-byte hop-staging regions under cap 8 must succeed");

    assert_eq!(res_hop.winner.peak_staging_bytes, 6);
    assert!(
        res_hop.objective_qualification.exact_winner_us + 1e-6 >= 2.0 * big_compute_us,
        "two independent 6-byte hop-staging launches MUST serialize on staging lease clock: got {} us < 2 * {} us",
        res_hop.objective_qualification.exact_winner_us,
        big_compute_us
    );
    assert!(
        res_hop.winner.cost.effective_wall_us + 1e-6 >= 2.0 * big_compute_us,
        "reconstructed DAG cost must include explicit staging-lease ordering edge: got {} us < 2 * {} us",
        res_hop.winner.cost.effective_wall_us,
        big_compute_us
    );
    assert!(
        !res_hop.winner.dag.edges.is_empty(),
        "reconstructed DAG must carry the explicit staging-lease ordering edge between independent hop-staging regions"
    );
}

// ============================================================================
// `keep_k = 1` Tied & Sub-ps Inverted Qualification Controls (`mtcn8f`)
// ============================================================================

/// 6. `keep_k = 1` exact-tie control (`mtcn8f`):
///    Two distinct valid joint plans with identical picosecond AND exact `f64`
///    cost under `keep_k = 1` MUST still discover the tied runner-up internally
///    (`internal_keep_k = coupling.keep_k.max(2)`) and emit
///    `QuantizationMarginStatus::WithinQuantizationMargin` with
///    `certified_gap_ps == Some(0)` — NEVER falsely claiming `UniquePlan` or
///    `CertifiedStrict`!
#[test]
fn s5_keep_k_1_tied_plans_never_certifies_unique_plan() {
    let physics = calibrated_cuda_physics();
    let entries = single_collective_entry();
    let payload_bytes = 256u64;
    let empty_hist = BTreeMap::new();
    let empty_scans = BTreeMap::new();
    let mut cache = RegionCompileCache::default();

    // Two distinct openings with identical Bulk latency (5.0 us), bandwidth (100 GB/s),
    // and opening setup latency (1.0 us) -> exact 0 ps tie between two distinct plans.
    let open_tie_a = open_two_route_target(80, 15.0, 5.0, 100.0, 4096);
    let open_tie_b = open_two_route_target(90, 15.0, 5.0, 100.0, 4096);
    let offers_tie = BTreeMap::from([(
        0usize,
        vec![
            select_route(&open_tie_a, payload_bytes, [21; 32], CudaExchange::Bulk),
            select_route(&open_tie_b, payload_bytes, [21; 32], CudaExchange::Bulk),
        ],
    )]);
    let coupling_k1 = JointCouplingConfig {
        max_host_staging_bytes: Some(512),
        opening_policies: vec![
            JointOpeningPolicy {
                target: open_tie_a,
                max_staging_bytes: Some(512),
                opening_setup_us: 1.0,
                staging_setup_us_per_byte: 0.0,
            },
            JointOpeningPolicy {
                target: open_tie_b,
                max_staging_bytes: Some(512),
                opening_setup_us: 1.0,
                staging_setup_us_per_byte: 0.0,
            },
        ],
        pinned_opening: None,
        keep_k: 1,
        record_discards: false,
    };

    let plan = plan_coupled_region_entries(
        &entries,
        RowRegime::General,
        1,
        &physics,
        &PrecisionContract::Exact,
        &offers_tie,
        &coupling_k1,
        &empty_hist,
        &empty_scans,
        None,
        &mut cache,
    )
    .expect("keep_k=1 tied joint search must succeed");

    let proof = plan.joint_proof();
    let qual = &proof.objective_qualification;
    assert!(proof.verify_all_certificates());
    assert!(
        plan.runner_up.is_none(),
        "caller requested keep_k=1 so compiled runner-up witness must stay None"
    );
    assert_eq!(
        proof.runner_up_makespan_ps,
        Some(proof.certified_makespan_ps),
        "internal keep_k.max(2) must certify the exact tied runner-up makespan"
    );
    assert_eq!(qual.certified_gap_ps, Some(0));
    assert_ne!(
        qual.status,
        QuantizationMarginStatus::UniquePlan,
        "keep_k=1 with two tied plans MUST NEVER emit UniquePlan"
    );
    assert_eq!(
        qual.status,
        QuantizationMarginStatus::WithinQuantizationMargin,
        "keep_k=1 exact tie must emit WithinQuantizationMargin"
    );
    assert!(
        qual.exact_margin_us.expect("exact_margin_us present").abs() < 1e-12,
        "exact f64 margin for identical plans must be 0.0 us, got {:?}",
        qual.exact_margin_us
    );
    assert!(!qual.inverted_under_exact_f64);
}

/// 7. `keep_k = 1` sub-picosecond inverted & post-rounding-tied controls (`mtcn8f`):
///    - Case A (true sub-ps inversion): across 2 collective stages + terminal setup,
///      Plan A accumulates `3 * (+0.4 ps) = +1.2 ps` rounded DOWN to `0 ps`, while
///      Plan B has `+0.6 ps` on terminal setup rounded UP to `+1 ps`. Thus integer
///      picoseconds rank `Plan A < Plan B` (`certified_gap_ps == Some(1)`), while exact
///      unrounded `f64` replay proves `Plan B` is `0.6 ps` FASTER (`exact_margin_us < 0.0`,
///      `inverted_under_exact_f64 == true`). Under `keep_k = 1`, this MUST emit
///      `WithinQuantizationMargin` with `inverted_under_exact_f64 == true` — NEVER
///      `UniquePlan` and NEVER `CertifiedStrict`!
///    - Case B (sub-ps margin collapsing to exact 0 ps tie after rounding): `0.2 ps`
///      separation on `opening_setup_us` under `keep_k = 1` rounds to `certified_gap_ps == Some(0)`
///      and MUST also emit `WithinQuantizationMargin` (NEVER `UniquePlan`).
#[test]
fn s5_keep_k_1_sub_ps_inverted_plans_never_certifies_unique_plan() {
    let physics = calibrated_cuda_physics();
    let payload_bytes = 256u64;
    let empty_hist = BTreeMap::new();
    let empty_scans = BTreeMap::new();
    let mut cache = RegionCompileCache::default();

    // Case A: true sub-ps inversion across 2 stages + terminal setup with `keep_k = 1`.
    {
        let entries = two_stage_collective_entries();
        // Plan A: each Bulk hop adds +0.4 ps (rounds DOWN), setup adds +0.4 ps (rounds DOWN)
        //   -> rounded delta = 0 ps, exact delta = +1.2 ps.
        // Plan B: each Bulk hop adds 0.0 ps, setup adds +0.6 ps (rounds UP to +1 ps)
        //   -> rounded delta = +1 ps, exact delta = +0.6 ps (0.6 ps FASTER in exact f64!).
        let open_a = open_two_route_target(100, 15.0, 5.0 + 4e-7, 100.0, 4096);
        let open_b = open_two_route_target(110, 15.0, 5.0, 100.0, 4096);

        let offers_inv = BTreeMap::from([
            (
                0usize,
                vec![
                    select_route(&open_a, payload_bytes, [31; 32], CudaExchange::Bulk),
                    select_route(&open_b, payload_bytes, [31; 32], CudaExchange::Bulk),
                ],
            ),
            (
                1usize,
                vec![
                    select_route(&open_a, payload_bytes, [32; 32], CudaExchange::Bulk),
                    select_route(&open_b, payload_bytes, [32; 32], CudaExchange::Bulk),
                ],
            ),
        ]);
        let coupling_inv = JointCouplingConfig {
            max_host_staging_bytes: Some(512),
            opening_policies: vec![
                JointOpeningPolicy {
                    target: open_a,
                    max_staging_bytes: Some(512),
                    opening_setup_us: 1.0 + 4e-7,
                    staging_setup_us_per_byte: 0.0,
                },
                JointOpeningPolicy {
                    target: open_b,
                    max_staging_bytes: Some(512),
                    opening_setup_us: 1.0 + 6e-7,
                    staging_setup_us_per_byte: 0.0,
                },
            ],
            pinned_opening: None,
            keep_k: 1,
            record_discards: false,
        };

        let inv_plan = plan_coupled_region_entries(
            &entries,
            RowRegime::General,
            1,
            &physics,
            &PrecisionContract::Exact,
            &offers_inv,
            &coupling_inv,
            &empty_hist,
            &empty_scans,
            None,
            &mut cache,
        )
        .expect("keep_k=1 sub-ps inverted joint search must succeed and qualify inversion");

        let proof = inv_plan.joint_proof();
        let qual = &proof.objective_qualification;
        assert!(proof.verify_all_certificates());
        assert!(
            inv_plan.runner_up.is_none(),
            "caller requested keep_k=1 so compiled runner-up witness must stay None"
        );
        assert_eq!(
            qual.certified_gap_ps,
            Some(1),
            "integer picosecond rounding must separate Plan A and Plan B by +1 ps"
        );
        assert!(
            qual.inverted_under_exact_f64,
            "exact f64 replay MUST detect the sub-ps inversion (exact_margin_us={:?})",
            qual.exact_margin_us
        );
        let exact_margin_ps = qual.exact_margin_us.expect("exact_margin_us present") * PS_PER_US;
        assert!(
            exact_margin_ps < -0.1,
            "exact f64 runner-up must be strictly faster than rounded winner, got {exact_margin_ps} ps"
        );
        assert_ne!(
            qual.status,
            QuantizationMarginStatus::UniquePlan,
            "keep_k=1 sub-ps inverted pair MUST NEVER emit UniquePlan"
        );
        assert_eq!(
            qual.status,
            QuantizationMarginStatus::WithinQuantizationMargin,
            "keep_k=1 sub-ps inverted pair MUST surface WithinQuantizationMargin"
        );
    }

    // Case B: sub-ps separation (0.2 ps) that collapses to an exact 0 ps tie after rounding
    // under `keep_k = 1` MUST also surface `WithinQuantizationMargin` (never `UniquePlan`).
    {
        let entries = single_collective_entry();
        let open_1 = open_two_route_target(120, 15.0, 5.0, 100.0, 4096);
        let open_2 = open_two_route_target(130, 15.0, 5.0, 100.0, 4096);
        let offers_sub = BTreeMap::from([(
            0usize,
            vec![
                select_route(&open_1, payload_bytes, [33; 32], CudaExchange::Bulk),
                select_route(&open_2, payload_bytes, [33; 32], CudaExchange::Bulk),
            ],
        )]);
        let coupling_sub = JointCouplingConfig {
            max_host_staging_bytes: Some(512),
            opening_policies: vec![
                JointOpeningPolicy {
                    target: open_1,
                    max_staging_bytes: Some(512),
                    opening_setup_us: 1.0,
                    staging_setup_us_per_byte: 0.0,
                },
                JointOpeningPolicy {
                    target: open_2,
                    max_staging_bytes: Some(512),
                    opening_setup_us: 1.0 + 2e-7, // 0.2 ps slower -> rounds to identical ps
                    staging_setup_us_per_byte: 0.0,
                },
            ],
            pinned_opening: None,
            keep_k: 1,
            record_discards: false,
        };

        let sub_plan = plan_coupled_region_entries(
            &entries,
            RowRegime::General,
            1,
            &physics,
            &PrecisionContract::Exact,
            &offers_sub,
            &coupling_sub,
            &empty_hist,
            &empty_scans,
            None,
            &mut cache,
        )
        .expect("keep_k=1 sub-ps post-rounding tie must succeed");

        let proof = sub_plan.joint_proof();
        let qual = &proof.objective_qualification;
        assert!(sub_plan.runner_up.is_none());
        assert_eq!(qual.certified_gap_ps, Some(0));
        assert_ne!(qual.status, QuantizationMarginStatus::UniquePlan);
        assert_eq!(qual.status, QuantizationMarginStatus::WithinQuantizationMargin);
        let exact_margin_ps = qual.exact_margin_us.unwrap().abs() * PS_PER_US;
        assert!(
            (exact_margin_ps - 0.2).abs() < 0.05,
            "expected ~0.2 ps exact separation under keep_k=1, got {exact_margin_ps} ps"
        );
    }
}
