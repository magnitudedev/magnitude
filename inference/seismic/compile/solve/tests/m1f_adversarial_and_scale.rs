use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Instant;

use seismic_lang::registry::representation;
use seismic_lang::types::DType;
use seismic_loop_ir::compute::{EntryInstanceId, SourceOrigin};
use seismic_loop_ir::{StmtId, SymExpr, TensorId};
use seismic_operand::recipe::{StorageCapabilities, SubgroupContract, SubgroupOps};
use seismic_operand::{
    DecodePlacement, DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor,
    ExecutableOperandRecipe, HardExecutionLimits, MatrixElem, OnChipHierarchySpec, OperandFormat,
    OperandView, PhysicalIdentity, PhysicalService, ReportedResidency, ResidencyLimits,
};
use seismic_schedule::identity::{
    BoundaryContract, CodeFamilyKey, GroupStructuralKey, TopologyCanonicalKey,
};
use seismic_schedule::planner::{
    default_resource_graph_for_device, BarrierEmission, BarrierSites, CandidateEligibility,
    ComputeDemand, EventDemand, FormedKernelResources, InstructionDemand, MissingServiceRates,
    PhysicalCandidateSpec, PrecomputedLaunchContext,
};
use seismic_schedule::planning::family::{
    ContractSplitFamilySpec, LegalParamDomain, ParamBinding, ParametricSplitFamily,
    ParametricSplitKind, RealizationFamily,
};
use seismic_schedule::planning::partition::CoupledGroupAlternative;
use seismic_schedule::planning::providers::contract_map::{
    ContractForm, DenseDots, SplitWorkModel,
};
use seismic_schedule::planning::providers::{
    ContinuationSignature, ContractMapPayload, ContractMrwRealization, EffectBarrierContract,
    ExecutableAlternative, ExecutionPhaseSpec, FrontierAlternative, TypedOpExecutionPayload,
};
use seismic_schedule::scratch::{DerivedFenceScope, LaunchLocalSmemLayout};
use seismic_schedule::{
    AccessMode, CodeWordSchedule, ContractionMap, ExecutionMapping, MultiRowWarpMapping,
    WarpRowLayout,
};

use seismic_solve::{
    project_axis_cached, project_axis_uncached, validate_region_dag_acyclic, AxisFamily,
    ChoiceCoord, ChoicePricer, CollectiveHops, ContinuationContext, CoupledRefusalKey,
    CouplingConstraint, DriverObservation, EvidenceEnvironment, EvidenceStore, FactoredSpace,
    FormationGeometry, FormationQuery, FormationStep, GroupAxis, HardwareLaunchPricer, HingeCurve,
    HingeTerm, LowerBoundVector, OccurrenceBindings, OptimizeOutcome, OptimizeQuery, ProjectedCost,
    ProjectionCache, ProjectionQueryMode, ProvedIncumbent, QualifyOutcome, QualifyQuery,
    RealizationTopology, SpanOccurrence, SpanTemplate,
};

// ============================================================================
// Shared Test Fixture Helpers
// ============================================================================

fn test_env() -> EvidenceEnvironment {
    EvidenceEnvironment {
        target_hash: [0x11; 32],
        options_hash: [0x22; 32],
        device_legality_hash: [0x33; 32],
        driver_epoch: 1,
    }
}

fn dummy_formed(block_threads: u32) -> FormedKernelResources {
    FormedKernelResources {
        emission: BarrierEmission::Generated(BarrierSites::default()),
        block_threads,
        registers_per_thread: 32,
        local_bytes_per_thread: 0,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        max_blocks_per_sm: NonZeroU32::new(4).unwrap(),
    }
}

/// Construct a distinct singleton [`AxisFamily`] ordered deterministically by
/// `variant_rank` (encoding `variant_rank` into `block_threads` / `elems_per_thread`
/// so `CodeFamilyKey`, `GroupStructuralKey`, and `BoundExecutionKey` are all
/// distinct and strictly ordered by `variant_rank` without touching diagnostic strings!).
fn make_singleton_family(variant_rank: u32) -> AxisFamily {
    let elems = variant_rank + 1;
    let block_threads = 128;
    let spec = PhysicalCandidateSpec {
        id: format!("cand_{variant_rank}"),
        block_threads,
        subgroup_width: 32,
        estimated_grid: [16, 1, 1],
        smem_bytes: 0,
        regs_per_thread: 32,
        union_tax_extra_regs: 0,
        compute: ComputeDemand::vector_fp32(1024.0 * f64::from(elems)),
        link_us: 0.0,
        global_bytes: 4096 * u64::from(elems),
        l2_bytes: 0,
        repeated_read_bytes: 0,
        instruction_demand: InstructionDemand::default(),
        workgroup_traffic: None,
        dynamic_barriers_per_cta: EventDemand::Exact(0),
        launch_count: 1,
    };
    let elig = CandidateEligibility::generic();
    let alt = ExecutableAlternative {
        payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
            vectorized: true,
            elems_per_thread: elems,
            block_threads,
            grid_strided: false,
        }),
        diagnostic_label: "map_test",
        phases: vec![ExecutionPhaseSpec::single_launch(0, "map_test")],
        selected_planes: Vec::new(),
        local_temps: Vec::new(),
        eligibility: elig.clone(),
        proof_obligations: Vec::new(),
        bind_requirements: Vec::new(),
        physical_spec: spec,
    };
    let frontier = FrontierAlternative::new(
        alt,
        LaunchLocalSmemLayout::default(),
        Vec::new(),
        ContinuationSignature::global_row_major(None, 16, &elig),
        EffectBarrierContract {
            max_fence_scope: Some(DerivedFenceScope::Threadgroup),
            preserves_exact_order: false,
            has_external_sync: false,
        },
        1.0,
    );
    let coupled = Arc::new(CoupledGroupAlternative::direct(
        SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(0),
        },
        1,
        frontier,
    ));
    AxisFamily::from_family(RealizationFamily::Singleton(coupled), None)
}

/// Construct a real `ParametricSplitFamily` (`ContractSplitFamilySpec`) covering
/// `domain` in O(1) bytes.
fn make_contract_split_axis_family(domain: LegalParamDomain) -> AxisFamily {
    let mrw = Arc::new(MultiRowWarpMapping {
        logical_n: SymExpr::Const(32),
        tile_n: 4,
        rows_per_warp: 1,
        subgroup_size: 32,
        code_word_schedule: CodeWordSchedule::FullSubblockPreload,
        access_mode: AccessMode::Default,
        row_layout: WarpRowLayout::Contiguous,
        tile_m: 1,
        logical_m: SymExpr::Const(1),
        segments: Vec::new(),
    });
    let dots = DenseDots {
        batch: 1,
        m: 1,
        n: 32,
        k: 4096,
    };
    let output_elements = dots.batch * dots.m * dots.n;
    let output_bytes = output_elements * 2;
    let base_global_bytes = 4096 * 2 + 32 * 4096 * 2 + output_bytes;
    let base_repeated_read_bytes = 0;
    let base_estimated_grid = [8, 1, 1];
    let base_flops = (output_elements as f64) * 2.0 * (dots.k as f64);

    let base_partial = PhysicalCandidateSpec {
        id: "split_k_base".to_string(),
        block_threads: 128,
        subgroup_width: 32,
        estimated_grid: base_estimated_grid,
        smem_bytes: 0,
        regs_per_thread: 40,
        union_tax_extra_regs: 0,
        compute: ComputeDemand::vector_fp32(base_flops),
        link_us: 0.0,
        global_bytes: base_global_bytes,
        l2_bytes: 0,
        repeated_read_bytes: base_repeated_read_bytes,
        instruction_demand: InstructionDemand::default(),
        workgroup_traffic: None,
        dynamic_barriers_per_cta: EventDemand::Exact(0),
        launch_count: 1,
    };
    let mut base_merge = base_partial.clone();
    base_merge.repeated_read_bytes = 0;
    base_merge.instruction_demand = InstructionDemand::default();

    let family_spec = ContractSplitFamilySpec {
        dots,
        work_model: SplitWorkModel::Quantized,
        output_bytes,
        output_elements,
        base_sectors_applicable: false,
        base_global_load_sector_bytes: EventDemand::Inapplicable,
        base_unresolved: MissingServiceRates::default(),
        exact_shape: true,
        base_global_bytes,
        base_repeated_read_bytes,
        base_estimated_grid,
        base_flops,
        mrw_mapping: Arc::clone(&mrw),
        device_gpu_fma_width: 32,
        is_gpu: true,
        base_id: "split_k_base".to_string(),
    };

    let fmt = OperandFormat::dense(representation("f16").unwrap(), DType::F16);
    let recipe = ExecutableOperandRecipe::try_new(
        fmt,
        OperandView::DirectNative(MatrixElem::F16),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        Vec::new(),
        false,
    )
    .unwrap();
    let realization = ContractMrwRealization {
        contract_map: ContractionMap {
            origins: None,
            output_body: None,
            logical_m: SymExpr::Const(1),
            logical_n: SymExpr::Const(32),
            logical_k: SymExpr::Const(4096),
            k_start: SymExpr::Const(0),
            k_step: SymExpr::Const(1),
            a_tensor: TensorId(0),
            a_physical_m: None,
            a_physical_k: None,
            a_is_reshaped_rank3: false,
            b_tensor: TensorId(1),
            b_physical_n: None,
            b_physical_n_axis: None,
            b_physical_k: None,
            batched_rank3: None,
        },
        a_recipe: recipe.clone(),
        b_recipe: recipe,
        tile_k: 64,
        mapping: ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 1,
            lane_axis: 2,
        },
        mrw_mapping: mrw,
        split: None,
        symbolic_grid: [SymExpr::Const(8), SymExpr::Const(1), SymExpr::Const(1)],
    };
    let elig = CandidateEligibility::generic();
    let alt = ExecutableAlternative {
        payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            form: ContractForm::Dense2D,
            rows_per_warp: 1,
            warps_per_cta: 4,
            block_threads: 128,
            realization: Box::new(realization),
        }),
        diagnostic_label: "contract_split_k",
        phases: vec![
            ExecutionPhaseSpec::single_launch(0, "partial"),
            ExecutionPhaseSpec::launch(1, "merge", base_merge),
        ],
        selected_planes: Vec::new(),
        local_temps: Vec::new(),
        eligibility: elig.clone(),
        proof_obligations: Vec::new(),
        bind_requirements: Vec::new(),
        physical_spec: base_partial,
    };
    let frontier = FrontierAlternative::new(
        alt,
        LaunchLocalSmemLayout::default(),
        Vec::new(),
        ContinuationSignature::global_row_major(None, 16, &elig),
        EffectBarrierContract {
            max_fence_scope: Some(DerivedFenceScope::Threadgroup),
            preserves_exact_order: false,
            has_external_sync: false,
        },
        1.0,
    );
    let boundary = BoundaryContract::from_frontier(&frontier, None);
    let code_family = CodeFamilyKey::from_frontier(&frontier);
    let structural_key = GroupStructuralKey::from_frontier(&frontier, None);
    let coupled = Arc::new(CoupledGroupAlternative::direct(
        SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(0),
        },
        2,
        frontier,
    ));
    let fam = Arc::new(ParametricSplitFamily {
        base: coupled,
        boundary: boundary.clone(),
        code_family,
        domain,
        kind: ParametricSplitKind::ContractSplit(family_spec),
    });
    AxisFamily::new(
        RealizationFamily::Parametric(fam),
        code_family,
        boundary,
        structural_key,
    )
}

fn test_gpu_physics() -> DevicePhysics {
    let spec = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x42; 16]),
        DeviceCapabilities {
            subgroup_ops: SubgroupOps::FULL,
            subgroup: SubgroupContract::GuaranteedFixed(32),
            matrix_atoms: Vec::new(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_subgroups_per_cta: Some(32),
            max_local_size: [1024, 1024, 64],
            residency: ResidencyLimits::Reported(ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 96 * 1024,
            max_static_smem_bytes_per_cta: 96 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        OnChipHierarchySpec::default(),
    )
    .expect("valid test DeviceSpec");
    DevicePhysics::test_fixture(&spec, |svc| match svc {
        PhysicalService::DramRead => Ok(1000.0),
        PhysicalService::VectorF32 => Ok(32_000.0),
        PhysicalService::Launch => Ok(1.5),
        _ => Ok(1000.0),
    })
    .expect("valid DevicePhysics")
}

/// Pluggable analytical pricer for exact counterexample and scale tests.
struct FnPricer<F> {
    tag: u8,
    f: F,
}

impl<F> FnPricer<F> {
    fn new(tag: u8, f: F) -> Self {
        Self { tag, f }
    }
}

impl<F> ChoicePricer for FnPricer<F>
where
    F: Fn(usize, u32, ParamBinding, Option<FormedKernelResources>) -> ProjectedCost,
{
    fn pricing_law_hash(&self) -> [u8; 32] {
        [self.tag; 32]
    }

    fn stream_family(
        &self,
        group: usize,
        family_idx: u32,
        axis_family: &AxisFamily,
        domain: &LegalParamDomain,
        evidence: &EvidenceStore,
        env: &EvidenceEnvironment,
        emit: &mut dyn FnMut(
            ParamBinding,
            Option<FormedKernelResources>,
            FormationGeometry,
            ProjectedCost,
        ),
        reject: &mut dyn FnMut(String),
    ) {
        let geom = FormationGeometry {
            block_threads: 128,
            smem_bytes: 0,
        };
        let mut handle = |param: ParamBinding| {
            if let Some(reason) = evidence.is_family_refused(env, axis_family.code_family, param) {
                reject(reason.to_string());
                return;
            }
            let formed = evidence.formed_resources(env, axis_family.code_family, param);
            let cost = (self.f)(group, family_idx, param, formed);
            emit(param, formed, geom, cost);
        };
        match domain {
            LegalParamDomain::Unit => handle(ParamBinding::Unit),
            LegalParamDomain::Interval { lo, hi } => {
                for s in *lo..=*hi {
                    handle(ParamBinding::Split(s));
                }
            }
            LegalParamDomain::Explicit(vals) => {
                for &s in vals.iter() {
                    handle(ParamBinding::Split(s));
                }
            }
        }
    }
}

fn single_topo_template(groups: Vec<GroupAxis>) -> Arc<SpanTemplate> {
    let group_families: Vec<Vec<u32>> = groups
        .iter()
        .map(|g| (0..g.len() as u32).collect())
        .collect();
    let incoming = vec![Vec::new(); groups.len()];
    let topo = RealizationTopology::new(0, TopologyCanonicalKey::default(), group_families);
    SpanTemplate::new(groups, incoming, Arc::new(CollectiveHops::new()), vec![topo])
}

// ============================================================================
// 1. Astra Cold Counterexample: (1, 9) vs (9, 1) with suffixes (8, 0) & (0, 8)
// ============================================================================

#[test]
fn astra_cold_counterexample_relaxation_never_discards_winners() {
    let env = test_env();
    let bindings = OccurrenceBindings::default();
    // Three unresolved alternatives:
    //   0: (compute=1, memory=9) -> wins under suffix (8, 0) with wall=9
    //   1: (compute=9, memory=1) -> wins under suffix (0, 8) with wall=9
    //   2: (compute=12, memory=12) -> strictly loses in BOTH suffix worlds (20 > 9)
    let template = single_topo_template(vec![GroupAxis::new(vec![
        make_singleton_family(0),
        make_singleton_family(1),
        make_singleton_family(2),
    ])]);
    let space = FactoredSpace::from_template(Arc::clone(&template), Vec::new(), Vec::new());
    let evidence = EvidenceStore::new();

    let pricer = FnPricer::new(1, |_g, fi, _p, _formed| match fi {
        0 => ProjectedCost::exact_compute_memory(1.0, 9.0, 0, 1),
        1 => ProjectedCost::exact_compute_memory(9.0, 1.0, 0, 1),
        2 => ProjectedCost::exact_compute_memory(12.0, 12.0, 0, 1),
        _ => unreachable!(),
    });

    // Verify optimistic relaxation lb({0, 1}) == (1, 1):
    let lb_0 = LowerBoundVector::from_compute_memory(1.0, 9.0);
    let lb_1 = LowerBoundVector::from_compute_memory(9.0, 1.0);
    let lb_union = lb_0.union(lb_1);
    assert_eq!(lb_union.services[0], 1.0);
    assert_eq!(lb_union.services[4], 1.0);

    let suffixes = vec![
        LowerBoundVector::from_compute_memory(8.0, 0.0),
        LowerBoundVector::from_compute_memory(0.0, 8.0),
    ];
    let continuation = ContinuationContext::with_suffixes(LowerBoundVector::zero(), suffixes, false);

    // Even with a proved concrete incumbent `U = 9.0` across both suffix worlds:
    // - `lb_union + (8, 0) = (9, 1)` -> wall 9.0 (NOT > 9.0)
    // - `lb_union + (0, 8) = (1, 9)` -> wall 9.0 (NOT > 9.0)
    // - Alternative 0 + (8, 0) = (9, 9) -> wall 9.0 (NOT > 9.0 -> MUST STAY LIVE!)
    // - Alternative 1 + (0, 8) = (9, 9) -> wall 9.0 (NOT > 9.0 -> MUST STAY LIVE!)
    // - Alternative 2 + both suffixes = 20.0 > 9.0 -> STRICTLY EXCLUDED!
    let incumbent = ProvedIncumbent::uniform(ChoiceCoord::new(0, vec![(99, ParamBinding::Unit)]), 9.0);
    let step = FormationQuery::step(
        &space,
        &evidence,
        &env,
        &bindings,
        &pricer,
        Some(&incumbent),
        &continuation,
        ProjectionQueryMode::Standard,
    );

    match step {
        FormationStep::NeedsEvidence {
            requests,
            exclusions,
        } => {
            let requested_fams: Vec<u32> = requests.iter().map(|r| r.seed_coord.choices[0].0).collect();
            assert!(requested_fams.contains(&0), "must request evidence for (1, 9)");
            assert!(requested_fams.contains(&1), "must request evidence for (9, 1)");
            assert!(
                !requested_fams.contains(&2),
                "strictly worse (12, 12) must be excluded against U=9.0"
            );
            assert!(
                exclusions.iter().any(|e| e.excluded_family == Some(2)),
                "exclusion certificate for family 2 must be recorded"
            );
        }
        other => panic!("expected NeedsEvidence for cold (1,9) & (9,1), got {other:?}"),
    }

    // Cold OptimizeQuery must NEVER treat optimistic relaxation (1, 1) as a concrete witness!
    match OptimizeQuery::run(&space, &evidence, &env, &bindings, &pricer, None, false) {
        OptimizeOutcome::NeedsEvidence(reqs) => {
            assert!(!reqs.is_empty());
        }
        other => panic!("cold OptimizeQuery must request evidence, got {other:?}"),
    }
}

// ============================================================================
// 2. Astra Off-Diagonal Counterexample: {(2, 3), (3, 2)} legal, (2, 2) & (3, 3) refused
// ============================================================================

#[test]
fn astra_off_diagonal_counterexample_qualify_and_formation_recovery() {
    let env = test_env();
    let bindings = OccurrenceBindings::default();

    // 2 axes, each with 2 families representing parameter choices 2 (idx 0) and 3 (idx 1).
    let template = single_topo_template(vec![
        GroupAxis::new(vec![make_singleton_family(2), make_singleton_family(3)]),
        GroupAxis::new(vec![make_singleton_family(2), make_singleton_family(3)]),
    ]);

    // (a) Qualify with explicit AllowedSubset {(0, 1), (1, 0)} (i.e. {(2, 3), (3, 2)}):
    // Local minima (0, 0) = (2, 2) is ILLEGAL -> Qualify MUST return least completable (0, 1) = (2, 3)!
    let allowed_constraint = CouplingConstraint::allowed_subset(
        0,
        vec![0, 1],
        vec![
            vec![(0, ParamBinding::Unit), (1, ParamBinding::Unit)],
            vec![(1, ParamBinding::Unit), (0, ParamBinding::Unit)],
        ],
    );
    let space_allowed = FactoredSpace::from_template(
        Arc::clone(&template),
        vec![allowed_constraint],
        Vec::new(),
    );
    let empty_ev = EvidenceStore::new();
    match QualifyQuery::run(&space_allowed, &empty_ev, Some(&env)) {
        QualifyOutcome::Qualified(witnesses) => {
            assert_eq!(witnesses.len(), 1);
            assert_eq!(
                witnesses[0].coord,
                ChoiceCoord::new(0, vec![(0, ParamBinding::Unit), (1, ParamBinding::Unit)]),
                "Qualify must select least completable (2, 3), not illegal local minimum (2, 2)"
            );
        }
        other => panic!("expected Qualified, got {other:?}"),
    }

    // (a2) Also verify Qualify on parametric {2, 3} x {2, 3} with ForbiddenTuple((2,2)) & ((3,3)):
    let param_template = single_topo_template(vec![
        GroupAxis::new(vec![make_contract_split_axis_family(
            LegalParamDomain::from_values([2, 3]),
        )]),
        GroupAxis::new(vec![make_contract_split_axis_family(
            LegalParamDomain::from_values([2, 3]),
        )]),
    ]);
    let mut param_space =
        FactoredSpace::from_template(Arc::clone(&param_template), Vec::new(), Vec::new());
    param_space.apply_coupled_refusal(CoupledRefusalKey::new(
        param_template.id,
        0,
        vec![(0, (0, ParamBinding::Split(2))), (1, (0, ParamBinding::Split(2)))],
    ));
    param_space.apply_coupled_refusal(CoupledRefusalKey::new(
        param_template.id,
        0,
        vec![(0, (0, ParamBinding::Split(3))), (1, (0, ParamBinding::Split(3)))],
    ));
    match QualifyQuery::run(&param_space, &empty_ev, Some(&env)) {
        QualifyOutcome::Qualified(witnesses) => {
            assert_eq!(witnesses.len(), 1);
            assert_eq!(
                witnesses[0].coord,
                ChoiceCoord::new(0, vec![(0, ParamBinding::Split(2)), (0, ParamBinding::Split(3))]),
                "Parametric Qualify must advance from blocked S_min (2,2) to legal (2,3)"
            );
        }
        other => panic!("expected Qualified parametric witness (2,3), got {other:?}"),
    }

    // (b) Diagonal formation + off-diagonal recovery on the 2x2 singleton space:
    let mut space = FactoredSpace::from_template(Arc::clone(&template), Vec::new(), Vec::new());
    let mut evidence = EvidenceStore::new();
    let pricer = FnPricer::new(2, |g, fi, _p, _formed| {
        // Distinct costs so (2, 3) = (0, 1) costs 10 + 30 = 40 and (3, 2) = (1, 0) costs 15 + 20 = 35
        let cost = match (g, fi) {
            (0, 0) => 10.0,
            (0, 1) => 15.0,
            (1, 0) => 20.0,
            (1, 1) => 30.0,
            _ => unreachable!(),
        };
        ProjectedCost::exact_scalar(cost, 0, 1)
    });

    // Round 1: before diagonal refusals are discovered, diagonal batching proposes (0, 0) and (1, 1).
    let step1 = FormationQuery::step(
        &space,
        &evidence,
        &env,
        &bindings,
        &pricer,
        None,
        &ContinuationContext::empty(),
        ProjectionQueryMode::Standard,
    );
    let diag_coords: Vec<ChoiceCoord> = match step1 {
        FormationStep::NeedsEvidence { requests, .. } => {
            let mut coords: Vec<ChoiceCoord> = requests.into_iter().map(|r| r.seed_coord).collect();
            coords.sort();
            coords.dedup();
            coords
        }
        other => panic!("round 1 expected NeedsEvidence, got {other:?}"),
    };
    assert_eq!(
        diag_coords,
        vec![
            ChoiceCoord::new(0, vec![(0, ParamBinding::Unit), (0, ParamBinding::Unit)]),
            ChoiceCoord::new(0, vec![(1, ParamBinding::Unit), (1, ParamBinding::Unit)]),
        ],
        "round 1 must propose diagonal batch (2,2) and (3,3)"
    );

    // Record scoped coupled refusals for BOTH diagonal tuples (2,2) and (3,3).
    // This MUST NOT poison families 2 or 3 for off-diagonal tuples!
    for &(fi0, fi1) in &[(0u32, 0u32), (1u32, 1u32)] {
        let refusal = CoupledRefusalKey::new(
            template.id,
            0,
            vec![(0, (fi0, ParamBinding::Unit)), (1, (fi1, ParamBinding::Unit))],
        );
        let scope = env.scope_for(
            template.groups[0].families[fi0 as usize].code_family,
            LegalParamDomain::Unit,
        );
        assert!(evidence.record_driver(
            scope,
            DriverObservation::Refused {
                scope: env.scope_for(
                    template.groups[0].families[fi0 as usize].code_family,
                    LegalParamDomain::Unit,
                ),
                reason: "coupled diagonal smem conflict".into(),
                coupled_tuple: Some(refusal.clone()),
            },
        ));
        space.apply_coupled_refusal(refusal);
    }

    // Round 2: Formation MUST recover off-diagonal tuples (2, 3) and (3, 2)!
    let step2 = FormationQuery::step(
        &space,
        &evidence,
        &env,
        &bindings,
        &pricer,
        None,
        &ContinuationContext::empty(),
        ProjectionQueryMode::Standard,
    );
    let off_diag_coords: Vec<ChoiceCoord> = match step2 {
        FormationStep::NeedsEvidence { requests, .. } => {
            for req in &requests {
                // Verify no diagonal refused tuple is ever re-requested!
                assert_ne!(req.seed_coord.choices[0].0, req.seed_coord.choices[1].0);
            }
            let mut coords: Vec<ChoiceCoord> = requests.into_iter().map(|r| r.seed_coord).collect();
            coords.sort();
            coords.dedup();
            coords
        }
        other => panic!("round 2 must recover off-diagonal tuples, got {other:?}"),
    };
    assert_eq!(
        off_diag_coords,
        vec![
            ChoiceCoord::new(0, vec![(0, ParamBinding::Unit), (1, ParamBinding::Unit)]),
            ChoiceCoord::new(0, vec![(1, ParamBinding::Unit), (0, ParamBinding::Unit)]),
        ],
        "round 2 must recover off-diagonal (2,3) and (3,2) after diagonal refusal"
    );

    // Record Formed for all 4 underlying code families (acquired via off-diagonal seeds).
    for g in 0..2 {
        for fi in 0..2 {
            let cf = template.groups[g].families[fi].code_family;
            evidence.record_driver(
                env.scope_for(cf, LegalParamDomain::Unit),
                DriverObservation::formed_single(dummy_formed(128)),
            );
        }
    }

    // Round 3: terminates cleanly with Resolved, and Optimize selects exact off-diagonal optimum!
    let step3 = FormationQuery::step(
        &space,
        &evidence,
        &env,
        &bindings,
        &pricer,
        None,
        &ContinuationContext::empty(),
        ProjectionQueryMode::Standard,
    );
    assert!(matches!(step3, FormationStep::Resolved { .. }));

    // Parallel combine: max(10, 30)=30 for (0,1) vs max(15, 20)=20 for (1,0) -> winner is (1, 0) = (3, 2)!
    match OptimizeQuery::run(&space, &evidence, &env, &bindings, &pricer, None, false) {
        OptimizeOutcome::Optimal { winner, .. } => {
            assert_eq!(
                winner,
                ChoiceCoord::new(0, vec![(1, ParamBinding::Unit), (0, ParamBinding::Unit)]),
                "Optimize must select optimal legal off-diagonal witness (3, 2)"
            );
        }
        other => panic!("expected Optimal off-diagonal winner, got {other:?}"),
    }
}

// ============================================================================
// 3. Astra Warm Counterexamples (All 6 Rules of Theorem M1f)
// ============================================================================

#[test]
fn astra_warm_counterexample_coupled_refusal_never_eliminates_compatible_b() {
    let env = test_env();
    let bindings = OccurrenceBindings::default();
    // Group 0: A (idx 0, cost 1, incompatible with X) vs B (idx 1, cost 2, compatible with X)
    // Group 1: X (idx 0, cost 5)
    let template = single_topo_template(vec![
        GroupAxis::new(vec![make_singleton_family(0), make_singleton_family(1)]),
        GroupAxis::new(vec![make_singleton_family(10)]),
    ]);
    let refusal = CoupledRefusalKey::new(
        template.id,
        0,
        vec![(0, (0, ParamBinding::Unit)), (1, (0, ParamBinding::Unit))],
    );
    let space = FactoredSpace::from_template(
        Arc::clone(&template),
        vec![CouplingConstraint::ForbiddenTuple(refusal)],
        Vec::new(),
    );
    let mut evidence = EvidenceStore::new();
    for g in 0..2 {
        for fam in template.groups[g].families.iter() {
            evidence.record_driver(
                env.scope_for(fam.code_family, LegalParamDomain::Unit),
                DriverObservation::formed_single(dummy_formed(128)),
            );
        }
    }
    let pricer = FnPricer::new(3, |g, fi, _p, _f| match (g, fi) {
        (0, 0) => ProjectedCost::exact_scalar(1.0, 0, 1),
        (0, 1) => ProjectedCost::exact_scalar(2.0, 0, 1),
        (1, 0) => ProjectedCost::exact_scalar(5.0, 0, 1),
        _ => unreachable!(),
    });

    // Even when projecting the full unsplit group 0 axis domain {A, B}, A MUST NOT eliminate B!
    let full_axis_0 = seismic_solve::ResidualAxisDomain::new(vec![
        (0, LegalParamDomain::Unit),
        (1, LegalParamDomain::Unit),
    ]);
    let proj = project_axis_uncached(
        &space,
        0,
        0,
        &full_axis_0,
        &evidence,
        &env,
        &pricer,
        ProjectionQueryMode::Standard,
    );
    let surviving: Vec<u32> = proj.rows.iter().map(|r| r.family_idx).collect();
    assert!(
        surviving.contains(&0) && surviving.contains(&1),
        "A (incompatible with X) MUST NEVER eliminate B (compatible with X), got {surviving:?}"
    );

    // Optimize picks (B, X) = (1, 0)!
    match OptimizeQuery::run(&space, &evidence, &env, &bindings, &pricer, None, false) {
        OptimizeOutcome::Optimal { winner, .. } => {
            assert_eq!(
                winner,
                ChoiceCoord::new(0, vec![(1, ParamBinding::Unit), (0, ParamBinding::Unit)])
            );
        }
        other => panic!("expected Optimal (B, X), got {other:?}"),
    }
}

#[test]
fn astra_warm_counterexample_unformed_a_never_eliminates_formed_b() {
    let env = test_env();
    let bindings = OccurrenceBindings::default();
    // A (idx 0, cost 1, UNFORMED) vs B (idx 1, cost 2, FORMED)
    let template = single_topo_template(vec![GroupAxis::new(vec![
        make_singleton_family(0),
        make_singleton_family(1),
    ])]);
    let space = FactoredSpace::from_template(Arc::clone(&template), Vec::new(), Vec::new());
    let mut evidence = EvidenceStore::new();
    // Only B (family 1) is driver-proved Formed!
    evidence.record_driver(
        env.scope_for(template.groups[0].families[1].code_family, LegalParamDomain::Unit),
        DriverObservation::formed_single(dummy_formed(128)),
    );

    let pricer = FnPricer::new(4, |_g, fi, _p, _f| match fi {
        0 => ProjectedCost::exact_scalar(1.0, 0, 1),
        1 => ProjectedCost::exact_scalar(2.0, 0, 1),
        _ => unreachable!(),
    });

    let proj = project_axis_uncached(
        &space,
        0,
        0,
        &space.residuals[0].axes[0],
        &evidence,
        &env,
        &pricer,
        ProjectionQueryMode::Standard,
    );
    let surviving: Vec<u32> = proj.rows.iter().map(|r| r.family_idx).collect();
    assert!(
        surviving.contains(&0) && surviving.contains(&1),
        "Unformed A (cost 1) MUST NEVER eliminate driver-proved Formed B (cost 2), got {surviving:?}"
    );

    // Now suppose driver refuses A -> Optimize cleanly selects surviving B!
    evidence.record_driver(
        env.scope_for(template.groups[0].families[0].code_family, LegalParamDomain::Unit),
        DriverObservation::Refused {
            scope: env.scope_for(
                template.groups[0].families[0].code_family,
                LegalParamDomain::Unit,
            ),
            reason: "register spill exceeds limit".into(),
            coupled_tuple: None,
        },
    );
    match OptimizeQuery::run(&space, &evidence, &env, &bindings, &pricer, None, false) {
        OptimizeOutcome::Optimal { winner, .. } => {
            assert_eq!(winner, ChoiceCoord::new(0, vec![(1, ParamBinding::Unit)]));
        }
        other => panic!("expected Optimal B after A refused, got {other:?}"),
    }
}

#[test]
fn astra_warm_counterexample_challenger_returns_b_without_expand() {
    let env = test_env();
    let bindings = OccurrenceBindings::default();
    let template = single_topo_template(vec![GroupAxis::new(vec![
        make_singleton_family(0), // A: cost 1 (incumbent)
        make_singleton_family(1), // B: cost 2 (challenger)
        make_singleton_family(2), // C: cost 3
    ])]);
    let space = FactoredSpace::from_template(Arc::clone(&template), Vec::new(), Vec::new());
    let mut evidence = EvidenceStore::new();
    for fam in template.groups[0].families.iter() {
        evidence.record_driver(
            env.scope_for(fam.code_family, LegalParamDomain::Unit),
            DriverObservation::formed_single(dummy_formed(128)),
        );
    }
    let pricer = FnPricer::new(5, |_g, fi, _p, _f| {
        ProjectedCost::exact_scalar(f64::from(fi + 1), 0, 1)
    });

    let inc_coord = ChoiceCoord::new(0, vec![(0, ParamBinding::Unit)]);
    let inc_key = template.bound_execution_key(&inc_coord, &bindings);

    // Challenger query with `exclude_incumbent: Some(&inc_key)` (without even passing coord):
    match OptimizeQuery::run(&space, &evidence, &env, &bindings, &pricer, Some(&inc_key), false) {
        OptimizeOutcome::Optimal { winner, .. } => {
            assert_eq!(
                winner,
                ChoiceCoord::new(0, vec![(1, ParamBinding::Unit)]),
                "challenger query must return B (cost 2)"
            );
        }
        other => panic!("expected Optimal challenger B, got {other:?}"),
    }

    // Also verify `run_with_incumbent_coord` (uses `split_around_tuple` directly):
    match OptimizeQuery::run_with_incumbent_coord(
        &space,
        &evidence,
        &env,
        &bindings,
        &pricer,
        Some(&inc_key),
        Some(&inc_coord),
        false,
    ) {
        OptimizeOutcome::Optimal { winner, .. } => {
            assert_eq!(winner, ChoiceCoord::new(0, vec![(1, ParamBinding::Unit)]));
        }
        other => panic!("expected Optimal challenger B via split_around_tuple, got {other:?}"),
    }
}

#[test]
fn astra_warm_counterexample_acyclic_tie_break_and_full_ties() {
    let env = test_env();
    let bindings = OccurrenceBindings::default();
    let template = single_topo_template(vec![GroupAxis::new(vec![
        make_singleton_family(0),
        make_singleton_family(1),
    ])]);
    let space = FactoredSpace::from_template(Arc::clone(&template), Vec::new(), Vec::new());
    let mut evidence = EvidenceStore::new();
    for fam in template.groups[0].families.iter() {
        evidence.record_driver(
            env.scope_for(fam.code_family, LegalParamDomain::Unit),
            DriverObservation::formed_single(dummy_formed(128)),
        );
    }
    let pricer = FnPricer::new(6, |_g, _fi, _p, _f| ProjectedCost::exact_scalar(5.0, 1024, 1));

    // Standard mode: acyclic strict CanonicalKey tie-break keeps exactly 1 winner (never 0!).
    match OptimizeQuery::run(&space, &evidence, &env, &bindings, &pricer, None, false) {
        OptimizeOutcome::Optimal { winner, .. } => {
            let k0 = template.canonical_key_for(&ChoiceCoord::new(0, vec![(0, ParamBinding::Unit)]));
            let k1 = template.canonical_key_for(&ChoiceCoord::new(0, vec![(1, ParamBinding::Unit)]));
            let expected = if k0 < k1 { 0 } else { 1 };
            assert_eq!(winner, ChoiceCoord::new(0, vec![(expected, ParamBinding::Unit)]));
        }
        other => panic!("acyclic tie-break must never mutually eliminate both ties, got {other:?}"),
    }

    // FullTies mode: returns BOTH identical-cost witnesses in `ties`!
    match OptimizeQuery::run(&space, &evidence, &env, &bindings, &pricer, None, true) {
        OptimizeOutcome::Optimal { ties, .. } => {
            assert_eq!(ties.len(), 2, "full tie set must include both tied choices");
            assert!(ties.contains(&ChoiceCoord::new(0, vec![(0, ParamBinding::Unit)])));
            assert!(ties.contains(&ChoiceCoord::new(0, vec![(1, ParamBinding::Unit)])));
        }
        other => panic!("expected Optimal with 2 ties, got {other:?}"),
    }
}

#[test]
fn astra_warm_counterexample_non_endpoint_interior_crossover() {
    let env = test_env();
    let bindings = OccurrenceBindings::default();

    // Part A: `max(1, 2x)` vs `max(1, 1.5x + 0.5)` on `x in [0, 1]`.
    // Give `max(1, 1.5x + 0.5)` the SMALLER CanonicalKey (family 0) and
    // `max(1, 2x)` the LARGER CanonicalKey (family 1).
    // Endpoints match identically: both equal 1 at x=0 and 2 at x=1!
    // Yet in the interior at x=0.5, family 1 is 1.0 < 1.25 (family 0)!
    // Endpoint agreement MUST NEVER let family 0 eliminate interior winner family 1!
    let template = single_topo_template(vec![GroupAxis::new(vec![
        make_singleton_family(0), // max(1, 1.5x + 0.5)
        make_singleton_family(1), // max(1, 2x)  <-- interior winner at x=0.5!
    ])]);
    let space = FactoredSpace::from_template(Arc::clone(&template), Vec::new(), Vec::new());
    let mut evidence = EvidenceStore::new();
    for fam in template.groups[0].families.iter() {
        evidence.record_driver(
            env.scope_for(fam.code_family, LegalParamDomain::Unit),
            DriverObservation::formed_single(dummy_formed(128)),
        );
    }

    let pricer_interior = FnPricer::new(7, |_g, fi, _p, _f| match fi {
        0 => ProjectedCost::from_hinge(
            HingeCurve::new(0.0, 1.0, 0.0, vec![HingeTerm::max_floor(1.0, 0.5, 1.5)]),
            0,
            1,
        ),
        1 => ProjectedCost::from_hinge(
            HingeCurve::new(0.0, 1.0, 0.0, vec![HingeTerm::max_floor(1.0, 0.0, 2.0)]),
            0,
            1,
        ),
        _ => unreachable!(),
    });

    let proj = project_axis_uncached(
        &space,
        0,
        0,
        &space.residuals[0].axes[0],
        &evidence,
        &env,
        &pricer_interior,
        ProjectionQueryMode::Standard,
    );
    let surviving: Vec<u32> = proj.rows.iter().map(|r| r.family_idx).collect();
    assert!(
        surviving.contains(&1),
        "endpoint-matching max(1, 1.5x+0.5) MUST NEVER eliminate interior winner max(1, 2x)! surviving={surviving:?}"
    );
    // And when `max(1, 2x)` has the smaller CanonicalKey (family 0), it beats
    // `max(1, 1.5x+0.5)` (family 1) at EVERY world x in [0, 1] (strictly at x=0.5,
    // canonical tie-break winner at x=0 and x=1) so family 1 IS cleanly subsumed!
    let pricer_interior_canonical = FnPricer::new(71, |_g, fi, _p, _f| match fi {
        0 => ProjectedCost::from_hinge(
            HingeCurve::new(0.0, 1.0, 0.0, vec![HingeTerm::max_floor(1.0, 0.0, 2.0)]),
            0,
            1,
        ),
        1 => ProjectedCost::from_hinge(
            HingeCurve::new(0.0, 1.0, 0.0, vec![HingeTerm::max_floor(1.0, 0.5, 1.5)]),
            0,
            1,
        ),
        _ => unreachable!(),
    });
    let proj_canon = project_axis_uncached(
        &space,
        0,
        0,
        &space.residuals[0].axes[0],
        &evidence,
        &env,
        &pricer_interior_canonical,
        ProjectionQueryMode::Standard,
    );
    let surviving_canon: Vec<u32> = proj_canon.rows.iter().map(|r| r.family_idx).collect();
    assert_eq!(surviving_canon, vec![0]);

    // Part B: True interior crossing from M1b (`mbeyjm`):
    // X(a) = max(1, a) + max(3, a) vs Y(a) = 0.5 + 2*max(2, a) on a in [0, 4].
    // X wins at both endpoints a=0 (4 < 4.5) and a=4 (8 < 8.5), yet Y strictly wins at a=2 (4.5 < 5)!
    let pricer_crossing = FnPricer::new(8, |_g, fi, _p, _f| match fi {
        0 => ProjectedCost::from_hinge(
            HingeCurve::new(
                0.0,
                4.0,
                0.0,
                vec![
                    HingeTerm::max_floor(1.0, 0.0, 1.0),
                    HingeTerm::max_floor(3.0, 0.0, 1.0),
                ],
            ),
            0,
            2,
        ),
        1 => ProjectedCost::from_hinge(
            HingeCurve::new(
                0.0,
                4.0,
                0.5,
                vec![
                    HingeTerm::max_floor(2.0, 0.0, 1.0),
                    HingeTerm::max_floor(2.0, 0.0, 1.0),
                ],
            ),
            0,
            2,
        ),
        _ => unreachable!(),
    });
    match OptimizeQuery::run(&space, &evidence, &env, &bindings, &pricer_crossing, None, false) {
        OptimizeOutcome::UnresolvedUncertainty { live_witnesses, .. } => {
            assert_eq!(live_witnesses.len(), 2, "both crossing winners X and Y must survive");
        }
        other => panic!("crossing curves must yield UnresolvedUncertainty, got {other:?}"),
    }
}

#[test]
fn astra_warm_counterexample_complete_info_vs_unique_winner_terminates() {
    let env = test_env();
    let bindings = OccurrenceBindings::default();
    // T_A(h) = h vs T_B(h) = 1 - h on h in [0, 1], ALL driver facts settled!
    let template = single_topo_template(vec![GroupAxis::new(vec![
        make_singleton_family(0),
        make_singleton_family(1),
    ])]);
    let space = FactoredSpace::from_template(Arc::clone(&template), Vec::new(), Vec::new());
    let mut evidence = EvidenceStore::new();
    for fam in template.groups[0].families.iter() {
        evidence.record_driver(
            env.scope_for(fam.code_family, LegalParamDomain::Unit),
            DriverObservation::formed_single(dummy_formed(128)),
        );
    }
    let epoch_before = evidence.epoch();

    let pricer = FnPricer::new(9, |_g, fi, _p, _f| match fi {
        0 => ProjectedCost::from_hinge(
            HingeCurve::new(0.0, 1.0, 0.0, vec![HingeTerm::affine(0.0, 1.0)]),
            0,
            1,
        ),
        1 => ProjectedCost::from_hinge(
            HingeCurve::new(0.0, 1.0, 0.0, vec![HingeTerm::affine(1.0, -1.0)]),
            0,
            1,
        ),
        _ => unreachable!(),
    });

    // FormationQuery MUST terminate immediately with SettledWithUncertainty — ZERO infinite loop!
    match FormationQuery::step(
        &space,
        &evidence,
        &env,
        &bindings,
        &pricer,
        None,
        &ContinuationContext::empty(),
        ProjectionQueryMode::Standard,
    ) {
        FormationStep::SettledWithUncertainty { live_witnesses, .. } => {
            assert_eq!(live_witnesses.len(), 2);
            assert!(live_witnesses.contains(&ChoiceCoord::new(0, vec![(0, ParamBinding::Unit)])));
            assert!(live_witnesses.contains(&ChoiceCoord::new(0, vec![(1, ParamBinding::Unit)])));
        }
        other => panic!(
            "settled crossing curves T_A(h)=h vs T_B(h)=1-h must terminate with SettledWithUncertainty, got {other:?}"
        ),
    }
    assert_eq!(evidence.epoch(), epoch_before);
}

// ============================================================================
// 4. Astra Non-Interval Domain: {2, 4} without 3
// ============================================================================

#[test]
fn astra_non_interval_domain_two_four_without_three() {
    let env = test_env();
    let bindings = OccurrenceBindings::default();
    let domain = LegalParamDomain::interval(2, 4).remove(3);
    assert_eq!(domain, LegalParamDomain::from_values([2, 4]));
    assert!(domain.contains(2));
    assert!(!domain.contains(3));
    assert!(domain.contains(4));

    let template = single_topo_template(vec![GroupAxis::new(vec![
        make_contract_split_axis_family(domain.clone()),
    ])]);
    let mut space = FactoredSpace::from_template(Arc::clone(&template), Vec::new(), Vec::new());
    let mut evidence = EvidenceStore::new();
    let cf = template.groups[0].families[0].code_family;

    // Qualify picks S=2 first.
    match QualifyQuery::run(&space, &evidence, Some(&env)) {
        QualifyOutcome::Qualified(w) => {
            assert_eq!(w[0].coord, ChoiceCoord::new(0, vec![(0, ParamBinding::Split(2))]));
        }
        other => panic!("expected Split(2), got {other:?}"),
    }

    // Refuse S=2 -> Qualify MUST jump to S=4, NEVER illegal S=3!
    space.exclude_tuple(&ChoiceCoord::new(0, vec![(0, ParamBinding::Split(2))]));
    match QualifyQuery::run(&space, &evidence, Some(&env)) {
        QualifyOutcome::Qualified(w) => {
            assert_eq!(w[0].coord, ChoiceCoord::new(0, vec![(0, ParamBinding::Split(4))]));
        }
        other => panic!("expected Split(4), got {other:?}"),
    }

    // Restore {2, 4} and run Optimize where S=3 would hypothetically have cost 0.1,
    // S=4 has cost 3.0, and S=2 has cost 5.0 -> Optimize MUST pick S=4 and NEVER see S=3!
    let full_space = FactoredSpace::from_template(Arc::clone(&template), Vec::new(), Vec::new());
    evidence.record_driver(
        env.scope_for(cf, domain),
        DriverObservation::formed_single(dummy_formed(128)),
    );
    let pricer = FnPricer::new(10, |_g, _fi, p, _f| {
        let s = match p {
            ParamBinding::Split(s) => s,
            ParamBinding::Unit => panic!("unexpected Unit"),
        };
        assert_ne!(s, 3, "illegal hole S=3 must NEVER be evaluated");
        let cost = match s {
            2 => 5.0,
            4 => 3.0,
            _ => unreachable!(),
        };
        ProjectedCost::exact_scalar(cost, 0, 2)
    });

    match OptimizeQuery::run(&full_space, &evidence, &env, &bindings, &pricer, None, false) {
        OptimizeOutcome::Optimal { winner, .. } => {
            assert_eq!(winner, ChoiceCoord::new(0, vec![(0, ParamBinding::Split(4))]));
        }
        other => panic!("expected Optimal Split(4), got {other:?}"),
    }
}

// ============================================================================
// 5. Scale Separation Tests
// ============================================================================

#[test]
fn scale_dense_split_k_4096_streaming_and_exact_non_monotone_peak_at_1373() {
    let env = test_env();
    let bindings = OccurrenceBindings::default();
    let domain = LegalParamDomain::interval(2, 4096);
    let fam = make_contract_split_axis_family(domain.clone());

    // O(1) family bytes invariant: `ParametricSplitFamily` uses `LegalParamDomain::Interval`
    // with ZERO per-S heap allocation — identical size for S=2..=4 and S=2..=4096!
    let small_fam = make_contract_split_axis_family(LegalParamDomain::interval(2, 4));
    assert_eq!(
        std::mem::size_of_val(&fam),
        std::mem::size_of_val(&small_fam),
        "ParametricSplitFamily footprint must be O(1), independent of S range"
    );
    assert!(matches!(fam.domain(), LegalParamDomain::Interval { lo: 2, hi: 4096 }));

    let cf = fam.code_family;
    let template = single_topo_template(vec![GroupAxis::new(vec![fam])]);
    let space = FactoredSpace::from_template(Arc::clone(&template), Vec::new(), Vec::new());
    let mut evidence = EvidenceStore::new();
    evidence.record_driver(
        env.scope_for(cf, domain),
        DriverObservation::formed_single(dummy_formed(128)),
    );

    // (a) Real HardwareLaunchPricer zero-alloc streaming over S = 2..=4096 via
    //     PrecomputedLaunchContext + price_launch_direct + stack-local scratch!
    let physics = test_gpu_physics();
    let graph = default_resource_graph_for_device(&physics);
    let ctx = PrecomputedLaunchContext::new(&physics, &graph, 1).unwrap();
    let hw_pricer = HardwareLaunchPricer::new(&ctx);

    let t0 = Instant::now();
    let hw_proj = project_axis_uncached(
        &space,
        0,
        0,
        &space.residuals[0].axes[0],
        &evidence,
        &env,
        &hw_pricer,
        ProjectionQueryMode::Standard,
    );
    let hw_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(hw_proj.total_evaluated, 4095);
    assert!(
        !hw_proj.rows.is_empty() && hw_proj.rows.len() <= 16,
        "online contextual dominance must collapse S=2..=4096 into a tiny frontier, got {} rows",
        hw_proj.rows.len(),
    );
    assert!(
        hw_ms < 50.0,
        "HardwareLaunchPricer streaming S=2..=4096 took {hw_ms:.2} ms (limit < 50 ms)"
    );

    // (b) Synthetic non-monotone read curve whose unique optimum is at S = 1373:
    //     f(S) = 100.0 + ((S - 1373)^2) * 1e-4 + 15.0 * sin(S * 0.03)^2 (0 at S=1373!)
    let curve = |s: u32| -> f64 {
        let d = (s as f64) - 1373.0;
        let ripple = if s == 1373 {
            0.0
        } else {
            15.0 * (f64::from(s) * 0.03).sin().powi(2) + 0.01
        };
        100.0 + d * d * 1e-4 + ripple
    };
    let brute_best_s = (2..=4096u32)
        .min_by(|&a, &b| curve(a).total_cmp(&curve(b)))
        .unwrap();
    assert_eq!(brute_best_s, 1373);

    let curve_pricer = FnPricer::new(11, |_g, _fi, p, _f| {
        let ParamBinding::Split(s) = p else {
            unreachable!()
        };
        ProjectedCost::exact_scalar(curve(s), 0, 2)
    });

    let t1 = Instant::now();
    let outcome = OptimizeQuery::run(&space, &evidence, &env, &bindings, &curve_pricer, None, false);
    let opt_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert!(
        opt_ms < 50.0,
        "S=2..=4096 non-monotone Optimize took {opt_ms:.2} ms (limit < 50 ms)"
    );
    match outcome {
        OptimizeOutcome::Optimal { winner, .. } => {
            assert_eq!(
                winner,
                ChoiceCoord::new(0, vec![(0, ParamBinding::Split(1373))]),
                "streaming projection must match brute-force optimum S=1373"
            );
        }
        other => panic!("expected Optimal S=1373, got {other:?}"),
    }
}

#[test]
fn scale_32_layer_template_multiplicity_single_cache_hit() {
    let env = test_env();
    let shared_template = single_topo_template(vec![
        GroupAxis::new((0..32).map(make_singleton_family).collect()),
        GroupAxis::new((0..32).map(make_singleton_family).collect()),
    ]);
    let shared_bindings = OccurrenceBindings {
        history_key: 1024,
        scan_visits_key: 64,
        alias_weight_hash: [0xAB; 32],
    };

    // 32 identical layer occurrences sharing ONE `Arc<SpanTemplate>`.
    let occurrences: Vec<SpanOccurrence> = (0..32)
        .map(|layer| {
            SpanOccurrence::new(
                vec![layer * 4, layer * 4 + 1],
                Vec::new(),
                Arc::clone(&shared_template),
                shared_bindings.clone(),
            )
        })
        .collect();

    let mut evidence = EvidenceStore::new();
    for g in 0..2 {
        for fam in shared_template.groups[g].families.iter() {
            evidence.record_driver(
                env.scope_for(fam.code_family, LegalParamDomain::Unit),
                DriverObservation::formed_single(dummy_formed(128)),
            );
        }
    }
    let pricer = FnPricer::new(12, |g, fi, _p, _f| {
        ProjectedCost::exact_scalar(f64::from(fi + 1) + (g as f64) * 0.5, 0, 1)
    });

    let mut cache = ProjectionCache::new();
    let t0 = Instant::now();
    for occ in &occurrences {
        let space = FactoredSpace::from_template(Arc::clone(&occ.template), Vec::new(), Vec::new());
        for g in 0..2 {
            let proj = project_axis_cached(
                &mut cache,
                &space,
                0,
                g,
                &space.residuals[0].axes[g],
                &evidence,
                env,
                &occ.bindings,
                &pricer,
                ProjectionQueryMode::Standard,
            );
            assert_eq!(proj.rows.len(), 1);
            assert_eq!(proj.rows[0].family_idx, 0);
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(cache.misses, 2, "only layer 0's 2 axes should miss cache");
    assert_eq!(cache.hits, 62, "all 31 remaining layers x 2 axes must hit cache");
    assert!(
        elapsed_ms < 10.0,
        "32-layer template projection took {elapsed_ms:.2} ms (limit < 10 ms)"
    );

    // Distinct OccurrenceBindings (e.g. different history/weight provenance) MUST miss cache!
    let distinct_bindings = OccurrenceBindings {
        history_key: 2048,
        scan_visits_key: 64,
        alias_weight_hash: [0xCD; 32],
    };
    let space = FactoredSpace::from_template(Arc::clone(&shared_template), Vec::new(), Vec::new());
    let _ = project_axis_cached(
        &mut cache,
        &space,
        0,
        0,
        &space.residuals[0].axes[0],
        &evidence,
        env,
        &distinct_bindings,
        &pricer,
        ProjectionQueryMode::Standard,
    );
    assert_eq!(
        cache.misses, 3,
        "distinct OccurrenceBindings must NEVER alias a cached projection"
    );
}

#[test]
fn scale_100_pow_4_non_split_factored_space_under_50ms() {
    let env = test_env();
    let bindings = OccurrenceBindings::default();

    // 4 axes x 100 distinct singleton families each = 100^4 = 100,000,000 tuples!
    let groups: Vec<GroupAxis> = (0..4)
        .map(|_| GroupAxis::new((0..100).map(make_singleton_family).collect()))
        .collect();
    let template = single_topo_template(groups);
    let space = FactoredSpace::from_template(Arc::clone(&template), Vec::new(), Vec::new());
    let mut evidence = EvidenceStore::new();

    // Verify O(|V|+|E|) region DAG validation helper works cleanly.
    assert!(validate_region_dag_acyclic(4, &[(0, 1), (1, 2), (2, 3)]).is_ok());
    assert!(validate_region_dag_acyclic(2, &[(0, 1), (1, 0)]).is_err());

    // 1. Qualify on 100^4: must finish in < 50 ms with 0 Cartesian allocation!
    let t_q = Instant::now();
    let q_out = QualifyQuery::run(&space, &evidence, Some(&env));
    let q_ms = t_q.elapsed().as_secs_f64() * 1000.0;
    assert!(q_ms < 50.0, "100^4 Qualify took {q_ms:.2} ms (limit < 50 ms)");
    match q_out {
        QualifyOutcome::Qualified(w) => {
            assert_eq!(w.len(), 1);
            assert_eq!(
                w[0].coord,
                ChoiceCoord::new(
                    0,
                    vec![
                        (0, ParamBinding::Unit),
                        (0, ParamBinding::Unit),
                        (0, ParamBinding::Unit),
                        (0, ParamBinding::Unit),
                    ]
                )
            );
        }
        other => panic!("expected Qualified on 100^4, got {other:?}"),
    }

    // Cost function with additive service loads on axis 0..3 so every choice has
    // distinct cost `1.0 + fi`, giving total cost `sum(1 + fi)`.
    let pricer = FnPricer::new(13, |_g, fi, _p, _f| {
        ProjectedCost::exact_compute_memory(f64::from(fi + 1), 0.0, 0, 1)
    });

    // 2. Cold Formation (diagonal batching) on 100^4:
    //    All 400 families unresolved -> diagonal batching proposes AT MOST 100 diagonal
    //    tuples (NEVER 10^8!) in < 50 ms!
    let t_f_cold = Instant::now();
    let f_cold = FormationQuery::step(
        &space,
        &evidence,
        &env,
        &bindings,
        &pricer,
        None,
        &ContinuationContext::empty(),
        ProjectionQueryMode::Standard,
    );
    let f_cold_ms = t_f_cold.elapsed().as_secs_f64() * 1000.0;
    assert!(
        f_cold_ms < 50.0,
        "100^4 cold Formation took {f_cold_ms:.2} ms (limit < 50 ms)"
    );
    match f_cold {
        FormationStep::NeedsEvidence { requests, .. } => {
            let distinct_tuples: std::collections::HashSet<ChoiceCoord> =
                requests.iter().map(|r| r.seed_coord.clone()).collect();
            assert!(
                distinct_tuples.len() <= 100,
                "diagonal batching must propose <= 100 tuples on 100^4, got {}",
                distinct_tuples.len()
            );
            assert!(!distinct_tuples.is_empty());
        }
        other => panic!("expected NeedsEvidence on cold 100^4, got {other:?}"),
    }

    // 3. Warm Formation with concrete incumbent `U = 6.0` (e.g. (0, 0, 0, 2) = 1+1+1+3 = 6):
    //    On any axis `g`, family `fi >= 3` has `min_floor = (fi+1) + 1 + 1 + 1 = fi + 4 >= 7 > 6`!
    //    Theorem M1e excludes 97/100 families per axis -> only <= 3 diagonal tuples remain!
    let inc = ProvedIncumbent::uniform(
        ChoiceCoord::new(
            0,
            vec![
                (0, ParamBinding::Unit),
                (0, ParamBinding::Unit),
                (0, ParamBinding::Unit),
                (2, ParamBinding::Unit),
            ],
        ),
        6.0,
    );
    let t_f_warm = Instant::now();
    let f_warm = FormationQuery::step(
        &space,
        &evidence,
        &env,
        &bindings,
        &pricer,
        Some(&inc),
        &ContinuationContext::empty(),
        ProjectionQueryMode::Standard,
    );
    let f_warm_ms = t_f_warm.elapsed().as_secs_f64() * 1000.0;
    assert!(
        f_warm_ms < 50.0,
        "100^4 warm Formation took {f_warm_ms:.2} ms (limit < 50 ms)"
    );
    match f_warm {
        FormationStep::NeedsEvidence {
            requests,
            exclusions,
        } => {
            let distinct_tuples: std::collections::HashSet<ChoiceCoord> =
                requests.iter().map(|r| r.seed_coord.clone()).collect();
            assert!(
                distinct_tuples.len() <= 3,
                "exclusion against U=6.0 must leave <= 3 diagonal tuples, got {}",
                distinct_tuples.len()
            );
            assert!(
                exclusions.len() >= 380,
                "expected >= 380 per-axis exclusions, got {}",
                exclusions.len()
            );
        }
        other => panic!("expected NeedsEvidence with exclusions on warm 100^4, got {other:?}"),
    }

    // Mark all 400 families Formed to benchmark Optimize + Challenger on full 100^4!
    for g in 0..4 {
        for fam in template.groups[g].families.iter() {
            evidence.record_driver(
                env.scope_for(fam.code_family, LegalParamDomain::Unit),
                DriverObservation::formed_single(dummy_formed(128)),
            );
        }
    }

    // 4. Optimize on 100^4 (incomparable 2D vector costs across axes so all 100
    //    choices per axis survive projection and exercise the AxisIntervals segment
    //    tree + factored branch-and-bound on the genuine 100^4 product!).
    let pareto_pricer = FnPricer::new(14, |_g, fi, _p, _f| {
        // Compute = 1 + fi, Memory = 200 - fi -> all 100 choices on each axis are
        // mutually Pareto-incomparable (so ZERO collapse in AxisProjection!),
        // forcing OptimizeQuery to solve the genuine 100^4 = 10^8 factored product!
        // Combined total: compute = 4 + sum(fi), memory = 800 - sum(fi).
        // Wall = max(4 + S, 800 - S) minimized uniquely at S = 398 -> wall = 402!
        ProjectedCost::exact_compute_memory(f64::from(1 + fi), f64::from(200 - fi), 0, 1)
    });
    // First test the clean monotone pricer (instant collapse + O(1) solve):
    let t_opt1 = Instant::now();
    let opt1 = OptimizeQuery::run(&space, &evidence, &env, &bindings, &pricer, None, false);
    let opt1_ms = t_opt1.elapsed().as_secs_f64() * 1000.0;
    assert!(opt1_ms < 50.0, "100^4 Optimize took {opt1_ms:.2} ms (limit < 50 ms)");
    let winner_coord = match opt1 {
        OptimizeOutcome::Optimal {
            winner,
            winner_cost,
            ..
        } => {
            assert_eq!(winner_cost.nominal.wall_us(), 4.0);
            winner
        }
        other => panic!("expected Optimal on 100^4, got {other:?}"),
    };
    assert_eq!(
        winner_coord,
        ChoiceCoord::new(
            0,
            vec![
                (0, ParamBinding::Unit),
                (0, ParamBinding::Unit),
                (0, ParamBinding::Unit),
                (0, ParamBinding::Unit),
            ]
        )
    );

    // 5. Challenger on 100^4 excluding (0, 0, 0, 0) via `split_around_tuple`:
    //    Splits 100^4 into 4 disjoint sub-boxes -> runner-up has wall = 5.0 in < 50 ms!
    let inc_key = template.bound_execution_key(&winner_coord, &bindings);
    let t_chal = Instant::now();
    let chal = OptimizeQuery::run_with_incumbent_coord(
        &space,
        &evidence,
        &env,
        &bindings,
        &pricer,
        Some(&inc_key),
        Some(&winner_coord),
        false,
    );
    let chal_ms = t_chal.elapsed().as_secs_f64() * 1000.0;
    assert!(chal_ms < 50.0, "100^4 Challenger took {chal_ms:.2} ms (limit < 50 ms)");
    match chal {
        OptimizeOutcome::Optimal {
            winner,
            winner_cost,
            ..
        } => {
            assert_ne!(winner, winner_coord);
            assert_eq!(winner_cost.nominal.wall_us(), 5.0);
        }
        other => panic!("expected Optimal challenger on 100^4, got {other:?}"),
    }

    // 6. Also verify `AxisIntervals` segment tree over all 100 Pareto-surviving rows!
    let pareto_proj = project_axis_uncached(
        &space,
        0,
        0,
        &space.residuals[0].axes[0],
        &evidence,
        &env,
        &pareto_pricer,
        ProjectionQueryMode::Standard,
    );
    assert_eq!(
        pareto_proj.rows.len(),
        100,
        "all 100 Pareto-incomparable rows must survive axis projection"
    );
    let tree = seismic_solve::AxisIntervals::build(&pareto_proj.rows);
    let (flb, _, has_unformed) = tree.query(0, 99);
    assert!(!has_unformed);
    assert_eq!(flb.services[0], 1.0);
    assert_eq!(flb.services[4], 101.0);
}

// ============================================================================
// Wave C1: SpanSolver / FactoredSpanSession `project_boundary_front` &
//          Whole-Step Formation Deduplication Tests
// ============================================================================

#[test]
fn c1_bridge_single_axis_dense_ssm_alpha_boundary_front_under_15ms() {
    use seismic_solve::{
        BoundaryFrontOutcome, FactoredSpanSession, SpanSolver,
    };

    // 1-axis dense S = 2..=2560 (matching `ssm_alpha` F32 2560x32) wrapped via
    // `SpanTemplate::from_prepared`.
    let af_split = make_contract_split_axis_family(LegalParamDomain::interval(2, 2560));
    let cf = af_split.code_family;
    let template = SpanTemplate::from_prepared(
        vec![GroupAxis::new(vec![af_split])],
        vec![vec![]],
        CollectiveHops::new(),
        vec![],
    );
    let space = FactoredSpace::from_template(Arc::clone(&template), vec![], vec![]);
    let env = test_env();
    let mut evidence = EvidenceStore::new();
    evidence.record_driver(
        env.scope_for(cf, LegalParamDomain::interval(2, 2560)),
        DriverObservation::formed_single(dummy_formed(128)),
    );

    let physics = test_gpu_physics();
    let graph = default_resource_graph_for_device(&physics);
    let ctx = PrecomputedLaunchContext::new(&physics, &graph, 1).unwrap();
    let hw_pricer = HardwareLaunchPricer::new(&ctx);
    let bindings = OccurrenceBindings::default();

    let mut session = FactoredSpanSession::new(env);
    // 1. HardwareLaunchPricer streaming across all 2,559 split counts:
    //    < 15 ms in release (~0.6 ms actual); < 50 ms in unoptimized debug builds.
    let t0 = Instant::now();
    let outcome = session.project_boundary_front(
        &space,
        &evidence,
        &bindings,
        &hw_pricer,
        0xCAFE,
        ProjectionQueryMode::Standard,
        true,
        None,
    );
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let hw_limit_ms = if cfg!(debug_assertions) { 50.0 } else { 15.0 };
    assert!(
        elapsed_ms < hw_limit_ms,
        "1-axis S=2..=2560 HardwareLaunchPricer project_boundary_front took {elapsed_ms:.3} ms (limit < {hw_limit_ms} ms)"
    );

    // 2. Analytic non-monotone pricer across all 2,559 split counts: < 15 ms even in debug mode!
    let analytic_pricer = FnPricer::new(200, |_g, _fi, p, _f| {
        let ParamBinding::Split(s) = p else {
            unreachable!()
        };
        let d = (s as f64) - 64.0;
        ProjectedCost::exact_scalar(10.0 + d * d * 1e-3, u64::from(s) * 128, 2)
    });
    let t_a = Instant::now();
    let analytic_out = session.project_boundary_front(
        &space,
        &evidence,
        &bindings,
        &analytic_pricer,
        0xCAFF,
        ProjectionQueryMode::Standard,
        true,
        None,
    );
    let analytic_ms = t_a.elapsed().as_secs_f64() * 1000.0;
    assert!(
        analytic_ms < 15.0,
        "1-axis S=2..=2560 project_boundary_front took {analytic_ms:.3} ms (limit < 15 ms)"
    );
    match analytic_out {
        BoundaryFrontOutcome::Witnesses(w) => {
            assert!(!w.is_empty());
            assert_eq!(w[0].coord, ChoiceCoord::new(0, vec![(0, ParamBinding::Split(64))]));
        }
        other => panic!("expected Witnesses on analytic ssm_alpha, got {other:?}"),
    }

    match outcome {
        BoundaryFrontOutcome::Witnesses(witnesses) => {
            assert!(
                !witnesses.is_empty() && witnesses.len() <= 64,
                "expected compact surviving boundary front out of 2559 splits, got {}",
                witnesses.len()
            );
            assert!(witnesses.iter().all(|w| w.all_formed));
            // Verify on-demand O(1) materialization of the winning ChoiceCoord!
            let ra = template.materialize_coord(&witnesses[0].coord);
            assert_eq!(ra.launch_units.len(), 2);
        }
        other => panic!("expected Witnesses on formed ssm_alpha, got {other:?}"),
    }

    // Second layer sharing the same SpanTemplate must hit ProjectionCache!
    let hits_before = session.cache().hits;
    let outcome2 = session.project_boundary_front(
        &space,
        &evidence,
        &bindings,
        &hw_pricer,
        0xCAFE,
        ProjectionQueryMode::Standard,
        true,
        None,
    );
    assert!(matches!(outcome2, BoundaryFrontOutcome::Witnesses(_)));
    assert_eq!(session.cache().hits, hits_before + 1);

    // Qualify returns 1 least-completable witness (S=2) cleanly.
    let qual = SpanSolver::qualify_span(&space, &evidence, Some(&env));
    match qual {
        QualifyOutcome::Qualified(w) => {
            assert_eq!(w.len(), 1);
            assert_eq!(w[0].coord, ChoiceCoord::new(0, vec![(0, ParamBinding::Split(2))]));
        }
        other => panic!("expected Qualified, got {other:?}"),
    }
}

#[test]
fn c1_bridge_four_axis_100_pow_4_pareto_boundary_front_under_50ms() {
    use seismic_solve::{BoundaryFrontOutcome, FactoredSpanSession};

    // 4-axis 100^4 = 10^8 span built via `SpanTemplate::from_prepared`:
    // - Axes 0 and 1 each contain two genuinely incomparable trade-off leaders
    //   `(compute=1, memory=9)` and `(compute=9, memory=1)` plus 98 dominated
    //   candidates, while axes 2 and 3 have 100 candidates with a unique leader
    //   `(compute=1, memory=1)`.
    // - We also test a second pricer where ALL 100 choices on EVERY axis are
    //   mutually Pareto-incomparable `(compute=1+fi, memory=200-fi)` so ZERO
    //   collapse occurs in `AxisProjection`, exercising exact multi-axis
    //   Pareto convolution on the genuine 100^4 space in < 50 ms!
    let groups: Vec<GroupAxis> = (0..4)
        .map(|_| GroupAxis::new((0..100u32).map(make_singleton_family).collect()))
        .collect();
    let template = SpanTemplate::from_prepared(
        groups,
        vec![vec![], vec![], vec![], vec![]],
        CollectiveHops::new(),
        vec![],
    );
    let space = FactoredSpace::from_template(Arc::clone(&template), vec![], vec![]);
    let env = test_env();
    let mut evidence = EvidenceStore::new();
    for g in 0..4 {
        for fam in template.groups[g].families.iter() {
            evidence.record_driver(
                env.scope_for(fam.code_family, LegalParamDomain::Unit),
                DriverObservation::formed_single(dummy_formed(128)),
            );
        }
    }

    let bindings = OccurrenceBindings::default();
    let mut session = FactoredSpanSession::new(env);

    // Part A: Incomparable `(1, 9)` vs `(9, 1)` on axis 0 (and fixed `(0, 0)` on axes 1..3),
    // verifying BOTH `(1, 9)` and `(9, 1)` survive on the exact boundary front!
    let trade_off_pricer = FnPricer::new(201, |g, fi, _p, _f| {
        if g == 0 || g == 1 {
            match fi {
                0 => ProjectedCost::exact_compute_memory(1.0, 9.0, 0, 1),
                1 => ProjectedCost::exact_compute_memory(9.0, 1.0, 0, 1),
                _ => ProjectedCost::exact_compute_memory(10.0 + f64::from(fi), 10.0 + f64::from(fi), 0, 1),
            }
        } else {
            ProjectedCost::exact_compute_memory(1.0 + f64::from(fi), 1.0 + f64::from(fi), 0, 1)
        }
    });

    let t0 = Instant::now();
    let out_a = session.project_boundary_front(
        &space,
        &evidence,
        &bindings,
        &trade_off_pricer,
        1,
        ProjectionQueryMode::Standard,
        true,
        None,
    );
    let ms_a = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(ms_a < 50.0, "4-axis trade-off front took {ms_a:.2} ms (limit < 50 ms)");
    match out_a {
        BoundaryFrontOutcome::Witnesses(witnesses) => {
            // Exact combined Pareto front of {(1,9),(9,1)} + {(1,9),(9,1)} + (1,1) + (1,1):
            //   (0,0,0,0) -> (4, 20)
            //   (0,1,0,0) -> (12, 12)  (exact tie with (1,0,0,0), canonical winner is (0,1,0,0))
            //   (1,1,0,0) -> (20, 4)
            assert_eq!(witnesses.len(), 3, "expected exact 3-point Pareto front, got {witnesses:?}");
            let vecs: Vec<(f64, f64)> = witnesses
                .iter()
                .map(|w| (w.cost.nominal.service_load.vector_fp32_us, w.cost.nominal.service_load.dram_us))
                .collect();
            assert!(vecs.contains(&(4.0, 20.0)), "must preserve compute-light (4, 20), got {vecs:?}");
            assert!(vecs.contains(&(12.0, 12.0)), "must preserve balanced (12, 12), got {vecs:?}");
            assert!(vecs.contains(&(20.0, 4.0)), "must preserve memory-light (20, 4), got {vecs:?}");
        }
        other => panic!("expected Witnesses for trade-off front, got {other:?}"),
    }

    // Part B: Full 100^4 genuine multi-objective curve (100 incomparable points per axis ->
    // 10^8 total combinations collapsing via exact Pareto convolution to 397 exact Pareto points!).
    let full_100_4_pricer = FnPricer::new(202, |_g, fi, _p, _f| {
        ProjectedCost::exact_compute_memory(f64::from(1 + fi), f64::from(200 - fi), 0, 1)
    });
    let t1 = Instant::now();
    let out_b = session.project_boundary_front(
        &space,
        &evidence,
        &bindings,
        &full_100_4_pricer,
        2,
        ProjectionQueryMode::Standard,
        true,
        None,
    );
    let ms_b = t1.elapsed().as_secs_f64() * 1000.0;
    assert!(
        ms_b < 50.0,
        "full 100^4 = 10^8 Pareto boundary front took {ms_b:.2} ms (limit < 50 ms)"
    );
    match out_b {
        BoundaryFrontOutcome::Witnesses(witnesses) => {
            // Sum of 4 indices in 0..=99 spans 0..=396 -> exactly 397 distinct Pareto points!
            assert_eq!(witnesses.len(), 397);
            // Best wall time is at S = 396 -> compute = 400, memory = 404 -> wall = 404.0!
            assert_eq!(witnesses[0].cost.nominal.wall_us(), 404.0);
        }
        other => panic!("expected Witnesses on 100^4 full Pareto curve, got {other:?}"),
    }
}

#[test]
fn c1_bridge_four_axis_cold_formation_and_whole_step_deduplication() {
    use seismic_solve::{
        BoundaryFrontOutcome, FactoredSpanSession, StepSpanFormationInput,
    };

    // 4-axis span with 20 choices per axis (20^4 = 160,000 tuples):
    // - Family 0 on each axis is already FORMED with cost (compute=5, memory=5) -> total (20, 20).
    // - Family 1 on each axis is UNFORMED with cheaper cost (compute=1, memory=1) -> NOT excluded!
    // - Families 2..20 on each axis are UNFORMED with expensive cost (compute=50, memory=50) ->
    //   STRICTLY excluded by the concrete formed witness (20, 20) without requesting formation!
    let groups: Vec<GroupAxis> = (0..4)
        .map(|_| GroupAxis::new((0..20u32).map(make_singleton_family).collect()))
        .collect();
    let template = SpanTemplate::from_prepared(
        groups,
        vec![vec![], vec![], vec![], vec![]],
        CollectiveHops::new(),
        vec![],
    );
    let space = FactoredSpace::from_template(Arc::clone(&template), vec![], vec![]);
    let env = test_env();
    let mut evidence = EvidenceStore::new();
    for g in 0..4 {
        let cf0 = template.groups[g].families[0].code_family;
        evidence.record_driver(
            env.scope_for(cf0, LegalParamDomain::Unit),
            DriverObservation::formed_single(dummy_formed(128)),
        );
    }

    let pricer = FnPricer::new(203, |_g, fi, _p, _f| match fi {
        0 => ProjectedCost::exact_compute_memory(5.0, 5.0, 0, 1),
        1 => ProjectedCost::exact_compute_memory(1.0, 9.0, 0, 1),
        2 => ProjectedCost::exact_compute_memory(9.0, 1.0, 0, 1),
        _ => ProjectedCost::exact_compute_memory(50.0 + f64::from(fi), 50.0 + f64::from(fi), 0, 1),
    });

    let bindings = OccurrenceBindings::default();
    let mut session = FactoredSpanSession::new(env);

    let outcome = session.project_boundary_front(
        &space,
        &evidence,
        &bindings,
        &pricer,
        0,
        ProjectionQueryMode::Standard,
        true,
        None,
    );

    match outcome {
        BoundaryFrontOutcome::NeedsFormation {
            lower_bounds,
            requests,
            formed_witnesses,
        } => {
            // 1. Concrete proved formed witness (0, 0, 0, 0) with wall=20.0 strictly separated!
            assert_eq!(formed_witnesses.len(), 1);
            assert!(formed_witnesses[0].all_formed);
            assert_eq!(formed_witnesses[0].cost.nominal.wall_us(), 20.0);
            assert_eq!(
                formed_witnesses[0].coord,
                ChoiceCoord::new(
                    0,
                    vec![
                        (0, ParamBinding::Unit),
                        (0, ParamBinding::Unit),
                        (0, ParamBinding::Unit),
                        (0, ParamBinding::Unit),
                    ]
                )
            );

            // 2. Optimistic residual lower bound `lb(D) = (4, 4)` reported in `lower_bounds`
            //    (NEVER injected into `formed_witnesses`!).
            assert_eq!(lower_bounds.len(), 1);
            assert_eq!(lower_bounds[0].lower_bound.wall_us(), 4.0);

            // 3. Only the 2 incomparable non-excluded unformed families (fi=1 `(1,9)` and
            //    fi=2 `(9,1)`) are requested (families 3..20 were strictly dominated by formed
            //    fi=0 `(5,5)`!), deduplicated across all 4 identical axes!
            assert_eq!(
                requests.len(),
                2,
                "expected 2 deduplicated FormationRequests for non-excluded fi=1,2, got {}",
                requests.len()
            );
            let req_cfs: std::collections::HashSet<_> =
                requests.iter().map(|r| r.scope.code_family).collect();
            assert!(req_cfs.contains(&template.groups[0].families[1].code_family));
            assert!(req_cfs.contains(&template.groups[0].families[2].code_family));
        }
        other => panic!("expected NeedsFormation on cold 4-axis span, got {other:?}"),
    }

    // 4. Whole-step `compute_formation_step` across 24 identical GDN layers deduplicates
    //    `FormationRequest`s by `EvidenceScope` in one call!
    let continuation = ContinuationContext::empty();
    let step_inputs: Vec<StepSpanFormationInput<'_>> = (0..24)
        .map(|layer| StepSpanFormationInput {
            span_index: layer,
            space: &space,
            bindings: &bindings,
            incumbent: None,
            continuation: &continuation,
            query_mode: ProjectionQueryMode::Standard,
        })
        .collect();
    let step_out = session.compute_formation_step(&step_inputs, &evidence, &pricer);
    // Across 24 identical layers, only the 2 surviving non-dominated unformed scopes
    // (`fi=1` and `fi=2`) are requested ONCE (NOT 24 * 2 = 48!).
    assert_eq!(
        step_out.requests.len(),
        2,
        "24 identical layers must deduplicate to 2 unique EvidenceScopes, got {}",
        step_out.requests.len()
    );
    assert!(step_out.infeasible_spans.is_empty());
}

#[test]
fn c1_metal_non_reconcile_9_axis_30_families_compact_pareto_under_20ms() {
    use seismic_schedule::planner::DeviceServiceLoad;
    use seismic_solve::{
        project_axis_uncached_for_mode, BoundaryFrontOutcome, FactoredSpanSession, WorldPointCost,
    };

    fn make_metal_cost(
        span_us: f64,
        vec_us: f64,
        dram_us: f64,
        l2_us: f64,
        occ_us: f64,
    ) -> ProjectedCost {
        let load = DeviceServiceLoad {
            vector_fp32_us: vec_us,
            dram_us,
            l2_us,
            occupied_sm_us: occ_us,
            ..Default::default()
        };
        let pt = WorldPointCost {
            span_us,
            service_load: load,
            total_service_us: vec_us + dram_us + l2_us + occ_us,
        };
        ProjectedCost {
            nominal: pt,
            fast: pt,
            slow: pt,
            materialized_bytes: 0,
            launch_count: 1,
            hinge: None,
            shared_world: None,
        }
    }

    // 9-axis GDN-like Metal span (`reconcile = false`, completely empty CUDA
    // `EvidenceStore`), 30 distinct families per axis (`30^9 = 1.97e13` raw
    // tuples), with causal incoming edges AND multi-service costs (`l2_us`,
    // `occupied_sm_us` non-zero) so the general `for step_idx in 1..k`
    // sequential Pareto convolution in `collect_residual_pareto_front` runs
    // (NOT just the synthetic 3-axis compact fast path!).
    let groups: Vec<GroupAxis> = (0..9)
        .map(|_| GroupAxis::new((0..30u32).map(make_singleton_family).collect()))
        .collect();
    // Three parallel 3-stage causal chains: 0->1->2, 3->4->5, 6->7->8.
    let incoming = vec![
        vec![],
        vec![0],
        vec![1],
        vec![],
        vec![3],
        vec![4],
        vec![],
        vec![6],
        vec![7],
    ];
    let template = SpanTemplate::from_prepared(groups, incoming, CollectiveHops::new(), vec![]);
    let space = FactoredSpace::from_template(Arc::clone(&template), vec![], vec![]);
    let env = test_env();
    // Completely empty EvidenceStore — zero CUDA `DriverObservation::Formed`!
    let evidence = EvidenceStore::new();
    let bindings = OccurrenceBindings::default();

    // Each axis has 2 genuinely incomparable trade-off leaders (`fi = 0` and
    // `fi = 1`) plus 28 strictly dominated families (`fi = 2..30`).
    let tradeoff_pricer = FnPricer::new(204, |_g, fi, _p, _f| match fi {
        0 => make_metal_cost(10.0, 1.0, 9.0, 2.0, 1.0),
        1 => make_metal_cost(10.0, 9.0, 1.0, 2.0, 1.0),
        _ => make_metal_cost(
            15.0 + f64::from(fi),
            10.0 + f64::from(fi),
            10.0 + f64::from(fi),
            3.0,
            2.0,
        ),
    });

    // 1. AxisProjection under `driver_reconcile = false`: every row has
    //    `is_driver_certain() == true` and `has_driver_observation() == false`,
    //    collapsing 30 families down to the 2 trade-off leaders.
    let axis0 = project_axis_uncached_for_mode(
        &space,
        0,
        0,
        &space.residuals[0].axes[0],
        &evidence,
        &env,
        &tradeoff_pricer,
        false,
        ProjectionQueryMode::Standard,
    );
    assert_eq!(axis0.rows.len(), 2);
    assert!(axis0
        .rows
        .iter()
        .all(|r| r.is_driver_certain() && !r.has_driver_observation()));

    // 2. Standard `project_boundary_front(..., reconcile = false, None)` must
    //    finish in < 20 ms with the exact 10-point Pareto front (never blowing
    //    up to millions of unformed prefixes!).
    let mut session = FactoredSpanSession::new(env);
    let t0 = Instant::now();
    let outcome = session.project_boundary_front(
        &space,
        &evidence,
        &bindings,
        &tradeoff_pricer,
        0xBEEF,
        ProjectionQueryMode::Standard,
        false,
        None,
    );
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(
        elapsed_ms < 20.0,
        "9-axis Metal (reconcile=false) project_boundary_front took {elapsed_ms:.3} ms (limit < 20 ms)"
    );
    let winner_coord = match outcome {
        BoundaryFrontOutcome::Witnesses(witnesses) => {
            assert_eq!(
                witnesses.len(),
                10,
                "expected exact 10-point Pareto front across 9 axes, got {}",
                witnesses.len()
            );
            assert!(witnesses.iter().all(|w| w.all_formed));
            // Optimal wall time occurs at k=4 or k=5 ones: max(span=30, vec=41, dram=49) = 49.0.
            assert_eq!(witnesses[0].cost.nominal.wall_us(), 49.0);
            witnesses[0].coord.clone()
        }
        other => panic!("expected Witnesses on non-reconcile 9-axis Metal span, got {other:?}"),
    };

    // 3. Challenger mode on the same 9-axis Metal span must ALSO finish in
    //    < 20 ms with a compact front (exercising k=2 challenger prefix pruning)
    //    and exclude the incumbent cleanly!
    let incumbent_key = template.bound_execution_key(&winner_coord, &bindings);
    let t_chal = Instant::now();
    let chal_outcome = session.project_boundary_front(
        &space,
        &evidence,
        &bindings,
        &tradeoff_pricer,
        0xBEEF,
        ProjectionQueryMode::Challenger {
            incumbent: incumbent_key,
            incumbent_group_key: None,
        },
        false,
        None,
    );
    let chal_ms = t_chal.elapsed().as_secs_f64() * 1000.0;
    assert!(
        chal_ms < 20.0,
        "9-axis Metal Challenger project_boundary_front took {chal_ms:.3} ms (limit < 20 ms)"
    );
    match chal_outcome {
        BoundaryFrontOutcome::Witnesses(witnesses) => {
            assert_eq!(witnesses.len(), 10);
            assert!(witnesses.iter().all(|w| w.coord != winner_coord));
            assert_eq!(witnesses[0].cost.nominal.wall_us(), 49.0);
        }
        other => panic!("expected Witnesses for 9-axis Metal Challenger, got {other:?}"),
    }

    // 4. `FormationQuery::step_for_mode` and `OptimizeQuery::run_for_mode` with
    //    `driver_reconcile = false` and empty CUDA evidence must NEVER emit
    //    spurious `NeedsEvidence` requests!
    let continuation = ContinuationContext::empty();
    match FormationQuery::step_for_mode(
        &space,
        &evidence,
        &env,
        &bindings,
        &tradeoff_pricer,
        None,
        &continuation,
        false,
        ProjectionQueryMode::Standard,
    ) {
        FormationStep::SettledWithUncertainty { live_witnesses, .. } => {
            assert!(!live_witnesses.is_empty());
        }
        other => panic!(
            "FormationQuery::step_for_mode(reconcile=false) must settle without requesting evidence, got {other:?}"
        ),
    }

    match OptimizeQuery::run_for_mode(
        &space,
        &evidence,
        &env,
        &bindings,
        &tradeoff_pricer,
        None,
        false,
        false,
    ) {
        OptimizeOutcome::UnresolvedUncertainty { live_witnesses, .. } => {
            assert!(!live_witnesses.is_empty());
        }
        other => panic!(
            "OptimizeQuery::run_for_mode(reconcile=false) must not request evidence, got {other:?}"
        ),
    }

    // 5. Clear-winner 9-axis Metal span (`reconcile = false`, empty evidence)
    //    resolves directly to `Resolved` / `Optimal` with zero formation requests.
    let winner_pricer = FnPricer::new(205, |_g, fi, _p, _f| match fi {
        0 => make_metal_cost(10.0, 2.0, 2.0, 1.0, 1.0),
        _ => make_metal_cost(
            12.0 + f64::from(fi),
            5.0 + f64::from(fi),
            5.0 + f64::from(fi),
            2.0,
            2.0,
        ),
    });
    match FormationQuery::step_for_mode(
        &space,
        &evidence,
        &env,
        &bindings,
        &winner_pricer,
        None,
        &continuation,
        false,
        ProjectionQueryMode::Standard,
    ) {
        FormationStep::Resolved { .. } => {}
        other => panic!(
            "FormationQuery::step_for_mode(reconcile=false) on clear winner must return Resolved, got {other:?}"
        ),
    }
    match OptimizeQuery::run_for_mode(
        &space,
        &evidence,
        &env,
        &bindings,
        &winner_pricer,
        None,
        false,
        false,
    ) {
        OptimizeOutcome::Optimal {
            winner,
            winner_cost,
            ..
        } => {
            assert_eq!(winner, ChoiceCoord::new(0, vec![(0, ParamBinding::Unit); 9]));
            assert_eq!(winner_cost.nominal.wall_us(), 30.0);
        }
        other => panic!(
            "OptimizeQuery::run_for_mode(reconcile=false) on clear winner must return Optimal, got {other:?}"
        ),
    }
}

// ============================================================================
// 8. Soundness, Single-Owner & Representation-Invariance Regressions
// ============================================================================

#[test]
fn regression_canonical_key_tie_break_order_compact_3axis_and_general_path() {
    use seismic_schedule::planner::DeviceServiceLoad;
    use seismic_solve::{BoundaryFrontOutcome, FactoredSpanSession, WorldPointCost};

    let env = test_env();
    let bindings = OccurrenceBindings::default();

    // Part A: Parametric axis 0 (`Split(2)` vs `Split(10)`, same `structural_key`)
    // paired with Singleton axis 1 (`fi=0` vs `fi=1`, distinct `structural_key`s).
    // `(Split(10), low_fi)` and `(Split(2), high_fi)` have IDENTICAL cost.
    // True `CanonicalKey` compares ALL `GroupStructuralKey`s `[0..k]` BEFORE ALL
    // `ParamBinding`s `[0..k]`, so `(Split(10), low_fi)` MUST win over `(Split(2), high_fi)`!
    let fam_s0 = make_singleton_family(0);
    let fam_s1 = make_singleton_family(1);
    let (low_fi, high_fi) = if fam_s0.structural_key < fam_s1.structural_key {
        (0u32, 1u32)
    } else {
        (1u32, 0u32)
    };
    let template = single_topo_template(vec![
        GroupAxis::new(vec![make_contract_split_axis_family(
            LegalParamDomain::from_values([2, 10]),
        )]),
        GroupAxis::new(vec![fam_s0, fam_s1]),
    ]);
    let space = FactoredSpace::from_template(Arc::clone(&template), vec![], vec![]);
    let mut evidence = EvidenceStore::new();
    evidence.record_driver(
        env.scope_for(
            template.groups[0].families[0].code_family,
            LegalParamDomain::from_values([2, 10]),
        ),
        DriverObservation::formed_single(dummy_formed(128)),
    );
    for fam in template.groups[1].families.iter() {
        evidence.record_driver(
            env.scope_for(fam.code_family, LegalParamDomain::Unit),
            DriverObservation::formed_single(dummy_formed(128)),
        );
    }

    // (a1) Compact 3-axis fast path (`span=0`, only `vector_fp32_us` & `dram_us`).
    let compact_pricer = FnPricer::new(210, move |g, fi, p, _f| match g {
        0 => match p {
            ParamBinding::Split(2) => ProjectedCost::exact_compute_memory(1.0, 9.0, 0, 1),
            ParamBinding::Split(10) => ProjectedCost::exact_compute_memory(9.0, 1.0, 0, 1),
            _ => unreachable!(),
        },
        1 => {
            if fi == low_fi {
                ProjectedCost::exact_compute_memory(1.0, 9.0, 0, 1)
            } else {
                ProjectedCost::exact_compute_memory(9.0, 1.0, 0, 1)
            }
        }
        _ => unreachable!(),
    });
    let mut session = FactoredSpanSession::new(env);
    let out_compact = session.project_boundary_front(
        &space,
        &evidence,
        &bindings,
        &compact_pricer,
        0x101,
        ProjectionQueryMode::Standard,
        true,
        None,
    );
    let expected_tie_winner = ChoiceCoord::new(
        0,
        vec![(0, ParamBinding::Split(10)), (low_fi, ParamBinding::Unit)],
    );
    let losing_tie = ChoiceCoord::new(
        0,
        vec![(0, ParamBinding::Split(2)), (high_fi, ParamBinding::Unit)],
    );
    assert!(
        template.canonical_key_for(&expected_tie_winner) < template.canonical_key_for(&losing_tie),
        "test invariant: (Split(10), low_fi) must have smaller CanonicalKey than (Split(2), high_fi)"
    );
    match out_compact {
        BoundaryFrontOutcome::Witnesses(ws) => {
            let tied = ws
                .iter()
                .find(|w| {
                    w.cost.nominal.service_load.vector_fp32_us == 10.0
                        && w.cost.nominal.service_load.dram_us == 10.0
                })
                .expect("balanced (10, 10) witness must survive");
            assert_eq!(
                tied.coord, expected_tie_winner,
                "compact 3-axis path must break exact cost ties by true CanonicalKey (structural keys before params)"
            );
        }
        other => panic!("expected Witnesses on compact 3-axis tie test, got {other:?}"),
    }

    // (a2) Compact 3-axis wall_us-sorted array index trap: put higher structural_key
    // at index 0 (smaller wall_us) and lower structural_key at index 1 (larger wall_us).
    let wall_trap_template = single_topo_template(vec![
        GroupAxis::new(vec![make_singleton_family(0), make_singleton_family(1)]),
        GroupAxis::new(vec![make_singleton_family(0), make_singleton_family(1)]),
    ]);
    let wall_trap_space =
        FactoredSpace::from_template(Arc::clone(&wall_trap_template), vec![], vec![]);
    let wall_trap_pricer = FnPricer::new(211, move |_g, fi, _p, _f| {
        if fi == high_fi {
            // Smaller wall_us (10.0) -> sorted into axis_rows[g][0]
            ProjectedCost::exact_compute_memory(1.0, 10.0, 0, 1)
        } else {
            // Larger wall_us (20.0) -> sorted into axis_rows[g][1]
            ProjectedCost::exact_compute_memory(20.0, 1.0, 0, 1)
        }
    });
    let out_wall_trap = session.project_boundary_front(
        &wall_trap_space,
        &evidence,
        &bindings,
        &wall_trap_pricer,
        0x102,
        ProjectionQueryMode::Standard,
        false,
        None,
    );
    match out_wall_trap {
        BoundaryFrontOutcome::Witnesses(ws) => {
            let balanced = ws
                .iter()
                .find(|w| {
                    w.cost.nominal.service_load.vector_fp32_us == 21.0
                        && w.cost.nominal.service_load.dram_us == 11.0
                })
                .expect("balanced (21, 11) witness must survive");
            let expected = ChoiceCoord::new(
                0,
                vec![(low_fi, ParamBinding::Unit), (high_fi, ParamBinding::Unit)],
            );
            assert_eq!(
                balanced.coord, expected,
                "compact 3-axis tie break must use structural_key order, NOT wall_us-sorted array index"
            );
        }
        other => panic!("expected Witnesses on compact wall_us trap, got {other:?}"),
    }

    // (b) General sequential path (3 axes + non-zero `l2_us` so compact 3-axis fast path
    // is bypassed, exercising both `prefix_buckets`/`prefix_canonical_lt` AND
    // `final_buckets`/`rows_canonical_lt`).
    let template_3 = single_topo_template(vec![
        GroupAxis::new(vec![make_contract_split_axis_family(
            LegalParamDomain::from_values([2, 10]),
        )]),
        GroupAxis::new(vec![make_singleton_family(0), make_singleton_family(1)]),
        GroupAxis::new(vec![make_singleton_family(0), make_singleton_family(1)]),
    ]);
    let space_3 = FactoredSpace::from_template(Arc::clone(&template_3), vec![], vec![]);
    let general_pricer = FnPricer::new(212, move |g, fi, p, _f| {
        let (vec_us, dram_us) = match g {
            0 => match p {
                ParamBinding::Split(2) => (1.0, 9.0),
                ParamBinding::Split(10) => (9.0, 1.0),
                _ => unreachable!(),
            },
            1 | 2 => {
                if fi == low_fi {
                    (1.0, 9.0)
                } else {
                    (9.0, 1.0)
                }
            }
            _ => unreachable!(),
        };
        let load = DeviceServiceLoad {
            vector_fp32_us: vec_us,
            dram_us,
            l2_us: 1.0,
            ..Default::default()
        };
        let pt = WorldPointCost {
            span_us: 0.0,
            service_load: load,
            total_service_us: vec_us + dram_us + 1.0,
        };
        ProjectedCost {
            nominal: pt,
            fast: pt,
            slow: pt,
            materialized_bytes: 0,
            launch_count: 1,
            hinge: None,
            shared_world: None,
        }
    });
    let out_gen = session.project_boundary_front(
        &space_3,
        &evidence,
        &bindings,
        &general_pricer,
        0x103,
        ProjectionQueryMode::Standard,
        false,
        None,
    );
    match out_gen {
        BoundaryFrontOutcome::Witnesses(ws) => {
            // For sum (vec=11, dram=19) — exactly one axis chooses (9,1) and two choose (1,9):
            //   (Split(10), low_fi, low_fi)   -> groups [S0, A, A], params [10, Unit, Unit]  <-- WINNER!
            //   (Split(2),  low_fi, high_fi)  -> groups [S0, A, B], params [2,  Unit, Unit]
            //   (Split(2),  high_fi, low_fi)  -> groups [S0, B, A], params [2,  Unit, Unit]
            let w11_19 = ws
                .iter()
                .find(|w| {
                    w.cost.nominal.service_load.vector_fp32_us == 11.0
                        && w.cost.nominal.service_load.dram_us == 19.0
                })
                .expect("(11, 19) Pareto point must survive");
            assert_eq!(
                w11_19.coord,
                ChoiceCoord::new(
                    0,
                    vec![
                        (0, ParamBinding::Split(10)),
                        (low_fi, ParamBinding::Unit),
                        (low_fi, ParamBinding::Unit),
                    ]
                ),
                "general sequential path must compare ALL structural_keys across 0..k before ALL params"
            );
        }
        other => panic!("expected Witnesses on general sequential tie test, got {other:?}"),
    }
}

#[test]
fn regression_apply_family_infeasible_horizontal_cover_topology() {
    // Base groups 0 and 1 (each with 2 families), plus horizontal cover `0..2`
    // (becomes template group 2 with 2 families).
    // Topologies generated by `from_prepared`:
    //   - base cover: active_groups = [0, 1] (2 axes)
    //   - horizontal cover: active_groups = [2] (1 axis)
    let groups = vec![
        GroupAxis::new(vec![make_singleton_family(0), make_singleton_family(1)]),
        GroupAxis::new(vec![make_singleton_family(2), make_singleton_family(3)]),
    ];
    let horizontal = vec![
        (0..2, make_singleton_family(10)),
        (0..2, make_singleton_family(11)),
    ];
    let template = SpanTemplate::from_prepared(
        groups,
        vec![vec![], vec![]],
        CollectiveHops::new(),
        horizontal,
    );
    assert_eq!(template.topologies.len(), 2);
    let base_topo_id = template
        .topologies
        .iter()
        .find(|t| t.active_groups.as_ref() == [0, 1])
        .expect("base topology [0, 1]")
        .id;
    let horiz_topo_id = template
        .topologies
        .iter()
        .find(|t| t.active_groups.as_ref() == [2])
        .expect("horizontal topology [2]")
        .id;

    let mut space = FactoredSpace::from_template(Arc::clone(&template), vec![], vec![]);

    // 1. Removing family 0 on template group 1 must affect ONLY base_topo slot 1
    //    (must NOT panic on 1-axis horiz_topo!).
    space.apply_family_infeasible(1, 0, &LegalParamDomain::Unit);
    assert!(!space.is_coord_legal(&ChoiceCoord::new(
        base_topo_id,
        vec![(0, ParamBinding::Unit), (0, ParamBinding::Unit)],
    )));
    assert!(space.is_coord_legal(&ChoiceCoord::new(
        base_topo_id,
        vec![(0, ParamBinding::Unit), (1, ParamBinding::Unit)],
    )));
    assert!(space.is_coord_legal(&ChoiceCoord::new(
        horiz_topo_id,
        vec![(0, ParamBinding::Unit)],
    )));
    assert!(space.is_coord_legal(&ChoiceCoord::new(
        horiz_topo_id,
        vec![(1, ParamBinding::Unit)],
    )));

    // 2. Removing family 0 on template group 0 must affect ONLY base_topo slot 0
    //    (must NOT corrupt horiz_topo slot 0 which belongs to template group 2!).
    space.apply_family_infeasible(0, 0, &LegalParamDomain::Unit);
    assert!(!space.is_coord_legal(&ChoiceCoord::new(
        base_topo_id,
        vec![(0, ParamBinding::Unit), (1, ParamBinding::Unit)],
    )));
    assert!(space.is_coord_legal(&ChoiceCoord::new(
        base_topo_id,
        vec![(1, ParamBinding::Unit), (1, ParamBinding::Unit)],
    )));
    assert!(
        space.is_coord_legal(&ChoiceCoord::new(horiz_topo_id, vec![(0, ParamBinding::Unit)])),
        "removing template group 0 family 0 must not remove horizontal group 2 family 0"
    );

    // 3. Removing family 0 on horizontal template group 2 must affect ONLY horiz_topo slot 0!
    space.apply_family_infeasible(2, 0, &LegalParamDomain::Unit);
    assert!(!space.is_coord_legal(&ChoiceCoord::new(
        horiz_topo_id,
        vec![(0, ParamBinding::Unit)],
    )));
    assert!(space.is_coord_legal(&ChoiceCoord::new(
        horiz_topo_id,
        vec![(1, ParamBinding::Unit)],
    )));
    assert!(space.is_coord_legal(&ChoiceCoord::new(
        base_topo_id,
        vec![(1, ParamBinding::Unit), (1, ParamBinding::Unit)],
    )));
}

#[test]
fn regression_evidence_store_order_subdivision_env_and_multilaunch() {
    let env_a = test_env();
    let cf = make_contract_split_axis_family(LegalParamDomain::interval(2, 8)).code_family;
    let res_partial = dummy_formed(128);
    let mut res_merge = dummy_formed(64);
    res_merge.registers_per_thread = 24;

    // 1. Multi-launch `[partial, merge]` storage and retrieval.
    let mut store_multi = EvidenceStore::new();
    let obs_multi = DriverObservation::formed_multi([res_partial, res_merge]);
    assert_eq!(obs_multi.first_launch(), Some(res_partial));
    assert_eq!(obs_multi.launch(0), Some(res_partial));
    assert_eq!(obs_multi.launch(1), Some(res_merge));
    assert_eq!(obs_multi.launch(2), None);
    assert!(store_multi.record_driver(
        env_a.scope_for(cf, LegalParamDomain::interval(2, 8)),
        obs_multi,
    ));
    assert_eq!(
        store_multi.formed_launches(&env_a, cf, ParamBinding::Split(4)),
        Some(&[res_partial, res_merge][..])
    );
    assert_eq!(
        store_multi.formed_resources(&env_a, cf, ParamBinding::Split(4)),
        Some(res_partial)
    );

    // 2. Order & subdivision invariance across 5 insertion patterns.
    let obs = DriverObservation::formed_multi([res_partial, res_merge]);
    let mut s_subdiv = EvidenceStore::new();
    assert!(s_subdiv.record_driver(env_a.scope_for(cf, LegalParamDomain::interval(2, 4)), obs.clone()));
    assert!(s_subdiv.record_driver(env_a.scope_for(cf, LegalParamDomain::interval(5, 8)), obs.clone()));

    let mut s_whole = EvidenceStore::new();
    assert!(s_whole.record_driver(env_a.scope_for(cf, LegalParamDomain::interval(2, 8)), obs.clone()));
    let epoch_before = s_whole.epoch();
    // Redundant subset must return false and NOT increment epoch!
    assert!(!s_whole.record_driver(env_a.scope_for(cf, LegalParamDomain::interval(3, 7)), obs.clone()));
    assert_eq!(s_whole.epoch(), epoch_before);

    let mut s_overlap_fwd = EvidenceStore::new();
    assert!(s_overlap_fwd.record_driver(env_a.scope_for(cf, LegalParamDomain::interval(2, 6)), obs.clone()));
    assert!(s_overlap_fwd.record_driver(env_a.scope_for(cf, LegalParamDomain::interval(4, 8)), obs.clone()));

    let mut s_overlap_rev = EvidenceStore::new();
    assert!(s_overlap_rev.record_driver(env_a.scope_for(cf, LegalParamDomain::interval(4, 8)), obs.clone()));
    assert!(s_overlap_rev.record_driver(env_a.scope_for(cf, LegalParamDomain::interval(2, 6)), obs.clone()));

    let mut s_explicit_mix = EvidenceStore::new();
    assert!(s_explicit_mix.record_driver(
        env_a.scope_for(cf, LegalParamDomain::from_values([2, 3, 4])),
        obs.clone()
    ));
    assert!(s_explicit_mix.record_driver(env_a.scope_for(cf, LegalParamDomain::interval(5, 8)), obs.clone()));

    for s in 1..=10 {
        let p = ParamBinding::Split(s);
        let expected = if (2..=8).contains(&s) {
            Some(&[res_partial, res_merge][..])
        } else {
            None
        };
        for st in [&s_subdiv, &s_whole, &s_overlap_fwd, &s_overlap_rev, &s_explicit_mix] {
            assert_eq!(st.formed_launches(&env_a, cf, p), expected, "mismatch at s={s}");
            assert_eq!(st.is_driver_settled(&env_a, cf, p), expected.is_some());
        }
    }

    // Disjoint domains on the same code_family MAY carry distinct observations.
    let mut s_disjoint = EvidenceStore::new();
    assert!(s_disjoint.record_driver(
        env_a.scope_for(cf, LegalParamDomain::interval(2, 4)),
        DriverObservation::formed_single(res_partial),
    ));
    assert!(s_disjoint.record_driver(
        env_a.scope_for(cf, LegalParamDomain::interval(5, 8)),
        DriverObservation::formed_single(res_merge),
    ));
    assert_eq!(
        s_disjoint.formed_resources(&env_a, cf, ParamBinding::Split(3)),
        Some(res_partial)
    );
    assert_eq!(
        s_disjoint.formed_resources(&env_a, cf, ParamBinding::Split(6)),
        Some(res_merge)
    );

    // 3. `EvidenceEnvironment` isolation for coupled refusals.
    let template = single_topo_template(vec![
        GroupAxis::new(vec![make_singleton_family(0)]),
        GroupAxis::new(vec![make_singleton_family(1)]),
    ]);
    let coord = ChoiceCoord::new(0, vec![(0, ParamBinding::Unit), (0, ParamBinding::Unit)]);
    let refusal = CoupledRefusalKey::new(
        template.id,
        0,
        vec![(0, (0, ParamBinding::Unit)), (1, (0, ParamBinding::Unit))],
    );
    let mut store_env = EvidenceStore::new();
    let scope_a = env_a.scope_for(template.groups[0].families[0].code_family, LegalParamDomain::Unit);
    assert!(store_env.record_driver(
        scope_a.clone(),
        DriverObservation::Refused {
            scope: scope_a,
            reason: "coupled smem".into(),
            coupled_tuple: Some(refusal),
        },
    ));
    assert!(store_env.is_coupled_refused(&env_a, template.id, &coord));
    assert_eq!(store_env.coupled_refusals_for(&env_a, template.id).len(), 1);

    let other_envs = [
        EvidenceEnvironment {
            target_hash: [0x99; 32],
            ..env_a
        },
        EvidenceEnvironment {
            options_hash: [0x99; 32],
            ..env_a
        },
        EvidenceEnvironment {
            device_legality_hash: [0x99; 32],
            ..env_a
        },
        EvidenceEnvironment {
            driver_epoch: env_a.driver_epoch + 1,
            ..env_a
        },
    ];
    for other_env in &other_envs {
        assert!(
            !store_env.is_coupled_refused(other_env, template.id, &coord),
            "coupled refusal leaked across EvidenceEnvironment {other_env:?}"
        );
        assert!(store_env.coupled_refusals_for(other_env, template.id).is_empty());
    }
}

#[test]
#[should_panic(expected = "contradictory DriverObservation::Formed")]
fn regression_evidence_store_panics_on_overlapping_formed_contradiction() {
    let env = test_env();
    let cf = make_contract_split_axis_family(LegalParamDomain::interval(2, 16)).code_family;
    let mut store = EvidenceStore::new();
    store.record_driver(
        env.scope_for(cf, LegalParamDomain::interval(2, 8)),
        DriverObservation::formed_single(dummy_formed(128)),
    );
    // Overlaps at {6, 7, 8} with different block_threads -> MUST panic!
    store.record_driver(
        env.scope_for(cf, LegalParamDomain::interval(6, 12)),
        DriverObservation::formed_single(dummy_formed(256)),
    );
}

#[test]
#[should_panic(expected = "contradictory DriverObservation (Formed vs Refused)")]
fn regression_evidence_store_panics_on_overlapping_formed_vs_refused() {
    let env = test_env();
    let cf = make_contract_split_axis_family(LegalParamDomain::interval(2, 16)).code_family;
    let mut store = EvidenceStore::new();
    store.record_driver(
        env.scope_for(cf, LegalParamDomain::from_values([2, 4, 6])),
        DriverObservation::formed_single(dummy_formed(128)),
    );
    // Interval [3, 5] intersects Explicit([2, 4, 6]) at {4} -> MUST panic!
    let scope = env.scope_for(cf, LegalParamDomain::interval(3, 5));
    store.record_driver(
        scope.clone(),
        DriverObservation::Refused {
            scope,
            reason: "driver rejected".into(),
            coupled_tuple: None,
        },
    );
}

#[test]
fn regression_representation_invariance_and_single_owner_execution_keys() {
    use seismic_schedule::identity::BoundExecutionKey;
    use seismic_solve::{BoundaryFrontOutcome, FactoredSpanSession};

    let env = test_env();
    let bindings = OccurrenceBindings::default();

    // Base 2-axis feasible space:
    //   Axis 0: 0 (cost 1), 1 (cost 2), 2 (cost 10)
    //   Axis 1: 0 (cost 1), 1 (cost 2), 2 (cost 10)
    // Optimal winner: (0, 0) with wall=1.0, total_svc=2.0.
    // Runner-up challengers: (0, 1) and (1, 0) with wall=2.0, total_svc=3.0.
    let base_template = single_topo_template(vec![
        GroupAxis::new(vec![
            make_singleton_family(0),
            make_singleton_family(1),
            make_singleton_family(2),
        ]),
        GroupAxis::new(vec![
            make_singleton_family(0),
            make_singleton_family(1),
            make_singleton_family(2),
        ]),
    ]);
    let base_space = FactoredSpace::from_template(Arc::clone(&base_template), vec![], vec![]);
    let mut evidence = EvidenceStore::new();
    for g in 0..2 {
        for fam in base_template.groups[g].families.iter() {
            evidence.record_driver(
                env.scope_for(fam.code_family, LegalParamDomain::Unit),
                DriverObservation::formed_single(dummy_formed(128)),
            );
        }
    }

    // 1. Verify `SpanTemplate::structural_execution_key` matches
    //    `BoundExecutionKey::from_region_alternative` identically on materialized executions!
    let winner_coord = ChoiceCoord::new(0, vec![(0, ParamBinding::Unit), (0, ParamBinding::Unit)]);
    let ra_winner = base_template.materialize_coord(&winner_coord);
    let topo = base_template.topology(0).unwrap();
    assert_eq!(
        base_template.structural_execution_key(&winner_coord),
        BoundExecutionKey::from_region_alternative(
            &ra_winner,
            ParamBinding::Unit,
            &topo.topology_key.vertical_fusion_decisions,
        ),
        "SpanTemplate::structural_execution_key must match BoundExecutionKey::from_region_alternative"
    );

    // Also verify on a parametric split family!
    let param_tpl = single_topo_template(vec![GroupAxis::new(vec![
        make_contract_split_axis_family(LegalParamDomain::interval(2, 8)),
    ])]);
    let p_coord_2 = ChoiceCoord::new(0, vec![(0, ParamBinding::Split(2))]);
    let p_coord_8 = ChoiceCoord::new(0, vec![(0, ParamBinding::Split(8))]);
    let ra_p2 = param_tpl.materialize_coord(&p_coord_2);
    let ra_p8 = param_tpl.materialize_coord(&p_coord_8);
    assert_eq!(
        param_tpl.structural_execution_key(&p_coord_2),
        BoundExecutionKey::from_region_alternative(&ra_p2, ParamBinding::Unit, &[])
    );
    assert_eq!(
        param_tpl.structural_execution_key(&p_coord_8),
        BoundExecutionKey::from_region_alternative(&ra_p8, ParamBinding::Unit, &[])
    );
    assert_ne!(
        param_tpl.structural_execution_key(&p_coord_2),
        param_tpl.structural_execution_key(&p_coord_8)
    );

    let pricer = FnPricer::new(220, |_g, fi, _p, _f| match fi {
        0 => ProjectedCost::exact_scalar(1.0, 0, 1),
        1 => ProjectedCost::exact_scalar(2.0, 0, 1),
        _ => ProjectedCost::exact_scalar(10.0 + f64::from(fi), 0, 1),
    });

    let mut session = FactoredSpanSession::new(env);

    // 2. Standard mode winner & compact frontier.
    let std_out = session.project_boundary_front(
        &base_space,
        &evidence,
        &bindings,
        &pricer,
        1,
        ProjectionQueryMode::Standard,
        true,
        None,
    );
    let std_ws = match std_out {
        BoundaryFrontOutcome::Witnesses(ws) => ws,
        other => panic!("expected Standard Witnesses, got {other:?}"),
    };
    assert_eq!(std_ws.len(), 1);
    assert_eq!(std_ws[0].coord, winner_coord);

    // 3. Challenger excluding a strictly dominated tuple `(2, 2)` with
    //    `incumbent_group_key: None` must produce the EXACT same Pareto optimal
    //    winner and compact frontier!
    let dominated_coord = ChoiceCoord::new(0, vec![(2, ParamBinding::Unit), (2, ParamBinding::Unit)]);
    let dominated_key = base_template.bound_execution_key(&dominated_coord, &bindings);
    let chal_dom_out = session.project_boundary_front(
        &base_space,
        &evidence,
        &bindings,
        &pricer,
        1,
        ProjectionQueryMode::Challenger {
            incumbent: dominated_key,
            incumbent_group_key: None,
        },
        true,
        None,
    );
    match chal_dom_out {
        BoundaryFrontOutcome::Witnesses(ws) => {
            assert_eq!(ws.len(), 1);
            assert_eq!(ws[0].coord, winner_coord);
            assert_eq!(ws[0].cost, std_ws[0].cost);
        }
        other => panic!("expected Challenger (dominated incumbent) Witnesses, got {other:?}"),
    }

    // 4. Challenger excluding the TRUE optimal winner `(0, 0)` with
    //    `incumbent_group_key: None` on a 2-axis space MUST find the exact
    //    2nd-best challenger (NEVER erasing axis 1's runner-up before leaf exclusion!).
    let inc_key = base_template.bound_execution_key(&winner_coord, &bindings);
    match OptimizeQuery::run(
        &base_space,
        &evidence,
        &env,
        &bindings,
        &pricer,
        Some(&inc_key),
        false,
    ) {
        OptimizeOutcome::Optimal {
            winner,
            winner_cost,
            ..
        } => {
            assert_ne!(winner, winner_coord);
            assert_eq!(winner_cost.nominal.wall_us(), 2.0);
        }
        other => panic!(
            "2-axis Challenger with incumbent_group_key=None must find true 2nd-best, got {other:?}"
        ),
    }

    // 5. Adding an extra implied coupled refusal on dominated `(2, 2)` produces
    //    the exact same Pareto optimal winner and compact frontier.
    let mut implied_space = base_space.clone();
    implied_space.apply_coupled_refusal(CoupledRefusalKey::new(
        base_template.id,
        0,
        vec![(0, (2, ParamBinding::Unit)), (1, (2, ParamBinding::Unit))],
    ));
    let implied_out = session.project_boundary_front(
        &implied_space,
        &evidence,
        &bindings,
        &pricer,
        1,
        ProjectionQueryMode::Standard,
        true,
        None,
    );
    match implied_out {
        BoundaryFrontOutcome::Witnesses(ws) => {
            assert_eq!(ws.len(), 1);
            assert_eq!(ws[0].coord, winner_coord);
            assert_eq!(ws[0].cost, std_ws[0].cost);
        }
        other => panic!("expected identical Witnesses with implied refusal, got {other:?}"),
    }

    // 6. Adding an extra dominated singleton launch family on axis 0 produces
    //    the exact same Pareto optimal winner and compact frontier.
    let extra_template = single_topo_template(vec![
        GroupAxis::new(vec![
            make_singleton_family(0),
            make_singleton_family(1),
            make_singleton_family(2),
            make_singleton_family(3), // extra dominated singleton
        ]),
        GroupAxis::new(vec![
            make_singleton_family(0),
            make_singleton_family(1),
            make_singleton_family(2),
        ]),
    ]);
    evidence.record_driver(
        env.scope_for(extra_template.groups[0].families[3].code_family, LegalParamDomain::Unit),
        DriverObservation::formed_single(dummy_formed(128)),
    );
    let extra_space = FactoredSpace::from_template(Arc::clone(&extra_template), vec![], vec![]);
    let extra_out = session.project_boundary_front(
        &extra_space,
        &evidence,
        &bindings,
        &pricer,
        1,
        ProjectionQueryMode::Standard,
        true,
        None,
    );
    match extra_out {
        BoundaryFrontOutcome::Witnesses(ws) => {
            assert_eq!(ws.len(), 1);
            assert_eq!(ws[0].coord, winner_coord);
            assert_eq!(ws[0].cost, std_ws[0].cost);
        }
        other => panic!("expected identical Witnesses with extra singleton, got {other:?}"),
    }
}

#[test]
fn regression_compute_formation_step_parallel_hinge_and_extrapolated_lb() {
    use seismic_schedule::planner::DeviceServiceLoad;
    use seismic_solve::{
        BoundaryFrontOutcome, FactoredSpanSession, SpanSolver, StepSpanFormationInput,
        WorldPointCost,
    };

    let env = test_env();
    let bindings = OccurrenceBindings::default();

    // 1. `ProjectedCost::combine_parallel` on crossing `HingeCurve`s `x` and `1 - x`
    //    on `[0, 1]` must compute exact parallel `max(x, 1 - x)`, NOT serial sum `1.0`!
    let c_a = ProjectedCost::from_hinge(
        HingeCurve::new(0.0, 1.0, 0.0, vec![HingeTerm::affine(0.0, 1.0)]),
        0,
        1,
    );
    let c_b = ProjectedCost::from_hinge(
        HingeCurve::new(0.0, 1.0, 0.0, vec![HingeTerm::affine(1.0, -1.0)]),
        0,
        1,
    );
    let par = c_a.combine_parallel(&c_b);
    let h = par.hinge.expect("parallel max of same-domain hinges must produce exact HingeCurve");
    assert!((h.eval(0.0) - 1.0).abs() < 1e-12);
    assert!((h.eval(0.5) - 0.5).abs() < 1e-12);
    assert!((h.eval(1.0) - 1.0).abs() < 1e-12);

    // 2. `SpanSolver::compute_formation_step` must NOT drop later `span_index` entries
    //    and must NOT conflate spans sharing `TemplateId` with distinct residuals!
    let template = single_topo_template(vec![GroupAxis::new(vec![
        make_singleton_family(0),
        make_singleton_family(1),
    ])]);
    let space_both = FactoredSpace::from_template(Arc::clone(&template), vec![], vec![]);
    let mut space_only_0 = space_both.clone();
    space_only_0.apply_family_infeasible(0, 1, &LegalParamDomain::Unit);

    let mut evidence = EvidenceStore::new();
    for fam in template.groups[0].families.iter() {
        evidence.record_driver(
            env.scope_for(fam.code_family, LegalParamDomain::Unit),
            DriverObservation::formed_single(dummy_formed(128)),
        );
    }
    let crossing_pricer = FnPricer::new(221, |_g, fi, _p, _f| match fi {
        0 => ProjectedCost::from_hinge(
            HingeCurve::new(0.0, 1.0, 0.0, vec![HingeTerm::affine(0.0, 1.0)]),
            0,
            1,
        ),
        1 => ProjectedCost::from_hinge(
            HingeCurve::new(0.0, 1.0, 0.0, vec![HingeTerm::affine(1.0, -1.0)]),
            0,
            1,
        ),
        _ => unreachable!(),
    });
    let cont = ContinuationContext::empty();
    let inputs = vec![
        StepSpanFormationInput {
            span_index: 0,
            space: &space_both, // crossing -> SettledWithUncertainty
            bindings: &bindings,
            incumbent: None,
            continuation: &cont,
            query_mode: ProjectionQueryMode::Standard,
        },
        StepSpanFormationInput {
            span_index: 1,
            space: &space_only_0, // same TemplateId, DIFFERENT residual -> Resolved!
            bindings: &bindings,
            incumbent: None,
            continuation: &cont,
            query_mode: ProjectionQueryMode::Standard,
        },
        StepSpanFormationInput {
            span_index: 2,
            space: &space_both, // identical to span 0 -> MUST replay span_index=2!
            bindings: &bindings,
            incumbent: None,
            continuation: &cont,
            query_mode: ProjectionQueryMode::Standard,
        },
    ];
    let step_out = SpanSolver::compute_formation_step(&inputs, &evidence, &env, &crossing_pricer);
    let uncertain_indices: Vec<usize> = step_out.uncertain_spans.iter().map(|(i, _)| *i).collect();
    assert_eq!(
        uncertain_indices,
        vec![0, 2],
        "compute_formation_step must replay uncertain_spans for span 2 and evaluate span 1 with its distinct residual"
    );

    // 3. `ParetoAxisNode::any_extrapolated`: dominator with `extrapolated_working_set = false`
    //    must NEVER prune an extrapolated candidate inside a >=32-element segment-tree interval!
    //    Construct 70 surviving rows on axis 1:
    //    - `fi = 0..35`: `ext = false`, incomparable `(1 + fi, 40 - fi)`
    //    - `fi = 35..70`: `ext = true`, incomparable `(200 + fi, 300 - fi)`
    //    Every row in `[35, 69]` is strictly dominated numerically by `fi = 0`, yet
    //    differs on `extrapolated_working_set` -> MUST survive interval pruning!
    let ext_template = single_topo_template(vec![
        GroupAxis::new(vec![make_singleton_family(0), make_singleton_family(1)]),
        GroupAxis::new((0..70u32).map(make_singleton_family).collect()),
    ]);
    let ext_space = FactoredSpace::from_template(Arc::clone(&ext_template), vec![], vec![]);
    let ext_pricer = FnPricer::new(222, |g, fi, _p, _f| {
        let extrapolated = g == 1 && fi >= 35;
        let (vec_us, dram_us) = if g == 0 {
            if fi == 0 {
                (1.0, 10.0)
            } else {
                (10.0, 1.0)
            }
        } else if fi < 35 {
            (1.0 + f64::from(fi), 40.0 - f64::from(fi))
        } else {
            let k = f64::from(fi - 35);
            (200.0 + k, 300.0 - k)
        };
        let load = DeviceServiceLoad {
            vector_fp32_us: vec_us,
            dram_us,
            l2_us: 1.0,
            extrapolated_working_set: extrapolated,
            ..Default::default()
        };
        let pt = WorldPointCost {
            span_us: 0.0,
            service_load: load,
            total_service_us: vec_us + dram_us + 1.0,
        };
        ProjectedCost {
            nominal: pt,
            fast: pt,
            slow: pt,
            materialized_bytes: 0,
            launch_count: 1,
            hinge: None,
            shared_world: None,
        }
    });
    let mut session = FactoredSpanSession::new(env);
    let ext_out = session.project_boundary_front(
        &ext_space,
        &evidence,
        &bindings,
        &ext_pricer,
        0x222,
        ProjectionQueryMode::Standard,
        false,
        None,
    );
    match ext_out {
        BoundaryFrontOutcome::Witnesses(ws) => {
            let ext_from_g0_1 = ws.iter().any(|w| {
                w.coord.choices[0].0 == 1 && w.cost.nominal.service_load.extrapolated_working_set
            });
            assert!(
                ext_from_g0_1,
                "extrapolated_working_set=true candidates from prefix 1 must survive ParetoAxisTree interval pruning"
            );
        }
        other => panic!("expected Witnesses on extrapolated interval test, got {other:?}"),
    }
}
