mod common;

use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::registry::representation;
use seismic_lang::types::DType;
use seismic_lang::program::ExactFloorSet;
use seismic_loop_ir::compute::{
    ContractAxis, ContractOperand, ContractSpec, EntryInstanceId, MemoryEffect, ScatterMonoidOp,
    SourceOrigin,
};
use seismic_loop_ir::{
    AxisId, PhysicalView, PureExpr, StmtId, StorageAccess, StorageId, SymExpr, TensorId, ValId,
    WorkDomainId,
};
use seismic_operand::recipe::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
};
use seismic_operand::views::{
    evaluate_narrowing_admission_with_floors, NarrowingRangeProof, NarrowingTarget,
};
use seismic_operand::{BackendTarget, BindRequirement, DeviceSpec};
use seismic_schedule::scratch::DerivedFenceScope;
use seismic_schedule::planning::plan_graph::{
    IndexedAccessCollisionLaw, ScheduledIndexedAccess, ScheduledMap, RegionId,
};
use seismic_schedule::planning::providers::contract_map::{
    classify_contract_form, propose_contract_frontier_for_device_spec,
    propose_indexed_access_frontier_for_device_spec, propose_map_frontier_for_device_spec,
    ContractForm, ContractProviderRequest, MovementProviderRequest, MovementRead,
};
use seismic_schedule::planning::providers::{
    canonical_structural_key, AliasLifetimeContract, BoundaryTensorLayout, ContinuationSignature,
    ContractMapPayload, EffectBarrierContract, ExecutableAlternative, ExecutionPhaseSpec,
    FeasibleFrontier, FrontierAlternative, OutputLayoutOrder, OutputPlacement,
    ProviderAlternativeArena,
    ProviderAlternativeId, ProviderPlanContext, ResourceVector, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{LayoutProvenanceFact, ProofObligation, ValEquiv};

/// Test-only continuation-aware selector for integration tests.
/// Production selection belongs to `planning::partition`.
trait FrontierTestExt {
    fn select_with_continuation_cost<F>(
        &self,
        continuation_cost_ns: F,
    ) -> Option<(ProviderAlternativeId, f64)>
    where
        F: FnMut(&FrontierAlternative) -> f64;
}

impl FrontierTestExt for FeasibleFrontier {
    fn select_with_continuation_cost<F>(
        &self,
        mut continuation_cost_ns: F,
    ) -> Option<(ProviderAlternativeId, f64)>
    where
        F: FnMut(&FrontierAlternative) -> f64,
    {
        let mut best: Option<(ProviderAlternativeId, f64, _)> = None;
        for (id, entry) in self.iter() {
            let total = entry.local_cost_ns + continuation_cost_ns(entry);
            let key = canonical_structural_key(entry);
            match &best {
                None => best = Some((id, total, key)),
                Some((_, best_total, best_key)) => {
                    if total < *best_total
                        || (total == *best_total && key < *best_key)
                    {
                        best = Some((id, total, key));
                    }
                }
            }
        }
        best.map(|(id, total, _)| (id, total))
    }
}

fn metal_apple8_backend() -> BackendTarget {
    BackendTarget::Metal {
        gpu_family: 8,
        has_simdgroup_matrix: true,
        has_nax_int8: false,
        has_bf16: false,
    }
}

fn mma_atom(m: u32, n: u32, k: u32, elem: MatrixElem, subgroup_size: u32) -> MatrixAtomSpec {
    MatrixAtomSpec {
        m,
        n,
        k,
        a: elem,
        b: elem,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(subgroup_size),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

fn with_mma_atoms(spec: DeviceSpec, atoms: Vec<MatrixAtomSpec>) -> DeviceSpec {
    let (id, mut caps, limits, dialect, hierarchy) = spec.into_parts();
    caps.matrix_atoms = atoms;
    caps.storage.storage_buffer_16bit = true;
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).expect("valid test DeviceSpec")
}

fn sm120_mma_device_spec() -> DeviceSpec {
    with_mma_atoms(
        common::sm120_device_spec(),
        vec![
            mma_atom(16, 8, 16, MatrixElem::BF16, 32),
            mma_atom(16, 8, 16, MatrixElem::F16, 32),
        ],
    )
}

fn sm86_mma_device_spec() -> DeviceSpec {
    with_mma_atoms(
        common::sm86_device_spec(),
        vec![
            mma_atom(16, 8, 16, MatrixElem::BF16, 32),
            mma_atom(16, 8, 16, MatrixElem::F16, 32),
        ],
    )
}

fn apple8_mma_device_spec() -> DeviceSpec {
    with_mma_atoms(
        common::apple8_device_spec(),
        vec![mma_atom(8, 8, 8, MatrixElem::F16, 32)],
    )
}

fn make_contract_spec(
    batch_axes: Vec<ContractAxis>,
    m_axes: Vec<ContractAxis>,
    n_axes: Vec<ContractAxis>,
    k_axes: Vec<ContractAxis>,
    lhs_repr_name: &str,
    rhs_repr_name: &str,
    lhs_access_map: Vec<PureExpr>,
    rhs_access_map: Vec<PureExpr>,
) -> ContractSpec {
    ContractSpec {
        domain: WorkDomainId(0),
        batch_axes,
        m_axes,
        n_axes,
        k_axes,
        lhs: ContractOperand {
            tensor: TensorId(0),
            access_map: lhs_access_map,
            use_repr: representation(lhs_repr_name).expect("valid lhs repr"),
            input_transform: None,
            exact_floor: false,
            aux_planes: vec![],
        },
        rhs: ContractOperand {
            tensor: TensorId(1),
            access_map: rhs_access_map,
            use_repr: representation(rhs_repr_name).expect("valid rhs repr"),
            input_transform: None,
            exact_floor: false,
            aux_planes: vec![],
        },
        accum_dtype: DType::F32,
        outputs: vec![(ValId(0), DType::F32)],
        epilogue: None,
        exact_floor: false,
        precision_target: Some(ObservableTarget::result(0)),
    }
}

#[test]
fn contract_2d_and_multi_axis_k_attention_output() {
    let device = sm120_mma_device_spec();
    let mut val_equiv = ValEquiv::default();
    val_equiv.layout_facts.insert(
        TensorId(0),
        LayoutProvenanceFact {
            contiguous: true,
            origin_align_bytes: 16,
            pitch_align_bytes: 16,
        },
    );
    val_equiv.layout_facts.insert(
        TensorId(1),
        LayoutProvenanceFact {
            contiguous: true,
            origin_align_bytes: 16,
            pitch_align_bytes: 16,
        },
    );

    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let precision = PrecisionContract::default_fidelity_margin();
    let exact_floors = ExactFloorSet::default();
    let provenance = DeclaredProvenance::default();

    // 1. Standard 2D [M=64, K=1024] x [N=2048, K=1024].
    let spec_2d = make_contract_spec(
        vec![],
        vec![ContractAxis {
            axis: AxisId(0),
            extent: SymExpr::Const(64),
        }],
        vec![ContractAxis {
            axis: AxisId(1),
            extent: SymExpr::Const(2048),
        }],
        vec![ContractAxis {
            axis: AxisId(2),
            extent: SymExpr::Const(1024),
        }],
        "bf16",
        "bf16",
        vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
        vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
    );
    let res_2d = propose_contract_frontier_for_device_spec(
        &ctx,
        &device,
        None,
        &ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "dense_proj_2d",
            spec: &spec_2d,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: Some(StorageId(1)),
            rhs_storage: Some(StorageId(2)),
            output: Some((StorageId(3), seismic_lang::registry::dense(seismic_lang::types::DType::F32))),
        },
    )
    .expect("2D contraction should build frontier cleanly");

    assert_eq!(res_2d.form, ContractForm::Dense2D);
    // A dense high-M projection still offers an actual split. It is
    // deliberately not required to win. Check both resource charges and
    // all productive counts, including subgroups with inactive lanes.
    let mut partitions = std::collections::BTreeSet::new();
    let mut direct_bytes = None;
    let mut split_bytes = None;
    for record in res_2d.frontier.entries() {
        let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            realization, ..
        }) = &record.alternative.payload else { continue };
        if realization.mrw_mapping.tile_m != 1 {
            continue;
        }
        let launches = record.alternative.launch_specs();
        if let Some(split) = &realization.split {
            partitions.insert(split.partitions);
            if split.partitions != 2 {
                continue;
            }
            let p_bytes = 64 * 2048 * 2 * 4;
            assert_eq!(record.internal_global_bytes, p_bytes);
            assert_eq!(record.internal_edges, [seismic_schedule::planner::DagMaterializationEdge::ordering(0, 1)]);
            assert_eq!(launches.len(), 2);
            // Two F32 partials are read once, one raw F32 result stored.
            assert_eq!(launches[1].global_bytes, p_bytes + 64 * 2048 * 4);
            split_bytes = Some(launches[0].global_bytes + launches[1].global_bytes);
        } else {
            direct_bytes = Some(launches[0].global_bytes);
        }
    }
    assert_eq!(split_bytes.unwrap(), direct_bytes.unwrap() + 2 * 64 * 2048 * 2 * 4);
    assert_eq!(partitions, (2..=1024).collect());
    assert!(res_2d.frontier.cuts.is_empty(), "{:?}", res_2d.frontier.cuts);

    let (best_2d_id, _) = res_2d
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let best_2d = res_2d.frontier.get(best_2d_id);
    assert!(
        matches!(
            best_2d.alternative.payload,
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma { .. })
        ),
        "prefill 2D BF16 on SM120 should prefer TensorCoreMma locally, got {:?}",
        best_2d.alternative.payload
    );
    assert!(
        res_2d.frontier.entries().all(|r| r.alternative.eligibility.admits(64)),
        "every proposed alternative must admit the requested shape"
    );
    assert!(
        best_2d.alternative.proof_obligations.iter().any(|ob| matches!(
            ob,
            ProofObligation::NoAlias {
                a: StorageId(3),
                b: StorageId(1),
                ..
            }
        )),
        "output vs lhs NoAlias obligation should be emitted"
    );

    // 2. Multi-axis K (`attention_output`: [M=64, Q=16, W=128] x [D=2048, Q*W]).
    let spec_attn_out = make_contract_spec(
        vec![],
        vec![ContractAxis {
            axis: AxisId(0),
            extent: SymExpr::Const(64),
        }],
        vec![ContractAxis {
            axis: AxisId(1),
            extent: SymExpr::Const(2048),
        }],
        vec![
            ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(16),
            },
            ContractAxis {
                axis: AxisId(3),
                extent: SymExpr::Const(128),
            },
        ],
        "bf16",
        "bf16",
        vec![
            PureExpr::Axis(AxisId(0)),
            PureExpr::Axis(AxisId(2)),
            PureExpr::Axis(AxisId(3)),
        ],
        vec![
            PureExpr::Axis(AxisId(1)),
            // Physical [D, Q*W] weight uses the flattened h * W + c.
            PureExpr::Binary {
                op: seismic_loop_ir::PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Binary {
                    op: seismic_loop_ir::PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Axis(AxisId(2))),
                    rhs: Box::new(PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::U32(128))),
                    dtype: DType::U32,
                }),
                rhs: Box::new(PureExpr::Axis(AxisId(3))),
                dtype: DType::U32,
            },
        ],
    );
    let res_multi_k = propose_contract_frontier_for_device_spec(
        &ctx,
        &device,
        None,
        &ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "attention_output",
            spec: &spec_attn_out,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: Some(StorageId(10)),
            rhs_storage: Some(StorageId(11)),
            output: Some((StorageId(12), seismic_lang::registry::dense(seismic_lang::types::DType::F32))),
        },
    )
    .expect("multi-axis K attention_output should build frontier");

    assert_eq!(
        res_multi_k.form,
        ContractForm::MultiAxisK {
            k_axis_count: 2,
            contiguous_k_proven: true,
        }
    );
    let (mk_id, _) = res_multi_k
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let best_mk = res_multi_k.frontier.get(mk_id);
    assert!(
        matches!(
            best_mk.alternative.payload,
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma { .. })
        ),
        "contiguous multi-axis K attention_output should admit TensorCoreMma"
    );
    assert!(
        best_mk
            .alternative
            .proof_obligations
            .iter()
            .any(|ob| matches!(ob, ProofObligation::AlignedStride { tensor: TensorId(0), .. })),
        "multi-axis K flattening must emit AlignedStride proof obligation"
    );
    assert!(
        best_mk
            .alternative
            .proof_obligations
            .iter()
            .any(|ob| matches!(ob, ProofObligation::DimEqual { .. })),
        "multi-axis K flattening must emit DimEqual proof obligation"
    );

    // Non-contiguous K layout must reject MMA & MRW and fall back to ExactSerialFallback.
    let mut non_contig_equiv = val_equiv.clone();
    non_contig_equiv.layout_facts.insert(
        TensorId(0),
        LayoutProvenanceFact {
            contiguous: false,
            origin_align_bytes: 16,
            pitch_align_bytes: 2,
        },
    );
    let non_contig_ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &non_contig_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let res_non_contig = propose_contract_frontier_for_device_spec(
        &non_contig_ctx,
        &device,
        None,
        &ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "attention_output_non_contig",
            spec: &spec_attn_out,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        },
    )
    .expect("non-contiguous multi-axis K should fall back cleanly");
    assert_eq!(
        res_non_contig.form,
        ContractForm::MultiAxisK {
            k_axis_count: 2,
            contiguous_k_proven: false,
        }
    );
    let (nc_id, _) = res_non_contig
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    assert!(matches!(
        res_non_contig.frontier.get(nc_id).alternative.payload,
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractExactSerial { .. })
    ));

    // Verify typed ExecutableAlternative carries selected planes and solved local layout directly.
    assert!(!best_mk.alternative.selected_planes.is_empty());
    assert!(best_mk.local_layout.total_smem_bytes > 0);
}

#[test]
fn contract_batched_rank3_direct_and_indirect_moe() {
    let device = sm86_mma_device_spec();
    let mut val_equiv = ValEquiv::default();
    val_equiv.layout_facts.insert(
        TensorId(0),
        LayoutProvenanceFact {
            contiguous: true,
            origin_align_bytes: 16,
            pitch_align_bytes: 16,
        },
    );
    val_equiv.layout_facts.insert(
        TensorId(1),
        LayoutProvenanceFact {
            contiguous: true,
            origin_align_bytes: 16,
            pitch_align_bytes: 16,
        },
    );
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };
    let precision = PrecisionContract::default_fidelity_margin();
    let exact_floors = ExactFloorSet::default();
    let provenance = DeclaredProvenance::default();

    // Direct batched rank-3: [M=16, G=8, K=128] x [G=8, N=256, K=128]
    let direct_spec = make_contract_spec(
        vec![ContractAxis {
            axis: AxisId(0),
            extent: SymExpr::Const(8),
        }],
        vec![ContractAxis {
            axis: AxisId(1),
            extent: SymExpr::Const(16),
        }],
        vec![ContractAxis {
            axis: AxisId(2),
            extent: SymExpr::Const(256),
        }],
        vec![ContractAxis {
            axis: AxisId(3),
            extent: SymExpr::Const(128),
        }],
        "f16",
        "f16",
        vec![
            PureExpr::Axis(AxisId(1)),
            PureExpr::Axis(AxisId(0)),
            PureExpr::Axis(AxisId(3)),
        ],
        vec![
            PureExpr::Axis(AxisId(0)),
            PureExpr::Axis(AxisId(2)),
            PureExpr::Axis(AxisId(3)),
        ],
    );

    // Indirect MoE batched rank-3: [B=8, T=4, K=2048] x [placement[blocks[b]], N=1024, K=2048]
    // The indirect expert index arrives as `PureExpr::Val(ValId(42))` in `rhs.access_map`.
    let moe_spec = make_contract_spec(
        vec![ContractAxis {
            axis: AxisId(0),
            extent: SymExpr::Const(8),
        }],
        vec![ContractAxis {
            axis: AxisId(1),
            extent: SymExpr::Const(4),
        }],
        vec![ContractAxis {
            axis: AxisId(2),
            extent: SymExpr::Const(1024),
        }],
        vec![ContractAxis {
            axis: AxisId(3),
            extent: SymExpr::Const(2048),
        }],
        "bf16",
        "bf16",
        vec![
            PureExpr::Axis(AxisId(0)),
            PureExpr::Axis(AxisId(1)),
            PureExpr::Axis(AxisId(3)),
        ],
        vec![
            PureExpr::Val(ValId(42)),
            PureExpr::Axis(AxisId(2)),
            PureExpr::Axis(AxisId(3)),
        ],
    );
    let propose = |origin: &'static str, spec: &ContractSpec| {
        propose_contract_frontier_for_device_spec(
            &ctx,
            &device,
            None,
            &ContractProviderRequest {
                guards: &[],
                contract_axes: &Default::default(),
                admit_quantized_act_i8: false,
                origin,
                spec,
                precision: &precision,
                exact_floors: &exact_floors,
                provenance: &provenance,
                range_proof: NarrowingRangeProof::default(),
                lhs_storage: Some(StorageId(1)),
                rhs_storage: Some(StorageId(2)),
                output: Some((StorageId(3), seismic_lang::registry::dense(DType::F32))),
            },
        )
        .expect("rank-3 contraction should build a frontier")
    };

    // Same useful work at different M and batch. Staged 32x32 tiles issue
    // eight times as many operations on the short rows. A tail in every
    // axis still executes all fragments of the final tile.
    for (batch, rows, cols, k, issued) in [
        (2, 128, 256, 512, 67_108_864.0),
        (64, 4, 256, 512, 536_870_912.0),
        (2, 127, 255, 504, 67_108_864.0),
    ] {
        let mut shape = direct_spec.clone();
        shape.batch_axes[0].extent = SymExpr::Const(batch);
        shape.m_axes[0].extent = SymExpr::Const(rows);
        shape.n_axes[0].extent = SymExpr::Const(cols);
        shape.k_axes[0].extent = SymExpr::Const(k);
        let result = propose("batched_issue", &shape);
        let mut checked = false;
        for (_, candidate) in result.frontier.iter() {
            let alt = &candidate.alternative;
            if let TypedOpExecutionPayload::ContractMap(
                ContractMapPayload::ContractTensorCoreMma { tile_m: 32, tile_n: 32, .. },
            ) = &alt.payload {
                assert_eq!(alt.physical_spec.total_flops(), issued);
                // Two 32x512 half inputs, each staged once and read by
                // two subgroups. No shared output traffic on a direct F32 store.
                let tiles = alt.physical_spec.estimated_grid.into_iter().product::<u64>();
                assert_eq!(
                    alt.physical_spec.workgroup_traffic,
                    Some(seismic_schedule::planner::WorkgroupTraffic::Launch {
                        read_bytes: tiles * 131_072,
                        write_bytes: tiles * 65_536,
                    })
                );
                checked = true;
            }
        }
        assert!(checked, "expected a staged 32x32 tile for {batch}x{rows}x{cols}x{k}");
    }
    // Pricing can select the flat serial schedule or a tiled implementation.
    // Verify the coverage and expert lookup of every admitted implementation.
    for (origin, spec, form, rows, cols, k, a_group_axis, expert) in [
        (
            "direct_batched",
            &direct_spec,
            ContractForm::BatchedDirect { batch_rank: 1 },
            16_u64,
            256_u64,
            128_u64,
            1,
            None,
        ),
        (
            "routed_experts_moe",
            &moe_spec,
            ContractForm::BatchedIndirectMoe {
                batch_rank: 1,
                indirect_operand_is_rhs: true,
            },
            4,
            1024,
            2048,
            0,
            Some(PureExpr::Val(ValId(42))),
        ),
    ] {
        assert_eq!(classify_contract_form(spec, &val_equiv), form);
        let result = propose(origin, spec);
        assert_eq!(result.form, form);
        let outputs = 8 * rows * cols;
        let constant = |x: u64| SymExpr::Const(i64::try_from(x).unwrap());
        let mut saw_serial = false;
        let mut saw_tiled = false;
        for (_, candidate) in result.frontier.iter() {
            let alt = &candidate.alternative;
            let physical = &alt.physical_spec;
            if !physical.uses_matrix_unit() {
                assert_eq!(physical.total_flops(), (2 * outputs * k) as f64);
            }
            assert!(
                alt.bind_requirements
                    .iter()
                    .any(|r| matches!(r.requirement, BindRequirement::AlignedStride { .. })),
                "{origin} selected plane plans must emit AlignedStride bind requirements"
            );
            let TypedOpExecutionPayload::ContractMap(payload) = &alt.payload else {
                panic!("expected a contraction for {origin}");
            };
            let (map, symbolic, tile_m, tile_n, split) = match payload {
                ContractMapPayload::ContractExactSerial {
                    form: actual,
                    block_threads,
                } => {
                    // One linear lane per output. Both fixtures divide evenly.
                    saw_serial = true;
                    assert_eq!(*actual, form);
                    assert_eq!(physical.block_threads, *block_threads);
                    let [x, y, z] = physical.estimated_grid;
                    assert_eq!([y, z], [1, 1]);
                    assert_eq!(x * u64::from(*block_threads), outputs);
                    // A routed weight may be shared by all groups. Only one
                    // expert is compulsory, but every lane requests both rows.
                    let weight_groups = if expert.is_some() { 1 } else { 8 };
                    let first = (8 * rows + weight_groups * cols) * k * 2;
                    assert_eq!(physical.global_bytes, first + outputs * 4);
                    assert_eq!(physical.repeated_read_bytes, outputs * k * 4 - first);
                    continue;
                }
                ContractMapPayload::ContractTensorCoreMma {
                    form: actual,
                    realization,
                    ..
                } => {
                    assert_eq!(*actual, form);
                    let tile = &realization.tile_pipeline;
                    let issued_rows = rows.next_multiple_of(u64::from(tile.tile_m));
                    assert_eq!(physical.total_flops(), (2 * 8 * issued_rows * cols * k) as f64);
                    (
                        &realization.contract_map,
                        &realization.symbolic_grid,
                        tile.tile_m,
                        tile.tile_n,
                        None,
                    )
                }
                ContractMapPayload::ContractMultiRowWarp {
                    form: actual,
                    realization,
                    ..
                } => {
                    assert_eq!(*actual, form);
                    let tile = &realization.mrw_mapping;
                    tile.validate([physical.block_threads, 1, 1]).unwrap();
                    (
                        &realization.contract_map,
                        &realization.symbolic_grid,
                        tile.tile_m,
                        tile.tile_n,
                        realization.split.as_ref(),
                    )
                }
                other => panic!("expected a contraction for {origin}, got {other:?}"),
            };
            saw_tiled = true;
            // Each output has the unique tile (n / tile_n, m / tile_m, group).
            // A split adds one partial per K slice, then merges exactly once.
            let grid = [
                cols.div_ceil(u64::from(tile_n)),
                rows.div_ceil(u64::from(tile_m)),
                8,
            ];
            assert_eq!(
                symbolic.each_ref().map(SymExpr::simplify),
                grid.map(constant)
            );
            if let Some(split) = split {
                assert!(split.partitions > 1);
                assert_eq!(candidate.launch_scratch.len(), 2);
                for launch in &candidate.launch_scratch {
                    assert_eq!(launch.local_temps, alt.local_temps);
                    assert_eq!(launch.layout, candidate.local_layout);
                    assert_eq!(launch.derived_fences, candidate.derived_fences);
                }
                let partial = [grid[0], grid[1], 8 * u64::from(split.partitions)];
                assert_eq!(
                    split.partial_grid.each_ref().map(SymExpr::simplify),
                    partial.map(constant)
                );
                let launches = alt.launch_specs();
                assert_eq!(launches.len(), 2);
                assert_eq!(launches[0].estimated_grid, partial);
                assert_eq!(launches[1].estimated_grid, grid);
            } else {
                assert_eq!(physical.estimated_grid, grid);
            }
            assert_eq!(map.logical_m.simplify(), constant(rows));
            assert_eq!(map.logical_n.simplify(), constant(cols));
            assert_eq!(map.logical_k.simplify(), constant(k));
            assert_eq!((map.a_tensor, map.b_tensor), (TensorId(0), TensorId(1)));
            let layout = map
                .batched_rank3
                .as_ref()
                .expect("rank-3 tiled address map");
            assert_eq!(layout.batch_axis, AxisId(0));
            assert_eq!(layout.a_group_axis, a_group_axis);
            assert_eq!(layout.b_group_axis, 0);
            assert_eq!(layout.b_group_expr, expert, "{origin} expert selector");
            assert_eq!(map.b_physical_n_axis, Some(1));
            // There is no terminal epilogue. The accumulator is [M, G, N].
            assert_eq!(layout.c_group_axis, 1);
        }
        assert!(saw_serial, "{origin} must retain an exact serial proposal");
        assert!(saw_tiled, "{origin} must expose a tiled rank-3 proposal");
    }
}

#[test]
fn apple8_bf16_vs_f16_narrowing_admission_separates_capability_range_and_speed() {
    let apple8 = metal_apple8_backend();
    let device = apple8_mma_device_spec();
    let val_equiv = ValEquiv::default();
    let precision = PrecisionContract::default_fidelity_margin();
    let exact_floors = ExactFloorSet::default();
    let provenance = DeclaredProvenance::default();

    // Weight fits F16, but activation range is NOT proven!
    let weight_only_proof = NarrowingRangeProof {
        weight_fits_f16: true,
        activation_range_proven: false,
    };

    // Case 1: BF16 activations on Apple8 with weight_fits_f16=true, activation_range_proven=false
    // -> hardware_capable=true for F16, range_proof_required=true, numerically_admissible=false!
    // -> bf16_report.hardware_capable=false (Apple8 lacks BF16 MMA).
    let f16_report = evaluate_narrowing_admission_with_floors(
        DType::BF16,
        NarrowingTarget::F16,
        &precision,
        &exact_floors,
        false,
        None,
        &provenance,
        true,
        weight_only_proof.activation_range_proven,
        Some(2.0_f32),
    );
    let bf16_report = evaluate_narrowing_admission_with_floors(
        DType::BF16,
        NarrowingTarget::Bf16,
        &precision,
        &exact_floors,
        false,
        None,
        &provenance,
        false,
        true,
        Some(2.0_f32),
    );
    let _ = apple8;
    assert!(f16_report.hardware_capable);
    assert!(f16_report.range_proof_required);
    assert!(
        !f16_report.numerically_admissible,
        "BF16 -> F16 must be rejected when only weight_fits_f16 is proven without activation_range_proven"
    );
    assert!(f16_report.relative_speed_ratio.is_some());
    assert!(!bf16_report.hardware_capable);

    // End-to-end provider check: BF16 contraction on Apple8 without activation range proof
    // MUST reject TensorCoreMma and NOT silently narrow BF16 -> F16!
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let bf16_spec = make_contract_spec(
        vec![],
        vec![ContractAxis {
            axis: AxisId(0),
            extent: SymExpr::Const(64),
        }],
        vec![ContractAxis {
            axis: AxisId(1),
            extent: SymExpr::Const(1024),
        }],
        vec![ContractAxis {
            axis: AxisId(2),
            extent: SymExpr::Const(1024),
        }],
        "bf16",
        "f16",
        vec![],
        vec![],
    );
    let bf16_res = propose_contract_frontier_for_device_spec(
        &ctx,
        &device,
        None,
        &ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "apple8_bf16_no_act_range",
            spec: &bf16_spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: weight_only_proof,
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        },
    )
    .expect("BF16 on Apple8 should still build frontier via MRW/fallback");
    assert!(
        bf16_res.frontier.entries().all(|e| !matches!(
            e.alternative.payload,
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma { .. })
        )),
        "TensorCoreMma must be rejected for BF16 on Apple8 without activation range proof"
    );
    assert!(
        bf16_res
            .frontier
            .rejected_reasons
            .iter()
            .any(|r| r.contains("TensorCoreMma rejected")),
        "rejection reason for TensorCoreMma must be recorded"
    );

    // Case 2: F16 activations on Apple8 with the EXACT SAME weight_only_proof
    // -> admitted for F16 MMA and emits DecodedWeightFitsF16 obligation!
    let f16_report = evaluate_narrowing_admission_with_floors(
        DType::F16,
        NarrowingTarget::F16,
        &precision,
        &exact_floors,
        false,
        None,
        &provenance,
        true,
        true,
        Some(2.0_f32),
    );
    assert!(f16_report.hardware_capable);
    assert!(!f16_report.range_proof_required);
    assert!(
        f16_report.numerically_admissible,
        "F16 -> F16 must be admitted when weight_fits_f16 is proven"
    );

    let f16_spec = make_contract_spec(
        vec![],
        vec![ContractAxis {
            axis: AxisId(0),
            extent: SymExpr::Const(64),
        }],
        vec![ContractAxis {
            axis: AxisId(1),
            extent: SymExpr::Const(1024),
        }],
        vec![ContractAxis {
            axis: AxisId(2),
            extent: SymExpr::Const(1024),
        }],
        "f16",
        "f16",
        vec![],
        vec![],
    );
    let f16_res = propose_contract_frontier_for_device_spec(
        &ctx,
        &device,
        None,
        &ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "apple8_f16_admitted",
            spec: &f16_spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: weight_only_proof,
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        },
    )
    .expect("F16 on Apple8 should admit TensorCoreMma");
    let (f16_id, _) = f16_res
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let best_f16 = f16_res.frontier.get(f16_id);
    assert!(matches!(
        best_f16.alternative.payload,
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
            mma_target: NarrowingTarget::F16,
            ..
        })
    ));
    assert!(
        best_f16.alternative.proof_obligations.iter().any(|ob| matches!(
            ob,
            ProofObligation::DecodedWeightFitsF16 {
                tensor: TensorId(1),
                ..
            }
        )),
        "admitted F16 MMA must emit DecodedWeightFitsF16 proof obligation"
    );
}

#[test]
fn dense_output_1_3d_scatter_uses_multithread_cta_and_grid_legalization() {
    let device = common::apple8_device_spec();
    let preferred_subgroup_width = 32u32;
    let val_equiv = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };

    let scatter_op = ScheduledIndexedAccess {
        origin: SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(1),
        },
        domain: WorkDomainId(0),
        memory_effect: MemoryEffect::ReleaseWrite,
        exact_required: false,
        is_scatter: true,
        region: RegionId(0),
        stmt_ids: vec![StmtId(1)],
        input_tensors: vec![TensorId(0), TensorId(1)],
        output_tensors: vec![TensorId(2)],
        collision_law: IndexedAccessCollisionLaw::ScatterReduce {
            op: ScatterMonoidOp::Add,
            index_certified_unique: false,
        },
        iter_domain: None,
        guards: vec![],
    };

    let extract_movement = |entry: &FrontierAlternative| match &entry.alternative.payload {
        TypedOpExecutionPayload::ContractMap(
            ContractMapPayload::Map {
                block_threads,
                grid_strided,
                ..
            }
            | ContractMapPayload::IndexedAccess {
                block_threads,
                grid_strided,
                ..
            },
        ) => (entry.alternative.physical_spec.estimated_grid, *block_threads, *grid_strided),
        other => panic!("expected movement payload, got {other:?}"),
    };

    // dense_output#1 3D residual scatter: [O=5, SN=3, H=37] (555 total elements).
    let extents = [SymExpr::Const(5), SymExpr::Const(3), SymExpr::Const(37)];
    let scatter_view = PhysicalView {
        storage: StorageId(12),
        repr: representation("f32").unwrap(),
        decoded_dtype: DType::F32,
        extents: extents.to_vec(),
        strides: vec![SymExpr::Const(3 * 37), SymExpr::Const(37), SymExpr::Const(1)],
        byte_offset: SymExpr::Const(0),
        generation: 0,
        access: StorageAccess::DeviceReadWrite,
        slab: None,
    };
    let res = propose_indexed_access_frontier_for_device_spec(
        &ctx,
        &device,
        &scatter_op,
        &MovementProviderRequest {
            contract_axes: &Default::default(),
            origin: "dense_output#1",
            primary_view: (Some(TensorId(2)), &scatter_view),
            reads: &[MovementRead::Tensor(StorageId(10), DType::F32), MovementRead::Tensor(StorageId(11), DType::F32)],
            output_storages: &[StorageId(12)],
            staging_tile_elems: None,
        },
    )
    .expect("dense_output#1 3D scatter should build frontier");
    let (res_id, _) = res.frontier.select_with_continuation_cost(|_| 0.0).unwrap();
    let best_res = res.frontier.get(res_id);
    let (res_grid, res_block_threads, _) = extract_movement(best_res);

    // Must NEVER emit 1-element CTAs!
    assert!(
        res_block_threads >= preferred_subgroup_width,
        "block_threads ({}) must be >= subgroup width ({})",
        res_block_threads,
        preferred_subgroup_width
    );
    assert!(
        res_grid[0] <= 5,
        "555 elements with multi-thread CTA must launch <= 5 CTAs, got {:?}",
        res_grid
    );
    assert!(
        best_res
            .alternative
            .proof_obligations
            .iter()
            .any(|ob| matches!(ob, ProofObligation::NoAlias { a: StorageId(12), b: StorageId(10), .. })),
        "NoAlias obligation must be emitted for scatter output vs input"
    );
    // Vectorization changes instructions and grid geometry, not the number of
    // elements read and written. Only the vector candidate needs pitch alignment.
    let mut vectorized_scatter = false;
    for entry in res.frontier.entries() {
        // Index, contribution, destination read and destination write.
        assert_eq!(entry.alternative.physical_spec.global_bytes, 555 * 4 * 4);
        assert!(entry.local_cost_ns.is_infinite(), "scatter needs a checked iteration law");
        if matches!(
            entry.alternative.payload,
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::IndexedAccess {
                vectorized: true, ..
            })
        ) {
            vectorized_scatter = true;
            assert!(entry.alternative.proof_obligations.iter().any(|ob| {
                matches!(ob, ProofObligation::AlignedStride { .. })
            }));
        }
    }
    assert!(vectorized_scatter, "vectorized scatter must remain eligible");

    // Huge 113.4M element scatter on Vulkan (max_grid_dim = 65535) must legalize grid
    // with grid-strided looping instead of launching 113.4M 1-element CTAs.
    let vk_device = common::rdna3_device_spec();
    let vk_ctx = ProviderPlanContext {
        device: &vk_device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let huge_extents = [
        SymExpr::Const(2048),
        SymExpr::Const(18),
        SymExpr::Const(3072),
    ];
    let huge_view = PhysicalView {
        storage: StorageId(12),
        repr: representation("f32").unwrap(),
        decoded_dtype: DType::F32,
        extents: huge_extents.to_vec(),
        strides: vec![
            SymExpr::Const(18 * 3072),
            SymExpr::Const(3072),
            SymExpr::Const(1),
        ],
        byte_offset: SymExpr::Const(0),
        generation: 0,
        access: StorageAccess::DeviceReadWrite,
        slab: None,
    };
    let huge_res = propose_indexed_access_frontier_for_device_spec(
        &vk_ctx,
        &vk_device,
        &scatter_op,
        &MovementProviderRequest {
            contract_axes: &Default::default(),
            origin: "dense_output#1_huge",
            primary_view: (Some(TensorId(2)), &huge_view),
            reads: &[MovementRead::Tensor(StorageId(10), DType::F32)],
            output_storages: &[StorageId(12)],
            staging_tile_elems: None,
        },
    )
    .expect("huge 3D scatter on Vulkan should legalize grid");
    let (huge_id, _) = huge_res
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let (huge_grid, huge_block_threads, huge_grid_strided) =
        extract_movement(huge_res.frontier.get(huge_id));
    assert!(huge_block_threads >= 64);
    assert!(
        huge_grid[0] <= 65535,
        "Vulkan grid.x must be legalized <= 65535, got {}",
        huge_grid[0]
    );
    assert!(
        huge_grid_strided,
        "113.4M elements exceeding 65535 CTAs on Vulkan must enable grid-stride looping"
    );

    // Pointwise Map sanity check.
    let map_op = ScheduledMap {
        origin: SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(2),
        },
        domain: WorkDomainId(0),
        memory_effect: MemoryEffect::ReleaseWrite,
        exact_required: false,
        region: RegionId(0),
        stmt_ids: vec![StmtId(2)],
        input_tensors: vec![TensorId(0)],
        output_tensors: vec![TensorId(1)],
        guards: vec![],
    };
    let map_view = PhysicalView {
        storage: StorageId(2),
        repr: representation("bf16").unwrap(),
        decoded_dtype: DType::BF16,
        extents: vec![SymExpr::Const(128), SymExpr::Const(4096)],
        strides: vec![SymExpr::Const(4096), SymExpr::Const(1)],
        byte_offset: SymExpr::Const(0),
        generation: 0,
        access: StorageAccess::DeviceReadWrite,
        slab: None,
    };
    let map_res = propose_map_frontier_for_device_spec(
        &ctx,
        &device,
        &map_op,
        &MovementProviderRequest {
            contract_axes: &Default::default(),
            origin: "silu_mul_map",
            primary_view: (Some(TensorId(1)), &map_view),
            reads: &[MovementRead::Tensor(StorageId(1), DType::F32)],
            output_storages: &[StorageId(2)],
            staging_tile_elems: None,
        },
    )
    .expect("pointwise Map should build frontier cleanly");
    let (map_id, _) = map_res
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let best_map = map_res.frontier.get(map_id);
    let (_, map_block_threads, _) = extract_movement(best_map);
    assert!(map_block_threads >= preferred_subgroup_width);
    assert!(matches!(
        best_map.alternative.payload,
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map { .. })
    ));
    assert!(!best_map.alternative.selected_planes.is_empty());
}

#[test]
fn solve_launch_local_layout_smem_and_fence_derivation_in_mma_contract() {
    let device = sm120_mma_device_spec();
    let val_equiv = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let precision = PrecisionContract::default_fidelity_margin();
    let exact_floors = ExactFloorSet::default();
    let provenance = DeclaredProvenance::default();

    let spec = make_contract_spec(
        vec![],
        vec![ContractAxis {
            axis: AxisId(0),
            extent: SymExpr::Const(128),
        }],
        vec![ContractAxis {
            axis: AxisId(1),
            extent: SymExpr::Const(2048),
        }],
        vec![ContractAxis {
            axis: AxisId(2),
            extent: SymExpr::Const(2048),
        }],
        "bf16",
        "bf16",
        vec![],
        vec![],
    );

    let res = propose_contract_frontier_for_device_spec(
        &ctx,
        &device,
        None,
        &ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "mma_smem_fence_test",
            spec: &spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        },
    )
    .expect("MMA contraction should solve SMEM and fences via solve_launch_local_layout");

    let (res_id, _) = res.frontier.select_with_continuation_cost(|_| 0.0).unwrap();
    let best = res.frontier.get(res_id);
    assert!(matches!(
        best.alternative.payload,
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma { .. })
    ));
    // The stage count is a search decision. Check every offered geometry
    // against its live sets: A and B coexist, then C reuses their arena.
    for candidate in res.frontier.entries() {
        let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
            realization, ..
        }) = &candidate.alternative.payload else {
            continue;
        };
        let tile = &realization.tile_pipeline;
        let layout = &candidate.local_layout;
        assert_eq!(layout.allocations.len(), 3);
        for alloc in &layout.allocations {
            assert_eq!(alloc.align_bytes, 16);
            assert_eq!(alloc.byte_offset % 16, 0);
            assert!(alloc.byte_offset + alloc.byte_len <= layout.total_smem_bytes);
        }
        let a = layout.allocation("mma_stage_a").unwrap();
        let b = layout.allocation("mma_stage_b").unwrap();
        let c = layout.allocation("mma_epilogue_c").unwrap();
        let row_bytes = u32::from(tile.stage_count) * tile.tile_k * 2;
        assert_eq!(a.byte_len, tile.tile_m * row_bytes);
        assert_eq!(b.byte_len, tile.tile_n * row_bytes);
        assert_eq!(c.byte_len, tile.tile_m * tile.tile_n * 4);
        assert!(
            a.byte_offset + a.byte_len <= b.byte_offset
                || b.byte_offset + b.byte_len <= a.byte_offset
        );
        assert_eq!(c.byte_offset, 0);
        assert_eq!(layout.total_smem_bytes, (a.byte_len + b.byte_len).max(c.byte_len));
        assert_eq!(layout.total_smem_bytes, candidate.alternative.physical_spec.smem_bytes);
        assert!(
            candidate.derived_fences.iter().any(|f| f.scope == DerivedFenceScope::Threadgroup
                && f.after_phase == 1
                && f.before_phase == 2),
            "missing cross-warp fence before reusing the operand arena: {:?}",
            candidate.derived_fences
        );
    }

    // Exact mode must emit only ExactSerialFallback with 0 SMEM and 0 fences.
    let exact_ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: true,
    };
    let exact_res = propose_contract_frontier_for_device_spec(
        &exact_ctx,
        &device,
        None,
        &ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "exact_zero_smem_test",
            spec: &spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        },
    )
    .expect("exact mode contraction should build frontier via ExactSerialFallback");
    let (exact_id, _) = exact_res
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let best_exact = exact_res.frontier.get(exact_id);
    assert!(matches!(
        best_exact.alternative.payload,
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractExactSerial { .. })
    ));
    assert_eq!(best_exact.local_layout.total_smem_bytes, 0);
    assert!(best_exact.derived_fences.is_empty());
}

#[test]
fn astra_mnzexg_frontier_preserves_higher_local_cost_layout_for_global_continuation_opt() {
    let make_alt = |label, layout, local_cost_ns, dram_bytes| {
        make_synthetic_frontier_alt(
            label,
            Vec::new(),
            vec![BoundaryTensorLayout {
                port_name: "out".to_string(),
                placement: OutputPlacement::GlobalDram,
                layout,
                repr: representation("f16"),
                align_bytes: 16,
            }],
            AliasLifetimeContract::default(),
            ResourceVector {
                launch_count: 1,
                peak_regs_per_thread: 32,
                alu_ops: 1_000,
                dram_bytes,
                ..Default::default()
            },
            local_cost_ns,
        )
    };

    // Astra mnzexg canonical example:
    // - Alternative A: local cost 1 + layout L1 (requires conversion cost 8 for downstream op -> total 9)
    // - Alternative B: local cost 2 + layout L2 (requires conversion cost 0 for downstream op -> total 2)
    // - Alternative C: local cost 5 + layout L1 with twice the DRAM demand of A.
    let layout_l1 = OutputLayoutOrder::ColMajorContiguous;
    let layout_l2 = OutputLayoutOrder::RowMajorContiguous;
    let alt_a = make_alt("alt_a_l1", layout_l1, 1.0, 4096);
    let alt_b = make_alt("alt_b_l2", layout_l2, 2.0, 4096);
    let alt_c_dominated = make_alt("alt_c_l1_dominated", layout_l1, 5.0, 8192);

    let frontier =
        FeasibleFrontier::from_candidates(vec![alt_a, alt_b, alt_c_dominated], Vec::new())
            .expect("frontier must build cleanly");

    // An independent 6 ns path hides C's extra demand and cost.
    // Both L1 assignments can participate in a global minimum.
    assert_eq!(frontier.pruned_dominated_count, 0);
    assert_eq!(frontier.len(), 3);
    assert!(frontier
        .entries()
        .any(|e| e.alternative.diagnostic_label == "alt_a_l1"));
    assert!(frontier
        .entries()
        .any(|e| e.alternative.diagnostic_label == "alt_b_l2"));

    // Global continuation-aware selection combining local cost + downstream conversion cost:
    // A: 1 + 8 = 9, B: 2 + 0 = 2 => B MUST win!
    let (global_winner_id, total_cost) = frontier
        .select_with_continuation_cost(|entry| match entry.continuation.primary_output().unwrap().layout {
            OutputLayoutOrder::ColMajorContiguous => 8.0,
            OutputLayoutOrder::RowMajorContiguous => 0.0,
            _ => 100.0,
        })
        .expect("global selection must pick a winner");
    assert_eq!(
        frontier.get(global_winner_id).alternative.diagnostic_label,
        "alt_b_l2"
    );
    assert!((total_cost - 2.0).abs() < 1e-9);
}

#[test]
fn dynamic_symbolic_extents_never_use_placeholder_estimates_for_eligibility_or_grid_stride() {
    let device = sm120_mma_device_spec();
    let val_equiv = ValEquiv::default();
    // Decode context (`is_prefill = false`), but `M` is dynamically unbounded (`Param(ValId(0))`).
    let decode_ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };
    let precision = PrecisionContract::default_fidelity_margin();
    let exact_floors = ExactFloorSet::default();
    let provenance = DeclaredProvenance::default();

    let dyn_spec = make_contract_spec(
        vec![],
        vec![ContractAxis {
            axis: AxisId(0),
            extent: SymExpr::Param(ValId(0)),
        }],
        vec![ContractAxis {
            axis: AxisId(1),
            extent: SymExpr::Const(1024),
        }],
        vec![ContractAxis {
            axis: AxisId(2),
            extent: SymExpr::Const(1024),
        }],
        "bf16",
        "bf16",
        vec![],
        vec![],
    );

    let res = propose_contract_frontier_for_device_spec(
        &decode_ctx,
        &device,
        None,
        &ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "dyn_m_contract",
            spec: &dyn_spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        },
    )
    .expect("dynamic M contraction must build frontier");

    // Placeholder `est_m = 1` must NOT eliminate TensorCoreMma (`min_extent: 16`) when M is unbounded!
    assert!(
        res.frontier.entries().any(|e| matches!(
            e.alternative.payload,
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma { .. })
        )),
        "unbounded dynamic M must retain TensorCoreMma in frontier even when nominal decode est_m = 1"
    );
    assert!(
        res.frontier.entries().any(|e| matches!(
            e.alternative.payload,
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp { .. })
        )),
        "unbounded dynamic M must retain MultiRowWarp in frontier"
    );

    // Dynamic unbounded movement extent must NEVER prove `grid_strided = false` from placeholder 256!
    let map_op = ScheduledMap {
        origin: SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(99),
        },
        domain: WorkDomainId(0),
        memory_effect: MemoryEffect::ReleaseWrite,
        exact_required: false,
        region: RegionId(0),
        stmt_ids: vec![StmtId(99)],
        input_tensors: vec![TensorId(0)],
        output_tensors: vec![TensorId(1)],
        guards: vec![],
    };
    let dyn_view = PhysicalView {
        storage: StorageId(2),
        repr: representation("f32").unwrap(),
        decoded_dtype: DType::F32,
        extents: vec![SymExpr::Param(ValId(7))],
        strides: vec![SymExpr::Const(1)],
        byte_offset: SymExpr::Const(0),
        generation: 0,
        access: StorageAccess::DeviceReadWrite,
        slab: None,
    };
    let map_res = propose_map_frontier_for_device_spec(
        &decode_ctx,
        &device,
        &map_op,
        &MovementProviderRequest {
            contract_axes: &Default::default(),
            origin: "dyn_unbounded_map",
            primary_view: (Some(TensorId(1)), &dyn_view),
            reads: &[MovementRead::Tensor(StorageId(1), DType::F32)],
            output_storages: &[StorageId(2)],
            staging_tile_elems: None,
        },
    )
    .expect("dynamic unbounded map must build frontier");
    for entry in map_res.frontier.entries() {
        if let TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
            grid_strided, ..
        }) = entry.alternative.payload
        {
            assert!(
                grid_strided,
                "unbounded dynamic extent must conservatively enable grid_strided=true"
            );
        }
    }
}

fn make_synthetic_frontier_alt(
    label: &'static str,
    inputs: Vec<BoundaryTensorLayout>,
    escaping_outputs: Vec<BoundaryTensorLayout>,
    alias_lifetime: AliasLifetimeContract,
    resources: ResourceVector,
    local_cost_ns: f64,
) -> FrontierAlternative {
    use seismic_schedule::planner::{CandidateEligibility, PhysicalCandidateSpec, WorkgroupTraffic};
    use seismic_schedule::scratch::LaunchLocalSmemLayout;

    let eligibility = CandidateEligibility {
        max_extent: Some(1),
        ..CandidateEligibility::generic()
    };
    let physical_spec = PhysicalCandidateSpec {
        id: label.to_string(),
        block_threads: 128,
        subgroup_width: 32,
        estimated_grid: [64, 1, 1],
        smem_bytes: resources.smem_bytes as u32,
        regs_per_thread: resources.peak_regs_per_thread,
        union_tax_extra_regs: 0,
        compute: {
            let mut c = seismic_schedule::planner::ComputeDemand::vector_fp32(resources.alu_ops as f64);
            if resources.mma_ops > 0 {
                c.add_matrix(
                    seismic_schedule::planner::MatrixInstruction::default_mode(0),
                    resources.mma_ops as f64,
                );
            }
            c
        },
        link_us: 0.0,
        global_bytes: resources.dram_bytes,
        l2_bytes: resources.l2_bytes,
        repeated_read_bytes: 0,
        instruction_demand: Default::default(),
        // Each synthetic CTA stages its entire scratch allocation once.
        workgroup_traffic: Some(WorkgroupTraffic::StagedPerCta(resources.smem_bytes)),
        dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(0),
        launch_count: resources.launch_count.max(1),
    };
    let continuation = ContinuationSignature {
        inputs,
        escaping_outputs,
        alias_lifetime,
        eligibility: eligibility.clone(),
    };
    FrontierAlternative {
        launch_scratch: Vec::new(),
        alternative: ExecutableAlternative {
            payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                vectorized: true,
                elems_per_thread: 4,
                block_threads: 128,
                grid_strided: false,
            }),
            diagnostic_label: label,
            phases: vec![ExecutionPhaseSpec::single_launch(0, label)],
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            eligibility,
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            physical_spec,
        },
        local_layout: LaunchLocalSmemLayout {
            allocations: Vec::new(),
            total_smem_bytes: resources.smem_bytes as u32,
        },
        derived_fences: Vec::new(),
        continuation,
        effects: EffectBarrierContract {
            max_fence_scope: None,
            preserves_exact_order: false,
            has_external_sync: false,
        },
        internal_edges: Vec::new(),
        internal_global_bytes: 0,
        resources,
        local_cost_ns,
    }
}

#[test]
fn point_pricing_cannot_prune_across_shapes_or_occupancy() {
    use seismic_schedule::planner::CandidateEligibility;

    let make = |label, ns| {
        make_synthetic_frontier_alt(
            label,
            Vec::new(),
            Vec::new(),
            AliasLifetimeContract::default(),
            ResourceVector {
                launch_count: 1,
                peak_regs_per_thread: 32,
                ..Default::default()
            },
            ns,
        )
    };
    let a = make("prefill", 10.0);
    let b = make("decode", 11.0);
    let survivors = |a, b| FeasibleFrontier::from_candidates(vec![a, b], Vec::new()).unwrap();
    let duplicate = survivors(a.clone(), a.clone());
    assert_eq!(duplicate.len(), 1);
    assert_eq!(duplicate.pruned_dominated_count, 1);
    let mut changed = a.clone();
    changed.internal_global_bytes = 4;
    assert_eq!(survivors(a.clone(), changed).len(), 2);
    assert_eq!(survivors(a.clone(), b.clone()).len(), 2);

    for max_extent in [None, Some(128)] {
        // At M=128 prefill wins. Neither price says which wins at M=1.
        let domain = CandidateEligibility {
            max_extent,
            ..CandidateEligibility::generic()
        };
        let mut pair = [a.clone(), b.clone()];
        for record in &mut pair {
            record.alternative.eligibility = domain.clone();
            record.continuation.eligibility = domain.clone();
        }
        let [prefill, decode] = pair;
        assert_eq!(survivors(prefill, decode).len(), 2);
    }

    // The same capped launch grid can hide more visits in the cheaper
    // proposal. With one barrier each, two visits reverse a one-visit lead.
    let mut repeated = a.clone();
    let mut once = b.clone();
    repeated.alternative.physical_spec.dynamic_barriers_per_cta = seismic_schedule::planner::EventDemand::Exact(1);
    once.alternative.physical_spec.dynamic_barriers_per_cta = seismic_schedule::planner::EventDemand::Exact(1);
    let TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map { grid_strided, .. }) =
        &mut repeated.alternative.payload else { unreachable!() };
    *grid_strided = true;
    assert_eq!(survivors(repeated, once).len(), 2);

    let mut narrow = b;
    narrow.alternative.physical_spec.estimated_grid = [1; 3];
    assert_eq!(survivors(a, narrow).len(), 2);
}

#[test]
fn astra_m3y3rj_reverse_arena_insertion_invariance() {
    let out_row = vec![BoundaryTensorLayout::global_row_major(
        "out",
        representation("f16"),
        16,
    )];
    let base_res = ResourceVector {
        dram_bytes: 4096,
        l2_bytes: 1024,
        smem_bytes: 2048,
        alu_ops: 500,
        mma_ops: 0,
        peak_regs_per_thread: 32,
        launch_count: 1,
    };

    // Distinct tied assignments survive in canonical replay order.
    let alt_a = make_synthetic_frontier_alt(
        "alpha_tied",
        Vec::new(),
        out_row.clone(),
        AliasLifetimeContract::default(),
        base_res,
        5.0,
    );
    let alt_b = make_synthetic_frontier_alt(
        "beta_tied",
        Vec::new(),
        out_row,
        AliasLifetimeContract::default(),
        base_res,
        5.0,
    );
    let alt_c = make_synthetic_frontier_alt(
        "gamma_col_major",
        Vec::new(),
        vec![BoundaryTensorLayout {
            port_name: "out".to_string(),
            placement: OutputPlacement::GlobalDram,
            layout: OutputLayoutOrder::ColMajorContiguous,
            repr: representation("f16"),
            align_bytes: 16,
        }],
        AliasLifetimeContract::default(),
        base_res,
        5.0,
    );

    let fwd = FeasibleFrontier::from_candidates(
        vec![alt_a.clone(), alt_b.clone(), alt_c.clone()],
        Vec::new(),
    )
    .expect("forward frontier");
    let rev = FeasibleFrontier::from_candidates(vec![alt_c, alt_b, alt_a], Vec::new())
        .expect("reverse frontier");

    let fwd_labels: Vec<&str> = fwd
        .entries()
        .map(|e| e.alternative.diagnostic_label)
        .collect();
    let rev_labels: Vec<&str> = rev
        .entries()
        .map(|e| e.alternative.diagnostic_label)
        .collect();

    assert_eq!(
        fwd_labels, rev_labels,
        "surviving frontier set and canonical order must be 100% invariant to reverse arena insertion"
    );
    assert_eq!(fwd_labels, vec!["alpha_tied", "beta_tied", "gamma_col_major"]);
    assert_eq!(fwd.pruned_dominated_count, 0);
    assert_eq!(rev.pruned_dominated_count, 0);
}

#[test]
fn astra_m3y3rj_predecessor_conversion_preservation() {
    let same_out = vec![BoundaryTensorLayout::global_row_major(
        "out",
        representation("f16"),
        16,
    )];
    let base_res = ResourceVector {
        dram_bytes: 4096,
        l2_bytes: 0,
        smem_bytes: 0,
        alu_ops: 1000,
        mma_ops: 0,
        peak_regs_per_thread: 32,
        launch_count: 1,
    };

    // Identical escaping output!
    // A has local cost 1.0 but requires incoming repack layout InL1 (Tiled -> predecessor cost 8.0, total 9.0).
    // B has local cost 2.0 and consumes existing layout InL2 (RowMajor -> predecessor cost 0.0, total 2.0).
    let in_l1 = vec![BoundaryTensorLayout {
        port_name: "x".to_string(),
        placement: OutputPlacement::GlobalDram,
        layout: OutputLayoutOrder::Tiled {
            tile_outer: 16,
            tile_inner: 16,
        },
        repr: representation("f16"),
        align_bytes: 16,
    }];
    let in_l2 = vec![BoundaryTensorLayout::global_row_major(
        "x",
        representation("f16"),
        16,
    )];

    let alt_a = make_synthetic_frontier_alt(
        "alt_a_needs_repack",
        in_l1,
        same_out.clone(),
        AliasLifetimeContract::default(),
        base_res,
        1.0,
    );
    let alt_b = make_synthetic_frontier_alt(
        "alt_b_consumes_existing",
        in_l2,
        same_out,
        AliasLifetimeContract::default(),
        base_res,
        2.0,
    );

    let frontier = FeasibleFrontier::from_candidates(vec![alt_a, alt_b], Vec::new())
        .expect("frontier must preserve both input-layout alternatives");

    assert_eq!(
        frontier.len(),
        2,
        "A (cost 1, input InL1) must NOT prune B (cost 2, input InL2) even with identical escaping output"
    );
    assert_eq!(frontier.pruned_dominated_count, 0);

    // Global continuation pricing adds predecessor conversion cost:
    // A: 1.0 + 8.0 = 9.0, B: 2.0 + 0.0 = 2.0 => B MUST win!
    let (winner_id, total_cost) = frontier
        .select_with_continuation_cost(|entry| match entry.continuation.inputs[0].layout {
            OutputLayoutOrder::Tiled { .. } => 8.0,
            OutputLayoutOrder::RowMajorContiguous => 0.0,
            _ => 100.0,
        })
        .expect("global pricing must pick B");
    assert_eq!(
        frontier.get(winner_id).alternative.diagnostic_label,
        "alt_b_consumes_existing"
    );
    assert!((total_cost - 2.0).abs() < 1e-9);
}

#[test]
fn astra_m3y3rj_two_escaping_outputs_and_dram_vs_alu_resource_preservation() {
    let out0 = BoundaryTensorLayout::global_row_major("out0", representation("f16"), 16);
    let out1_row = BoundaryTensorLayout::global_row_major("out1", representation("f32"), 16);
    let out1_col = BoundaryTensorLayout {
        port_name: "out1".to_string(),
        placement: OutputPlacement::GlobalDram,
        layout: OutputLayoutOrder::ColMajorContiguous,
        repr: representation("f32"),
        align_bytes: 16,
    };
    let common_res = ResourceVector {
        dram_bytes: 8192,
        l2_bytes: 2048,
        smem_bytes: 4096,
        alu_ops: 2000,
        mma_ops: 0,
        peak_regs_per_thread: 32,
        launch_count: 1,
    };

    // Part 1: Two alternatives with identical first escaping output (`out0`)
    // but differing second escaping output (`out1`) MUST BOTH survive, even when
    // one has strictly lower local cost.
    let two_out_a = make_synthetic_frontier_alt(
        "two_out_a_cheaper",
        Vec::new(),
        vec![out0.clone(), out1_row.clone()],
        AliasLifetimeContract::default(),
        common_res,
        1.0,
    );
    let two_out_b = make_synthetic_frontier_alt(
        "two_out_b_diff_second_output",
        Vec::new(),
        vec![out0.clone(), out1_col],
        AliasLifetimeContract::default(),
        common_res,
        3.0,
    );
    let two_out_frontier =
        FeasibleFrontier::from_candidates(vec![two_out_a, two_out_b], Vec::new())
            .expect("two-output frontier");
    assert_eq!(
        two_out_frontier.len(),
        2,
        "differing second escaping output must prevent dominance pruning"
    );
    assert_eq!(two_out_frontier.pruned_dominated_count, 0);

    // Part 2: Identical boundary layouts, but A is DRAM-heavy / ALU-light and
    // B is DRAM-light / ALU-heavy. Even if A has lower scalar local_cost_ns,
    // B MUST survive so global pricing can overlap B with a bandwidth-bound sibling.
    let dram_heavy = make_synthetic_frontier_alt(
        "dram_heavy_alu_light",
        Vec::new(),
        vec![out0.clone()],
        AliasLifetimeContract::default(),
        ResourceVector {
            dram_bytes: 65_536,
            l2_bytes: 4096,
            smem_bytes: 4096,
            alu_ops: 1_000,
            mma_ops: 0,
            peak_regs_per_thread: 32,
            launch_count: 1,
        },
        1.0,
    );
    let alu_heavy = make_synthetic_frontier_alt(
        "dram_light_alu_heavy",
        Vec::new(),
        vec![out0.clone()],
        AliasLifetimeContract::default(),
        ResourceVector {
            dram_bytes: 4_096,
            l2_bytes: 4096,
            smem_bytes: 4096,
            alu_ops: 64_000,
            mma_ops: 0,
            peak_regs_per_thread: 32,
            launch_count: 1,
        },
        2.0,
    );
    let res_frontier = FeasibleFrontier::from_candidates(vec![dram_heavy, alu_heavy], Vec::new())
        .expect("resource vector frontier");
    assert_eq!(
        res_frontier.len(),
        2,
        "DRAM-heavy/ALU-light must NOT prune DRAM-light/ALU-heavy alternative"
    );
    assert_eq!(res_frontier.pruned_dominated_count, 0);

    // Part 3: Different alias/lifetime contract (in-place clobber vs non-clobbering)
    // MUST BOTH survive even with identical layouts and resources.
    let clobbering = make_synthetic_frontier_alt(
        "clobbers_input",
        Vec::new(),
        vec![out0.clone()],
        AliasLifetimeContract {
            clobbered_inputs: vec!["x".to_string()],
            in_place_aliases: vec![("out0".to_string(), "x".to_string())],
            escaping_live_ranges: Vec::new(),
        },
        common_res,
        1.0,
    );
    let pure_copy = make_synthetic_frontier_alt(
        "non_clobbering",
        Vec::new(),
        vec![out0],
        AliasLifetimeContract::default(),
        common_res,
        2.0,
    );
    let alias_frontier =
        FeasibleFrontier::from_candidates(vec![clobbering, pure_copy], Vec::new())
            .expect("alias frontier");
    assert_eq!(
        alias_frontier.len(),
        2,
        "in-place clobbering alternative must NOT prune non-clobbering alternative"
    );
}

#[test]
fn astra_m3y3rj_scoped_arena_handle_move_preserves_layout_and_fences() {
    use seismic_schedule::scratch::{DerivedFence, LocalTempAllocation, ParticipantKind};

    let out0 = vec![BoundaryTensorLayout::global_row_major(
        "out",
        representation("f16"),
        16,
    )];
    let mut rec = make_synthetic_frontier_alt(
        "winner_with_layout_and_fences",
        Vec::new(),
        out0,
        AliasLifetimeContract::default(),
        ResourceVector {
            dram_bytes: 4096,
            l2_bytes: 0,
            smem_bytes: 8192,
            alu_ops: 1000,
            mma_ops: 0,
            peak_regs_per_thread: 40,
            launch_count: 1,
        },
        3.5,
    );
    rec.local_layout.allocations.push(LocalTempAllocation {
        id: "tile_a".to_string(),
        byte_offset: 0,
        byte_len: 4096,
        align_bytes: 16,
        participant: ParticipantKind::CrossLaneCollective,
    });
    rec.local_layout.total_smem_bytes = 8192;
    rec.derived_fences.push(DerivedFence {
        after_phase: 0,
        before_phase: 1,
        scope: DerivedFenceScope::Threadgroup,
        reason: "tile_a".to_string(),
    });

    // Test ProviderAlternativeArena::take_record preserves full record intact.
    let mut arena = ProviderAlternativeArena::new();
    let handle: ProviderAlternativeId = arena.insert(rec.clone());
    assert_eq!(arena.len(), 1);
    let moved = arena.take_record(handle);
    assert!(arena.try_get(handle).is_none());
    assert!(arena.is_empty());
    assert_eq!(moved.local_layout.total_smem_bytes, 8192);
    assert_eq!(moved.local_layout.allocations.len(), 1);
    assert_eq!(moved.derived_fences.len(), 1);
    assert_eq!(moved.derived_fences[0].scope, DerivedFenceScope::Threadgroup);

    // Test FeasibleFrontier::into_surviving_records moves owned records intact.
    let frontier =
        FeasibleFrontier::from_candidates(vec![rec], Vec::new()).expect("single frontier");
    let transferred = frontier.into_surviving_records();
    assert_eq!(transferred.len(), 1);
    assert_eq!(transferred[0].local_layout.total_smem_bytes, 8192);
    assert_eq!(transferred[0].local_layout.allocations[0].id, "tile_a");
    assert_eq!(transferred[0].derived_fences.len(), 1);
}

#[test]
fn movement_mixed_rank_1d_norm_weight_and_2d_output_aligned_stride_targets_2d_output() {
    let device = sm86_mma_device_spec();
    let val_equiv = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };

    // Mixed-rank map: 1D bf16 norm weight [H=2048] (TensorId(0)) + 2D bf16 [M, H=2048] output (TensorId(1)).
    let norm_weight_tid = TensorId(0);
    let out_2d_tid = TensorId(1);
    let bf16 = representation("bf16").unwrap();

    let out_2d_view = PhysicalView {
        storage: StorageId(2),
        repr: bf16,
        decoded_dtype: DType::BF16,
        extents: vec![SymExpr::Param(ValId(1)), SymExpr::Const(2048)],
        strides: vec![SymExpr::Const(2048), SymExpr::Const(1)],
        byte_offset: SymExpr::Const(0),
        generation: 0,
        access: StorageAccess::DeviceReadWrite,
        slab: None,
    };
    let map_op = ScheduledMap {
        origin: SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(42),
        },
        domain: WorkDomainId(0),
        memory_effect: MemoryEffect::ReleaseWrite,
        exact_required: false,
        region: RegionId(0),
        stmt_ids: vec![StmtId(42)],
        input_tensors: vec![norm_weight_tid],
        output_tensors: vec![out_2d_tid],
        guards: vec![],
    };

    let res = propose_map_frontier_for_device_spec(
        &ctx,
        &device,
        &map_op,
        &MovementProviderRequest {
            contract_axes: &Default::default(),
            origin: "rms_norm_mixed_rank",
            primary_view: (Some(out_2d_tid), &out_2d_view),
            reads: &[MovementRead::Tensor(StorageId(1), DType::F32)],
            output_storages: &[StorageId(2)],
            staging_tile_elems: None,
        },
    )
    .expect("mixed-rank 1D+2D bf16 map should build frontier");

    let vec_alt = res
        .frontier
        .entries()
        .find(|e| {
            matches!(
                e.alternative.payload,
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                    vectorized: true,
                    ..
                })
            )
        })
        .expect("vectorized candidate must be present");

    let aligned_strides: Vec<(TensorId, usize, u32)> = vec_alt
        .alternative
        .proof_obligations
        .iter()
        .filter_map(|ob| match ob {
            ProofObligation::AlignedStride {
                tensor,
                axis,
                align_bytes,
                ..
            } => Some((*tensor, *axis, *align_bytes)),
            _ => None,
        })
        .collect();
    assert_eq!(
        aligned_strides,
        vec![(out_2d_tid, 0, 8)],
        "AlignedStride must target 2D output {:?} pitch axis 0 (NEVER 1D norm weight {:?})",
        out_2d_tid,
        norm_weight_tid
    );
}

#[test]
fn movement_rank3_vectorized_emits_aligned_stride_for_outer_batch_pitch_when_spanning_batches() {
    let device = sm86_mma_device_spec();
    let val_equiv = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };

    let out_tid = TensorId(7);
    let f32_repr = representation("f32").unwrap();
    let map_op = ScheduledMap {
        origin: SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(43),
        },
        domain: WorkDomainId(0),
        memory_effect: MemoryEffect::ReleaseWrite,
        exact_required: false,
        region: RegionId(0),
        stmt_ids: vec![StmtId(43)],
        input_tensors: vec![TensorId(6)],
        output_tensors: vec![out_tid],
        guards: vec![],
    };

    // Case 1: Rank-3 [B=4, R=3, C=16] with padded outer batch pitch (49 != 0 mod 4):
    // vector access spans batches, so BOTH axis 0 (batch pitch) and axis 1 (row pitch)
    // must carry AlignedStride(16).
    let multi_batch_view = PhysicalView {
        storage: StorageId(20),
        repr: f32_repr,
        decoded_dtype: DType::F32,
        extents: vec![SymExpr::Const(4), SymExpr::Const(3), SymExpr::Const(16)],
        strides: vec![SymExpr::Const(49), SymExpr::Const(16), SymExpr::Const(1)],
        byte_offset: SymExpr::Const(0),
        generation: 0,
        access: StorageAccess::DeviceReadWrite,
        slab: None,
    };
    let res_multi = propose_map_frontier_for_device_spec(
        &ctx,
        &device,
        &map_op,
        &MovementProviderRequest {
            contract_axes: &Default::default(),
            origin: "rank3_multi_batch_map",
            primary_view: (Some(out_tid), &multi_batch_view),
            reads: &[MovementRead::Tensor(StorageId(19), DType::F32)],
            output_storages: &[StorageId(20)],
            staging_tile_elems: None,
        },
    )
    .expect("rank-3 multi-batch map should build frontier");
    let vec_multi = res_multi
        .frontier
        .entries()
        .find(|e| {
            matches!(
                e.alternative.payload,
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                    vectorized: true,
                    ..
                })
            )
        })
        .expect("vectorized candidate must be present");
    let axes_multi: Vec<(TensorId, usize, u32)> = vec_multi
        .alternative
        .proof_obligations
        .iter()
        .filter_map(|ob| match ob {
            ProofObligation::AlignedStride {
                tensor,
                axis,
                align_bytes,
                ..
            } => Some((*tensor, *axis, *align_bytes)),
            _ => None,
        })
        .collect();
    assert_eq!(
        axes_multi,
        vec![(out_tid, 0, 16), (out_tid, 1, 16)],
        "rank-3 map spanning batches must guard BOTH outer batch pitch (axis 0) and row pitch (axis 1)"
    );

    // Case 2: Rank-3 [B=1, R=3, C=16] (single batch): vector access does not span batches,
    // so only row pitch (axis 1) requires AlignedStride(16).
    let single_batch_view = PhysicalView {
        storage: StorageId(20),
        repr: f32_repr,
        decoded_dtype: DType::F32,
        extents: vec![SymExpr::Const(1), SymExpr::Const(3), SymExpr::Const(16)],
        strides: vec![SymExpr::Const(49), SymExpr::Const(16), SymExpr::Const(1)],
        byte_offset: SymExpr::Const(0),
        generation: 0,
        access: StorageAccess::DeviceReadWrite,
        slab: None,
    };
    let res_single = propose_map_frontier_for_device_spec(
        &ctx,
        &device,
        &map_op,
        &MovementProviderRequest {
            contract_axes: &Default::default(),
            origin: "rank3_single_batch_map",
            primary_view: (Some(out_tid), &single_batch_view),
            reads: &[MovementRead::Tensor(StorageId(19), DType::F32)],
            output_storages: &[StorageId(20)],
            staging_tile_elems: None,
        },
    )
    .expect("rank-3 single-batch map should build frontier");
    let vec_single = res_single
        .frontier
        .entries()
        .find(|e| {
            matches!(
                e.alternative.payload,
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                    vectorized: true,
                    ..
                })
            )
        })
        .expect("vectorized candidate must be present");
    let axes_single: Vec<(TensorId, usize, u32)> = vec_single
        .alternative
        .proof_obligations
        .iter()
        .filter_map(|ob| match ob {
            ProofObligation::AlignedStride {
                tensor,
                axis,
                align_bytes,
                ..
            } => Some((*tensor, *axis, *align_bytes)),
            _ => None,
        })
        .collect();
    assert_eq!(
        axes_single,
        vec![(out_tid, 1, 16)],
        "rank-3 map with static B=1 does not span batches and only needs row pitch (axis 1)"
    );

    // A single physical address has no pitch. An abstract projection
    // without a tensor cannot own even an origin or an operand plane.
    let mut facts = ValEquiv::default();
    facts.record_layout_fact(out_tid, LayoutProvenanceFact {
        contiguous: true,
        origin_align_bytes: 16,
        pitch_align_bytes: 16,
    });
    let singleton_context = ProviderPlanContext { val_equiv: &facts, ..ctx };
    let singleton = PhysicalView {
        extents: vec![SymExpr::Const(1); 3],
        strides: vec![SymExpr::Const(1); 3],
        ..single_batch_view
    };
    for owner in [Some(out_tid), None] {
        let result = propose_map_frontier_for_device_spec(
            &singleton_context,
            &device,
            &map_op,
            &MovementProviderRequest {
                contract_axes: &Default::default(),
                origin: "singleton",
                primary_view: (owner, &singleton),
                reads: &[MovementRead::Tensor(StorageId(19), DType::F32)],
                output_storages: &[StorageId(20)],
                staging_tile_elems: None,
            },
        ).unwrap();
        assert_eq!(result.plane_recipes.len(), usize::from(owner.is_some()));
        let alt = &result.frontier.entries().next().expect("scalar movement").alternative;
        assert_eq!(alt.selected_planes.len(), usize::from(owner.is_some()));
        assert!(alt.bind_requirements.is_empty());
        assert!(!alt.proof_obligations.iter().any(|ob| matches!(ob,
            ProofObligation::AlignedStride { .. }
        )));
        assert_eq!(alt.proof_obligations.iter().any(|ob| matches!(ob,
            ProofObligation::AlignedOrigin { tensor, align_bytes: 4, .. } if *tensor == out_tid
        )), owner.is_some());
    }
}

#[test]
fn bf16_x_q8g32s_selects_mma_on_apple8_and_rdna3_under_standard_and_fails_closed_under_exact() {
    let val_equiv = ValEquiv::default();
    let standard = PrecisionContract::default_fidelity_margin();
    let exact = PrecisionContract::Exact;
    let exact_floors = ExactFloorSet::default();
    let provenance = DeclaredProvenance::default();

    let spec = make_contract_spec(
        vec![],
        vec![ContractAxis {
            axis: AxisId(0),
            extent: SymExpr::Const(512),
        }],
        vec![ContractAxis {
            axis: AxisId(1),
            extent: SymExpr::Const(2048),
        }],
        vec![ContractAxis {
            axis: AxisId(2),
            extent: SymExpr::Const(2048),
        }],
        "bf16",
        "q8g32s",
        vec![],
        vec![],
    );

    // 1. Metal Apple8 (8x8x8 F16 + 8x8x8 F32, no BF16 MMA):
    //    Even with default NarrowingRangeProof (no activation F16 range proof),
    //    Dense(BF16) widens losslessly to F32 and selects 8x8x8 F32 ContractTensorCoreMma!
    let apple8_f16_f32 = with_mma_atoms(
        common::apple8_device_spec(),
        vec![
            mma_atom(8, 8, 8, MatrixElem::F16, 32),
            mma_atom(8, 8, 8, MatrixElem::F32, 32),
        ],
    );
    let apple8_ctx = ProviderPlanContext {
        device: &apple8_f16_f32,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let apple8_res = propose_contract_frontier_for_device_spec(
        &apple8_ctx,
        &apple8_f16_f32,
        None,
        &ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "apple8_bf16_q8g32s_std",
            spec: &spec,
            precision: &standard,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        },
    )
    .expect("Apple8 Dense(BF16) x q8g32s frontier must succeed");
    let (apple8_best_id, _) = apple8_res
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .expect("Apple8 frontier non-empty");
    let apple8_best = apple8_res.frontier.get(apple8_best_id);
    match &apple8_best.alternative.payload {
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
            realization,
            ..
        }) => {
            assert_eq!(
                (
                    realization.tile_pipeline.mma.m,
                    realization.tile_pipeline.mma.n,
                    realization.tile_pipeline.mma.k,
                    realization.tile_pipeline.mma.a,
                    realization.tile_pipeline.mma.b,
                    realization.tile_pipeline.mma.acc,
                ),
                (8, 8, 8, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32),
                "Apple8 Dense(BF16) x q8g32s without activation F16 range proof must select lossless 8x8x8 F32 MMA"
            );
        }
        other => panic!("expected ContractTensorCoreMma on Apple8, got {other:?}"),
    }

    // 2. Vulkan RDNA3 (16x16x16 F16 only, no BF16/F32 MMA):
    //    (a) Falsifier: finite BF16 activation `65536.0` (0x4780) overflows F16 (max 65504.0 -> +Inf),
    //        even when weight B=[1.0] satisfies DecodedWeightFitsF16! Without real activation range
    //        evidence (`activation_range_proven = false`), F16 MMA MUST be rejected and the frontier
    //        MUST select range-preserving tiled-M F32 SIMT (`ContractMultiRowWarp` with `tile_m = 8`)
    //        instead of streaming weights per M row (`tile_m = 1`).
    let bf16_overflow_val: f32 = f32::from_bits(0x4780_0000); // exact finite BF16 = 65536.0
    let bf16_in_range_val: f32 = f32::from_bits(0x477f_0000); // exact finite BF16 = 65280.0 <= 65504.0
    assert!(bf16_overflow_val.is_finite() && bf16_overflow_val > 65504.0);
    assert!(bf16_in_range_val.is_finite() && bf16_in_range_val <= 65504.0);

    let mut rdna3_f16_atom = mma_atom(16, 16, 16, MatrixElem::F16, 32);
    rdna3_f16_atom.layout = MatrixLayoutTransparency::OpaqueCooperative;
    let rdna3_spec = with_mma_atoms(common::apple8_device_spec(), vec![rdna3_f16_atom.clone()]);
    let rdna3_ctx = ProviderPlanContext {
        device: &rdna3_spec,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let rdna3_unproven = propose_contract_frontier_for_device_spec(
        &rdna3_ctx,
        &rdna3_spec,
        None,
        &ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "rdna3_bf16_q8g32s_unproven_act",
            spec: &spec,
            precision: &standard,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof {
                weight_fits_f16: true,
                activation_range_proven: false,
            },
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        },
    )
    .expect("RDNA3 F16-only unproven BF16 frontier must succeed via tiled F32 MRW");
    assert!(
        rdna3_unproven.frontier.entries().all(|e| !matches!(
            e.alternative.payload,
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma { .. })
        )),
        "F16-only RDNA3 without activation_range_proven MUST reject F16 MMA (finite BF16 65536.0 overflows F16)"
    );
    let (rdna3_unproven_best_id, _) = rdna3_unproven
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .expect("RDNA3 unproven frontier non-empty");
    let rdna3_unproven_best = rdna3_unproven.frontier.get(rdna3_unproven_best_id);
    match &rdna3_unproven_best.alternative.payload {
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            realization,
            ..
        }) => {
            assert_eq!(
                realization.mrw_mapping.tile_m, 8,
                "prefill fallback without range-preserving MMA must select tiled-M F32 MRW (tile_m=8, not tile_m=1)"
            );
        }
        other => panic!("expected tiled ContractMultiRowWarp fallback on F16-only RDNA3, got {other:?}"),
    }

    //    (b) Just-in-range case (`activation_range_proven = true`, e.g. bounded <= 65504.0,
    //        with `weight_fits_f16 = false` so RhsB relies on BindRequirement::DecodedWeightFitsF16):
    //        selects 16x16x16 F16 ContractTensorCoreMma and emits BOTH BindRequirement + ProofObligation.
    let rdna3_res = propose_contract_frontier_for_device_spec(
        &rdna3_ctx,
        &rdna3_spec,
        None,
        &ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "rdna3_bf16_q8g32s_std",
            spec: &spec,
            precision: &standard,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof {
                weight_fits_f16: false,
                activation_range_proven: true,
            },
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        },
    )
    .expect("RDNA3 Dense(BF16) x q8g32s frontier must succeed");
    let (rdna3_best_id, _) = rdna3_res
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .expect("RDNA3 frontier non-empty");
    let rdna3_best = rdna3_res.frontier.get(rdna3_best_id);
    match &rdna3_best.alternative.payload {
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
            mma_target,
            realization,
            ..
        }) => {
            assert_eq!(*mma_target, NarrowingTarget::F16);
            assert_eq!(
                (
                    realization.tile_pipeline.mma.m,
                    realization.tile_pipeline.mma.n,
                    realization.tile_pipeline.mma.k,
                    realization.tile_pipeline.mma.a,
                    realization.tile_pipeline.mma.b,
                    realization.tile_pipeline.mma.acc,
                ),
                (16, 16, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
            );
        }
        other => panic!("expected ContractTensorCoreMma on RDNA3, got {other:?}"),
    }
    assert!(
        rdna3_best
            .alternative
            .bind_requirements
            .contains(&seismic_schedule::TensorBindRequirement {
                tensor: TensorId(1),
                requirement: BindRequirement::DecodedWeightFitsF16,
            }),
        "RDNA3 F16 MMA for q8g32s must attach BindRequirement::DecodedWeightFitsF16"
    );
    assert!(
        rdna3_best.alternative.proof_obligations.iter().any(|ob| matches!(
            ob,
            ProofObligation::DecodedWeightFitsF16 {
                tensor: TensorId(1),
                ..
            }
        )),
        "RDNA3 F16 MMA for q8g32s must emit ProofObligation::DecodedWeightFitsF16"
    );

    //    (c) Vulkan RDNA3 with VK_KHR_shader_bfloat16 (16x16x16 BF16 + F16):
    //        Even with default unproven NarrowingRangeProof, selects range-preserving 16x16x16 BF16 MMA!
    let mut rdna3_bf16_atom = mma_atom(16, 16, 16, MatrixElem::BF16, 32);
    rdna3_bf16_atom.layout = MatrixLayoutTransparency::OpaqueCooperative;
    let rdna3_bf16_spec = with_mma_atoms(
        common::apple8_device_spec(),
        vec![rdna3_f16_atom, rdna3_bf16_atom],
    );
    let rdna3_bf16_ctx = ProviderPlanContext {
        device: &rdna3_bf16_spec,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let rdna3_bf16_res = propose_contract_frontier_for_device_spec(
        &rdna3_bf16_ctx,
        &rdna3_bf16_spec,
        None,
        &ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "rdna3_bf16_coopmat_std",
            spec: &spec,
            precision: &standard,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        },
    )
    .expect("RDNA3 BF16 coopmat frontier must succeed");
    let (rdna3_bf16_best_id, _) = rdna3_bf16_res
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .expect("RDNA3 BF16 frontier non-empty");
    let rdna3_bf16_best = rdna3_bf16_res.frontier.get(rdna3_bf16_best_id);
    match &rdna3_bf16_best.alternative.payload {
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
            mma_target,
            realization,
            ..
        }) => {
            assert_eq!(*mma_target, NarrowingTarget::Bf16);
            assert_eq!(
                (
                    realization.tile_pipeline.mma.m,
                    realization.tile_pipeline.mma.n,
                    realization.tile_pipeline.mma.k,
                    realization.tile_pipeline.mma.a,
                    realization.tile_pipeline.mma.b,
                    realization.tile_pipeline.mma.acc,
                ),
                (16, 16, 16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32),
            );
        }
        other => panic!("expected 16x16x16 BF16 ContractTensorCoreMma on BF16-capable RDNA3, got {other:?}"),
    }

    // 3. Exact mode MUST fail closed (reject ContractTensorCoreMma on both Apple8 and RDNA3).
    for (label, dev) in [("apple8", &apple8_f16_f32), ("rdna3", &rdna3_spec)] {
        let exact_ctx = ProviderPlanContext {
            device: dev,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: true,
        };
        let exact_res = propose_contract_frontier_for_device_spec(
            &exact_ctx,
            dev,
            None,
            &ContractProviderRequest {
                guards: &[],
                contract_axes: &Default::default(),
                admit_quantized_act_i8: false,
                origin: "exact_bf16_q8g32s",
                spec: &spec,
                precision: &exact,
                exact_floors: &exact_floors,
                provenance: &provenance,
                range_proof: NarrowingRangeProof {
                    weight_fits_f16: true,
                    activation_range_proven: true,
                },
                lhs_storage: None,
                rhs_storage: None,
                output: None,
            },
        )
        .expect("Exact mode must still produce ContractExactSerial fallback");
        assert!(
            exact_res.frontier.entries().all(|e| !matches!(
                e.alternative.payload,
                TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::ContractTensorCoreMma { .. }
                )
            )),
            "{label}: Exact precision MUST reject ContractTensorCoreMma"
        );
    }
}
