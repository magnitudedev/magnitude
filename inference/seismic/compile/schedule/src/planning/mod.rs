//! Seismic direct scheduling layer (`seismic_schedule::planning`).
//!
//! Consumes `seismic_loop_ir::compute::Statement` directly with zero AST reverse-engineering:
//! - [`contract`]: `ContractSpec` -> `ScheduledContract` + paired sibling contraction sharing
//! - [`reduce`]: `Statement::Reduce(CertifiedLaw)` -> `ScheduledReduce`
//! - [`scan`]: `Statement::Scan(RecurrenceLaw)` -> `ScheduledScan`
//! - [`protocol`]: `Publish` / `Ring*` -> acyclic `ProtocolGraph`
//! - [`collective`]: `Statement::Collective` -> `CollectiveRequirement`
//! - [`plan_graph`]: ordered, control- and effect-preserving `PlanGraph` + `AttachedSchedule`

pub mod capability_grammar;
pub mod collective;
pub mod contract;
pub mod family;
pub mod joint_search;
pub mod partition;
pub mod plan_graph;
pub mod protocol;
pub mod providers;
pub mod reduce;
pub mod region_compose;
pub mod scan;
pub mod search;

pub use partition::{
    materialize_span_choice, materialize_span_families, partition_step_dag,
    prepare_bound_plan_graph_families, propose_plan_graph_alternatives_for_device_spec,
    propose_plan_graph_frontier_for_device_spec,
    propose_plan_graph_frontier_with_links_for_device_spec, AlternativeArena, AlternativeId,
    CollectiveHops, FusedRegionGroup, OpBarrierFlags, OriginLaunchManifest, PartitionCut,
    PartitionCutReason, PartitionError, PartitionPlan, PartitionedScratchBacking,
    PreparedFamilyGroup, PreparedSpanFamilies, RegionAlternative, StepOpPortDesc,
    StepOperatorNode, TierByteSummary, WireGeometry,
};
pub use region_compose::{
    compose_region_for_device_spec, entry_scratch_bytes,
    evaluate_buffer_elision_for_device_spec, BufferElisionDecision, BufferElisionRefusal,
    CanonicalEntryKey, CanonicalViewSig, CanonicalWiringEdge, ComposedEntryInstance,
    ComposedRegionCacheKey, ComposedRegion, EntryPortBinding, EntryResourceEstimate,
    LayoutProvenanceFact, ParallelDomainSummary, ProofObligation, RegionComposeError,
    RegionDispatchRegime, RegionEntryInput, RegionPortTarget, RegionValueId, ValEquiv,
};

pub use collective::{
    CollectiveAlgorithm, CollectiveRequirement, CollectiveRequirementError, CollectiveTransport,
    LinkCurve, TransportCurve,
};

pub use contract::{
    can_share_contract_input_transform, pair_sibling_contractions_for_device_spec,
    schedule_contract_for_device_spec, to_operand_transform_key, AbsorbedEpilogue,
    PairedContractionGroup, ScheduledContract, TileRegime,
};
pub use plan_graph::{
    build_plan_graph_for_device_spec, build_plan_graph_from_composed_for_device_spec,
    build_plan_graph_with_links_for_device_spec, EmittedLaunchBijection,
    ScheduledIndexedAccess, ScheduledMap, ScheduledOrderedRegion,
    ControlGuard, EmittedGraphAnalysis, EmittedHazard,
    EmittedHazardKind, EmittedLiveRange, EmittedRoundingPoint,
    OpEffects,
    OutputObligation, PlanGraph, RegionId, RegionNode, RingArmKind, ScheduledOp,
    ScheduledOpKind, ScheduledTarget, StorageAccess,
};
pub use seismic_loop_ir::compute::{EntryInstanceId, OriginEffect, OriginRole, SourceOrigin};
pub use protocol::{
    build_protocol_graph, verify_protocol_graph_acyclic,
    ProtocolEdgeKind, ProtocolEdge, ProtocolGraphError, ProtocolGraph, ProtocolNodeId,
    ProtocolAction, ProtocolOp,
};
pub use reduce::{
    schedule_reduce_fields_for_device_spec,
    schedule_reduce_fields_with_context_for_device_spec, schedule_reduce_for_device_spec,
    schedule_reduce_with_context_for_device_spec, ReduceScheduleContext,
    ReduceScheduleError, ReduceScheduleKind, ScheduledReduce,
};
pub use scan::{
    schedule_scan_for_device_spec, ScanScheduleError, ScanScheduleKind, ScheduledScan,
    SerialScanReason, WyLawKind,
};

/// Lack of a fixed subgroup does not imply a CPU execution model.
pub(crate) fn device_is_cpu(device: &seismic_operand::DeviceSpec) -> bool {
    matches!(device.dialect_floor(), seismic_operand::DialectVersionFloor::CpuIsa { .. })
}

/// L2 / SLC capacity in bytes from [`ResourceGraph`] (`0` if absent).
#[cfg(any(test, feature = "test-fixtures"))]
pub(crate) fn device_l2_bytes(graph: &crate::physics::ResourceGraph) -> u64 {
    graph
        .l2_level()
        .and_then(|lvl| lvl.capacity_bytes)
        .map_or(0, std::num::NonZeroU64::get)
}

/// Canonical display label for diagnostics derived from [`DeviceSpec::device_id`].
pub(crate) fn device_display_name(device: &seismic_operand::DeviceSpec) -> String {
    format!("{:?}", device.device_id())
}

/// Construct a conservative [`seismic_operand::PlaneSynthesisContext`] directly
/// from a validated [`seismic_operand::DeviceSpec`] without synthesizing a mirror
/// `BackendTarget` or assuming unproven 16-byte alignment (`origin_align_bytes = 1`
/// until proven by `ValEquiv` tensor layout facts).
pub(crate) fn plane_synthesis_ctx_from_device_spec(
    spec: &seismic_operand::DeviceSpec,
) -> seismic_operand::recipe::PlaneSynthesisContext {
    seismic_operand::recipe::PlaneSynthesisContext::from_device_spec(spec, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::registry::representation;
    use seismic_lang::types::DType;
    use seismic_lang::program::{ExactFloorSet, LeaseState, NanPolicy, TieBreakLaw};
    use seismic_loop_ir::compute::{
        ComputationBlock, CertifiedLaw, ContractAxis, ContractEpilogue, ContractOperand, ContractSpec,
        InputTransform, InputTransformProfile, IterationDomain, LeaseValId, MemoryEffect,
        PruneCert, PrunePrecisionProfile, PruneRule, PublishScope, PvContractDesc, RecurrenceLaw,
        ReduceOutput, RingDrainingArm, RingId, RingReadyArm, SoftmaxHomomorphism,
        SoftmaxSummaryKind, Statement, TapeOutputDesc, CheckpointDesc,
    };
    use seismic_loop_ir::{
        AxisId, ControlScopeId, PureExpr, StmtId, SymExpr, TensorId, ValId, WorkDomainId,
    };
    use seismic_operand::recipe::{
        MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
        StorageCapabilities, SubgroupContract, SubgroupOps,
    };
    use seismic_operand::{
        BackendTarget, CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
        HardExecutionLimits, OnChipHierarchySpec, PhysicalIdentity,
    };

    fn make_test_device_spec(
        id_byte: u8,
        subgroup: SubgroupContract,
        matrix_atoms: Vec<MatrixAtomSpec>,
        max_threads_per_cta: u32,
        max_ctas_per_sm: u32,
        max_smem_bytes_per_cta: u32,
        max_regs_per_thread: u32,
        reg_alloc_granularity: u32,
        supports_in_dispatch_host_poll: bool,
        dialect_floor: DialectVersionFloor,
    ) -> DeviceSpec {
        let min_buffer_alignment_bytes = match dialect_floor {
            DialectVersionFloor::MetalMsl { .. } => 16_384,
            DialectVersionFloor::CudaPtx { .. } | DialectVersionFloor::VulkanSpirv { .. } => 256,
            DialectVersionFloor::CpuIsa { .. } => 64,
        };
        let min_warp_width = subgroup.min_width().unwrap_or(1);
        let min_warps_for_one_cta = max_threads_per_cta.max(1).div_ceil(min_warp_width);
        DeviceSpec::try_new(
            PhysicalIdentity::Uuid([id_byte; 16]),
            DeviceCapabilities {
                subgroup_ops: if subgroup == SubgroupContract::NoSubgroup { SubgroupOps::NONE } else { SubgroupOps::FULL },
                subgroup,
                matrix_atoms,
                packed_dots: vec![],
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: max_threads_per_cta.max(1),
                max_subgroups_per_cta: None,
                max_local_size: [
                    max_threads_per_cta.max(1),
                    max_threads_per_cta.max(1),
                    max_threads_per_cta.min(64).max(1),
                ],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: max_ctas_per_sm.max(1),
                    max_warps_per_sm: 48u32.max(min_warps_for_one_cta),
                    max_regs_per_thread: max_regs_per_thread.max(1),
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: reg_alloc_granularity.max(1),
                }),
                max_smem_bytes_per_cta,
                max_static_smem_bytes_per_cta: max_smem_bytes_per_cta,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes,
                supports_in_dispatch_host_poll,
            },
            dialect_floor,
            OnChipHierarchySpec::default(),
        )
        .expect("test DeviceSpec must validate")
    }

    fn test_device_cuda() -> DeviceSpec {
        make_test_device_spec(
            0x12,
            SubgroupContract::GuaranteedFixed(32),
            vec![MatrixAtomSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MatrixElem::BF16,
                b: MatrixElem::BF16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
            1024,
            16,
            96 * 1024,
            255,
            8,
            true,
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 0,
            },
        )
    }

    fn test_device_cuda_sm86() -> DeviceSpec {
        make_test_device_spec(
            0x86,
            SubgroupContract::GuaranteedFixed(32),
            vec![MatrixAtomSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MatrixElem::F16,
                b: MatrixElem::F16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
            1024,
            16,
            96 * 1024,
            255,
            8,
            true,
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
        )
    }

    fn test_device_metal(gpu_family: u8) -> DeviceSpec {
        let atoms = if gpu_family >= 10 {
            vec![MatrixAtomSpec {
                m: 32,
                n: 32,
                k: 32,
                a: MatrixElem::BF16,
                b: MatrixElem::BF16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::OpaqueCooperative,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }]
        } else {
            vec![MatrixAtomSpec {
                m: 8,
                n: 8,
                k: 8,
                a: MatrixElem::BF16,
                b: MatrixElem::BF16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }]
        };
        make_test_device_spec(
            0xA0 + gpu_family,
            SubgroupContract::GuaranteedFixed(32),
            atoms,
            1024,
            16,
            32 * 1024,
            128,
            8,
            true,
            DialectVersionFloor::MetalMsl {
                gpu_family: u32::from(gpu_family),
                msl_major: 3,
                msl_minor: 2,
            },
        )
    }

    fn test_device_vulkan(subgroup_size: u32, supports_in_dispatch_host_poll: bool) -> DeviceSpec {
        make_test_device_spec(
            0x50 + (subgroup_size as u8),
            SubgroupContract::GuaranteedFixed(subgroup_size),
            vec![],
            1024,
            16,
            if subgroup_size >= 64 { 64 * 1024 } else { 32 * 1024 },
            if subgroup_size >= 64 { 256 } else { 128 },
            8,
            supports_in_dispatch_host_poll,
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
        )
    }

    fn test_device_cpu(max_smem_bytes_per_cta: u32) -> DeviceSpec {
        make_test_device_spec(
            0xC0,
            SubgroupContract::NoSubgroup,
            vec![],
            64,
            1,
            max_smem_bytes_per_cta,
            64,
            1,
            true,
            DialectVersionFloor::CpuIsa {
                simd_lanes: 4,
                arch: CpuArchKind::Aarch64,
            },
        )
    }

    fn empty_block() -> ComputationBlock {
        ComputationBlock {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        }
    }

    fn make_contract(
        rhs_tensor: TensorId,
        lhs_transform: Option<InputTransform>,
        exact_floor: bool,
        with_epilogue: bool,
    ) -> ContractSpec {
        let bf16 = representation("bf16").unwrap();
        ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(64),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(1024),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(1024),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                access_map: vec![],
                use_repr: bf16,
                input_transform: lhs_transform,
                exact_floor: false,
                aux_planes: vec![],
            },
            rhs: ContractOperand {
                tensor: rhs_tensor,
                access_map: vec![],
                use_repr: bf16,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: with_epilogue.then(|| ContractEpilogue {
                accum_val: ValId(0),
                body: empty_block(),
                output_tensor: Some(TensorId(10)),
            }),
            exact_floor,
            precision_target: Some(ObservableTarget::result(0)),
        }
    }

    #[test]
    fn contract_pairs_siblings_only_on_exact_input_transform_match() {
        let cuda_dev = test_device_cuda();
        let std_prec = PrecisionContract::default_fidelity_margin();
        let floors = ExactFloorSet::default();
        let prov = DeclaredProvenance::default();

        let shared_xform = InputTransform {
            profile: InputTransformProfile::PreQuantizeActI8Symmetric,
            source_view: TensorId(0),
            source_version: 1,
            group_size: 32,
        };
        let stale_xform = InputTransform {
            source_version: 2,
            ..shared_xform
        };

        let gate = make_contract(TensorId(1), Some(shared_xform), false, true);
        let up = make_contract(TensorId(2), Some(shared_xform), false, false);
        let after_write = make_contract(TensorId(3), Some(stale_xform), false, false);

        let groups = pair_sibling_contractions_for_device_spec(
            &[gate, up, after_write],
            &cuda_dev,
            &std_prec,
            &floors,
            &prov,
        );
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].member_indices, vec![0, 1]);
        assert!(matches!(groups[0].scheduled[0].regime, TileRegime::Mma { .. }));
        assert!(groups[0].scheduled[0].epilogue.is_some());
        assert_eq!(groups[1].member_indices, vec![2]);

        // Under Exact, regime drops to SerialExact and lossy i8 transform is not admitted.
        let exact_sched = schedule_contract_for_device_spec(
            &make_contract(TensorId(1), Some(shared_xform), false, false),
            &cuda_dev,
            None,
            &PrecisionContract::Exact,
            &floors,
            &prov,
        );
        assert_eq!(exact_sched.regime, TileRegime::SerialExact);
        assert!(exact_sched.lhs_transform.is_none());

        // Metal pre-M5 (Apple9) MUST NOT emit Nax; Metal M5 (Apple10) emits Nax.
        let m4_dev = test_device_metal(9);
        let m4_sched = schedule_contract_for_device_spec(
            &make_contract(TensorId(1), None, false, false),
            &m4_dev,
            None,
            &std_prec,
            &floors,
            &prov,
        );
        assert!(matches!(m4_sched.regime, TileRegime::Mma { .. }));

        let m5_dev = test_device_metal(10);
        let m5_sched = schedule_contract_for_device_spec(
            &make_contract(TensorId(1), None, false, false),
            &m5_dev,
            None,
            &std_prec,
            &floors,
            &prov,
        );
        assert!(matches!(m5_sched.regime, TileRegime::Nax { .. }));

        // CPU MUST emit CpuSimd, never CUDA Mma/Mrw.
        let cpu_dev = test_device_cpu(0);
        let cpu_sched = schedule_contract_for_device_spec(
            &make_contract(TensorId(1), None, false, false),
            &cpu_dev,
            None,
            &std_prec,
            &floors,
            &prov,
        );
        assert!(matches!(cpu_sched.regime, TileRegime::CpuSimd { .. }));
    }

    #[test]
    fn reduce_selects_serial_flash_splitkv_and_tree_with_pre_prune() {
        let target = test_device_cuda();
        let std_prec = PrecisionContract::default_fidelity_margin();
        let prov = DeclaredProvenance::default();
        let iter = IterationDomain::Range {
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(1024),
            step: SymExpr::Const(1),
        };

        // OnlineSoftmaxMerge -> FlashAttentionTiled (prefill) vs SplitKvReduce (decode) vs SerialReduce (Exact)
        let softmax_stmt = Statement::Reduce {
            domain: WorkDomainId(0),
            iter_domain: iter.clone(),
            law: CertifiedLaw::OnlineSoftmaxMerge {
                pivot_dtype: DType::F32,
                accum_dtype: DType::F32,
                homomorphism: SoftmaxHomomorphism::Exp2,
                value_extents: vec![SymExpr::Const(128)],
                pv_value_map: Some(PvContractDesc {
                    history_kv: None,
                    value_tensor: TensorId(3),
                    aux_planes: vec![],
                    value_access_map: vec![],
                    head_dim: SymExpr::Const(128),
                }),
                summary_maps: vec![
                    SoftmaxSummaryKind::MaxScore,
                    SoftmaxSummaryKind::SumExp,
                    SoftmaxSummaryKind::ValidBit,
                ],
                sink: None,
                nan: NanPolicy::Propagate,
            },
            pre_prune_body: None,
            prune: None,
            element_body: empty_block(),
            outputs: vec![ReduceOutput::Scalar {
                dst: ValId(0),
                dtype: DType::F32,
            }],
            exact_floor: false,
            precision_target: Some(ObservableTarget::result(0)),
        };

        let multi_row = schedule_reduce_for_device_spec(
            &softmax_stmt,
            &target,
            &std_prec,
            &ExactFloorSet::default(),
            &prov,
            Some(64),
        )
        .unwrap();
        assert!(matches!(
            multi_row.kind,
            ReduceScheduleKind::FlashAttentionTiled {
                pv_contract: Some(_),
                ..
            }
        ));

        let single_row = schedule_reduce_for_device_spec(
            &softmax_stmt,
            &target,
            &std_prec,
            &ExactFloorSet::default(),
            &prov,
            Some(1),
        )
        .unwrap();
        assert!(matches!(
            single_row.kind,
            ReduceScheduleKind::SplitKvReduce { .. }
        ));

        // Short multi-row batches (`M > 1`) with proven common KV are legally admitted
        // to tiled FlashAttention without any hardcoded `16/8` shape cutoff; calibrated
        // `DevicePhysics` compares FA2 against SplitKvReduce during frontier selection.
        let verify_ctx = ReduceScheduleContext {
            batch_rows: Some(4),
            group_heads: Some(4),
            kv_work_bound: Some(256),
            is_cpu: false,
            has_proven_common_kv: true,
            ..Default::default()
        };
        let verify_sched = schedule_reduce_with_context_for_device_spec(
            &softmax_stmt,
            &target,
            &std_prec,
            &ExactFloorSet::default(),
            &prov,
            &verify_ctx,
        )
        .unwrap();
        assert!(matches!(
            verify_sched.kind,
            ReduceScheduleKind::FlashAttentionTiled { .. }
        ));

        // A ragged per-row KV source requires an independent decode for each row.
        let ragged_prefill_ctx = ReduceScheduleContext {
            batch_rows: Some(64),
            group_heads: Some(4),
            kv_work_bound: None,
            is_cpu: false,
            has_proven_common_kv: false,
            ..Default::default()
        };
        let ragged_prefill = schedule_reduce_with_context_for_device_spec(
            &softmax_stmt,
            &target,
            &std_prec,
            &ExactFloorSet::default(),
            &prov,
            &ragged_prefill_ctx,
        )
        .unwrap();
        assert!(matches!(
            ragged_prefill.kind,
            ReduceScheduleKind::SplitKvReduce { .. }
        ));

        // 4. CPU backend gets its own legal direct implementation (`SerialReduce { preserve_order: false }`).
        let cpu_ctx = ReduceScheduleContext {
            batch_rows: Some(16),
            is_cpu: true,
            ..Default::default()
        };
        let cpu_sched = schedule_reduce_with_context_for_device_spec(
            &softmax_stmt,
            &target,
            &std_prec,
            &ExactFloorSet::default(),
            &prov,
            &cpu_ctx,
        )
        .unwrap();
        assert!(matches!(
            cpu_sched.kind,
            ReduceScheduleKind::SerialReduce {
                preserve_order: false
            }
        ));

        // 5. Tight SMEM budget shrinks FlashAttentionTiled below 64x64 cleanly on proven common KV.
        let (id, caps, mut limits, floor, hier) = target.clone().into_parts();
        limits.max_smem_bytes_per_cta = 24 * 1024;
        limits.max_static_smem_bytes_per_cta = 24 * 1024;
        let tight_target = DeviceSpec::try_new(id, caps, limits, floor, hier).unwrap();
        let tight_ctx = ReduceScheduleContext {
            batch_rows: Some(32),
            kv_work_bound: Some(128),
            is_cpu: false,
            has_proven_common_kv: true,
            ..Default::default()
        };
        let tight_sched = schedule_reduce_with_context_for_device_spec(
            &softmax_stmt,
            &tight_target,
            &std_prec,
            &ExactFloorSet::default(),
            &prov,
            &tight_ctx,
        )
        .unwrap();
        assert!(matches!(
            tight_sched.kind,
            ReduceScheduleKind::FlashAttentionTiled { q_tile, kv_tile, .. }
                if q_tile <= 32 && kv_tile < 64
        ));

        // ExactFloorSet on Return forces SerialReduce even under Standard.
        let floor_return = ExactFloorSet {
            whole_entry: false,
            exact_targets: vec![ObservableTarget::result(0)],
        };
        let exact_reduce = schedule_reduce_for_device_spec(
            &softmax_stmt,
            &target,
            &std_prec,
            &floor_return,
            &prov,
            Some(64),
        )
        .unwrap();
        assert!(matches!(
            exact_reduce.kind,
            ReduceScheduleKind::SerialReduce {
                preserve_order: true
            }
        ));

        // ProductMonoid with pre_prune_body + GumbelPhiloxUpperBound -> SubgroupAndCtaTree
        let sample_stmt = Statement::Reduce {
            domain: WorkDomainId(0),
            iter_domain: iter,
            law: CertifiedLaw::ProductMonoid {
                components: vec![
                    CertifiedLaw::BitOr { dtype: DType::U32 },
                    CertifiedLaw::ArgMax {
                        val_dtype: DType::F32,
                        idx_dtype: DType::U32,
                        tie: TieBreakLaw::LowestIndex,
                        nan: NanPolicy::Propagate,
                    },
                ],
            },
            pre_prune_body: Some(empty_block()),
            prune: Some(PruneCert {
                rule: PruneRule::GumbelPhiloxUpperBound {
                    max_noise_bits: seismic_lang::program::contract::GumbelNoiseBits::CERTIFIED,
                    incumbent_component: 1,
                    base_value: ValId(1),
                    bounded_score: ValId(2),
                },
                profile: PrunePrecisionProfile::Ieee754Binary32WithFtz,
                pre_prune_components: vec![0],
                identity_pruned_components: vec![1],
            }),
            element_body: empty_block(),
            outputs: vec![],
            exact_floor: false,
            precision_target: None,
        };
        let tree = schedule_reduce_for_device_spec(
            &sample_stmt,
            &target,
            &std_prec,
            &ExactFloorSet::default(),
            &prov,
            None,
        )
        .unwrap();
        assert!(matches!(
            tree.kind,
            ReduceScheduleKind::SubgroupAndCtaTree {
                block_threads,
                subgroup_size,
                has_pre_prune: true,
                prune: Some(_),
            } if block_threads > 0 && block_threads % subgroup_size == 0
        ));
    }

    #[test]
    fn scan_selects_serial_wy_and_ssd_preserving_tape_and_checkpoints() {
        let target = test_device_cuda();
        let std_prec = PrecisionContract::default_fidelity_margin();
        let floors = ExactFloorSet::default();
        let prov = DeclaredProvenance::default();
        let iter = IterationDomain::Range {
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(256),
            step: SymExpr::Const(1),
        };
        let tape = vec![TapeOutputDesc {
            tensor: TensorId(9),
            indices: vec![PureExpr::Axis(AxisId(0))],
            dtype: DType::F32,
            precision_target: Some(ObservableTarget::result(0)),
        }];
        let ckpt = vec![CheckpointDesc {
            tensor: TensorId(10),
            stride_steps: Some(SymExpr::Const(64)),
            target: ObservableTarget::Checkpoint(0),
        }];

        let gdn_scan = Statement::Scan {
            domain: WorkDomainId(0),
            iter_domain: iter.clone(),
            law: RecurrenceLaw::Rank1Affine {
                key_dim: SymExpr::Const(128),
                value_dim: SymExpr::Const(128),
                state_dtype: DType::F32,
                per_channel_decay: false,
                q: TensorId(0),
                k: TensorId(1),
                v: TensorId(2),
                decay: TensorId(3),
                beta: TensorId(4),
            },
            segment_reset: None,
            state_in: vec![],
            state_out: vec![],
            tape_outputs: tape.clone(),
            checkpoints: ckpt.clone(),
            exact_floor: false,
            state_precision_target: Some(ObservableTarget::Checkpoint(0)),
        };

        // Long sequence -> WyChunkedScan preserving tape & checkpoints
        let wy = schedule_scan_for_device_spec(&gdn_scan, &target, &std_prec, &floors, &prov)
            .unwrap();
        match wy.kind {
            ScanScheduleKind::WyChunkedScan {
                law_kind,
                tape_outputs,
                checkpoints,
                ..
            } => {
                assert_eq!(law_kind, WyLawKind::ScalarDecayRank1Affine);
                assert_eq!(tape_outputs.len(), 1);
                assert_eq!(checkpoints.len(), 1);
            }
            other => panic!("expected WyChunkedScan, got {other:?}"),
        }

        // CPU target with max_smem_bytes_per_cta == 0 MUST NOT treat 0 as infinite SMEM!
        let cpu_target = test_device_cpu(0);
        let cpu_scan =
            schedule_scan_for_device_spec(&gdn_scan, &cpu_target, &std_prec, &floors, &prov)
                .unwrap();
        assert!(matches!(
            cpu_scan.kind,
            ScanScheduleKind::SerialScan {
                reason: SerialScanReason::InsufficientSmem,
                ..
            }
        ));

        // Short static sequence (len == 1) -> SerialScan(ShortSequence)
        let mut short_scan = gdn_scan.clone();
        if let Statement::Scan {
            ref mut iter_domain,
            ..
        } = short_scan
        {
            *iter_domain = IterationDomain::Range {
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(1),
                step: SymExpr::Const(1),
            };
        }
        let short_res =
            schedule_scan_for_device_spec(&short_scan, &target, &std_prec, &floors, &prov)
                .unwrap();
        assert!(matches!(
            short_res.kind,
            ScanScheduleKind::SerialScan {
                reason: SerialScanReason::ShortSequence,
                ..
            }
        ));

        // Exact -> SerialScan(ExactPrecision)
        let exact = schedule_scan_for_device_spec(
            &gdn_scan,
            &target,
            &PrecisionContract::Exact,
            &floors,
            &prov,
        )
        .unwrap();
        assert!(matches!(
            exact.kind,
            ScanScheduleKind::SerialScan {
                reason: SerialScanReason::ExactPrecision,
                ..
            }
        ));

        // DiagonalAffine -> SsdChunkedScan
        let ssm_scan = Statement::Scan {
            domain: WorkDomainId(0),
            iter_domain: iter,
            law: RecurrenceLaw::DiagonalAffine {
                state_dim: SymExpr::Const(64),
                channel_dim: SymExpr::Const(64),
                state_dtype: DType::F32,
                decay: TensorId(0),
                input_proj: TensorId(1),
                output_proj: TensorId(2),
                input: TensorId(3),
            },
            segment_reset: None,
            state_in: vec![],
            state_out: vec![],
            tape_outputs: tape,
            checkpoints: ckpt,
            exact_floor: false,
            state_precision_target: None,
        };
        let ssd = schedule_scan_for_device_spec(&ssm_scan, &target, &std_prec, &floors, &prov)
            .unwrap();
        assert!(matches!(ssd.kind, ScanScheduleKind::SsdChunkedScan { .. }));
    }

    #[test]
    fn protocol_graph_pins_ring_peek_acquire_and_enforces_single_lease_drain() {
        let zero = PureExpr::Const(ReferenceScalar::U32(0));
        let ring = RingId(0);
        let l_flight = LeaseValId(1);
        let l_ready = LeaseValId(2);
        let l_to = LeaseValId(3);
        let l_cancel = LeaseValId(4);

        let block = ComputationBlock {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (
                    StmtId(0),
                    Statement::Publish {
                        scope: ControlScopeId(0),
                        tensors: vec![TensorId(0)],
                        publish_scope: PublishScope::BatchLocal,
                    },
                ),
                (
                    StmtId(1),
                    Statement::RingSignal {
                        scope: ControlScopeId(0),
                        ring,
                        record: zero.clone(),
                        lane: zero.clone(),
                        epoch: zero.clone(),
                        payload_tensors: vec![TensorId(0)],
                        lease_out: l_flight,
                    },
                ),
                (
                    StmtId(2),
                    Statement::RingPeek {
                        scope: ControlScopeId(0),
                        ring,
                        record: zero.clone(),
                        lane: zero.clone(),
                        epoch: zero.clone(),
                        status_out: ValId(99),
                    },
                ),
                (
                    StmtId(3),
                    Statement::RingAwait {
                        scope: ControlScopeId(0),
                        ring,
                        lease_in: l_flight,
                        timeout_cycles: None,
                        ready_arm: RingReadyArm {
                            lease_out: l_ready,
                            ready_views: vec![TensorId(0)],
                            body: ComputationBlock {
                                stmts: vec![(
                                    StmtId(4),
                                    Statement::RingRetire {
                                        scope: ControlScopeId(0),
                                        ring,
                                        lease_in: l_ready,
                                    },
                                )],
                                ..empty_block()
                            },
                        },
                        timed_out_arm: RingDrainingArm {
                            lease_out: l_to,
                            body: ComputationBlock {
                                stmts: vec![(
                                    StmtId(5),
                                    Statement::RingDrain {
                                        scope: ControlScopeId(0),
                                        ring,
                                        lease_in: l_to,
                                    },
                                )],
                                ..empty_block()
                            },
                        },
                        cancelled_arm: RingDrainingArm {
                            lease_out: l_cancel,
                            body: ComputationBlock {
                                stmts: vec![(
                                    StmtId(6),
                                    Statement::RingDrain {
                                        scope: ControlScopeId(0),
                                        ring,
                                        lease_in: l_cancel,
                                    },
                                )],
                                ..empty_block()
                            },
                        },
                        joins: vec![],
                    },
                ),
            ],
            yields: vec![],
            local_scratches: vec![],
        };

        let graph = protocol::block_protocol(&block, &[], &[]).unwrap();
        assert_eq!(graph.topo_order.len(), graph.nodes.len());

        let peek = graph
            .nodes
            .iter()
            .find(|n| matches!(n.op, ProtocolOp::RingPeek { .. }))
            .expect("RingPeek node");
        assert_eq!(peek.memory_effect, MemoryEffect::AcquireRead);
        assert!(peek.forbid_cse);
        assert!(peek.forbid_licm_hoist);

        let drains: Vec<_> = graph
            .nodes
            .iter()
            .filter(|n| {
                matches!(
                    n.op,
                    ProtocolOp::RingDrain {
                        single_record_epoch: true,
                        ..
                    }
                )
            })
            .collect();
        assert_eq!(drains.len(), 2);

        // Draining a Ready lease must be rejected!
        let bad_drain_block = ComputationBlock {
            stmts: vec![(
                StmtId(10),
                Statement::RingDrain {
                    scope: ControlScopeId(0),
                    ring,
                    lease_in: l_ready,
                },
            )],
            ..empty_block()
        };
        assert_eq!(
            protocol::block_protocol(&bad_drain_block, &[(l_ready, ring, LeaseState::Ready)], &[]),
            Err(ProtocolGraphError::InvalidLeaseState {
                stmt_id: StmtId(10),
                lease: l_ready,
                expected: LeaseState::Draining,
                found: LeaseState::Ready,
            })
        );
    }

    #[test]
    fn collective_requirement_retains_checked_payload_precision_and_protocol_order() {
        use seismic_lang::program::{CollectiveOp, MemoryScope, RankId, ReduceOp};

        let make_coll = |elems: i64, exact_floor: bool| Statement::Collective {
            scope: ControlScopeId(0),
            op: CollectiveOp::AllReduce(ReduceOp::Sum),
            src: TensorId(0),
            dst: TensorId(1),
            elem_count: SymExpr::Const(elems),
            dtype: DType::F32,
            ranks: vec![RankId(0), RankId(1), RankId(2), RankId(3)],
            peer_rank: None,
            memory_scope: MemoryScope::MultiGpu,
            exact_floor,
            precision_target: None,
        };

        let std_prec = PrecisionContract::default_fidelity_margin();
        let floors = ExactFloorSet::default();

        let extract = |stmt: &Statement| {
            CollectiveRequirement::from_statement(
                stmt, None, &ValEquiv::default(), &std_prec, &floors, &Default::default(),
            )
        };
        let small = extract(&make_coll(1024, false)).unwrap();
        assert_eq!(small.payload_bytes, 4096);
        assert_eq!(small.world_size, 4);
        assert!(!small.deterministic_order);
        let strict = extract(&make_coll(1024, true)).unwrap();
        assert!(strict.deterministic_order);
        for invalid in [-1, i64::MAX] {
            assert_eq!(
                extract(&make_coll(invalid, false)),
                Err(CollectiveRequirementError::UnknownPayloadBytes)
            );
        }

        // Protocol graph connects Publish -> Collective -> downstream ordering
        let block = ComputationBlock {
            stmts: vec![
                (
                    StmtId(0),
                    Statement::Publish {
                        scope: ControlScopeId(0),
                        tensors: vec![TensorId(0)],
                        publish_scope: PublishScope::BatchLocal,
                    },
                ),
                (StmtId(1), make_coll(1024, false)),
            ],
            ..empty_block()
        };
        let pg = protocol::block_protocol(&block, &[], &[]).expect("protocol graph with collective");
        assert_eq!(pg.nodes.len(), 2);
        assert!(pg
            .edges
            .iter()
            .any(|e| e.kind == ProtocolEdgeKind::PublishToConsumer(TensorId(0))));
    }

    fn make_phys_view(
        id: TensorId,
        storage: seismic_loop_ir::StorageId,
        repr_name: &str,
        dtype: DType,
        extents: Vec<i64>,
        role: seismic_loop_ir::TensorRole,
    ) -> seismic_loop_ir::compute::ViewDecl {
        let repr = representation(repr_name).unwrap();
        let mut strides = vec![SymExpr::Const(1); extents.len()];
        let mut running = 1i64;
        for i in (0..extents.len()).rev() {
            strides[i] = SymExpr::Const(running);
            running *= extents[i].max(1);
        }
        seismic_loop_ir::compute::ViewDecl::Physical {
            id,
            view: seismic_loop_ir::PhysicalView {
                storage,
                repr,
                decoded_dtype: dtype,
                extents: extents.into_iter().map(SymExpr::Const).collect(),
                strides,
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: seismic_loop_ir::StorageAccess::DeviceReadWrite,
                slab: None,
            },
            layout: seismic_lang::program::TractableLayout {
                modes: vec![],
                is_canonical_contiguous: true,
                min_origin_align_bytes: dtype.bytes().max(1) as u32,
            },
            granularity: seismic_lang::program::WriteGranularity {
                data_word_elems: 1,
                data_word_bytes: dtype.bytes().max(1) as u32,
                scale_block_elems: None,
                scale_block_bytes: None,
                packed_axis: None,
            },
            role,
        }
    }

    fn cuda_caps(batch_m: u32) -> seismic_operand::TargetCapabilities {
        seismic_operand::TargetCapabilities::from_backend(
            BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m,
        )
    }

    fn make_program(
        views: Vec<seismic_loop_ir::compute::ViewDecl>,
        params: Vec<seismic_loop_ir::RegionParam>,
        stmts: Vec<(StmtId, Statement)>,
        work_domains: Vec<seismic_loop_ir::WorkDomainRecord>,
    ) -> seismic_loop_ir::compute::Computation {
        seismic_loop_ir::compute::Computation {
            dim_facts: Default::default(),
            extent_bounds: Vec::new(),
            source_hash: 0x51a0_0001,
            params,
            views,
            rings: vec![],
            lease_params: vec![],
            lease_returns: vec![],
            body: ComputationBlock {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts,
                yields: vec![],
                local_scratches: vec![],
            },
            result: seismic_loop_ir::RegionValue::Scalar(
                PureExpr::Const(ReferenceScalar::I32(0)),
                DType::I32,
            ),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            exact_floors: ExactFloorSet::default(),
            provenance: DeclaredProvenance::default(),
            work_domains,
        }
    }

    #[test]
    fn plan_graph_forbids_pairing_across_intervening_write_or_alias_and_pairs_when_clean() {
        use seismic_loop_ir::{StorageId, TensorRole, WorkDomainKind, WorkDomainRecord, WorkDomainStatus};

        let target = test_device_cuda();
        let std_prec = PrecisionContract::default_fidelity_margin();

        let shared_xform = InputTransform {
            profile: InputTransformProfile::PreQuantizeActI8Symmetric,
            source_view: TensorId(0),
            source_version: 1,
            group_size: 32,
        };

        let mut c1 = make_contract(TensorId(1), Some(shared_xform), false, false);
        c1.domain = WorkDomainId(1);
        c1.outputs = vec![(ValId(1), DType::F32)];
        let mut c2 = make_contract(TensorId(2), Some(shared_xform), false, false);
        c2.domain = WorkDomainId(2);
        c2.outputs = vec![(ValId(2), DType::F32)];

        // Alias tensor TensorId(4) shares StorageId(0) with activation TensorId(0)!
        let views = vec![
            make_phys_view(TensorId(0), StorageId(0), "bf16", DType::BF16, vec![64, 1024], TensorRole::Input),
            make_phys_view(TensorId(1), StorageId(1), "bf16", DType::BF16, vec![1024, 1024], TensorRole::Input),
            make_phys_view(TensorId(2), StorageId(2), "bf16", DType::BF16, vec![1024, 1024], TensorRole::Input),
            make_phys_view(TensorId(4), StorageId(0), "bf16", DType::BF16, vec![64, 1024], TensorRole::InOut),
        ];
        let params = vec![
            seismic_loop_ir::RegionParam::Tensor(TensorId(0)),
            seismic_loop_ir::RegionParam::Tensor(TensorId(1)),
            seismic_loop_ir::RegionParam::Tensor(TensorId(2)),
            seismic_loop_ir::RegionParam::Tensor(TensorId(4)),
        ];
        let domains = vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(2),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ];

        // Case A: Clean sibling contractions (no intervening write) -> paired into 1 group!
        let clean_prog = make_program(
            views.clone(),
            params.clone(),
            vec![
                (StmtId(10), Statement::Contract(c1.clone())),
                (StmtId(11), Statement::Contract(c2.clone())),
            ],
            domains.clone(),
        );
        let clean_plan =
            build_plan_graph_for_device_spec(&clean_prog, &target, &std_prec, Some(64), None)
                .expect("clean plan graph");
        assert_eq!(clean_plan.ops.len(), 2);
        assert_eq!(clean_plan.paired_contractions.len(), 1);
        assert!(clean_plan.paired_contractions[0].is_paired());
        assert_eq!(
            clean_plan.paired_contractions[0].stmt_ids,
            vec![StmtId(10), StmtId(11)]
        );
        assert_eq!(
            clean_plan.paired_contractions[0].shared_transform,
            Some(shared_xform)
        );

        // Case B: Intervening direct Store to TensorId(0) -> MUST NOT pair (even with identical source_version)!
        let direct_write_prog = make_program(
            views.clone(),
            params.clone(),
            vec![
                (StmtId(10), Statement::Contract(c1.clone())),
                (
                    StmtId(15),
                    Statement::Store {
                        scope: ControlScopeId(0),
                        tensor: TensorId(0),
                        indices: vec![
                            PureExpr::Const(ReferenceScalar::U32(0)),
                            PureExpr::Const(ReferenceScalar::U32(0)),
                        ],
                        value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                    },
                ),
                (StmtId(11), Statement::Contract(c2.clone())),
            ],
            domains.clone(),
        );
        let direct_write_plan = build_plan_graph_for_device_spec(
            &direct_write_prog,
            &target,
            &std_prec,
            Some(64),
            None,
        )
        .expect("direct write plan graph");
        assert_eq!(direct_write_plan.ops.len(), 3);
        assert_eq!(direct_write_plan.paired_contractions.len(), 2);
        assert!(!direct_write_plan.paired_contractions[0].is_paired());
        assert!(!direct_write_plan.paired_contractions[1].is_paired());
        assert_ne!(
            direct_write_plan.ops[0].effects.reads[0].tensor_version,
            direct_write_plan.ops[2].effects.reads[0].tensor_version
        );

        // Case C: Intervening Store to ALIASING tensor TensorId(4) (same StorageId(0)) -> MUST NOT pair!
        let alias_write_prog = make_program(
            views,
            params,
            vec![
                (StmtId(10), Statement::Contract(c1)),
                (
                    StmtId(16),
                    Statement::Store {
                        scope: ControlScopeId(0),
                        tensor: TensorId(4),
                        indices: vec![
                            PureExpr::Const(ReferenceScalar::U32(0)),
                            PureExpr::Const(ReferenceScalar::U32(0)),
                        ],
                        value: PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits())),
                    },
                ),
                (StmtId(11), Statement::Contract(c2)),
            ],
            domains,
        );
        let alias_write_plan = build_plan_graph_for_device_spec(
            &alias_write_prog,
            &target,
            &std_prec,
            Some(64),
            None,
        )
        .expect("alias write plan graph");
        assert_eq!(alias_write_plan.ops.len(), 3);
        assert_eq!(alias_write_plan.paired_contractions.len(), 2);
        assert!(!alias_write_plan.paired_contractions[0].is_paired());
        assert!(!alias_write_plan.paired_contractions[1].is_paired());
        assert_ne!(
            alias_write_plan.ops[0].effects.reads[0].storage_version,
            alias_write_plan.ops[2].effects.reads[0].storage_version
        );
    }

    #[test]
    fn plan_graph_preserves_stmt_ids_and_control_guards_for_conditional_ops() {
        use seismic_lang::program::{CollectiveOp, MemoryScope, RankId, ReduceOp};
        use seismic_loop_ir::{StorageId, TensorRole, WorkDomainKind, WorkDomainRecord, WorkDomainStatus};

        let target = test_device_cuda();
        let std_prec = PrecisionContract::default_fidelity_margin();
        let curve = LinkCurve::from_transports(
            vec![TransportCurve {
                mechanism: CollectiveTransport::DirectP2p,
                latency_us: 2.0,
                bandwidth_gb_s: 50.0,
                deterministic_order: true,
            }],
            4,
        );

        let shared_xform = InputTransform {
            profile: InputTransformProfile::PreQuantizeActI8Symmetric,
            source_view: TensorId(0),
            source_version: 1,
            group_size: 32,
        };
        let cond_expr = PureExpr::Val(ValId(50));

        let contract_then = make_contract(TensorId(1), Some(shared_xform), false, false);
        let contract_else = make_contract(TensorId(2), Some(shared_xform), false, false);
        let iter = IterationDomain::Range {
            axis: AxisId(3),
            start: SymExpr::Const(0),
            end: SymExpr::Const(128),
            step: SymExpr::Const(1),
        };
        let reduce_stmt = Statement::Reduce {
            domain: WorkDomainId(1),
            iter_domain: iter.clone(),
            law: CertifiedLaw::Sum { dtype: DType::F32 },
            pre_prune_body: None,
            prune: None,
            element_body: empty_block(),
            outputs: vec![ReduceOutput::Scalar {
                dst: ValId(10),
                dtype: DType::F32,
            }],
            exact_floor: false,
            precision_target: None,
        };
        let scan_stmt = Statement::Scan {
            domain: WorkDomainId(2),
            iter_domain: iter,
            law: RecurrenceLaw::DiagonalAffine {
                state_dim: SymExpr::Const(64),
                channel_dim: SymExpr::Const(64),
                state_dtype: DType::F32,
                decay: TensorId(0),
                input_proj: TensorId(1),
                output_proj: TensorId(2),
                input: TensorId(3),
            },
            segment_reset: None,
            state_in: vec![],
            state_out: vec![],
            tape_outputs: vec![],
            checkpoints: vec![],
            exact_floor: false,
            state_precision_target: None,
        };
        let coll_stmt = Statement::Collective {
            scope: ControlScopeId(2),
            op: CollectiveOp::AllReduce(ReduceOp::Sum),
            src: TensorId(0),
            dst: TensorId(3),
            elem_count: SymExpr::Const(256),
            dtype: DType::F32,
            ranks: vec![RankId(0), RankId(1)],
            peer_rank: None,
            memory_scope: MemoryScope::MultiGpu,
            exact_floor: false,
            precision_target: None,
        };

        let prog = make_program(
            vec![
                make_phys_view(TensorId(0), StorageId(0), "bf16", DType::BF16, vec![64, 1024], TensorRole::Input),
                make_phys_view(TensorId(1), StorageId(1), "bf16", DType::BF16, vec![1024, 1024], TensorRole::Input),
                make_phys_view(TensorId(2), StorageId(2), "bf16", DType::BF16, vec![1024, 1024], TensorRole::Input),
                make_phys_view(TensorId(3), StorageId(3), "f32", DType::F32, vec![256], TensorRole::Output),
            ],
            vec![
                seismic_loop_ir::RegionParam::Scalar(ValId(50), DType::Bool),
                seismic_loop_ir::RegionParam::Tensor(TensorId(0)),
                seismic_loop_ir::RegionParam::Tensor(TensorId(1)),
                seismic_loop_ir::RegionParam::Tensor(TensorId(2)),
                seismic_loop_ir::RegionParam::Tensor(TensorId(3)),
            ],
            vec![(
                StmtId(100),
                Statement::If {
                    cond: cond_expr.clone(),
                    then_block: ComputationBlock {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(0),
                        stmts: vec![
                            (StmtId(101), Statement::Contract(contract_then)),
                            (StmtId(102), reduce_stmt),
                        ],
                        ..empty_block()
                    },
                    else_block: ComputationBlock {
                        scope: ControlScopeId(2),
                        domain: WorkDomainId(0),
                        stmts: vec![
                            (StmtId(103), Statement::Contract(contract_else)),
                            (StmtId(104), scan_stmt),
                            (StmtId(105), coll_stmt),
                        ],
                        ..empty_block()
                    },
                    joins: vec![],
                },
            )],
            vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        );

        let plan =
            build_plan_graph_for_device_spec(&prog, &target, &std_prec, Some(64), Some(&curve))
                .expect("conditional plan graph");

        // Exact program order preserved across then + else branches.
        let ordered_sids: Vec<StmtId> = plan.ops.iter().map(|o| o.stmt_id).collect();
        assert_eq!(
            ordered_sids,
            vec![StmtId(101), StmtId(102), StmtId(103), StmtId(104), StmtId(105)]
        );

        // Conditional contracts in opposite branches MUST NOT be paired!
        assert_eq!(plan.paired_contractions.len(), 2);
        assert!(!plan.paired_contractions[0].is_paired());
        assert!(!plan.paired_contractions[1].is_paired());

        // Guards preserved for every conditional op.
        for sid in [StmtId(101), StmtId(102)] {
            let op = plan.op_for_stmt(sid).expect("then op");
            assert_eq!(
                op.guards,
                vec![ControlGuard::IfThen {
                    stmt_id: StmtId(100),
                    cond: cond_expr.clone(),
                }]
            );
        }
        for sid in [StmtId(103), StmtId(104), StmtId(105)] {
            let op = plan.op_for_stmt(sid).expect("else op");
            assert_eq!(
                op.guards,
                vec![ControlGuard::IfElse {
                    stmt_id: StmtId(100),
                    cond: cond_expr.clone(),
                }]
            );
        }
    }

    #[test]
    fn plan_graph_collective_requirements_are_independent_of_transport_prices() {
        use seismic_lang::program::{CollectiveOp, MemoryScope, RankId, ReduceOp};
        use seismic_loop_ir::{
            RegionParam, StorageId, TensorRole, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };

        let target = test_device_cuda();
        let opts = crate::ScheduleProgramOptions::for_tests();

        let p2p = TransportCurve {
            mechanism: CollectiveTransport::DirectP2p,
            latency_us: 2.0,
            bandwidth_gb_s: 20.0,
            deterministic_order: false,
        };
        let ring_dma = TransportCurve {
            mechanism: CollectiveTransport::RingDma,
            latency_us: 18.0,
            bandwidth_gb_s: 200.0,
            deterministic_order: true,
        };
        let curve = LinkCurve::from_transports(vec![p2p, ring_dma], 8);

        let build_coll_prog = |elems: i64| {
            make_program(
                vec![
                    make_phys_view(TensorId(0), StorageId(0), "f32", DType::F32, vec![elems], TensorRole::Input),
                    make_phys_view(TensorId(1), StorageId(1), "f32", DType::F32, vec![elems], TensorRole::Output),
                ],
                vec![RegionParam::Tensor(TensorId(0)), RegionParam::Tensor(TensorId(1))],
                vec![
                    (
                        StmtId(1),
                        Statement::Publish {
                            scope: ControlScopeId(0),
                            tensors: vec![TensorId(0)],
                            publish_scope: PublishScope::BatchLocal,
                        },
                    ),
                    (
                        StmtId(2),
                        Statement::Collective {
                            scope: ControlScopeId(0),
                            op: CollectiveOp::AllReduce(ReduceOp::Sum),
                            src: TensorId(0),
                            dst: TensorId(1),
                            elem_count: SymExpr::Const(elems),
                            dtype: DType::F32,
                            ranks: vec![RankId(0), RankId(1), RankId(2), RankId(3)],
                            peer_rank: None,
                            memory_scope: MemoryScope::MultiGpu,
                            exact_floor: false,
                            precision_target: None,
                        },
                    ),
                ],
                vec![WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                }],
            )
        };

        // Without LinkCurve, multi-rank collective fails closed.
        let small_prog = build_coll_prog(1024);
        assert!(build_plan_graph_for_device_spec(
            &small_prog, &target, &opts.precision, Some(1), None,
        ).is_err());
        let small = build_plan_graph_for_device_spec(
            &small_prog, &target, &opts.precision, Some(1), Some(&curve),
        ).expect("small collective");
        assert_eq!(small.ops.len(), 2);
        let small_colls: Vec<_> = small.collectives().collect();
        assert_eq!(small_colls.len(), 1);
        assert_eq!(small_colls[0].0, StmtId(2));
        assert_eq!(small_colls[0].1.payload_bytes, 4096);
        let other = LinkCurve::from_transports(vec![ring_dma], 8);
        let repriced = build_plan_graph_for_device_spec(
            &small_prog, &target, &opts.precision, Some(1), Some(&other),
        ).expect("repriced collective");
        assert_eq!(small_colls, repriced.collectives().collect::<Vec<_>>());

        let large_prog = build_coll_prog(4 * 1024 * 1024);
        let large = build_plan_graph_for_device_spec(
            &large_prog, &target, &opts.precision, Some(1), Some(&curve),
        ).expect("large collective");
        let large_colls: Vec<_> = large.collectives().collect();
        assert_eq!(large_colls[0].1.payload_bytes, 16 * 1024 * 1024);
    }

    #[test]
    fn plan_graph_preserves_all_decisions_for_attention_gdn_and_paired_mlp() {
        use seismic_loop_ir::{
            RegionParam, StorageId, TensorRole, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };

        let target = test_device_cuda();
        let opts = crate::ScheduleProgramOptions::for_tests();

        // 1. Attention OnlineSoftmaxMerge: FlashAttentionTiled (prefill M=64) & SplitKvReduce (decode M=1)
        let attn_prog = make_program(
            vec![
                make_phys_view(TensorId(0), StorageId(0), "f32", DType::F32, vec![1024], TensorRole::Input),
                make_phys_view(TensorId(3), StorageId(1), "f32", DType::F32, vec![1024, 128], TensorRole::Input),
                make_phys_view(TensorId(4), StorageId(2), "f32", DType::F32, vec![1], TensorRole::Output),
            ],
            vec![
                RegionParam::Tensor(TensorId(0)),
                RegionParam::Tensor(TensorId(3)),
                RegionParam::Tensor(TensorId(4)),
            ],
            vec![
                (
                    StmtId(10),
                    Statement::Reduce {
                        domain: WorkDomainId(1),
                        iter_domain: IterationDomain::Range {
                            axis: AxisId(0),
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(1024),
                            step: SymExpr::Const(1),
                        },
                        law: CertifiedLaw::OnlineSoftmaxMerge {
                            pivot_dtype: DType::F32,
                            accum_dtype: DType::F32,
                            homomorphism: SoftmaxHomomorphism::Exp2,
                            value_extents: vec![SymExpr::Const(128)],
                            pv_value_map: Some(PvContractDesc {
                                history_kv: None,
                                value_tensor: TensorId(3),
                                aux_planes: vec![],
                                value_access_map: vec![],
                                head_dim: SymExpr::Const(128),
                            }),
                            summary_maps: vec![
                                SoftmaxSummaryKind::MaxScore,
                                SoftmaxSummaryKind::SumExp,
                                SoftmaxSummaryKind::ValidBit,
                            ],
                            sink: None,
                            nan: NanPolicy::Propagate,
                        },
                        pre_prune_body: None,
                        prune: None,
                        element_body: ComputationBlock {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            stmts: vec![(
                                StmtId(11),
                                Statement::Load {
                                    scope: ControlScopeId(1),
                                    dst: ValId(1),
                                    tensor: TensorId(0),
                                    indices: vec![PureExpr::Axis(AxisId(0))],
                                    dtype: DType::F32,
                                    component: None,
                                },
                            )],
                            yields: vec![seismic_loop_ir::RegionValue::Scalar(
                                PureExpr::Val(ValId(1)),
                                DType::F32,
                            )],
                            ..empty_block()
                        },
                        outputs: vec![ReduceOutput::Scalar {
                            dst: ValId(2),
                            dtype: DType::F32,
                        }],
                        exact_floor: false,
                        precision_target: Some(ObservableTarget::result(0)),
                    },
                ),
                (
                    StmtId(12),
                    Statement::Store {
                        scope: ControlScopeId(0),
                        tensor: TensorId(4),
                        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                        value: PureExpr::Val(ValId(2)),
                    },
                ),
            ],
            vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::AssociativeReduce,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        );

        let prefill = build_plan_graph_for_device_spec(
            &attn_prog, &target, &opts.precision, Some(64), None,
        ).expect("plan graph");
        assert_eq!(prefill.ops.len(), 2);
        assert_eq!(prefill.ops[0].stmt_id, StmtId(10));
        assert_eq!(prefill.ops[1].stmt_id, StmtId(12));
        assert!(matches!(
            prefill.reductions().next().unwrap().1.kind,
            ReduceScheduleKind::FlashAttentionTiled { .. }
        ));

        let decode = build_plan_graph_for_device_spec(
            &attn_prog, &target, &opts.precision, Some(1), None,
        ).expect("plan graph");
        assert_eq!(decode.ops.len(), 2);
        assert_eq!(decode.ops[0].stmt_id, StmtId(10));
        assert_eq!(decode.ops[1].stmt_id, StmtId(12));
        assert!(matches!(
            decode.reductions().next().unwrap().1.kind,
            ReduceScheduleKind::SplitKvReduce { .. }
        ));

        // 2. Gated Delta Net Rank1Affine Scan: WyChunkedScan (Standard) vs SerialScan (Exact)
        let gdn_prog = make_program(
            vec![
                make_phys_view(TensorId(0), StorageId(0), "f32", DType::F32, vec![64, 16], TensorRole::Input),
                make_phys_view(TensorId(1), StorageId(1), "f32", DType::F32, vec![64, 16], TensorRole::Input),
                make_phys_view(TensorId(2), StorageId(2), "f32", DType::F32, vec![64, 16], TensorRole::Input),
                make_phys_view(TensorId(3), StorageId(3), "f32", DType::F32, vec![64], TensorRole::Input),
                make_phys_view(TensorId(4), StorageId(4), "f32", DType::F32, vec![64], TensorRole::Input),
                make_phys_view(TensorId(5), StorageId(5), "f32", DType::F32, vec![64, 16], TensorRole::Output),
            ],
            vec![
                RegionParam::Tensor(TensorId(0)),
                RegionParam::Tensor(TensorId(1)),
                RegionParam::Tensor(TensorId(2)),
                RegionParam::Tensor(TensorId(3)),
                RegionParam::Tensor(TensorId(4)),
                RegionParam::Tensor(TensorId(5)),
            ],
            vec![(
                StmtId(20),
                Statement::Scan {
                    domain: WorkDomainId(1),
                    iter_domain: IterationDomain::Range {
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(64),
                        step: SymExpr::Const(1),
                    },
                    law: RecurrenceLaw::Rank1Affine {
                        key_dim: SymExpr::Const(16),
                        value_dim: SymExpr::Const(16),
                        state_dtype: DType::F32,
                        per_channel_decay: false,
                        q: TensorId(0),
                        k: TensorId(1),
                        v: TensorId(2),
                        decay: TensorId(3),
                        beta: TensorId(4),
                    },
                    segment_reset: None,
                    state_in: vec![],
                    state_out: vec![],
                    tape_outputs: vec![TapeOutputDesc {
                        tensor: TensorId(5),
                        indices: vec![PureExpr::Axis(AxisId(0))],
                        dtype: DType::F32,
                        precision_target: Some(ObservableTarget::result(0)),
                    }],
                    checkpoints: vec![],
                    exact_floor: false,
                    state_precision_target: Some(ObservableTarget::result(0)),
                },
            )],
            vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        );

        let gdn_std = build_plan_graph_for_device_spec(
            &gdn_prog, &target, &opts.precision, Some(1), None,
        ).expect("plan graph");
        assert_eq!(gdn_std.ops.len(), 1);
        assert_eq!(gdn_std.ops[0].stmt_id, StmtId(20));
        assert!(matches!(
            gdn_std.scans().next().unwrap().1.kind,
            ScanScheduleKind::WyChunkedScan { .. }
        ));

        let exact_opts = opts.clone().with_precision(PrecisionContract::Exact);
        let gdn_exact = build_plan_graph_for_device_spec(
            &gdn_prog, &target, &exact_opts.precision, Some(1), None,
        ).expect("plan graph");
        assert_eq!(gdn_exact.ops.len(), 1);
        assert!(matches!(
            gdn_exact.scans().next().unwrap().1.kind,
            ScanScheduleKind::SerialScan {
                reason: SerialScanReason::ExactPrecision,
                ..
            }
        ));

        // 3. Paired gate+up Contractions with shared PreQuantizeActI8Symmetric
        let shared_xform = InputTransform {
            profile: InputTransformProfile::PreQuantizeActI8Symmetric,
            source_view: TensorId(0),
            source_version: 1,
            group_size: 32,
        };
        let make_mlp_contract = |domain: WorkDomainId, rhs: TensorId, out: TensorId, out_val: ValId| {
            let mut spec = make_contract(rhs, Some(shared_xform), false, false);
            spec.domain = domain;
            spec.m_axes = vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(64),
            }];
            spec.n_axes = vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(128),
            }];
            spec.k_axes = vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(128),
            }];
            spec.lhs.access_map = vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))];
            spec.rhs.access_map = vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))];
            spec.outputs = vec![(out_val, DType::F32)];
            spec.epilogue = Some(ContractEpilogue {
                accum_val: out_val,
                body: ComputationBlock {
                    scope: ControlScopeId(1),
                    domain,
                    stmts: vec![(
                        StmtId(out.0 + 900),
                        Statement::Store {
                            scope: ControlScopeId(1),
                            tensor: out,
                            indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(1))],
                            value: PureExpr::Val(out_val),
                        },
                    )],
                    ..empty_block()
                },
                output_tensor: Some(out),
            });
            spec
        };

        let mlp_prog = make_program(
            vec![
                make_phys_view(TensorId(0), StorageId(0), "bf16", DType::BF16, vec![64, 128], TensorRole::Input),
                make_phys_view(TensorId(1), StorageId(1), "bf16", DType::BF16, vec![128, 128], TensorRole::Input),
                make_phys_view(TensorId(2), StorageId(2), "bf16", DType::BF16, vec![128, 128], TensorRole::Input),
                make_phys_view(TensorId(3), StorageId(3), "f32", DType::F32, vec![64, 128], TensorRole::Output),
                make_phys_view(TensorId(4), StorageId(4), "f32", DType::F32, vec![64, 128], TensorRole::Output),
            ],
            vec![
                RegionParam::Tensor(TensorId(0)),
                RegionParam::Tensor(TensorId(1)),
                RegionParam::Tensor(TensorId(2)),
                RegionParam::Tensor(TensorId(3)),
                RegionParam::Tensor(TensorId(4)),
            ],
            vec![
                (
                    StmtId(30),
                    Statement::Contract(make_mlp_contract(
                        WorkDomainId(1),
                        TensorId(1),
                        TensorId(3),
                        ValId(1),
                    )),
                ),
                (
                    StmtId(31),
                    Statement::Contract(make_mlp_contract(
                        WorkDomainId(2),
                        TensorId(2),
                        TensorId(4),
                        ValId(2),
                    )),
                ),
            ],
            vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        );

        let mlp = build_plan_graph_for_device_spec(
            &mlp_prog, &target, &opts.precision, Some(64), None,
        ).expect("plan graph");
        // Each contraction owns its direct terminal store. Extra map ops
        // would duplicate the store and double-charge output traffic.
        assert_eq!(mlp.ops.len(), 2);
        assert_eq!(
            mlp.ops.iter().flat_map(|op| &op.effects.writes)
                .map(|write| write.tensor).collect::<Vec<_>>(),
            [TensorId(3), TensorId(4)]
        );
        assert_eq!(
            mlp
                .ops
                .iter()
                .filter(|op| matches!(op.kind, crate::planning::ScheduledOpKind::Contract { .. }))
                .count(),
            2
        );
        assert_eq!(mlp.paired_contractions.len(), 1);
        assert!(mlp.paired_contractions[0].is_paired());
        assert_eq!(
            mlp.paired_contractions[0].stmt_ids,
            vec![StmtId(30), StmtId(31)]
        );
    }

    #[test]
    fn routed_route_schedules_across_all_backends() {
        use seismic_lang::expr::ExprArena;
        use seismic_lang::program::{
            StorageBacking, TieBreakLaw, ViewBacking, ViewDomain, ViewElem, ViewType,
            WriteGranularity,
        };
        use seismic_loop_ir::compute::{ContractAxis, ContractOperand};
        use seismic_loop_ir::{
            PureBinaryOp, RegionParam, RegionValue, StorageId, TensorRole, WorkDomainKind,
            WorkDomainRecord, WorkDomainStatus,
        };
        let f32_repr = representation("f32").unwrap();
        let make_1d_view_type = |dtype: DType, len: u64| {
            let mut arena = ExprArena::new();
            ViewType {
                domain: ViewDomain::Rectangular(vec![arena.nat(len)]),
                layout: None,
                elem: ViewElem::Scalar(dtype),
                granularity: WriteGranularity {
                    data_word_elems: 1,
                    data_word_bytes: 4,
                    scale_block_elems: None,
                    scale_block_bytes: None,
                    packed_axis: None,
                },
                backing: ViewBacking::Storage(StorageBacking {
                    access: seismic_lang::entry::TensorAccess::Mutable,
                    slab: None,
                    record_addressed: false,
                    aux_plane_params: Vec::new(),
                }),
            }
        };

        // Mirrors `routed_route`'s second `par for row in 0..M` body:
        // - nested `par for e in 0..E { contract for k in 0..H }` writing `local_scratch` `logits[e]`
        // - `max_l = reduce(Max) for e in 0..E { logits[e] }`
        // - `sum_e = reduce(Sum) for e in 0..E { exp(logits[e] - max_l) }`
        // - `top = reduce(TopK<K>) for e in 0..E { (exp(logits[e] - max_l) / sum_e, e) }`
        // - `denom = reduce(Sum) for r in 0..K { top_val[r] }`
        // - `for r in 0..K { routes[row, r] = top_idx[r]; scores[row, r] = top_val[r] / denom; }`
        // - `gate = contract for k in 0..H { (normalized[row, k], shared_router[k]) }`
        // - `coefficient[row] = 1.0 / (1.0 + exp(-gate))`
        let m = 20i64;
        let h = 32i64;
        let e = 4i64;
        let k_top = 2i64;

        let t_norm = TensorId(0);
        let t_router = TensorId(1);
        let t_srouter = TensorId(2);
        let t_routes = TensorId(3);
        let t_scores = TensorId(4);
        let t_coeff = TensorId(5);
        let t_logits = TensorId(6);
        let t_top_val = TensorId(7);
        let t_top_idx = TensorId(8);

        let ax_row = AxisId(0);
        let ax_e = AxisId(1);
        let ax_k_logits = AxisId(2);
        let ax_e_max = AxisId(3);
        let ax_e_sum = AxisId(4);
        let ax_e_top = AxisId(5);
        let ax_r_denom = AxisId(6);
        let ax_r_out = AxisId(7);
        let ax_k_gate = AxisId(8);

        let prog = make_program(
            vec![
                make_phys_view(t_norm, StorageId(0), "f32", DType::F32, vec![m, h], TensorRole::Input),
                make_phys_view(t_router, StorageId(1), "f32", DType::F32, vec![e, h], TensorRole::Input),
                make_phys_view(t_srouter, StorageId(2), "f32", DType::F32, vec![h], TensorRole::Input),
                make_phys_view(t_routes, StorageId(3), "u32", DType::U32, vec![m, k_top], TensorRole::Output),
                make_phys_view(t_scores, StorageId(4), "f32", DType::F32, vec![m, k_top], TensorRole::Output),
                make_phys_view(t_coeff, StorageId(5), "f32", DType::F32, vec![m], TensorRole::Output),
                make_phys_view(t_logits, StorageId(6), "f32", DType::F32, vec![e], TensorRole::Scratch),
                make_phys_view(t_top_val, StorageId(7), "f32", DType::F32, vec![k_top], TensorRole::Scratch),
                make_phys_view(t_top_idx, StorageId(8), "u32", DType::U32, vec![k_top], TensorRole::Scratch),
            ],
            vec![
                RegionParam::Tensor(t_norm),
                RegionParam::Tensor(t_router),
                RegionParam::Tensor(t_srouter),
                RegionParam::Tensor(t_routes),
                RegionParam::Tensor(t_scores),
                RegionParam::Tensor(t_coeff),
            ],
            vec![(
                StmtId(1),
                Statement::ParFor {
                    domain: WorkDomainId(1),
                    axes: vec![IterationDomain::Range {
                        axis: ax_row,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(m),
                        step: SymExpr::Const(1),
                    }],
                    body: ComputationBlock {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(1),
                        local_scratches: vec![t_logits, t_top_val, t_top_idx],
                        stmts: vec![
                            (
                                StmtId(2),
                                Statement::ParFor {
                                    domain: WorkDomainId(2),
                                    axes: vec![IterationDomain::Range {
                                        axis: ax_e,
                                        start: SymExpr::Const(0),
                                        end: SymExpr::Const(e),
                                        step: SymExpr::Const(1),
                                    }],
                                    body: ComputationBlock {
                                        scope: ControlScopeId(2),
                                        domain: WorkDomainId(2),
                                        stmts: vec![
                                            (
                                                StmtId(3),
                                                Statement::Contract(ContractSpec {
                                                    domain: WorkDomainId(3),
                                                    batch_axes: vec![],
                                                    m_axes: vec![ContractAxis {
                                                        axis: ax_row,
                                                        extent: SymExpr::Const(m),
                                                    }],
                                                    n_axes: vec![ContractAxis {
                                                        axis: ax_e,
                                                        extent: SymExpr::Const(e),
                                                    }],
                                                    k_axes: vec![ContractAxis {
                                                        axis: ax_k_logits,
                                                        extent: SymExpr::Const(h),
                                                    }],
                                                    lhs: ContractOperand {
                                                        tensor: t_norm,
                                                        access_map: vec![
                                                            PureExpr::Axis(ax_row),
                                                            PureExpr::Axis(ax_k_logits),
                                                        ],
                                                        use_repr: f32_repr,
                                                        input_transform: None,
                                                        exact_floor: false,
                                                        aux_planes: vec![],
                                                    },
                                                    rhs: ContractOperand {
                                                        tensor: t_router,
                                                        access_map: vec![
                                                            PureExpr::Axis(ax_e),
                                                            PureExpr::Axis(ax_k_logits),
                                                        ],
                                                        use_repr: f32_repr,
                                                        input_transform: None,
                                                        exact_floor: false,
                                                        aux_planes: vec![],
                                                    },
                                                    accum_dtype: DType::F32,
                                                    outputs: vec![(ValId(1), DType::F32)],
                                                    epilogue: None,
                                                    exact_floor: false,
                                                    precision_target: Some(ObservableTarget::result(0)),
                                                }),
                                            ),
                                            (
                                                StmtId(4),
                                                Statement::Store {
                                                    scope: ControlScopeId(2),
                                                    tensor: t_logits,
                                                    indices: vec![PureExpr::Axis(ax_e)],
                                                    value: PureExpr::Val(ValId(1)),
                                                },
                                            ),
                                        ],
                                        ..empty_block()
                                    },
                                },
                            ),
                            (
                                StmtId(5),
                                Statement::Reduce {
                                    domain: WorkDomainId(4),
                                    iter_domain: IterationDomain::Range {
                                        axis: ax_e_max,
                                        start: SymExpr::Const(0),
                                        end: SymExpr::Const(e),
                                        step: SymExpr::Const(1),
                                    },
                                    law: CertifiedLaw::Max {
                                        dtype: DType::F32,
                                        nan: NanPolicy::Propagate,
                                    },
                                    pre_prune_body: None,
                                    prune: None,
                                    element_body: ComputationBlock {
                                        scope: ControlScopeId(3),
                                        domain: WorkDomainId(4),
                                        stmts: vec![(
                                            StmtId(6),
                                            Statement::Load {
                                                scope: ControlScopeId(3),
                                                dst: ValId(2),
                                                tensor: t_logits,
                                                indices: vec![PureExpr::Axis(ax_e_max)],
                                                dtype: DType::F32,
                                                component: None,
                                            },
                                        )],
                                        yields: vec![RegionValue::Scalar(
                                            PureExpr::Val(ValId(2)),
                                            DType::F32,
                                        )],
                                        ..empty_block()
                                    },
                                    outputs: vec![ReduceOutput::Scalar {
                                        dst: ValId(3),
                                        dtype: DType::F32,
                                    }],
                                    exact_floor: false,
                                    precision_target: None,
                                },
                            ),
                            (
                                StmtId(7),
                                Statement::Reduce {
                                    domain: WorkDomainId(5),
                                    iter_domain: IterationDomain::Range {
                                        axis: ax_e_sum,
                                        start: SymExpr::Const(0),
                                        end: SymExpr::Const(e),
                                        step: SymExpr::Const(1),
                                    },
                                    law: CertifiedLaw::Sum { dtype: DType::F32 },
                                    pre_prune_body: None,
                                    prune: None,
                                    element_body: ComputationBlock {
                                        scope: ControlScopeId(4),
                                        domain: WorkDomainId(5),
                                        stmts: vec![(
                                            StmtId(8),
                                            Statement::Load {
                                                scope: ControlScopeId(4),
                                                dst: ValId(4),
                                                tensor: t_logits,
                                                indices: vec![PureExpr::Axis(ax_e_sum)],
                                                dtype: DType::F32,
                                                component: None,
                                            },
                                        )],
                                        yields: vec![RegionValue::Scalar(
                                            PureExpr::Binary {
                                                op: PureBinaryOp::Sub,
                                                lhs: Box::new(PureExpr::Val(ValId(4))),
                                                rhs: Box::new(PureExpr::Val(ValId(3))),
                                                dtype: DType::F32,
                                            },
                                            DType::F32,
                                        )],
                                        ..empty_block()
                                    },
                                    outputs: vec![ReduceOutput::Scalar {
                                        dst: ValId(5),
                                        dtype: DType::F32,
                                    }],
                                    exact_floor: false,
                                    precision_target: None,
                                },
                            ),
                            (
                                StmtId(9),
                                Statement::Reduce {
                                    domain: WorkDomainId(6),
                                    iter_domain: IterationDomain::Range {
                                        axis: ax_e_top,
                                        start: SymExpr::Const(0),
                                        end: SymExpr::Const(e),
                                        step: SymExpr::Const(1),
                                    },
                                    law: CertifiedLaw::TopK {
                                        k: k_top as u32,
                                        tie: TieBreakLaw::HighestIndex,
                                        val_dtype: DType::F32,
                                        idx_dtype: DType::U32,
                                        nan: NanPolicy::Ignore,
                                    },
                                    pre_prune_body: None,
                                    prune: None,
                                    element_body: ComputationBlock {
                                        scope: ControlScopeId(5),
                                        domain: WorkDomainId(6),
                                        stmts: vec![(
                                            StmtId(10),
                                            Statement::Load {
                                                scope: ControlScopeId(5),
                                                dst: ValId(6),
                                                tensor: t_logits,
                                                indices: vec![PureExpr::Axis(ax_e_top)],
                                                dtype: DType::F32,
                                                component: None,
                                            },
                                        )],
                                        yields: vec![
                                            RegionValue::Scalar(
                                                PureExpr::Binary {
                                                    op: PureBinaryOp::Sub,
                                                    lhs: Box::new(PureExpr::Val(ValId(6))),
                                                    rhs: Box::new(PureExpr::Val(ValId(5))),
                                                    dtype: DType::F32,
                                                },
                                                DType::F32,
                                            ),
                                            RegionValue::Scalar(
                                                PureExpr::Axis(ax_e_top),
                                                DType::U32,
                                            ),
                                        ],
                                        ..empty_block()
                                    },
                                    outputs: vec![
                                        ReduceOutput::Tensor {
                                            dst: t_top_val,
                                            view: make_1d_view_type(DType::F32, k_top as u64),
                                        },
                                        ReduceOutput::Tensor {
                                            dst: t_top_idx,
                                            view: make_1d_view_type(DType::U32, k_top as u64),
                                        },
                                    ],
                                    exact_floor: false,
                                    precision_target: None,
                                },
                            ),
                            (
                                StmtId(11),
                                Statement::Reduce {
                                    domain: WorkDomainId(7),
                                    iter_domain: IterationDomain::Range {
                                        axis: ax_r_denom,
                                        start: SymExpr::Const(0),
                                        end: SymExpr::Const(k_top),
                                        step: SymExpr::Const(1),
                                    },
                                    law: CertifiedLaw::Sum { dtype: DType::F32 },
                                    pre_prune_body: None,
                                    prune: None,
                                    element_body: ComputationBlock {
                                        scope: ControlScopeId(6),
                                        domain: WorkDomainId(7),
                                        stmts: vec![(
                                            StmtId(12),
                                            Statement::Load {
                                                scope: ControlScopeId(6),
                                                dst: ValId(7),
                                                tensor: t_top_val,
                                                indices: vec![PureExpr::Axis(ax_r_denom)],
                                                dtype: DType::F32,
                                                component: None,
                                            },
                                        )],
                                        yields: vec![RegionValue::Scalar(
                                            PureExpr::Val(ValId(7)),
                                            DType::F32,
                                        )],
                                        ..empty_block()
                                    },
                                    outputs: vec![ReduceOutput::Scalar {
                                        dst: ValId(8),
                                        dtype: DType::F32,
                                    }],
                                    exact_floor: false,
                                    precision_target: None,
                                },
                            ),
                            (
                                StmtId(13),
                                Statement::SeqFor {
                                    domain: WorkDomainId(8),
                                    axes: vec![IterationDomain::Range {
                                        axis: ax_r_out,
                                        start: SymExpr::Const(0),
                                        end: SymExpr::Const(k_top),
                                        step: SymExpr::Const(1),
                                    }],
                                    body: ComputationBlock {
                                        scope: ControlScopeId(7),
                                        domain: WorkDomainId(8),
                                        stmts: vec![
                                            (
                                                StmtId(14),
                                                Statement::Load {
                                                    scope: ControlScopeId(7),
                                                    dst: ValId(9),
                                                    tensor: t_top_idx,
                                                    indices: vec![PureExpr::Axis(ax_r_out)],
                                                    dtype: DType::U32,
                                                    component: None,
                                                },
                                            ),
                                            (
                                                StmtId(15),
                                                Statement::Load {
                                                    scope: ControlScopeId(7),
                                                    dst: ValId(10),
                                                    tensor: t_top_val,
                                                    indices: vec![PureExpr::Axis(ax_r_out)],
                                                    dtype: DType::F32,
                                                    component: None,
                                                },
                                            ),
                                            (
                                                StmtId(16),
                                                Statement::Store {
                                                    scope: ControlScopeId(7),
                                                    tensor: t_routes,
                                                    indices: vec![
                                                        PureExpr::Axis(ax_row),
                                                        PureExpr::Axis(ax_r_out),
                                                    ],
                                                    value: PureExpr::Val(ValId(9)),
                                                },
                                            ),
                                            (
                                                StmtId(17),
                                                Statement::Store {
                                                    scope: ControlScopeId(7),
                                                    tensor: t_scores,
                                                    indices: vec![
                                                        PureExpr::Axis(ax_row),
                                                        PureExpr::Axis(ax_r_out),
                                                    ],
                                                    value: PureExpr::Binary {
                                                        op: PureBinaryOp::Mul,
                                                        lhs: Box::new(PureExpr::Val(ValId(10))),
                                                        rhs: Box::new(PureExpr::Val(ValId(8))),
                                                        dtype: DType::F32,
                                                    },
                                                },
                                            ),
                                        ],
                                        ..empty_block()
                                    },
                                },
                            ),
                            (
                                StmtId(18),
                                Statement::Contract(ContractSpec {
                                    domain: WorkDomainId(9),
                                    batch_axes: vec![],
                                    m_axes: vec![ContractAxis {
                                        axis: ax_row,
                                        extent: SymExpr::Const(m),
                                    }],
                                    n_axes: vec![],
                                    k_axes: vec![ContractAxis {
                                        axis: ax_k_gate,
                                        extent: SymExpr::Const(h),
                                    }],
                                    lhs: ContractOperand {
                                        tensor: t_norm,
                                        access_map: vec![
                                            PureExpr::Axis(ax_row),
                                            PureExpr::Axis(ax_k_gate),
                                        ],
                                        use_repr: f32_repr,
                                        input_transform: None,
                                        exact_floor: false,
                                        aux_planes: vec![],
                                    },
                                    rhs: ContractOperand {
                                        tensor: t_srouter,
                                        access_map: vec![PureExpr::Axis(ax_k_gate)],
                                        use_repr: f32_repr,
                                        input_transform: None,
                                        exact_floor: false,
                                        aux_planes: vec![],
                                    },
                                    accum_dtype: DType::F32,
                                    outputs: vec![(ValId(11), DType::F32)],
                                    epilogue: None,
                                    exact_floor: false,
                                    precision_target: Some(ObservableTarget::result(0)),
                                }),
                            ),
                            (
                                StmtId(19),
                                Statement::Store {
                                    scope: ControlScopeId(1),
                                    tensor: t_coeff,
                                    indices: vec![PureExpr::Axis(ax_row)],
                                    value: PureExpr::Val(ValId(11)),
                                },
                            ),
                        ],
                        ..empty_block()
                    },
                },
            )],
            vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(3),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(4),
                    kind: WorkDomainKind::AssociativeReduce,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(5),
                    kind: WorkDomainKind::AssociativeReduce,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(6),
                    kind: WorkDomainKind::AssociativeReduce,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(7),
                    kind: WorkDomainKind::AssociativeReduce,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(8),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(9),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        );

        let targets = [
            (
                "cpu",
                test_device_cpu(64 * 1024),
                seismic_operand::TargetCapabilities::from_backend(
                    BackendTarget::Cpu {
                        has_sme2: false,
                        has_avx512_vnni: false,
                        has_neon_sdot: true,
                    },
                    m as u32,
                ),
            ),
            ("cuda", test_device_cuda(), cuda_caps(m as u32)),
            (
                "metal",
                test_device_metal(9),
                seismic_operand::TargetCapabilities::from_backend(
                    BackendTarget::Metal {
                        gpu_family: 9,
                        has_simdgroup_matrix: true,
                        has_nax_int8: false,
                        has_bf16: true,
                    },
                    m as u32,
                ),
            ),
            (
                "vulkan",
                test_device_vulkan(32, false),
                seismic_operand::TargetCapabilities::from_backend(
                    BackendTarget::Vulkan {
                        has_coop_mat: false,
                        has_int8_coop_mat: false,
                        has_int_dot: true,
                        has_bf16: false,
                        subgroup_size: 32,
                    },
                    m as u32,
                ),
            ),
        ];

        for (name, target, caps) in targets {
            for precision in [PrecisionContract::Exact, PrecisionContract::default()] {
                let plan = build_plan_graph_for_device_spec(
                    &prog, &target, &precision, Some(caps.batch_m), None,
                ).unwrap_or_else(|err| panic!("routed_route failed on {name}: {err:?}"));
                assert!(!plan.ops.is_empty());
            }
        }
    }

    #[test]
    fn indistinguishable_sibling_domains_keep_distinct_publication_origins() {
        use seismic_loop_ir::{
            StorageId, TensorRole, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };
        let t_x = TensorId(0);
        let t_w = TensorId(1);
        let t_y_split = TensorId(2);
        let t_y_fused = TensorId(3);
        let flag_val = ValId(0);
        let acc_split = ValId(1);
        let shifted_val = ValId(2);
        let acc_fused = ValId(3);

        let ax_m1 = AxisId(0);
        let ax_n1 = AxisId(1);
        let ax_k1 = AxisId(2);
        let ax_m2 = AxisId(3);
        let ax_n2 = AxisId(4);
        let ax_k2 = AxisId(5);

        let s_split_par = StmtId(10);
        let s_split_contract = StmtId(11);
        let s_split_shift = StmtId(12);
        let s_split_guard = StmtId(13);
        let s_split_store = StmtId(14);
        let s_pub = StmtId(20);
        let s_fused_par = StmtId(30);
        let s_fused_contract = StmtId(31);
        let s_fused_store = StmtId(32);

        let bf16 = representation("bf16").unwrap();
        let make_contract_spec = |domain: WorkDomainId,
                                  ax_m: AxisId,
                                  ax_n: AxisId,
                                  ax_k: AxisId,
                                  out_val: ValId,
                                  epilogue: Option<ContractEpilogue>| {
            ContractSpec {
                domain,
                batch_axes: vec![],
                m_axes: vec![ContractAxis {
                    axis: ax_m,
                    extent: SymExpr::Const(64),
                }],
                n_axes: vec![ContractAxis {
                    axis: ax_n,
                    extent: SymExpr::Const(64),
                }],
                k_axes: vec![ContractAxis {
                    axis: ax_k,
                    extent: SymExpr::Const(64),
                }],
                lhs: ContractOperand {
                    tensor: t_x,
                    access_map: vec![PureExpr::Axis(ax_m), PureExpr::Axis(ax_k)],
                    use_repr: bf16,
                    input_transform: None,
                    exact_floor: false,
                    aux_planes: vec![],
                },
                rhs: ContractOperand {
                    tensor: t_w,
                    access_map: vec![PureExpr::Axis(ax_n), PureExpr::Axis(ax_k)],
                    use_repr: bf16,
                    input_transform: None,
                    exact_floor: false,
                    aux_planes: vec![],
                },
                accum_dtype: DType::F32,
                outputs: vec![(out_val, DType::F32)],
                epilogue,
                precision_target: Some(ObservableTarget::result(0)),
                exact_floor: false,
            }
        };

        // Sibling 1 (SPLIT): 2D ParFor with Contract + post-op Let + guarded Store -> fissioned
        // into a contraction stage and a separate epilogue stage.
        let split_par = Statement::ParFor {
            domain: WorkDomainId(1),
            axes: vec![
                IterationDomain::Range {
                    axis: ax_m1,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(64),
                    step: SymExpr::Const(1),
                },
                IterationDomain::Range {
                    axis: ax_n1,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(64),
                    step: SymExpr::Const(1),
                },
            ],
            body: ComputationBlock {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![
                    (
                        s_split_contract,
                        Statement::Contract(make_contract_spec(
                            WorkDomainId(2),
                            ax_m1,
                            ax_n1,
                            ax_k1,
                            acc_split,
                            None,
                        )),
                    ),
                    (
                        s_split_shift,
                        Statement::Let {
                            dst: shifted_val,
                            dtype: DType::F32,
                            expr: PureExpr::Binary {
                                op: seismic_loop_ir::PureBinaryOp::Add,
                                lhs: Box::new(PureExpr::Val(acc_split)),
                                rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0_f32.to_bits()))),
                                dtype: DType::F32,
                            },
                        },
                    ),
                    (
                        s_split_guard,
                        Statement::If {
                            cond: PureExpr::Binary {
                                op: seismic_loop_ir::PureBinaryOp::Eq,
                                lhs: Box::new(PureExpr::Val(flag_val)),
                                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0))),
                                dtype: DType::Bool,
                            },
                            then_block: ComputationBlock {
                                scope: ControlScopeId(2),
                                domain: WorkDomainId(3),
                                params: vec![],
                                stmts: vec![(
                                    s_split_store,
                                    Statement::Store {
                                        scope: ControlScopeId(2),
                                        tensor: t_y_split,
                                        indices: vec![PureExpr::Axis(ax_m1), PureExpr::Axis(ax_n1)],
                                        value: PureExpr::Val(shifted_val),
                                    },
                                )],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            else_block: ComputationBlock {
                                scope: ControlScopeId(3),
                                domain: WorkDomainId(4),
                                params: vec![],
                                stmts: vec![],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            joins: vec![],
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
        };

        // Publication barrier between the two sibling domains.
        let publish_stmt = Statement::Publish {
            scope: ControlScopeId(0),
            tensors: vec![t_y_split],
            publish_scope: PublishScope::BatchLocal,
        };

        // Sibling 2 (FUSED): identical `[64, 64] x [64, 64]` shape & shared `(X, W)` operands,
        // with absorbed epilogue storing directly to `Y_fused` in one fused node.
        let fused_par = Statement::ParFor {
            domain: WorkDomainId(5),
            axes: vec![
                IterationDomain::Range {
                    axis: ax_m2,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(64),
                    step: SymExpr::Const(1),
                },
                IterationDomain::Range {
                    axis: ax_n2,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(64),
                    step: SymExpr::Const(1),
                },
            ],
            body: ComputationBlock {
                scope: ControlScopeId(4),
                domain: WorkDomainId(5),
                params: vec![],
                stmts: vec![(
                    s_fused_contract,
                    Statement::Contract(make_contract_spec(
                        WorkDomainId(6),
                        ax_m2,
                        ax_n2,
                        ax_k2,
                        acc_fused,
                        Some(ContractEpilogue {
                            accum_val: acc_fused,
                            body: ComputationBlock {
                                scope: ControlScopeId(5),
                                domain: WorkDomainId(7),
                                params: vec![],
                                stmts: vec![(
                                    s_fused_store,
                                    Statement::Store {
                                        scope: ControlScopeId(5),
                                        tensor: t_y_fused,
                                        indices: vec![PureExpr::Axis(ax_m2), PureExpr::Axis(ax_n2)],
                                        value: PureExpr::Val(acc_fused),
                                    },
                                )],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            output_tensor: Some(t_y_fused),
                        }),
                    )),
                )],
                yields: vec![],
                local_scratches: vec![],
            },
        };

        let prog = make_program(
            vec![
                make_phys_view(t_x, StorageId(0), "bf16", DType::F32, vec![64, 64], TensorRole::Input),
                make_phys_view(t_w, StorageId(1), "bf16", DType::F32, vec![64, 64], TensorRole::Input),
                make_phys_view(t_y_split, StorageId(2), "f32", DType::F32, vec![64, 64], TensorRole::Output),
                make_phys_view(t_y_fused, StorageId(3), "f32", DType::F32, vec![64, 64], TensorRole::Output),
            ],
            vec![
                seismic_loop_ir::RegionParam::Scalar(flag_val, DType::U32),
                seismic_loop_ir::RegionParam::Tensor(t_x),
                seismic_loop_ir::RegionParam::Tensor(t_w),
                seismic_loop_ir::RegionParam::Tensor(t_y_split),
                seismic_loop_ir::RegionParam::Tensor(t_y_fused),
            ],
            vec![
                (s_split_par, split_par),
                (s_pub, publish_stmt),
                (s_fused_par, fused_par),
            ],
            vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(3),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(4),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(5),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(6),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(7),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        );

        let target = test_device_cuda();
        let plan = build_plan_graph_for_device_spec(
            &prog, &target, &PrecisionContract::default(), Some(64), None,
        ).expect("sibling schedule");
        for stmt_id in [s_split_contract, s_pub, s_fused_contract] {
            let origin = SourceOrigin {
                entry_instance: EntryInstanceId(prog.source_hash),
                stmt_id,
            };
            let op = plan.op_for_origin(origin).expect("sibling origin");
            assert_eq!(op.stmt_id, stmt_id);
        }
    }

    mod corpus {
        include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/corpus.rs"));
    }

    #[test]
    fn qwen4_35b_a3b_all_kernels_build_plan_graph() {
        use seismic_lang::program::ast::Item;
        use seismic_lang::program::{check_module, monomorphize_entry, parse_module};
        use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
        use seismic_loop_ir::compute::verify::verify_computation;
        use seismic_operand::TargetCapabilities;

        fn computations_src(file: &str) -> String {
            let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            let path = manifest_dir
                .join("../../../engine/kernels/computations")
                .join(file);
            std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        }

        let target_sm86 = (
            "cuda-sm86",
            test_device_cuda_sm86(),
            TargetCapabilities::from_backend(
                BackendTarget::Cuda {
                    sm_arch: 86,
                    has_nvfp4_mma: false,
                    has_dp4a: true,
                    has_bf16: true,
                },
                1,
            ),
        );

        let target_sm120 = (
            "cuda-sm120",
            test_device_cuda(),
            cuda_caps(1),
        );

        let target_vulkan = (
            "vulkan-sg64",
            test_device_vulkan(64, true),
            TargetCapabilities::from_backend(
                BackendTarget::Vulkan {
                    subgroup_size: 64,
                    has_coop_mat: false,
                    has_int8_coop_mat: false,
                    has_int_dot: true,
                    has_bf16: true,
                },
                1,
            ),
        );

        let target_metal = (
            "metal-3.2",
            test_device_metal(9),
            TargetCapabilities::from_backend(
                BackendTarget::Metal {
                    gpu_family: 9,
                    has_simdgroup_matrix: true,
                    has_nax_int8: false,
                    has_bf16: true,
                },
                1,
            ),
        );

        let target_cpu = (
            "cpu",
            test_device_cpu(64 * 1024),
            TargetCapabilities::from_backend(
                BackendTarget::Cpu {
                    has_sme2: false,
                    has_avx512_vnni: false,
                    has_neon_sdot: true,
                },
                1,
            ),
        );

        let targets = [
            target_sm86,
            target_sm120,
            target_vulkan,
            target_metal,
            target_cpu,
        ];

        let cases: &[(&str, &str, &str)] = &[
            ("streams.seismic", "stream_mix_down", "nvfp4g16a4"),
            ("streams.seismic", "stream_mix_up", "nvfp4g16a4"),
            ("streams.seismic", "stream_join", "nvfp4g16a4"),
            ("streams.seismic", "stream_collapse", "nvfp4g16a4"),
            ("streams.seismic", "repeat_rows", "nvfp4g16a4"),
            ("routed.seismic", "routed_route", "f16"),
            ("routed.seismic", "routed_route_shared", "f16"),
            ("routed.seismic", "routed_group", "f16"),
            ("routed.seismic", "routed_expand", "nvfp4g16a4"),
            ("routed.seismic", "routed_experts", "nvfp4g16a4"),
            ("routed.seismic", "routed_output", "nvfp4g16a4"),
            ("routed.seismic", "routed_combine", "f16"),
            ("ngram.seismic", "ngram_rows", "f16"),
            ("target.seismic", "stored_rows", "nvfp4g16a4"),
            ("ngram.seismic", "ngram_gate", "f16"),
            ("ngram.seismic", "ngram_inject", "f16"),
            ("attention.seismic", "pool_rows", "f16"),
            ("attention.seismic", "indexer_score", "f16"),
            ("indexer.seismic", "rows_topk", "f16"),
            ("indexer.seismic", "unit_reads", "f16"),
            ("recurrent.seismic", "gated_delta_project", "nvfp4g16a4"),
            ("recurrent.seismic", "gated_delta", "f16"),
            ("attention.seismic", "attention_project", "nvfp4g16a4"),
            ("attention.seismic", "attention_append", "f16"),
            ("attention.seismic", "attention_kv", "f16"),
            ("attention.seismic", "attention_output", "nvfp4g16a4"),
            ("dense.seismic", "project_rows", "nvfp4g16a4"),
            ("readout.seismic", "readout_head_rows", "nvfp4g16a4"),
            ("sampling.seismic", "sample_rows", "f16"),
        ];

        let mut failures = Vec::new();
        for &(file, entry_name, repr_name) in cases {
            let src = computations_src(file);
            let ast = parse_module(&src).unwrap_or_else(|e| panic!("parse {file}: {e:?}"));
            let checked = check_module(&src, &ast).unwrap_or_else(|e| panic!("check {file}: {e:?}"));
            let fn_decl = ast
                .items
                .iter()
                .find_map(|it| match it {
                    Item::Fn(f) if f.name == entry_name => Some(f),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("missing fn {entry_name} in {file}"));
            let bindings = corpus::bindings(fn_decl, repr_name, corpus::OptionalPorts { values: true, leases: false });
            let mono = monomorphize_entry(
                &checked,
                entry_name,
                bindings,
                PrecisionContract::default_fidelity_margin(),
            )
            .unwrap_or_else(|e| panic!("monomorphize {file}::{entry_name}: {e:?}"));
            let lifted = lift_monomorphized_entry(&mono)
                .unwrap_or_else(|e| panic!("lift {file}::{entry_name}: {e:?}"));
            verify_computation(&lifted.program)
                .unwrap_or_else(|e| panic!("verify_computation {file}::{entry_name}: {e:?}"));

            let mut opts = crate::ScheduleProgramOptions::for_tests();
            opts.precision = PrecisionContract::default();

            for (tname, target, caps) in &targets {
                let plan = build_plan_graph_for_device_spec(
                    &lifted.program, target, &opts.precision, Some(caps.batch_m), None,
                );
                if let Err(err) = plan {
                    failures.push(format!("{file}::{entry_name}({repr_name}) on {tname}: {err:?}"));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "Qwen4-35B-A3B plan_graph failures ({}):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn mixed_exact_and_relaxed_origins_in_one_plan_stay_isolated() {
        use seismic_loop_ir::compute::{Computation, ViewDecl};
        use seismic_loop_ir::{
            RegionParam, StorageAccess, StorageId, TensorRole, WorkDomainKind, WorkDomainRecord,
            WorkDomainStatus,
        };
        let target = test_device_cuda();
        let std_prec = PrecisionContract::default_fidelity_margin();
        let f32_r = seismic_lang::registry::representation("f32").unwrap();

        // Build one Computation containing TWO OnlineSoftmaxMerge reductions:
        //   - StmtId(1): `exact_floor: true` (must stay SerialReduce { preserve_order: true })
        //   - StmtId(2): `exact_floor: false` (must get SplitKvReduce)
        let make_os_stmt = |dom: u32, exact_floor: bool, out_v: u32| Statement::Reduce {
            domain: WorkDomainId(dom),
            iter_domain: IterationDomain::Range {
                axis: AxisId(dom),
                start: SymExpr::Const(0),
                end: SymExpr::Const(1024),
                step: SymExpr::Const(1),
            },
            law: CertifiedLaw::OnlineSoftmaxMerge {
                pivot_dtype: DType::F32,
                accum_dtype: DType::F32,
                homomorphism: SoftmaxHomomorphism::Exp,
                value_extents: vec![SymExpr::Const(64)],
                pv_value_map: Some(PvContractDesc {
                    history_kv: None,
                    value_tensor: TensorId(0),
                    aux_planes: Vec::new(),
                    value_access_map: vec![PureExpr::Axis(AxisId(dom))],
                    head_dim: SymExpr::Const(64),
                }),
                summary_maps: vec![
                    SoftmaxSummaryKind::MaxScore,
                    SoftmaxSummaryKind::SumExp,
                    SoftmaxSummaryKind::ValidBit,
                ],
                sink: None,
                nan: NanPolicy::Propagate,
            },
            pre_prune_body: None,
            prune: None,
            element_body: empty_block(),
            outputs: vec![ReduceOutput::Scalar {
                dst: ValId(out_v),
                dtype: DType::F32,
            }],
            exact_floor,
            precision_target: Some(ObservableTarget::result(0)),
        };

        let prog = Computation {
            dim_facts: Default::default(),
            extent_bounds: Vec::new(),
            source_hash: 0xABCD,
            params: vec![RegionParam::Tensor(TensorId(0))],
            lease_params: Vec::new(),
            lease_returns: Vec::new(),
            views: vec![ViewDecl::Physical {
                id: TensorId(0),
                view: seismic_loop_ir::PhysicalView {
                    storage: StorageId(0),
                    repr: f32_r,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(1024), SymExpr::Const(64)],
                    strides: vec![SymExpr::Const(64), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
                role: TensorRole::Input,
                layout: seismic_lang::program::TractableLayout {
                    modes: Vec::new(),
                    is_canonical_contiguous: true,
                    min_origin_align_bytes: 4,
                },
                granularity: seismic_lang::program::WriteGranularity {
                    data_word_elems: 1,
                    data_word_bytes: 4,
                    scale_block_elems: None,
                    scale_block_bytes: None,
                    packed_axis: None,
                },
            }],
            rings: Vec::new(),
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::AssociativeReduce,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::AssociativeReduce,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            precision: std_prec.clone(),
            exact_floors: ExactFloorSet::default(),
            provenance: DeclaredProvenance::default(),
            use_edges: Vec::new(),
            body: ComputationBlock {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: vec![
                    (StmtId(1), make_os_stmt(1, true, 1)),
                    (StmtId(2), make_os_stmt(2, false, 2)),
                ],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            result: seismic_loop_ir::RegionValue::Tensor(TensorId(0)),
        };

        let plan = build_plan_graph_for_device_spec(&prog, &target, &std_prec, Some(1), None)
        .expect("build mixed plan graph");
        let mut reductions = plan.reductions();
        let (id, exact) = reductions.next().unwrap();
        assert_eq!(id, StmtId(1));
        assert_eq!(exact.kind, ReduceScheduleKind::SerialReduce { preserve_order: true });
        let (id, relaxed) = reductions.next().unwrap();
        assert_eq!(id, StmtId(2));
        assert!(matches!(relaxed.kind, ReduceScheduleKind::SplitKvReduce { .. }));
    }
}
